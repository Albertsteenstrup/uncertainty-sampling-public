import math
import unittest

try:
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False


def tiny_model(tie: bool) -> "LlamaForCausalLM":
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=tie,
    )
    model = LlamaForCausalLM(config).to(torch.float64)
    model.eval()
    return model


def reference_epistemic(model, full_ids, n_context):
    params = [p for p in model.parameters() if p.requires_grad]
    values = []
    for t in range(n_context, full_ids.shape[1]):
        with torch.enable_grad():
            logits = model(input_ids=full_ids).logits[0]
            prob = torch.softmax(logits[t - 1], dim=-1)[full_ids[0, t]]
            grads = torch.autograd.grad(prob, params, allow_unused=True)
        values.append(sum(float(g.pow(2).sum()) for g in grads if g is not None))
    return torch.tensor(values, dtype=torch.float64)


@unittest.skipUnless(HAVE_DEPS, "needs torch and transformers")
class EpistemicTest(unittest.TestCase):
    def test_bf16_gradients_are_reduced_in_fp32(self):
        from utils.uncertainty import squared_gradient_norm

        grads = [torch.tensor([0.10009765625, -0.30078125], dtype=torch.bfloat16),
                 None, torch.tensor([0.0625, 0.5], dtype=torch.bfloat16)]
        expected = (205 / 2048) ** 2 + (77 / 256) ** 2 + (1 / 16) ** 2 + (1 / 2) ** 2
        got = squared_gradient_norm(grads)
        self.assertEqual(got.dtype, torch.float32)
        self.assertAlmostEqual(got.item(), expected, delta=expected * 1e-6)

    def setUp(self):
        torch.manual_seed(1)
        self.full_ids = torch.randint(0, 64, (1, 14))
        self.n_context = 4

    def _check_against_reference(self, tie: bool):
        from utils.uncertainty import compute_epistemic

        model = tiny_model(tie)
        got = compute_epistemic(model, self.full_ids, self.n_context).double()
        want = reference_epistemic(model, self.full_ids, self.n_context)
        self.assertEqual(got.shape, want.shape)
        self.assertFalse(torch.isnan(got).any())
        self.assertTrue(
            torch.allclose(got, want, rtol=1e-4, atol=1e-10),
            msg=f"\ngot  {got.tolist()}\nwant {want.tolist()}",
        )

    def test_matches_fresh_backward_per_position(self):
        self._check_against_reference(tie=False)

    def test_matches_with_tied_embeddings(self):
        self._check_against_reference(tie=True)

    def test_batched_gradients_match_independent_token_targets(self):
        from utils.uncertainty import compute_epistemic

        for tie in (False, True):
            for batch in (2, 3, 4, 8, 16):
                with self.subTest(tie=tie, batch=batch):
                    model = tiny_model(tie)
                    got = compute_epistemic(
                        model, self.full_ids, self.n_context,
                        backward_batch_size=batch,
                    ).double()
                    want = reference_epistemic(model, self.full_ids, self.n_context)
                    self.assertTrue(torch.allclose(got, want, rtol=1e-4, atol=1e-10),
                                    msg=f"\ngot {got.tolist()}\nwant {want.tolist()}")

    def test_batched_bf16_gradients_retain_serial_values(self):
        from utils.uncertainty import compute_epistemic

        for tie in (False, True):
            with self.subTest(tie=tie):
                model = tiny_model(tie).to(torch.bfloat16)
                serial = compute_epistemic(model, self.full_ids, self.n_context)
                for batch in (3, 4, 8):
                    batched = compute_epistemic(
                        model, self.full_ids, self.n_context, backward_batch_size=batch,
                    )
                    self.assertTrue(torch.allclose(batched, serial, rtol=0.01, atol=1e-8),
                                    msg=f"\nserial {serial.tolist()}\nbatched {batched.tolist()}")

    def test_batched_stride_and_skip_preserve_position_meaning(self):
        from utils.uncertainty import compute_epistemic

        model = tiny_model(True)
        serial = compute_epistemic(model, self.full_ids, self.n_context,
                                   stride=3, skip_bounds=(0.01, 0.02))
        batched = compute_epistemic(model, self.full_ids, self.n_context,
                                    stride=3, skip_bounds=(0.01, 0.02),
                                    backward_batch_size=2)
        self.assertTrue(torch.allclose(serial, batched, rtol=1e-4, atol=1e-10,
                                       equal_nan=True))

    def test_rejects_invalid_backward_batch_size(self):
        from utils.uncertainty import compute_epistemic

        for batch in (0, -1, 1.5, True):
            with self.subTest(batch=batch), self.assertRaises(ValueError):
                compute_epistemic(tiny_model(False), self.full_ids, self.n_context,
                                  backward_batch_size=batch)

    def test_values_are_positive(self):
        from utils.uncertainty import compute_epistemic

        got = compute_epistemic(tiny_model(False), self.full_ids, self.n_context)
        self.assertTrue((got > 0).all())

    def test_stride_scores_every_kth_position_and_leaves_nan(self):
        from utils.uncertainty import compute_epistemic

        model = tiny_model(False)
        full = compute_epistemic(model, self.full_ids, self.n_context, stride=1)
        strided = compute_epistemic(model, self.full_ids, self.n_context, stride=3)
        for r in range(full.shape[0]):
            if r % 3 == 0:
                self.assertAlmostEqual(strided[r].item(), full[r].item(), places=5)
            else:
                self.assertTrue(math.isnan(strided[r].item()), msg=f"position {r}")

    def test_rejects_bad_stride(self):
        from utils.uncertainty import compute_epistemic

        with self.assertRaises(ValueError):
            compute_epistemic(tiny_model(False), self.full_ids, self.n_context, stride=0)

    def test_restores_training_mode(self):
        from utils.uncertainty import compute_epistemic

        model = tiny_model(False)
        model.train()
        compute_epistemic(model, self.full_ids, self.n_context)
        self.assertTrue(model.training)

    def test_segment_means_ignore_skipped_positions(self):
        from utils.uncertainty import segment_means

        per_token = torch.tensor([1.0, float("nan"), 3.0, float("nan")])
        self.assertAlmostEqual(segment_means(per_token, [0], 4)[0], 2.0)
        means = segment_means(per_token, [0, 1, 2, 3], 4)
        self.assertEqual(means[0], 1.0)
        self.assertTrue(math.isnan(means[1]))


@unittest.skipUnless(HAVE_DEPS, "needs torch and transformers")
class SkipRuleTest(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(1)
        self.full_ids = torch.randint(0, 64, (1, 14))
        self.n_context = 4
        self.model = tiny_model(False)

    def independent_probs(self):
        with torch.no_grad():
            logits = self.model(input_ids=self.full_ids).logits[0]
        probs = torch.softmax(logits[self.n_context - 1 : -1], dim=-1)
        targets = self.full_ids[0, self.n_context :]
        return probs[torch.arange(len(targets)), targets]

    def every_token(self):
        from utils.uncertainty import compute_epistemic

        return compute_epistemic(self.model, self.full_ids, self.n_context)

    def test_drawn_token_probs_match_the_full_logits_route(self):
        from utils.uncertainty import drawn_token_probs

        with torch.no_grad():
            hidden = self.model(
                input_ids=self.full_ids, output_hidden_states=True
            ).hidden_states[-1][0]
        got = drawn_token_probs(
            self.model.get_output_embeddings(), hidden, self.full_ids, self.n_context, chunk=3
        )
        self.assertEqual(got.shape, (10,))
        self.assertTrue(torch.allclose(got.double(), self.independent_probs(), rtol=1e-4))

    def test_bounds_that_skip_nothing_change_nothing(self):
        from utils.uncertainty import compute_epistemic

        got = compute_epistemic(
            self.model, self.full_ids, self.n_context, skip_bounds=(0.0, 1.0)
        )
        self.assertTrue(torch.equal(got, self.every_token()))

    def test_skipped_positions_are_zero_and_the_rest_match_every_token(self):
        from utils.uncertainty import compute_epistemic

        probs = self.independent_probs()
        ranked = probs.sort().values
        low = float((ranked[4] + ranked[5]) / 2)
        skipped = probs < low
        self.assertEqual(int(skipped.sum()), 5)
        got = compute_epistemic(
            self.model, self.full_ids, self.n_context, skip_bounds=(low, 1.0)
        )
        full = self.every_token()
        self.assertFalse(torch.isnan(got).any())
        self.assertTrue((got[skipped] == 0.0).all())
        self.assertTrue(torch.allclose(got[~skipped], full[~skipped], rtol=1e-5))

    def test_the_upper_bound_skips_likely_tokens(self):
        from utils.uncertainty import compute_epistemic

        probs = self.independent_probs()
        ranked = probs.sort().values
        high = float((ranked[6] + ranked[7]) / 2)
        skipped = probs > high
        self.assertEqual(int(skipped.sum()), 3)
        got = compute_epistemic(
            self.model, self.full_ids, self.n_context, skip_bounds=(0.0, high)
        )
        self.assertTrue((got[skipped] == 0.0).all())
        self.assertTrue((got[~skipped] > 0).all())

    def test_skipping_every_position_gives_zeros_without_error(self):
        from utils.uncertainty import compute_epistemic

        high = float(self.independent_probs().min()) / 2
        got = compute_epistemic(
            self.model, self.full_ids, self.n_context, skip_bounds=(0.0, high)
        )
        self.assertTrue((got == 0.0).all())

    def test_rule_and_stride_together(self):
        from utils.uncertainty import compute_epistemic

        probs = self.independent_probs()
        low = float((probs.sort().values[4] + probs.sort().values[5]) / 2)
        got = compute_epistemic(
            self.model, self.full_ids, self.n_context, stride=2, skip_bounds=(low, 1.0)
        )
        full = self.every_token()
        for r in range(got.shape[0]):
            if r % 2:
                self.assertTrue(math.isnan(got[r].item()), msg=f"off-stride position {r}")
            elif probs[r] < low:
                self.assertEqual(got[r].item(), 0.0, msg=f"skipped position {r}")
            else:
                self.assertAlmostEqual(got[r].item(), full[r].item(), places=5)

    def test_rejects_bad_bounds(self):
        from utils.uncertainty import compute_epistemic

        for bounds in ((0.9, 0.1), (-0.1, 0.5), (0.1, 1.5)):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                compute_epistemic(
                    self.model, self.full_ids, self.n_context, skip_bounds=bounds
                )


if __name__ == "__main__":
    unittest.main()
