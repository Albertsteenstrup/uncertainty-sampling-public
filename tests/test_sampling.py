import math
import unittest

try:
    import torch

    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

if HAVE_TORCH:
    from utils.sampling import (
        DEFAULT_SEED,
        SAMPLER_SWEEP,
        SamplerConfig,
        apply_min_p,
        apply_temperature,
        apply_top_k,
        apply_top_p,
        apply_truncation,
        entropy_from_log_probs,
        get_sampler,
        sampler_from_args,
        sampling_log_probs,
    )
    from utils.uncertainty import compute_token_metrics


def _logits(*values):
    return torch.tensor([list(values)], dtype=torch.float32)


def _kept(logits):
    return set(torch.isfinite(logits[0]).nonzero().flatten().tolist())


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class TruncationRuleTest(unittest.TestCase):
    def test_top_k_keeps_exactly_k(self):
        logits = _logits(5.0, 4.0, 3.0, 2.0, 1.0)
        self.assertEqual(_kept(apply_top_k(logits, 2)), {0, 1})
        self.assertEqual(_kept(apply_top_k(logits, 5)), {0, 1, 2, 3, 4})

    def test_top_k_larger_than_vocab_is_a_no_op(self):
        logits = _logits(5.0, 4.0, 3.0)
        self.assertEqual(_kept(apply_top_k(logits, 100)), {0, 1, 2})

    def test_top_k_none_is_a_no_op(self):
        logits = _logits(5.0, 4.0, 3.0)
        self.assertTrue(torch.equal(apply_top_k(logits, None), logits))

    def test_top_p_keeps_the_token_that_crosses_the_threshold(self):
        logits = torch.tensor([[0.5, 0.3, 0.2]]).log()
        self.assertEqual(_kept(apply_top_p(logits, 0.7)), {0, 1})
        self.assertEqual(_kept(apply_top_p(logits, 0.5)), {0})

    def test_top_p_always_keeps_the_mode(self):
        logits = torch.tensor([[0.9, 0.05, 0.05]]).log()
        self.assertEqual(_kept(apply_top_p(logits, 0.1)), {0})

    def test_top_p_one_is_a_no_op(self):
        logits = torch.tensor([[0.5, 0.3, 0.2]]).log()
        self.assertEqual(_kept(apply_top_p(logits, 1.0)), {0, 1, 2})

    def test_min_p_is_relative_to_the_mode(self):
        logits = torch.tensor([[0.6, 0.35, 0.05]]).log()
        self.assertEqual(_kept(apply_min_p(logits, 0.5)), {0, 1})
        self.assertEqual(_kept(apply_min_p(logits, 0.9)), {0})

    def test_truncation_order_is_temperature_then_min_p_then_top_k_then_top_p(self):
        probs = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
        logits = probs.log()
        cfg = SamplerConfig(name="t", temperature=1.0, top_k=3, top_p=0.9)
        self.assertEqual(_kept(apply_truncation(logits, cfg)), {0, 1, 2})

        by_hand = apply_top_p(apply_top_k(logits, 3), 0.9)
        self.assertEqual(
            _kept(apply_truncation(logits, cfg)), _kept(by_hand)
        )


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class TemperatureTest(unittest.TestCase):
    def test_temperature_one_is_a_no_op(self):
        logits = _logits(2.0, 1.0, 0.0)
        self.assertTrue(torch.allclose(apply_temperature(logits, 1.0), logits))

    def test_temperature_zero_collapses_onto_the_argmax(self):
        logits = _logits(1.0, 5.0, 3.0)
        probs = apply_temperature(logits, 0.0).softmax(-1)
        self.assertAlmostEqual(probs[0, 1].item(), 1.0, places=6)
        self.assertAlmostEqual(probs[0, 0].item(), 0.0, places=6)

    def test_greedy_scaled_entropy_is_zero_not_nan(self):
        logits = _logits(1.0, 5.0, 3.0)
        h = entropy_from_log_probs(
            torch.log_softmax(apply_temperature(logits, 0.0), dim=-1)
        )
        self.assertFalse(torch.isnan(h).any())
        self.assertAlmostEqual(h.item(), 0.0, places=6)

    def test_lower_temperature_lowers_entropy(self):
        logits = _logits(2.0, 1.0, 0.5, 0.0)
        entropies = [
            entropy_from_log_probs(
                torch.log_softmax(apply_temperature(logits, t), dim=-1)
            ).item()
            for t in (0.3, 0.7, 1.0, 2.0)
        ]
        self.assertEqual(entropies, sorted(entropies))


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class EffectiveEntropyTest(unittest.TestCase):
    def test_truncation_never_raises_entropy(self):
        logits = torch.randn(64, 500)
        cfg = SamplerConfig(name="t", temperature=1.0, top_k=10)
        h_full = entropy_from_log_probs(torch.log_softmax(logits, dim=-1))
        h_eff = entropy_from_log_probs(sampling_log_probs(logits, cfg))
        self.assertTrue((h_eff <= h_full + 1e-5).all())

    def test_top_k_caps_effective_entropy_at_log_k(self):
        logits = torch.randn(32, 500)
        cfg = SamplerConfig(name="t", temperature=1.0, top_k=10)
        h_eff = entropy_from_log_probs(sampling_log_probs(logits, cfg))
        self.assertTrue((h_eff <= math.log(10) + 1e-5).all())

    def test_pure_temperature_leaves_scaled_and_effective_equal(self):
        logits = torch.randn(16, 200)
        cfg = SamplerConfig(name="temp-0.7", temperature=0.7)
        out = compute_token_metrics(
            logits,
            torch.zeros(16, dtype=torch.long),
            metrics={"entropy", "entropy_scaled", "entropy_effective"},
            sampler=cfg,
        )
        self.assertTrue(
            torch.allclose(out["entropy_scaled"], out["entropy_effective"], atol=1e-6)
        )
        self.assertFalse(
            torch.allclose(out["entropy"], out["entropy_scaled"], atol=1e-3)
        )

    def test_h_full_is_identical_across_samplers(self):
        logits = torch.randn(16, 200)
        targets = torch.zeros(16, dtype=torch.long)
        reference = None
        for cfg in SAMPLER_SWEEP.values():
            out = compute_token_metrics(
                logits, targets, metrics={"entropy"}, sampler=cfg
            )
            if reference is None:
                reference = out["entropy"]
            else:
                self.assertTrue(torch.equal(reference, out["entropy"]))

    def test_sampler_dependent_metrics_refuse_to_guess(self):
        with self.assertRaises(ValueError) as ctx:
            compute_token_metrics(
                torch.randn(4, 50),
                torch.zeros(4, dtype=torch.long),
                metrics={"entropy_effective"},
            )
        self.assertIn("entropy_effective", str(ctx.exception))

    def test_sampler_independent_metrics_need_no_sampler(self):
        out = compute_token_metrics(
            torch.randn(4, 50),
            torch.zeros(4, dtype=torch.long),
            metrics={"entropy", "gini", "self_certainty", "deepconf"},
        )
        self.assertEqual(
            set(out), {"entropy", "gini", "self_certainty", "deepconf"}
        )


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class SamplerConfigTest(unittest.TestCase):
    def test_sweep_covers_the_designed_conditions(self):
        self.assertEqual(
            set(SAMPLER_SWEEP),
            {
                "greedy",
                "topp0.95-t0.6",
                "topp0.95-t1.0",
                "topp0.95-t1.5",
                "nocut-t0.6",
                "minp0.1-t1.5",
            },
        )

    def test_settings_have_the_designed_parameters(self):
        expected = {
            "greedy": (0.0, None, None),
            "topp0.95-t0.6": (0.6, 0.95, None),
            "topp0.95-t1.0": (1.0, 0.95, None),
            "topp0.95-t1.5": (1.5, 0.95, None),
            "nocut-t0.6": (0.6, None, None),
            "minp0.1-t1.5": (1.5, None, 0.1),
        }
        for name, (temperature, top_p, min_p) in expected.items():
            cfg = get_sampler(name)
            self.assertEqual(
                (cfg.temperature, cfg.top_p, cfg.min_p, cfg.top_k),
                (temperature, top_p, min_p, None),
                msg=name,
            )

    def test_neighbours_differ_in_one_factor(self):
        pairs = [
            ("topp0.95-t0.6", "topp0.95-t1.0"),
            ("topp0.95-t1.0", "topp0.95-t1.5"),
            ("topp0.95-t0.6", "nocut-t0.6"),
            ("topp0.95-t1.5", "minp0.1-t1.5"),
        ]
        for a, b in pairs:
            ca, cb = get_sampler(a), get_sampler(b)
            if (ca.top_p, ca.min_p) == (cb.top_p, cb.min_p):
                self.assertNotEqual(ca.temperature, cb.temperature, msg=(a, b))
            else:
                self.assertEqual(ca.temperature, cb.temperature, msg=(a, b))

    def test_no_name_is_a_substring_of_another(self):
        names = list(SAMPLER_SWEEP)
        for a in names:
            for b in names:
                if a != b:
                    self.assertNotIn(a, b, msg=f"{a!r} is inside {b!r}")

    def test_greedy_neither_scales_ambiguously_nor_truncates(self):
        greedy = get_sampler("greedy")
        self.assertTrue(greedy.is_greedy)
        self.assertFalse(greedy.truncates)

    def test_truncation_at_temperature_zero_is_rejected(self):
        with self.assertRaises(ValueError):
            SamplerConfig(name="nonsense", temperature=0.0, top_k=10)

    def test_provenance_round_trips(self):
        for cfg in SAMPLER_SWEEP.values():
            restored = SamplerConfig.from_provenance(cfg.provenance())
            self.assertEqual(restored, cfg, msg=cfg.name)

    def test_provenance_records_inactive_parameters_explicitly(self):
        block = get_sampler("nocut-t0.6").provenance()
        for key in ("top_k", "top_p", "min_p", "seed", "temperature"):
            self.assertIn(key, block)
        self.assertIsNone(block["top_k"])

    def test_missing_provenance_raises_rather_than_defaulting(self):
        with self.assertRaises(KeyError):
            SamplerConfig.from_provenance({})

    def test_vllm_kwargs_use_the_disabled_sentinels(self):
        kwargs = get_sampler("minp0.1-t1.5").to_vllm_kwargs()
        self.assertEqual(kwargs["top_k"], 0)
        self.assertEqual(kwargs["top_p"], 1.0)
        self.assertEqual(kwargs["min_p"], 0.1)
        self.assertEqual(kwargs["n"], 1)
        self.assertEqual(kwargs["seed"], DEFAULT_SEED)


class ArgParsingTest(unittest.TestCase):

    class Args:
        def __init__(self, **kw):
            self.sampler = kw.get("sampler")
            self.temperature = kw.get("temperature")
            self.top_k = kw.get("top_k")
            self.top_p = kw.get("top_p")
            self.min_p = kw.get("min_p")
            self.seed = kw.get("seed", 1234)

    def test_named_preset(self):
        from utils.sampling import sampler_from_args as parse

        self.assertEqual(parse(self.Args(sampler="topp0.95-t0.6")).top_p, 0.95)

    def test_preset_plus_override_is_rejected(self):
        from utils.sampling import sampler_from_args as parse

        with self.assertRaises(ValueError):
            parse(self.Args(sampler="topp0.95-t0.6", temperature=0.5))

    def test_ad_hoc_config_matching_a_preset_takes_the_preset_name(self):
        from utils.sampling import sampler_from_args as parse

        self.assertEqual(
            parse(self.Args(temperature=1.5, min_p=0.1)).name, "minp0.1-t1.5"
        )

    def test_ad_hoc_config_gets_a_descriptive_name(self):
        from utils.sampling import sampler_from_args as parse

        self.assertEqual(parse(self.Args(temperature=0.5, top_k=5)).name, "t0.5-k5")

    def test_nothing_specified_is_rejected(self):
        from utils.sampling import sampler_from_args as parse

        with self.assertRaises(ValueError):
            parse(self.Args())


if __name__ == "__main__":
    unittest.main()
