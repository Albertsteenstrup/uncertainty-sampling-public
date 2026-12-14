import unittest

try:
    import torch

    from utils.uncertainty import TOKEN_METRIC_KEYS, compute_token_metrics

    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False


@unittest.skipUnless(HAVE_DEPS, "needs torch")
class TopTokenCommittalTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        scales = torch.logspace(-1, 1.3, 200)[:, None]
        self.logits = torch.randn(200, 50) * scales
        self.probs = torch.softmax(self.logits, dim=-1)

    def metrics(self, target_ids, names=("gini", "gini_top")):
        return compute_token_metrics(self.logits, target_ids, metrics=set(names))

    def test_value_is_p_max_times_one_minus_p_max(self):
        p_max = self.probs.max(dim=-1).values
        got = self.metrics(torch.zeros(200, dtype=torch.long))["gini_top"]
        self.assertTrue(torch.allclose(got, p_max * (1 - p_max), atol=1e-6))

    def test_equals_gini_when_the_drawn_token_is_the_most_likely_one(self):
        out = self.metrics(self.logits.argmax(dim=-1))
        self.assertTrue(torch.allclose(out["gini"], out["gini_top"], atol=1e-6))

    def test_never_smaller_than_gini_whichever_token_is_drawn(self):
        for token in range(self.logits.shape[1]):
            with self.subTest(token=token):
                out = self.metrics(torch.full((200,), token, dtype=torch.long))
                self.assertTrue((out["gini"] <= out["gini_top"] + 1e-6).all())

    def test_the_gap_is_positive_when_a_less_likely_token_is_drawn(self):
        least_likely = self.logits.argmin(dim=-1)
        out = self.metrics(least_likely)
        self.assertGreater((out["gini_top"] - out["gini"]).mean().item(), 0.01)

    def test_needs_no_sampler(self):
        out = compute_token_metrics(
            self.logits, torch.zeros(200, dtype=torch.long), metrics={"gini_top"}
        )
        self.assertEqual(set(out), {"gini_top"})

    def test_stays_in_range(self):
        got = self.metrics(torch.zeros(200, dtype=torch.long))["gini_top"]
        self.assertTrue(((got >= 0) & (got <= 0.25 + 1e-6)).all())


@unittest.skipUnless(HAVE_DEPS, "needs torch")
class MetricRegistryTest(unittest.TestCase):

    def test_enum_and_trace_keys_mirror_the_metric_keys(self):
        try:
            from utils.config import UncertaintyMetric
            from utils.stats_utils import UNCERTAINTY_TYPES
        except ImportError:
            self.skipTest("needs pandas")
        self.assertEqual({m.value for m in UncertaintyMetric}, set(TOKEN_METRIC_KEYS))
        self.assertEqual(set(UNCERTAINTY_TYPES), set(TOKEN_METRIC_KEYS.values()))

    def test_the_new_column_is_registered(self):
        self.assertEqual(TOKEN_METRIC_KEYS["gini_top"], "segment_ginis_top")


if __name__ == "__main__":
    unittest.main()
