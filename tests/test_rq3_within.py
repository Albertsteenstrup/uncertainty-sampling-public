import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    import numpy as np
    from sklearn.metrics import roc_auc_score

    _spec = importlib.util.spec_from_file_location("rq3_within", ROOT / "scripts/analysis/rq3_within.py")
    W = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(W)
    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False


@unittest.skipUnless(HAVE_DEPS, "needs numpy, pandas, scipy and scikit-learn")
class ShiftWithinTest(unittest.TestCase):
    def test_percentile_counts_ties_half(self):
        self.assertEqual(W.greedy_percentile(2.0, [1.0, 2.0, 3.0, 4.0]), 37.5)
        self.assertEqual(W.greedy_percentile(0.0, [1.0, 2.0]), 0.0)
        self.assertEqual(W.greedy_percentile(9.0, [1.0, 2.0]), 100.0)

    def test_verdict_reads_low_percentile_as_rise(self):
        self.assertEqual(W.percentile_verdict(30.0, 45.0), "rises")
        self.assertEqual(W.percentile_verdict(55.0, 70.0), "falls")
        self.assertEqual(W.percentile_verdict(45.0, 55.0), "no detectable change")

    def test_mean_interval_contains_mean(self):
        m, lo, hi = W.mean_with_interval(np.linspace(0, 100, 50))
        self.assertAlmostEqual(m, 50.0)
        self.assertLess(lo, m)
        self.assertGreater(hi, m)


@unittest.skipUnless(HAVE_DEPS, "needs numpy, pandas, scipy and scikit-learn")
class PredictionWithinTest(unittest.TestCase):
    def test_auc_rows_matches_sklearn_with_ties(self):
        rng = np.random.default_rng(0)
        Y = rng.integers(0, 2, size=(20, 30))
        S = rng.integers(0, 4, size=(20, 30)).astype(float)
        got = W.auc_rows(Y, S)
        for i in range(20):
            self.assertAlmostEqual(got[i], roc_auc_score(Y[i], S[i]))
        self.assertTrue(np.isnan(W.auc_rows(np.ones((1, 5)), np.arange(5.0)[None, :]))[0])

    def test_centred_features_have_zero_question_means(self):
        X = np.array([[1.0, 10.0], [3.0, 14.0], [5.0, 0.0], [7.0, 2.0], [9.0, 4.0]])
        q = np.array([0, 0, 1, 1, 1])
        c = W.group_centred(X, q)
        np.testing.assert_allclose(c[:2].mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(c[2:].mean(axis=0), 0.0, atol=1e-12)

    def test_within_auroc_ignores_a_constant_per_question(self):
        rng = np.random.default_rng(1)
        q = np.repeat(np.arange(10), 8)
        y = rng.integers(0, 2, size=len(q))
        s = rng.normal(size=len(q))
        keys = np.unique(q)
        shifted = s + rng.normal(size=10)[q] * 5
        self.assertEqual(W.within_parts(y, s, q, keys)[0].sum(), W.within_parts(y, shifted, q, keys)[0].sum())

    def test_question_signal_is_high_across_and_chance_within(self):
        rng = np.random.default_rng(2)
        q = np.repeat(np.arange(60), 20)
        p = np.repeat(np.linspace(0.05, 0.95, 60), 20)
        y = (rng.random(len(q)) < p).astype(int)
        s = p.copy()
        r = W.across_within(y, s, q, draws=200, n_resamples=200)
        self.assertGreater(r["across_repeats"], 0.75)
        self.assertAlmostEqual(r["within"], 0.5)
        self.assertGreater(r["gap_repeats_lo"], 0)

    def test_sample_signal_is_perfect_within(self):
        q = np.repeat(np.arange(30), 10)
        y = np.tile([0, 1] * 5, 30)
        s = y + np.repeat(np.arange(30), 10) * 0.01
        r = W.across_within(y, s, q, draws=100, n_resamples=100)
        self.assertEqual(r["within"], 1.0)
        self.assertEqual(r["mixed_questions"], 30)

    def test_cutoff_longer_than_trace_equals_full(self):
        values = list(np.sin(np.arange(40) / 3.0) + 2)
        f = W.series_features(values, cutoffs=(10, 100))
        self.assertEqual(f[100], f[W.FULL])
        self.assertNotEqual(f[10], f[W.FULL])


if __name__ == "__main__":
    unittest.main()
