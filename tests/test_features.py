import math
import unittest

try:
    import numpy as np

    from utils.stats_utils import extract_trace_features, paper_profile_features

    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False


@unittest.skipUnless(HAVE_DEPS, "needs numpy, scipy, pandas, statsmodels")
class PaperProfileFeaturesTest(unittest.TestCase):
    def test_quarters_and_a_perfect_line(self):
        trace = np.arange(8, dtype=float)
        f = paper_profile_features(trace)
        self.assertAlmostEqual(f["mu_early"], 0.5)
        self.assertAlmostEqual(f["mu_mid"], 3.5)
        self.assertAlmostEqual(f["mu_late"], 6.5)
        self.assertAlmostEqual(f["slope"], 1.0)
        self.assertAlmostEqual(f["r2"], 1.0)

    def test_skipped_positions_are_dropped_not_zeroed(self):
        full = np.arange(12, dtype=float) + 1.0
        strided = full.copy()
        strided[1::2] = np.nan
        f = paper_profile_features(strided)
        self.assertAlmostEqual(f["slope"], 1.0)
        self.assertAlmostEqual(f["r2"], 1.0)
        self.assertGreater(f["mu_early"], 0.0)

    def test_constant_trace_has_zero_slope_and_zero_r2(self):
        f = paper_profile_features(np.full(10, 2.0))
        self.assertAlmostEqual(f["slope"], 0.0)
        self.assertEqual(f["r2"], 0.0)

    def test_too_short_returns_nothing(self):
        self.assertEqual(paper_profile_features([1.0, 2.0, 3.0]), {})

    def test_prefix(self):
        f = paper_profile_features(np.arange(8.0), prefix="U_D.")
        self.assertIn("U_D.slope", f)

    def test_wide_features_ignore_nan(self):
        trace = np.array([1.0, np.nan, 3.0, np.nan, 5.0])
        f = extract_trace_features(trace)
        self.assertAlmostEqual(f["mean"], 3.0)
        self.assertFalse(any(isinstance(v, float) and math.isnan(v) for v in f.values()))


if __name__ == "__main__":
    unittest.main()
