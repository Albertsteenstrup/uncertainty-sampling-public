import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    import numpy as np

    _spec = importlib.util.spec_from_file_location("rq1_shift", ROOT / "scripts/analysis/rq1_shift.py")
    S = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(S)
    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False


@unittest.skipUnless(HAVE_DEPS, "needs numpy and pandas")
class ShiftTest(unittest.TestCase):
    def test_d_sign_and_size(self):
        ref, new = np.array([0.0, 1.0, 2.0]), np.array([2.0, 3.0, 4.0])
        self.assertAlmostEqual(S.cohens_d(ref, new), 2.0)
        self.assertAlmostEqual(S.cohens_d(new, ref), -2.0)
        self.assertTrue(np.isnan(S.cohens_d([1.0], new)))
        self.assertTrue(np.isnan(S.cohens_d([1.0, 1.0], [1.0, 1.0])))

    def test_weighted_d_equals_d_on_the_resampled_traces(self):
        rng = np.random.default_rng(0)
        q = 40
        m0, m1 = (rng.random(q) < 0.7).astype(float), (rng.random(q) < 0.6).astype(float)
        x0, x1 = rng.normal(size=q) * m0, (rng.normal(size=q) + 0.5) * m1
        counts = rng.multinomial(q, np.full(q, 1 / q), size=5).astype(float)
        got = S.weighted_d(counts, m0, x0, m1, x1)
        for b in range(5):
            idx = np.repeat(np.arange(q), counts[b].astype(int))
            want = S.cohens_d(x0[idx][m0[idx] == 1], x1[idx][m1[idx] == 1])
            self.assertAlmostEqual(got[b], want, places=10)

    def test_verdict_rule(self):
        self.assertEqual(S.verdict(50, 50, 0.1, 0.4), "rises")
        self.assertEqual(S.verdict(50, 50, -0.4, -0.1), "falls")
        self.assertEqual(S.verdict(50, 50, -0.1, 0.2), "no detectable change")
        self.assertEqual(S.verdict(4, 50, 0.1, 0.4), "not estimable")
        self.assertEqual(S.verdict(50, 50, float("nan"), 0.4), "not estimable")


if __name__ == "__main__":
    unittest.main()
