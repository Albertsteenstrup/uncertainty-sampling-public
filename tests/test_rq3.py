import math
import unittest

try:
    import numpy as np

    from utils import rq3

    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False


@unittest.skipUnless(HAVE_DEPS, "needs numpy")
class Icc1Test(unittest.TestCase):
    def test_known_variance_shares(self):
        rng = np.random.default_rng(0)
        g = np.repeat(np.arange(400), 30)
        between = rng.normal(0, 1.0, 400)[g]
        within = rng.normal(0, 1.0, len(g))
        self.assertAlmostEqual(rq3.icc1(between + within, g), 0.5, delta=0.05)
        self.assertAlmostEqual(rq3.icc1(within, g), 0.0, delta=0.03)
        self.assertGreater(rq3.icc1(between + 0.1 * within, g), 0.95)

    def test_unequal_group_sizes_match_the_textbook_formula(self):
        v = np.array([1, 2, 3, 6, 7, 2.5, 3.5, 4.5, 5.5], dtype=float)
        g = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
        means = {0: 2.0, 1: 6.5, 2: 4.0}
        grand = v.mean()
        msb = (3 * (2 - grand) ** 2 + 2 * (6.5 - grand) ** 2 + 4 * (4 - grand) ** 2) / 2
        msw = sum((x - means[k]) ** 2 for x, k in zip(v, g)) / (9 - 3)
        k0 = (9 - (9 + 4 + 16) / 9) / 2
        self.assertAlmostEqual(rq3.icc1(v, g), (msb - msw) / (msb + (k0 - 1) * msw))

    def test_one_group_is_not_defined(self):
        self.assertTrue(math.isnan(rq3.icc1([1.0, 2.0, 3.0], [0, 0, 0])))


@unittest.skipUnless(HAVE_DEPS, "needs numpy")
class WithinQuestionAurocTest(unittest.TestCase):
    def test_pairs_stay_inside_questions(self):
        v = [1, 2, 5, 6, 10, 11, 3, 4, 7]
        g = [0, 0, 0, 0, 1, 1, 1, 1, 2]
        w = [0, 0, 1, 1, 0, 0, 1, 1, 0]
        auc, pairs, mixed = rq3.within_question_auroc(v, g, w, +1)
        self.assertEqual((auc, pairs, mixed), (0.5, 8, 2))

    def test_direction_and_ties(self):
        v = [1, 1, 2, 2]
        g = [0, 0, 0, 0]
        w = [0, 1, 0, 1]
        self.assertEqual(rq3.within_question_auroc(v, g, w, +1)[0], 0.5)
        self.assertEqual(rq3.within_question_auroc([1, 3], [0, 0], [0, 1], +1)[0], 1.0)
        self.assertEqual(rq3.within_question_auroc([1, 3], [0, 0], [0, 1], -1)[0], 0.0)

    def test_parts_give_the_same_pooled_auroc(self):
        rng = np.random.default_rng(4)
        g = np.repeat(np.arange(60), 16)
        w = rng.random(len(g)) < 0.4
        v = rng.normal(size=len(g)) + 0.5 * w
        auc, pairs, mixed = rq3.within_question_auroc(v, g, w, +1)
        parts = rq3.within_question_parts(v, g, w, +1)
        self.assertAlmostEqual(sum(p[0] for p in parts.values()) / sum(p[1] for p in parts.values()), auc)
        self.assertEqual((len(parts), sum(p[1] for p in parts.values())), (mixed, pairs))
        lo, hi = rq3.bootstrap_within(parts, n_resamples=500)
        self.assertLess(lo, auc)
        self.assertGreater(hi, auc)

    def test_no_mixed_question(self):
        auc, pairs, mixed = rq3.within_question_auroc([1, 2], [0, 1], [0, 1], +1)
        self.assertTrue(math.isnan(auc))
        self.assertEqual((pairs, mixed), (0, 0))


@unittest.skipUnless(HAVE_DEPS, "needs numpy")
class BootstrapTest(unittest.TestCase):
    def test_interval_covers_the_estimate_and_is_reproducible(self):
        rng = np.random.default_rng(1)
        g = np.repeat(np.arange(150), 20)
        v = rng.normal(0, 1, 150)[g] + rng.normal(0, 1, len(g))
        est = rq3.icc1(v, g)
        lo, hi = rq3.bootstrap(lambda gg, vv: rq3.icc1(vv, gg), g, [v], n_resamples=300)
        self.assertLess(lo, est)
        self.assertGreater(hi, est)
        self.assertEqual((lo, hi), rq3.bootstrap(lambda gg, vv: rq3.icc1(vv, gg), g, [v], n_resamples=300))

    def test_a_question_drawn_twice_is_two_groups(self):
        seen = []
        rq3.bootstrap(lambda gg, vv: seen.append(len(np.unique(gg))) or 0.0, [0, 0, 1, 1], [[1, 2, 3, 4]], n_resamples=20)
        self.assertTrue(all(n == 2 for n in seen))


if __name__ == "__main__":
    unittest.main()
