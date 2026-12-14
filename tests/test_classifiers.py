import json
import math
import unittest
from pathlib import Path

try:
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    from utils import classifiers as C

    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False

ROOT = Path(__file__).resolve().parents[1]


def row_with(series, count=None):
    n = len(next(iter(series.values()))) if count is None else count
    token = {key: list(values) + [0.0] for key, values in series.items()}
    return {"reasoning_token_count": n, "segmentations": {"token": token}}


@unittest.skipUnless(HAVE_DEPS, "needs numpy and scikit-learn")
class WeightedAucTest(unittest.TestCase):
    def test_matches_sklearn_with_ties_and_repeated_rows(self):
        rng = np.random.default_rng(0)
        s = np.round(rng.normal(size=60), 1)
        y = (rng.random(60) < 0.4).astype(float)
        w = rng.integers(0, 3, size=60).astype(float)
        ours = C._weighted_auc(s, y, np.vstack([np.ones(60), w]))
        self.assertAlmostEqual(ours[0], roc_auc_score(y, s), places=12)
        rep = np.repeat(np.arange(60), w.astype(int))
        self.assertAlmostEqual(ours[1], roc_auc_score(y[rep], s[rep]), places=12)


@unittest.skipUnless(HAVE_DEPS, "needs numpy and scikit-learn")
class FloorAndFoldsTest(unittest.TestCase):
    def test_floor_is_five_of_each_class(self):
        self.assertFalse(C.estimable([1] * 40 + [0] * 4))
        self.assertTrue(C.estimable([1] * 40 + [0] * 5))
        self.assertIsNone(C.cross_validate(np.zeros((44, 2)), [1] * 40 + [0] * 4, "lr"))

    def test_folds_are_the_papers_stratified_split(self):
        y = np.array([1] * 30 + [0] * 7)
        ours = C.folds(y)
        ref = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
        self.assertEqual([t.tolist() for _, t in ours], [t.tolist() for _, t in ref])
        for _, test in ours:
            self.assertTrue(0 < y[test].sum() < len(test))

    def test_models_use_the_paper_settings(self):
        lr = C.build_model("lr").steps[-1][1]
        gb = C.build_model("gb").steps[-1][1]
        self.assertEqual((lr.C, lr.max_iter, lr.random_state), (1.0, 1000, 42))
        self.assertEqual((gb.n_estimators, gb.max_depth, gb.random_state), (100, 3, 42))
        self.assertEqual(C.build_model("lr").steps[0][0], "standardscaler")

    def test_cross_validate_gives_one_prediction_per_row(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(80, 3))
        y = (X[:, 0] + rng.normal(scale=0.5, size=80) > 0).astype(int)
        out = C.cross_validate(X, y, "lr")
        self.assertTrue(np.isfinite(out["oof"]).all())
        self.assertEqual(len(out["fold_auroc"]), 5)
        self.assertGreater(out["auroc_pooled"], 0.7)


@unittest.skipUnless(HAVE_DEPS, "needs numpy and scikit-learn")
class FeatureAndBaselineTest(unittest.TestCase):
    def series(self, n):
        x = np.arange(n, dtype=float)
        return {"segment_entropies": x, "segment_ginis": x[::-1].copy(), "segment_epistemics": (x % 7) + 1.0}

    def test_short_trace_enters_whole_and_prefix_uses_first_tokens(self):
        row = row_with(self.series(40))
        full = C.profile_features(C.trace_series(row))
        self.assertEqual(set(full), set(C.FEATURES))
        self.assertEqual(C.profile_features(C.trace_series(row), cutoff=3072), full)
        cut = C.profile_features(C.trace_series(row), cutoff=10)
        self.assertAlmostEqual(cut["distributional_slope"], 1.0)
        self.assertAlmostEqual(cut["distributional_mu_late"], np.mean([8, 9]))

    def test_too_short_prefix_gives_no_features(self):
        row = row_with(self.series(40))
        self.assertIsNone(C.profile_features(C.trace_series(row), cutoff=3))

    def test_deepconf_lowest_group(self):
        c = [5.0] * 200 + [1.0] * 128 + [5.0] * 50
        self.assertAlmostEqual(C.deepconf_lowest_group(c), 1.0)
        self.assertAlmostEqual(C.deepconf_lowest_group([2.0, 4.0]), 3.0)
        self.assertTrue(math.isnan(C.deepconf_lowest_group([])))

    def test_baselines_read_the_reasoning_trace_only(self):
        row = row_with({"segment_self_certainties": [1.0, 3.0], "segment_confidences": [2.0, 2.0]})
        row["segmentations"]["token"]["segment_self_certainties"][-1] = 100.0
        b = C.baseline_scores(row)
        self.assertEqual(b, {"self_certainty": 2.0, "deepconf_lowest_group": 2.0})


@unittest.skipUnless(HAVE_DEPS, "needs numpy and scikit-learn")
class BootstrapAndVerdictTest(unittest.TestCase):
    def test_verdict_bands(self):
        self.assertEqual(C.verdict(-0.04, 0.03), "as well")
        self.assertEqual(C.verdict(0.06, 0.10), "better")
        self.assertEqual(C.verdict(-0.12, -0.051), "worse")
        self.assertEqual(C.verdict(-0.02, 0.07), "inconclusive")

    def test_identical_settings_give_zero_difference(self):
        rng = np.random.default_rng(2)
        q = np.arange(200)
        y = (rng.random(200) < 0.5).astype(int)
        s = rng.random(200)
        a = {"qid": q, "y": y, "score": s}
        out = C.paired_bootstrap(q, a, a, n_resamples=500)
        self.assertEqual((out["lo"], out["hi"], out["verdict"]), (0.0, 0.0, "as well"))

    def test_missing_questions_and_a_clear_drop(self):
        rng = np.random.default_rng(3)
        q = np.arange(300)
        y = (rng.random(300) < 0.5).astype(int)
        good = {"qid": q, "y": y, "score": y + rng.normal(scale=0.3, size=300)}
        keep = q[q % 4 != 0]
        bad = {"qid": keep, "y": y[keep], "score": rng.random(len(keep))}
        out = C.paired_bootstrap(q, good, bad, n_resamples=500)
        self.assertEqual(out["verdict"], "worse")
        self.assertLess(out["hi"], -0.3)


@unittest.skipUnless(HAVE_DEPS, "needs numpy and scikit-learn")
class SavedFeaturesTest(unittest.TestCase):

    def test_matches_saved_csv(self):
        cid = "llama-3.2-1b_gsm8k_greedy"
        pkl = ROOT / f"data/production-20261110/{cid}/{cid}_epistemic.pkl.gz"
        csv = ROOT / f"data/production-20261110/{cid}/{cid}_features.csv"
        if not (pkl.exists() and csv.exists()):
            self.skipTest("local production data not present")
        import pandas as pd
        rows = pd.read_pickle(pkl).to_dict("records")
        saved = pd.read_csv(csv).set_index("question_id")
        checked = 0
        for r in rows:
            token = (r.get("segmentations") or {}).get("token") or {}
            if not token.get("segment_epistemics") or int(r["index"]) not in saved.index:
                continue
            ours = C.profile_features(C.trace_series(r))
            if ours is None:
                continue
            for f in C.FEATURES:
                self.assertTrue(math.isclose(ours[f], saved.loc[int(r["index"]), f], rel_tol=1e-6, abs_tol=1e-9), (r["index"], f))
            checked += 1
            if checked >= 50:
                break
        self.assertGreater(checked, 10)


if __name__ == "__main__":
    unittest.main()


class PrecisionRecallGainTest(unittest.TestCase):

    def test_weighted_ap_matches_sklearn_with_ties(self):
        from sklearn.metrics import average_precision_score
        rng = np.random.default_rng(1)
        for _ in range(20):
            y = rng.integers(0, 2, 60)
            if y.sum() in (0, 60):
                continue
            s = np.round(rng.normal(size=60), 1)
            got = C.pr_gain(s, y, np.ones((1, 60)))[0] + y.mean()
            self.assertAlmostEqual(got, average_precision_score(y, s), places=12)
            got_w = C.pr_gain(s, y, np.ones((1, 60)), positive="wrong")[0] + (1 - y).mean()
            self.assertAlmostEqual(got_w, average_precision_score(1 - y, -s), places=12)

    def test_integer_weights_equal_repeated_rows(self):
        from sklearn.metrics import average_precision_score
        rng = np.random.default_rng(2)
        y = rng.integers(0, 2, 40); s = rng.normal(size=40); w = rng.integers(0, 4, 40)
        rep = np.repeat(np.arange(40), w)
        self.assertAlmostEqual(C.pr_gain(s, y, w[None, :])[0] + y[rep].mean(), average_precision_score(y[rep], s[rep]), places=12)

    def test_identical_settings_give_zero_difference(self):
        rng = np.random.default_rng(3)
        q = np.arange(200); y = rng.integers(0, 2, 200); s = y + rng.normal(size=200)
        d = {"qid": q, "y": y, "score": s}
        r = C.paired_bootstrap_pr(q, d, d, n_resamples=200)
        self.assertEqual((r["lo"], r["hi"], r["verdict"]), (0.0, 0.0, "as well"))
