from __future__ import annotations

import math

import numpy as np

from utils.analysis_inputs import reasoning_token_values
from utils.stats_utils import paper_profile_features

MEASURES = {"distributional": "segment_entropies", "committal": "segment_ginis", "epistemic": "segment_epistemics"}
PROFILE = ("mu_early", "mu_mid", "mu_late", "slope", "r2")
FEATURES = tuple(f"{m}_{f}" for m in MEASURES for f in PROFILE)
CUTOFFS = (10, 25, 50, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000, 3072)
MIN_PER_CLASS = 5
N_FOLDS = 5
SEED = 42
PR_BELOW = 0.20
MARGIN = 0.05
DEEPCONF_WINDOW = 128
PAPER_TABLE3_LR_GSM8K = {"llama-3.2-1b": 0.754, "qwen2.5-0.5b": 0.787,
                         "deepseek-r1-distill-qwen-1.5b": 0.765, "qwen3-0.6b": 0.722}
PAPER_TABLE3_GB_GSM8K = {"llama-3.2-1b": 0.747, "qwen2.5-0.5b": 0.777,
                         "deepseek-r1-distill-qwen-1.5b": 0.753, "qwen3-0.6b": 0.692}


def trace_series(row):
    return {m: reasoning_token_values(row, key) for m, key in MEASURES.items()}


def profile_features(series, cutoff=None):
    out = {}
    for m in MEASURES:
        values = series[m] if cutoff is None else series[m][:cutoff]
        feats = paper_profile_features(values, prefix=f"{m}_")
        if len(feats) != len(PROFILE):
            return None
        out.update(feats)
    return out


def deepconf_lowest_group(confidences, window=DEEPCONF_WINDOW):
    c = np.asarray(confidences, dtype=float)
    if len(c) == 0:
        return math.nan
    if len(c) <= window:
        return float(c.mean())
    csum = np.concatenate(([0.0], np.cumsum(c)))
    return float(((csum[window:] - csum[:-window]) / window).min())


def baseline_scores(row, cutoff=None):
    sc = reasoning_token_values(row, "segment_self_certainties")
    conf = reasoning_token_values(row, "segment_confidences")
    if cutoff is not None:
        sc, conf = sc[:cutoff], conf[:cutoff]
    return {"self_certainty": float(np.mean(sc)), "deepconf_lowest_group": deepconf_lowest_group(conf)}


def estimable(y):
    y = np.asarray(y, dtype=int)
    return int(y.sum()) >= MIN_PER_CLASS and int(len(y) - y.sum()) >= MIN_PER_CLASS


def build_model(name):
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if name == "lr":
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    elif name == "gb":
        clf = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=SEED)
    else:
        raise ValueError(name)
    return make_pipeline(StandardScaler(), clf)


def folds(y):
    from sklearn.model_selection import StratifiedKFold
    return list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))


def cross_validate(X, y, model):
    from sklearn.metrics import roc_auc_score
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=int)
    if not estimable(y):
        return None
    oof = np.full(len(y), np.nan)
    fold_auc = []
    for train, test in folds(y):
        m = build_model(model).fit(X[train], y[train])
        oof[test] = m.predict_proba(X[test])[:, 1]
        fold_auc.append(roc_auc_score(y[test], oof[test]))
    return {"oof": oof, "fold_auroc": fold_auc, "auroc_mean": float(np.mean(fold_auc)),
            "auroc_sd": float(np.std(fold_auc, ddof=1)), "auroc_pooled": float(roc_auc_score(y, oof))}


def score_summary(y, s):
    from sklearn.metrics import average_precision_score, roc_auc_score
    y, s = np.asarray(y, dtype=int), np.asarray(s, dtype=float)
    out = {"n": int(len(y)), "n_correct": int(y.sum()), "n_wrong": int(len(y) - y.sum()),
           "accuracy": float(y.mean()) if len(y) else math.nan, "estimable": estimable(y)}
    if out["estimable"]:
        out["auroc"] = float(roc_auc_score(y, s))
        out["pr_area"] = float(average_precision_score(y, s)) if out["accuracy"] < PR_BELOW else None
    return out


def _weighted_auc(scores, labels, weights):
    order = np.argsort(scores, kind="mergesort")
    s, y, w = scores[order], labels[order], weights[:, order]
    _, starts = np.unique(s, return_index=True)
    pos = np.add.reduceat(w * y, starts, axis=1)
    neg = np.add.reduceat(w * (1 - y), starts, axis=1)
    below = np.cumsum(neg, axis=1) - neg
    wp, wn = pos.sum(axis=1), neg.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (pos * (below + 0.5 * neg)).sum(axis=1) / (wp * wn)


def paired_bootstrap(population, a, b, n_resamples=10_000, seed=SEED, chunk=1000):
    population = np.asarray(population)
    index = {q: i for i, q in enumerate(population)}
    ia = np.array([index[q] for q in a["qid"]])
    ib = np.array([index[q] for q in b["qid"]])
    ya, yb = np.asarray(a["y"], dtype=float), np.asarray(b["y"], dtype=float)
    sa, sb = np.asarray(a["score"], dtype=float), np.asarray(b["score"], dtype=float)
    rng = np.random.default_rng(seed)
    diffs = []
    for start in range(0, n_resamples, chunk):
        k = min(chunk, n_resamples - start)
        draws = rng.integers(0, len(population), size=(k, len(population)))
        counts = np.zeros((k, len(population)))
        np.add.at(counts, (np.repeat(np.arange(k), len(population)), draws.ravel()), 1)
        diffs.append(_weighted_auc(sb, yb, counts[:, ib]) - _weighted_auc(sa, ya, counts[:, ia]))
    d = np.concatenate(diffs)
    d = d[np.isfinite(d)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    q05, q95 = np.percentile(d, [5, 95])
    return {"lo": float(lo), "hi": float(hi), "q05": float(q05), "q95": float(q95), "valid_resamples": int(len(d)),
            "verdict": verdict(lo, hi), "noninferior_90": bool(q05 > -MARGIN), "equivalent_90": bool(q05 > -MARGIN and q95 < MARGIN)}


def _weighted_ap(scores, labels, weights):
    order = np.argsort(-scores, kind="mergesort")
    s, y, w = scores[order], labels[order], weights[:, order]
    _, starts = np.unique(-s, return_index=True)
    tp = np.cumsum(np.add.reduceat(w * y, starts, axis=1), axis=1)
    fp = np.cumsum(np.add.reduceat(w * (1 - y), starts, axis=1), axis=1)
    p = tp[:, -1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = tp / (tp + fp)
        recall_step = np.diff(np.concatenate([np.zeros((len(w), 1)), tp], axis=1), axis=1) / p
        return np.nansum(recall_step * precision, axis=1) / np.where(p[:, 0] > 0, 1, np.nan)


def pr_gain(scores, labels, weights, positive="correct"):
    y = np.asarray(labels, dtype=float)
    sc = np.asarray(scores, dtype=float)
    if positive == "wrong":
        y, sc = 1 - y, -sc
    elif positive != "correct":
        raise ValueError(positive)
    w = np.atleast_2d(np.asarray(weights, dtype=float))
    with np.errstate(invalid="ignore", divide="ignore"):
        share = (w * y).sum(axis=1) / w.sum(axis=1)
    return _weighted_ap(sc, y, w) - share


def paired_bootstrap_pr(population, a, b, positive="correct", n_resamples=10_000, seed=SEED, chunk=1000):
    population = np.asarray(population)
    index = {q: i for i, q in enumerate(population)}
    ia = np.array([index[q] for q in a["qid"]])
    ib = np.array([index[q] for q in b["qid"]])
    rng = np.random.default_rng(seed)
    diffs = []
    for start in range(0, n_resamples, chunk):
        k = min(chunk, n_resamples - start)
        draws = rng.integers(0, len(population), size=(k, len(population)))
        counts = np.zeros((k, len(population)))
        np.add.at(counts, (np.repeat(np.arange(k), len(population)), draws.ravel()), 1)
        diffs.append(pr_gain(b["score"], b["y"], counts[:, ib], positive) - pr_gain(a["score"], a["y"], counts[:, ia], positive))
    d = np.concatenate(diffs)
    d = d[np.isfinite(d)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    q05, q95 = np.percentile(d, [5, 95])
    return {"lo": float(lo), "hi": float(hi), "q05": float(q05), "q95": float(q95), "valid_resamples": int(len(d)),
            "verdict": verdict(lo, hi), "noninferior_90": bool(q05 > -MARGIN), "equivalent_90": bool(q05 > -MARGIN and q95 < MARGIN)}


def verdict(lo, hi, margin=MARGIN):
    if -margin <= lo and hi <= margin:
        return "as well"
    if lo > margin:
        return "better"
    if hi < -margin:
        return "worse"
    return "inconclusive"
