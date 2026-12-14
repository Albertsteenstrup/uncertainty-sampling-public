#!/usr/bin/env python3
import argparse
import importlib.util
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["RQ3_SUBSET"] = "epi100"
os.environ["RQ3_EPI"] = "all"
from utils import rq3  # noqa: E402
from utils.analysis_inputs import reasoning_token_values  # noqa: E402
from utils.classifiers import (CUTOFFS, MEASURES, MIN_PER_CLASS, PROFILE, SEED, baseline_scores, build_model,  # noqa: E402
                               estimable, profile_features)
from utils.stats_utils import paper_profile_features  # noqa: E402

_spec = importlib.util.spec_from_file_location("rq3_repeats", ROOT / "scripts/analysis/rq3_repeats.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)
_spec2 = importlib.util.spec_from_file_location("rq2_classifiers", ROOT / "scripts/analysis/rq2_classifiers.py")
Q2 = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(Q2)

FEATURES = [f"{m}_{f}" for m in MEASURES for f in PROFILE]
FORWARD = ("distributional", "committal")
OUT = ROOT / "paper/figures/rq3-within-20261212"
RQ2_SETTING = "topp0.95-t0.6"
RQ2_RESULTS = (ROOT / "paper/figures/rq2-classifiers-20261118b/results.csv",
               ROOT / "paper/figures/rq2-classifiers-20261124-granite/results.csv")
N_QUESTIONS = 500
CACHE = ROOT / "data/rq3-within-cache-20261209"
SHIFT = ROOT / "paper/figures/rq1-shift-20261127/shift.csv"
SPLIT_SAMPLES = ROOT / "paper/figures/rq3-split-20261203-q100-allepi"
FOUR = ("llama-3.2-1b", "qwen2.5-0.5b", "qwen3-0.6b", "deepseek-r1-distill-qwen-1.5b")
SCORES = ("lr_across", "lr_within", "self_certainty", "deepconf_lowest_group")
MIN_CORRECT_SAMPLES = 5
RESAMPLES = 2000
DRAWS = 1000
FULL = 0


def series_features(values, cutoffs=CUTOFFS):
    out = {}
    for c in (FULL, *cutoffs):
        f = paper_profile_features(values if c == FULL else values[:c])
        out[c] = f if len(f) == len(PROFILE) else None
    return out


def sample_records(row, cutoffs=CUTOFFS):
    series = {m: reasoning_token_values(row, MEASURES[m]) for m in FORWARD}
    n = len(series["distributional"])
    feats = {m: series_features(series[m], cutoffs) for m in FORWARD}
    recs = []
    for c in (FULL, *cutoffs):
        rec = {"cutoff": c, "n_tokens": n}
        for m in FORWARD:
            for k in PROFILE:
                rec[f"{m}_{k}"] = feats[m][c][k] if feats[m][c] is not None else np.nan
        try:
            rec.update(baseline_scores(row, None if c == FULL else c))
        except RuntimeError:
            rec.update({"self_certainty": np.nan, "deepconf_lowest_group": np.nan})
        recs.append(rec)
    return recs


def build_cache(run_dir, cutoffs=CUTOFFS):
    run = run_dir.name
    model = run.split("_")[0]
    labs = R.labels_for(model)
    recs = []
    for f in sorted(run_dir.glob("*-completed.pkl.gz")):
        for r in R.read_frames([f]):
            q, s = int(r["question_index"]), int(r["sample_index"])
            lab = labs.get((run, q * 1000 + s)) if labs else None
            ok = lab is not None and lab["status"] in R.QUALIFIED
            for rec in sample_records(r, cutoffs):
                recs.append({"q": q, "s": s, "correct": float(bool(lab["is_correct"])) if ok else np.nan, **rec})
    df = pd.DataFrame(recs)
    epi = []
    for f in R.epi_files(run_dir):
        for r in R.read_frames([f]):
            q, s = int(r["question_index"]), int(r["sample_index"])
            try:
                feats = series_features(reasoning_token_values(r, MEASURES["epistemic"]), cutoffs)
            except RuntimeError:
                continue
            for c, fe in feats.items():
                epi.append({"q": q, "s": s, "cutoff": c,
                            **{f"epistemic_{k}": (fe[k] if fe is not None else np.nan) for k in PROFILE}})
    e = pd.DataFrame(epi, columns=["q", "s", "cutoff"] + [f"epistemic_{k}" for k in PROFILE])
    e = e.drop_duplicates(["q", "s", "cutoff"], keep="last")
    return df.merge(e, on=["q", "s", "cutoff"], how="left")


def load_cache(run_dir, rebuild=False):
    path = CACHE / f"{run_dir.name}.csv.gz"
    if path.exists() and not rebuild:
        return pd.read_csv(path, float_precision="round_trip")
    CACHE.mkdir(parents=True, exist_ok=True)
    df = build_cache(run_dir)
    df.to_csv(path, index=False)
    return df


_RQ2_LABELS = {}


def build_rq2_cache(model, dataset):
    if not _RQ2_LABELS:
        _RQ2_LABELS.update(labels=Q2.load_labels(), digest=Q2.digest_fn())
    cid = f"{model}_{dataset}_{RQ2_SETTING}"
    data, cov = Q2.cell_data(cid, _RQ2_LABELS["labels"], _RQ2_LABELS["digest"], [])
    recs = []
    for q, y, series, n, base in data:
        for c in (FULL, *CUTOFFS):
            f = profile_features(series, None if c == FULL else c)
            recs.append({"q": q, "correct": y, "n_tokens": n, "cutoff": c,
                         **{k: (f[k] if f is not None else np.nan) for k in FEATURES}, **base[None if c == FULL else c]})
    return pd.DataFrame(recs), cov


def load_rq2_cache(model, dataset, rebuild=False):
    path = CACHE / f"rq2-{model}_{dataset}_{RQ2_SETTING}.csv.gz"
    if path.exists() and not rebuild:
        return pd.read_csv(path, float_precision="round_trip")
    CACHE.mkdir(parents=True, exist_ok=True)
    df, cov = build_rq2_cache(model, dataset)
    df.to_csv(path, index=False)
    print(f"  RQ2 traces {model} {dataset}: {cov}", flush=True)
    return df


def rq2_rows(rq2, c, variant):
    d = rq2[rq2.cutoff == c]
    if variant == "running" and c != FULL:
        d = d[d.n_tokens > c]
    return d[d[FEATURES].notna().all(axis=1)].sort_values("q").reset_index(drop=True)


def greedy_percentile(greedy_value, sample_values):
    v = np.asarray(sample_values, dtype=float)
    return float(100 * ((v < greedy_value).sum() + 0.5 * (v == greedy_value).sum()) / len(v))


def percentile_verdict(lo, hi):
    if hi < 50:
        return "rises"
    if lo > 50:
        return "falls"
    return "no detectable change"


def mean_with_interval(values, n_resamples=RESAMPLES, seed=SEED):
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_resamples, len(v)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


CLASSES = {"correct": 1, "incorrect": 0}


def shift_within(full, greedy, model, dataset, cls="correct"):
    rows, per_q = [], []
    corr = full[full.correct == CLASSES[cls]]
    g_ok = greedy[greedy.correct == CLASSES[cls]]
    for feat in FEATURES:
        ps = []
        for qid, gv in g_ok[feat].dropna().items():
            vals = corr.loc[corr.q == qid, feat].dropna().to_numpy()
            if len(vals) < MIN_CORRECT_SAMPLES:
                continue
            p = greedy_percentile(gv, vals)
            ps.append(p)
            per_q.append({"model": model, "dataset": dataset, "class": cls, "feature": feat, "q": int(qid), "samples": len(vals),
                          "greedy": float(gv), "sample_median": float(np.median(vals)), "percentile": p})
        m, f = feat.split("_", 1)
        if len(ps) < MIN_CORRECT_SAMPLES:
            rows.append({"model": model, "dataset": dataset, "class": cls, "measure": m, "feature": f, "questions": len(ps),
                         "mean_percentile": np.nan, "lo": np.nan, "hi": np.nan, "verdict": "not estimable"})
            continue
        mean, lo, hi = mean_with_interval(ps)
        rows.append({"model": model, "dataset": dataset, "class": cls, "measure": m, "feature": f, "questions": len(ps),
                     "mean_percentile": mean, "lo": lo, "hi": hi, "verdict": percentile_verdict(lo, hi)})
    return rows, per_q


def auc_rows(Y, S):
    Y = np.asarray(Y, dtype=float)
    S = np.asarray(S, dtype=float)
    ranks = rankdata(S, axis=1)
    n1 = Y.sum(axis=1)
    n0 = Y.shape[1] - n1
    u = (ranks * Y).sum(axis=1) - n1 * (n1 + 1) / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        a = u / (n1 * n0)
    a[(n1 == 0) | (n0 == 0)] = np.nan
    return a


def question_layout(q):
    q = np.asarray(q)
    keys, starts, counts = np.unique(q, return_index=True, return_counts=True)
    assert (np.diff(starts) > 0).all() and (np.sort(starts) == starts).all()
    return keys, starts, counts


def within_parts(y, s, q, keys):
    parts = rq3.within_question_parts(s, q, np.asarray(y) == 0, -1)
    ps = np.array([parts.get(k, (0.0, 0))[0] for k in keys], dtype=float)
    pn = np.array([parts.get(k, (0.0, 0))[1] for k in keys], dtype=float)
    return ps, pn


def across_within(y, s, q, draws=DRAWS, n_resamples=RESAMPLES, seed=SEED):
    y, s = np.asarray(y, dtype=float), np.asarray(s, dtype=float)
    keys, starts, counts = question_layout(q)
    ps, pn = within_parts(y, s, q, keys)
    rng = np.random.default_rng(seed)
    idx = starts[None, :] + np.floor(rng.random((draws, len(keys))) * counts[None, :]).astype(int)
    across = float(np.nanmean(auc_rows(y[idx], s[idx])))
    within = float(ps.sum() / pn.sum()) if pn.sum() else np.nan
    rng = np.random.default_rng(seed)
    qd = rng.integers(0, len(keys), size=(n_resamples, len(keys)))
    idx = starts[qd] + np.floor(rng.random(qd.shape) * counts[qd]).astype(int)
    a_b = auc_rows(y[idx], s[idx])
    with np.errstate(invalid="ignore", divide="ignore"):
        w_b = ps[qd].sum(axis=1) / pn[qd].sum(axis=1)
    out = {"across_repeats": across, "within": within, "gap_repeats": across - within}
    for name, v in (("across_repeats", a_b), ("within", w_b), ("gap_repeats", a_b - w_b)):
        lo, hi = np.nanpercentile(v, [2.5, 97.5]) if np.isfinite(v).any() else (np.nan, np.nan)
        out[f"{name}_lo"], out[f"{name}_hi"] = float(lo), float(hi)
    out.update({"mixed_questions": int((pn > 0).sum()), "pairs": int(pn.sum()), "questions": len(keys)})
    return out


def across_rq2(y, s, n_resamples=RESAMPLES, seed=SEED):
    y, s = np.asarray(y, dtype=float), np.asarray(s, dtype=float)
    if not len(y) or not estimable(y):
        return {"across": np.nan, "across_lo": np.nan, "across_hi": np.nan}
    point = float(auc_rows(y[None, :], s[None, :])[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_resamples, len(y)))
    lo, hi = np.nanpercentile(auc_rows(y[idx], s[idx]), [2.5, 97.5])
    return {"across": point, "across_lo": float(lo), "across_hi": float(hi)}


def group_centred(X, q):
    X = np.asarray(X, dtype=float)
    keys, inv = np.unique(np.asarray(q), return_inverse=True)
    sums = np.zeros((len(keys), X.shape[1]))
    np.add.at(sums, inv, X)
    return X - (sums / np.bincount(inv)[:, None])[inv]


SPARE_FOLD = np.random.default_rng(SEED).permutation(N_QUESTIONS) % 5


def classifier_scores(X, y, q, X2=None, q2=None):
    from sklearn.model_selection import StratifiedGroupKFold
    X, y, q = np.asarray(X, dtype=float), np.asarray(y, dtype=int), np.asarray(q)
    Xc = group_centred(X, q)
    a, b = np.full(len(y), np.nan), np.full(len(y), np.nan)
    splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, q))
    models = []
    for train, test in splits:
        ma = build_model("lr").fit(X[train], y[train])
        mb = build_model("lr").fit(Xc[train], y[train])
        a[test] = ma.predict_proba(X[test])[:, 1]
        b[test] = mb.decision_function(X[test])
        models.append((ma, mb))
    if X2 is None or not len(X2):
        return a, b, np.array([]), np.array([]), np.array([], dtype=int)
    X2, q2 = np.asarray(X2, dtype=float), np.asarray(q2).astype(int)
    held = {int(v): k for k, (_, test) in enumerate(splits) for v in np.unique(q[test])}
    fold2 = np.array([held.get(int(v), SPARE_FOLD[int(v)]) for v in q2])
    a2, b2 = np.full(len(q2), np.nan), np.full(len(q2), np.nan)
    for k, ((train, _), (ma, mb)) in enumerate(zip(splits, models)):
        sel = fold2 == k
        assert not set(q2[sel].tolist()) & set(q[train].tolist()), "an RQ2 trace is scored by a model that saw its question"
        if sel.any():
            a2[sel] = ma.predict_proba(X2[sel])[:, 1]
            b2[sel] = mb.decision_function(X2[sel])
    return a, b, a2, b2, fold2


def prediction_cells(cache, rq2, model, dataset):
    rows, scored, scored2 = [], [], []
    lab = cache[cache.correct.notna()]
    n_full = int(lab[(lab.cutoff == FULL)][FEATURES].notna().all(axis=1).sum())
    for c in (FULL, *CUTOFFS):
        for variant in (("running",) if c == FULL else ("running", "all")):
            d = lab[lab.cutoff == c]
            if variant == "running" and c != FULL:
                d = d[d.n_tokens > c]
            d = d[d[FEATURES + ["self_certainty", "deepconf_lowest_group"]].notna().all(axis=1)]
            d = d.sort_values(["q", "s"]).reset_index(drop=True)
            d2 = rq2_rows(rq2, c, variant)
            y = d.correct.to_numpy(dtype=int)
            y2 = d2.correct.to_numpy(dtype=int)
            base = {"model": model, "dataset": dataset, "cutoff": "full" if c == FULL else c, "variant": variant,
                    "samples": len(d), "share_of_full": len(d) / n_full if n_full else np.nan,
                    "correct_share": float(y.mean()) if len(y) else np.nan,
                    "rq2_traces": len(d2), "rq2_correct": int(y2.sum()), "rq2_estimable": bool(len(y2) and estimable(y2))}
            ok = len(y) and int(y.sum()) >= MIN_PER_CLASS and int(len(y) - y.sum()) >= MIN_PER_CLASS and d.q.nunique() >= 5
            if not ok:
                for sc in SCORES:
                    rows.append({**base, "score": sc, "estimable": False})
                continue
            a, b, a2, b2, fold2 = classifier_scores(d[FEATURES].to_numpy(), y, d.q.to_numpy(), d2[FEATURES].to_numpy(), d2.q.to_numpy())
            vals = {"lr_across": a, "lr_within": b, "self_certainty": d.self_certainty.to_numpy(),
                    "deepconf_lowest_group": d.deepconf_lowest_group.to_numpy()}
            vals2 = {"lr_across": a2, "lr_within": b2, "self_certainty": d2.self_certainty.to_numpy(),
                     "deepconf_lowest_group": d2.deepconf_lowest_group.to_numpy()}
            for sc in SCORES:
                r = {**base, "score": sc, "estimable": True, **across_within(y, vals[sc], d.q.to_numpy()),
                     **across_rq2(y2, vals2[sc])}
                r["gap"] = r["across"] - r["within"]
                rows.append(r)
            scored.append(d[["q", "s", "correct", "n_tokens"]].assign(cutoff=base["cutoff"], variant=variant, **vals))
            scored2.append(d2[["q", "correct", "n_tokens"]].assign(cutoff=base["cutoff"], variant=variant, fold=fold2, **vals2))
    cat = lambda x: pd.concat(x, ignore_index=True) if x else pd.DataFrame()
    return rows, cat(scored), cat(scored2)


def rq2_check(C):
    ref = pd.concat([pd.read_csv(p) for p in RQ2_RESULTS if p.exists()], ignore_index=True)
    ref = ref[(ref.setting == RQ2_SETTING) & ref.method.isin(["self_certainty", "deepconf_lowest_group"])].copy()
    ref["variant"] = np.where((ref.traces == "still running") | (ref.cutoff.astype(str) == "full"), "running", "all")
    ref = ref.rename(columns={"method": "score", "auroc_pooled": "rq2_auroc", "n": "rq2_n"})
    ref["cutoff"] = ref.cutoff.astype(str)
    mine = C[C.estimable.astype(bool) & C.score.isin(["self_certainty", "deepconf_lowest_group"])].copy()
    mine["cutoff"] = mine.cutoff.astype(str)
    m = mine.merge(ref[["model", "dataset", "cutoff", "variant", "score", "rq2_auroc", "rq2_n"]],
                   on=["model", "dataset", "cutoff", "variant", "score"], how="left")
    m["difference"] = m.across - m.rq2_auroc
    m["same_n"] = m.rq2_traces == m.rq2_n
    return m[["model", "dataset", "cutoff", "variant", "score", "rq2_traces", "rq2_n", "same_n", "across", "rq2_auroc", "difference"]]


def feature_check(full, run):
    path = SPLIT_SAMPLES / f"samples-{run}.csv.gz"
    if not path.exists():
        return None
    old = pd.read_csv(path)
    m = full.merge(old, on=["q", "s"], suffixes=("", "_old"))
    diffs = [np.nanmax(np.abs(m[f] - m[f + "_old"])) for f in FEATURES if m[f].notna().any() and (f + "_old") in m]
    return {"rows_matched": int(len(m)), "max_abs_diff": float(np.nanmax(diffs)) if diffs else None}


def summarise(G, C, checks):
    four = C[C.model.isin(FOUR) & C.estimable.astype(bool)]
    out = {}
    for (variant, cutoff, score), x in four.groupby(["variant", "cutoff", "score"]):
        out[f"{variant}|{cutoff}|{score}"] = {
            "runs": int(len(x)), "across_median": round(float(x.across.median()), 3),
            "within_median": round(float(x.within.median()), 3), "gap_median": round(float(x.gap.median()), 3),
            "across_range": [round(float(x.across.min()), 3), round(float(x.across.max()), 3)],
            "within_range": [round(float(x.within.min()), 3), round(float(x.within.max()), 3)],
            "within_above_half": int((x.within_lo > 0.5).sum()), "across_above_half": int((x.across_lo > 0.5).sum()),
            "across_repeats_median": round(float(x.across_repeats.median()), 3),
            "gap_repeats_above_zero": int((x.gap_repeats_lo > 0).sum()),
            "share_of_full_median": round(float(x.share_of_full.median()), 3)}
    shift = {}
    for cls, g in G[G.verdict != "not estimable"].groupby("class"):
        both = g[g.rq1_verdict.isin(["rises", "falls"]) & g.verdict.isin(["rises", "falls"])]
        shift[cls] = {
            "cells": int(len(g)), "runs": int(g.groupby(["model", "dataset"]).ngroups),
            "detectable": int(g.verdict.isin(["rises", "falls"]).sum()),
            "rq1_detectable": int(g.rq1_verdict.isin(["rises", "falls"]).sum()),
            "both_detectable": int(len(both)), "both_same_direction": int((both.verdict == both.rq1_verdict).sum()),
            "by_feature": {f"{r.measure}|{r.feature}": {"median_percentile": round(float(r.median_percentile), 1),
                                                        "rises": int(r.rises), "falls": int(r.falls), "runs": int(r.runs)}
                           for r in g.groupby(["measure", "feature"]).agg(
                               median_percentile=("mean_percentile", "median"), rises=("verdict", lambda v: (v == "rises").sum()),
                               falls=("verdict", lambda v: (v == "falls").sum()), runs=("verdict", "size")).reset_index().itertuples()}}
    return {"written_at": datetime.now(timezone.utc).isoformat(), "script": "scripts/analysis/rq3_within.py",
            "post_hoc": True,
            "subset": "epi100", "epistemic": "all completed samples", "seed": SEED, "resamples": RESAMPLES, "draws": DRAWS,
            "across": f"RQ2 traces of {RQ2_SETTING}, all scored traces together (decisions 2026-12-12)",
            "min_correct_samples_greedy": MIN_CORRECT_SAMPLES, "min_per_class": MIN_PER_CLASS, "cutoffs": list(CUTOFFS),
            "shift_within": shift, "prediction_four_models": out, "feature_checks": checks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None, help="only runs whose folder name contains one of these")
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prod = pd.read_csv(R.PROD).drop_duplicates()
    shift = pd.read_csv(SHIFT)
    shift = shift[(shift.reference == "greedy") & (shift.setting == "topp0.95-t0.6")]
    G, Q, C, checks = [], [], [], {}
    t0 = time.time()
    for run_dir in sorted(R.DATA.glob("*_repeats-*")):
        if args.runs and not any(s in run_dir.name for s in args.runs):
            continue
        model, dataset = run_dir.name.split("_")[0], run_dir.name.split("_")[1]
        if R.labels_for(model) is None:
            continue
        cache = load_cache(run_dir, args.rebuild_cache)
        full = cache[cache.cutoff == FULL]
        checks[run_dir.name] = feature_check(full, run_dir.name)
        greedy = prod[(prod.model == model) & (prod.dataset == dataset) & (prod.setting == "greedy")].set_index("question_id")
        for cls in CLASSES:
            rows, per_q = shift_within(full, greedy, model, dataset, cls)
            G += rows
            Q += per_q
        rq2 = load_rq2_cache(model, dataset, args.rebuild_cache)
        cells, scored, scored2 = prediction_cells(cache, rq2, model, dataset)
        C += cells
        if len(scored):
            scored.to_csv(out / f"scores-{model}_{dataset}.csv.gz", index=False)
        if len(scored2):
            scored2.to_csv(out / f"scores-rq2-{model}_{dataset}.csv.gz", index=False)
        print(f"[{time.time() - t0:6.0f}s] {run_dir.name}: {full.q.nunique()} questions, {len(full)} samples, "
              f"check {checks[run_dir.name]}", flush=True)
    G = pd.DataFrame(G).merge(shift[["model", "dataset", "class", "measure", "feature", "d", "verdict"]].rename(
        columns={"d": "rq1_d", "verdict": "rq1_verdict"}), on=["model", "dataset", "class", "measure", "feature"], how="left")
    C = pd.DataFrame(C)
    G.to_csv(out / "greedy.csv", index=False)
    pd.DataFrame(Q).to_csv(out / "greedy_questions.csv", index=False)
    C.to_csv(out / "cutoffs.csv", index=False)
    chk = rq2_check(C)
    chk.to_csv(out / "rq2_check.csv", index=False)
    summary = summarise(G, C, checks)
    summary["rq2_baseline_check"] = {"cells": int(len(chk)), "matched": int(chk.rq2_auroc.notna().sum()),
                                     "same_trace_count": int(chk.same_n.sum()),
                                     "max_abs_difference": float(chk.difference.abs().max()) if chk.difference.notna().any() else None}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("RQ2 baseline check:", summary["rq2_baseline_check"])
    print(json.dumps({k: v for k, v in summary["prediction_four_models"].items() if k.startswith("running|full")}, indent=1))
    print(json.dumps({c: {k: v for k, v in x.items() if k != "by_feature"} for c, x in summary["shift_within"].items()}, indent=1))


if __name__ == "__main__":
    main()
