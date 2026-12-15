#!/usr/bin/env python3
"""RQ3: answer agreement among the repeated samples against the trace profiles.

Usage: RQ3_SUBSET=epi100 RQ3_EPI=all python scripts/analysis/rq3_agreement.py [--out DIR] [--runs SUBSTR ...]
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import re
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from utils import rq3  # noqa: E402
from utils.classifiers import SEED, baseline_scores, build_model  # noqa: E402
from utils.text_parsing import _normalize_math, normalize_numeric  # noqa: E402

_spec = importlib.util.spec_from_file_location("rq3_repeats", ROOT / "scripts/analysis/rq3_repeats.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

FORWARD = ("distributional", "committal")
FEATURES = [f"{m}_{f}" for m in FORWARD for f in R.PROFILE]
if R.EPI == "all":
    FEATURES += [f"epistemic_{f}" for f in R.PROFILE]
SCORES = ("agreement", "profile_lr", "profile_agreement_lr", "self_certainty", "deepconf_lowest_group")
RESAMPLES = 2000


def _numeric_key(s):
    v = normalize_numeric(s)
    if v is None:
        return None
    try:
        return "num:" + format(Decimal(v).normalize(), "f")
    except InvalidOperation:
        return None


def answer_key(pred):
    if pred is None or (isinstance(pred, float) and np.isnan(pred)):
        return None
    s = str(pred).strip()
    if not s:
        return None
    s = s.replace(r"\$", "").replace(r"\%", "").replace("%", "").replace("π", r"\pi").replace("°", "")
    s = re.sub(r"\\(left|right|displaystyle)\b", "", s)
    s = re.sub(r"\\[,;:! ]", "", s)
    s = re.sub(r"\^\{?\\circ\}?", "", s)
    k = _numeric_key(s)
    if k is not None:
        return k
    words = re.sub(r"\\(?:text|mbox|mathrm)\{\s*([A-Za-z][A-Za-z .]*)\}", r" \1", s)
    m = re.fullmatch(r"\s*(-?\d[\d,]*(?:\.\d+)?)\s*[A-Za-z]{2,}[A-Za-z .]*", words)
    if m and _numeric_key(m.group(1).replace(",", "")) is not None:
        return _numeric_key(m.group(1).replace(",", ""))
    s = _normalize_math(s)
    return _numeric_key(s) or "tex:" + s


def agreement(keys, groups):
    out = np.full(len(keys), np.nan)
    df = pd.DataFrame({"k": keys, "q": groups})
    for q, g in df.groupby("q"):
        valid = g[g.k.notna()]
        n = len(valid)
        if n < 2:
            continue
        counts = valid.k.value_counts()
        out[valid.index.to_numpy()] = (valid.k.map(counts).to_numpy() - 1) / (n - 1)
    return out


def auc(y, s):
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def grouped_oof(X, y, groups):
    from sklearn.model_selection import StratifiedGroupKFold
    oof = np.full(len(y), np.nan)
    for train, test in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, groups):
        oof[test] = build_model("lr").fit(X[train], y[train]).predict_proba(X[test])[:, 1]
    return oof


def pooled_bootstrap(y, scores, groups, n_resamples=RESAMPLES, seed=42):
    keys = np.unique(groups)
    index = {k: np.flatnonzero(groups == k) for k in keys}
    rng = np.random.default_rng(seed)
    draws = {s: [] for s in scores}
    for _ in range(n_resamples):
        idx = np.concatenate([index[k] for k in rng.choice(keys, size=len(keys), replace=True)])
        for s, v in scores.items():
            draws[s].append(auc(y[idx], v[idx]))
    draws = {s: np.array(v) for s, v in draws.items()}
    draws["agreement_minus_profile"] = draws["agreement"] - draws["profile_lr"]
    draws["combined_minus_profile"] = draws["profile_agreement_lr"] - draws["profile_lr"]
    return {s: tuple(float(x) for x in np.nanpercentile(v, [2.5, 97.5])) for s, v in draws.items()}


def safe_baselines(r):
    try:
        return baseline_scores(r)
    except RuntimeError:
        return {"self_certainty": np.nan, "deepconf_lowest_group": np.nan}


def analyse(run_dir):
    run = run_dir.name
    model, dataset = run.split("_")[0], run.split("_")[1]
    labs = R.labels_for(model)
    if labs is None:
        return None
    rows = R.read_frames(sorted(run_dir.glob("*-completed.pkl.gz")))
    dirs = R.directions(model, dataset)
    epi = {}
    if R.EPI == "all":
        for r in R.read_frames(R.epi_files(run_dir)):
            epi[(int(r["question_index"]), int(r["sample_index"]))] = R.measure_features(r, "epistemic")
    recs = []
    for r in rows:
        q, s = int(r["question_index"]), int(r["sample_index"])
        feats = {}
        for m in FORWARD:
            f = R.measure_features(r, m)
            if f is None:
                feats = None
                break
            feats.update(f)
        if R.EPI == "all" and feats is not None:
            fe = epi.get((q, s))
            feats = None if fe is None else {**feats, **fe}
        lab = labs.get((run, q * 1000 + s))
        ok = lab is not None and lab["status"] in R.QUALIFIED
        recs.append({"q": q, "s": s, "key": answer_key(r.get("predicted_answer")), "has_features": feats is not None,
                     "labelled": ok, "correct": int(bool(lab["is_correct"])) if ok else None, **(feats or {}),
                     **safe_baselines(r)})
    df = pd.DataFrame(recs)
    df["agreement"] = agreement(df["key"].to_numpy(), df["q"].to_numpy())
    lab = df[df.labelled & df.has_features & df.self_certainty.notna() & df.deepconf_lowest_group.notna()]
    ev = lab[lab.key.notna() & lab.agreement.notna()].reset_index(drop=True)
    y, g = ev["correct"].to_numpy(dtype=int), ev["q"].to_numpy()
    X = ev[FEATURES].to_numpy(dtype=float)
    scores = {"agreement": ev["agreement"].to_numpy(),
              "profile_lr": grouped_oof(X, y, g),
              "profile_agreement_lr": grouped_oof(np.column_stack([X, ev["agreement"].to_numpy()]), y, g),
              "self_certainty": ev["self_certainty"].to_numpy(), "deepconf_lowest_group": ev["deepconf_lowest_group"].to_numpy()}
    ev.assign(profile_lr=scores["profile_lr"], profile_agreement_lr=scores["profile_agreement_lr"]).to_csv(
        OUT_DIR / f"per-sample-{model}_{dataset}.csv.gz", index=False)
    ci = pooled_bootstrap(y, scores, g)
    acc_q = ev.groupby("q")["correct"].mean()
    row = {"model": model, "dataset": dataset, "questions": int(ev.q.nunique()), "completed_samples": len(df),
           "labelled_samples": len(lab), "no_answer_left_out": int((lab.key.isna() | lab.agreement.isna()).sum()),
           "evaluated_samples": len(ev), "correct_share": float(y.mean()), "mixed_questions": int(((acc_q > 0) & (acc_q < 1)).sum()),
           "questions_with_wrong": int((acc_q < 1).sum()), "largest_question_share_of_wrong": float(ev[ev.correct == 0].q.value_counts(normalize=True).max()),
           "mean_agreement": float(ev.agreement.mean()),
           "correct_key_purity": float(ev[ev.correct == 1].groupby("q")["key"].agg(lambda k: k.value_counts().iloc[0]).sum()
                                       / max(1, int((ev.correct == 1).sum())))}
    for s, v in scores.items():
        row[f"{s}_auroc"] = auc(y, v)
        row[f"{s}_lo"], row[f"{s}_hi"] = ci[s]
    for d, (a, b) in (("agreement_minus_profile", ("agreement", "profile_lr")), ("combined_minus_profile", ("profile_agreement_lr", "profile_lr"))):
        row[d] = row[f"{a}_auroc"] - row[f"{b}_auroc"]
        row[f"{d}_lo"], row[f"{d}_hi"] = ci[d]
    wrong = (y == 0)
    for s, v in scores.items():
        parts = rq3.within_question_parts(v, g, wrong, -1)
        pairs = int(sum(p[1] for p in parts.values()))
        row[f"{s}_within"] = sum(p[0] for p in parts.values()) / pairs if pairs else np.nan
        row[f"{s}_within_lo"], row[f"{s}_within_hi"] = rq3.bootstrap_within(parts, n_resamples=RESAMPLES)
    row["within_pairs"] = pairs
    best = (np.nan, "", np.nan, np.nan)
    for k in FEATURES:
        if dirs[k] is None:
            continue
        parts = rq3.within_question_parts(ev[k].to_numpy(dtype=float), g, wrong, dirs[k])
        pairs = int(sum(p[1] for p in parts.values()))
        a = sum(p[0] for p in parts.values()) / pairs if pairs else np.nan
        if np.isfinite(a) and not a <= best[0]:
            best = (a, k, *rq3.bootstrap_within(parts, n_resamples=RESAMPLES))
    row["best_feature_within"], row["best_feature"], row["best_feature_within_lo"], row["best_feature_within_hi"] = best
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / f"paper/figures/rq3-agreement-{datetime.now():%Y%m%d}"))
    ap.add_argument("--runs", nargs="*", default=[])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    global OUT_DIR
    OUT_DIR = out
    t0, rows, done = time.time(), [], []
    for run_dir in sorted(d for d in R.DATA.iterdir() if d.is_dir()):
        if a.runs and not any(s in run_dir.name for s in a.runs):
            continue
        row = analyse(run_dir)
        if row is None:
            print(run_dir.name, "no complete labels; skipped", flush=True)
            continue
        rows.append(row)
        done.append(run_dir.name)
        print(f"[{time.time() - t0:6.0f}s] {run_dir.name}: agreement {row['agreement_auroc']:.3f}, profile {row['profile_lr_auroc']:.3f}, "
              f"both {row['profile_agreement_lr_auroc']:.3f}; within agreement {row['agreement_within']:.3f}", flush=True)
    with open(out / "agreement.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps({
        "written_at": datetime.now(timezone.utc).isoformat(), "script": "scripts/analysis/rq3_agreement.py", "runs": done,
        "resamples": RESAMPLES, "features": FEATURES, "scores": SCORES,
        "evaluated": "completed, labelled (qualified statuses) samples with an extracted answer; voters = all completed samples with an answer",
        "post_hoc": "best_feature_* = the single forward feature with the highest within-question AUROC on these samples, chosen after seeing them",
        "label_files": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(R.JUDGE.glob("*/final-labels.json")) + sorted(R.JUDGE.glob("*/multibox/corrections.json"))},
        "seconds": round(time.time() - t0)}, indent=1) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
