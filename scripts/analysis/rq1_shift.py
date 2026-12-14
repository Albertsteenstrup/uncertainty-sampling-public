#!/usr/bin/env python3
import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ROOT / "paper/figures/feature-maps-20261118/per-response-features.csv"
STATUS = ROOT / "paper/figures/run-status-20261127/production.json"
OUT = ROOT / "paper/figures/rq1-shift-20261127"
MEASURES = ("distributional", "committal", "epistemic")
PROFILE = ("mu_early", "mu_mid", "mu_late", "slope", "r2")
COLUMNS = [f"{m}_{f}" for m in MEASURES for f in PROFILE]
SAMPLED = ("topp0.95-t0.6", "topp0.95-t1.0", "topp0.95-t1.5", "nocut-t0.6", "minp0.1-t1.5")
COMPARISONS = [("greedy", s) for s in SAMPLED] + [("topp0.95-t0.6", "nocut-t0.6"), ("topp0.95-t1.5", "minp0.1-t1.5")]
QUESTIONS = 500
FLOOR = 5
SEED = 42


def cohens_d(ref, new):
    ref, new = np.asarray(ref, float), np.asarray(new, float)
    if len(ref) < 2 or len(new) < 2:
        return float("nan")
    pooled = ((len(ref) - 1) * ref.var(ddof=1) + (len(new) - 1) * new.var(ddof=1)) / (len(ref) + len(new) - 2)
    return float((new.mean() - ref.mean()) / np.sqrt(pooled)) if pooled > 0 else float("nan")


def weighted_d(counts, ref_mask, ref_vals, new_mask, new_vals):
    def moments(mask, vals):
        n = counts @ mask
        s = counts @ (mask * vals)
        ss = counts @ (mask * vals * vals)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = s / n
            var = (ss - n * mean * mean) / (n - 1)
        return n, mean, np.where(n >= 2, np.maximum(var, 0), np.nan)
    n0, m0, v0 = moments(ref_mask, ref_vals)
    n1, m1, v1 = moments(new_mask, new_vals)
    with np.errstate(invalid="ignore", divide="ignore"):
        pooled = ((n0 - 1) * v0 + (n1 - 1) * v1) / (n0 + n1 - 2)
        d = (m1 - m0) / np.sqrt(pooled)
    return np.where(pooled > 0, d, np.nan)


def verdict(n_ref, n_new, lo, hi):
    if min(n_ref, n_new) < FLOOR or not (np.isfinite(lo) and np.isfinite(hi)):
        return "not estimable"
    return "rises" if lo > 0 else "falls" if hi < 0 else "no detectable change"


def per_question(cell, column, correct):
    mask, vals = np.zeros(QUESTIONS), np.zeros(QUESTIONS)
    rows = cell[(cell.correct == correct) & cell[column].notna()]
    mask[rows.question_id.to_numpy()] = 1
    vals[rows.question_id.to_numpy()] = rows[column].to_numpy()
    return mask, vals


def analyse(frame, counts):
    out = []
    for (model, dataset), block in frame.groupby(["model", "dataset"], sort=False):
        cells = {s: g for s, g in block.groupby("setting")}
        for ref, new in COMPARISONS:
            if ref not in cells or new not in cells:
                continue
            for correct, name in ((1, "correct"), (0, "incorrect")):
                for column in COLUMNS:
                    m0, x0 = per_question(cells[ref], column, correct)
                    m1, x1 = per_question(cells[new], column, correct)
                    a, b = x0[m0 == 1], x1[m1 == 1]
                    d = cohens_d(a, b)
                    boot = weighted_d(counts, m0, x0, m1, x1)
                    ok = boot[np.isfinite(boot)]
                    lo, hi = (np.percentile(ok, [2.5, 97.5]) if len(ok) else (np.nan, np.nan))
                    measure, feature = column.split("_", 1)
                    out.append({
                        "model": model, "dataset": dataset, "reference": ref, "setting": new, "class": name,
                        "measure": measure, "feature": feature, "n_reference": len(a), "n_setting": len(b),
                        "mean_reference": a.mean() if len(a) else np.nan, "mean_setting": b.mean() if len(b) else np.nan,
                        "d": d, "lo": lo, "hi": hi, "valid_resamples": len(ok),
                        "verdict": verdict(len(a), len(b), lo, hi)})
    return pd.DataFrame(out)


def outcomes():
    rows = json.loads(STATUS.read_text())["rows"]
    keep = ("model", "benchmark", "setting", "questions", "correct", "wrong", "token_limit", "no_final", "usable")
    table = pd.DataFrame([{k: r[k] for k in keep} for r in rows])
    table["accuracy_of_labelled"] = table.correct / (table.correct + table.wrong)
    table["token_limit_share"] = table.token_limit / table.questions
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--resamples", type=int, default=2000)
    args = ap.parse_args()
    start = time.time()
    frame = pd.read_csv(FEATURES).drop_duplicates()
    frame = frame[frame.question_id < QUESTIONS]
    if frame.duplicated(["model", "dataset", "setting", "question_id"]).any():
        sys.exit("more than one trace for a question in a run")
    rng = np.random.default_rng(SEED)
    counts = rng.multinomial(QUESTIONS, np.full(QUESTIONS, 1 / QUESTIONS), size=args.resamples).astype(float)
    shift = analyse(frame, counts)
    args.out.mkdir(parents=True, exist_ok=True)
    shift.to_csv(args.out / "shift.csv", index=False)
    outcomes().to_csv(args.out / "outcomes.csv", index=False)
    main_rows = shift[shift.reference == "greedy"]
    counts_by = (main_rows.groupby(["measure", "feature", "class", "verdict"]).size().unstack("verdict", fill_value=0))
    summary = {
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "scripts/analysis/rq1_shift.py",
        "rule": "95% percentile interval over questions; rises if above 0, falls if below 0, else no detectable change; "
                "not estimable under 5 traces in a group",
        "resamples": args.resamples, "seed": SEED,
        "inputs": [{"file": str(p.relative_to(ROOT)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                   for p in (FEATURES, STATUS)],
        "rows": len(shift),
        "verdicts_greedy_reference": {" | ".join(k): {c: int(v) for c, v in row.items()} for k, row in counts_by.iterrows()},
        "seconds": round(time.time() - start, 1),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{len(shift)} rows -> {args.out}  ({summary['seconds']} s)")
    print(main_rows.groupby("verdict").size().to_string())


if __name__ == "__main__":
    main()
