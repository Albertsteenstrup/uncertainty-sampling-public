#!/usr/bin/env python3
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "paper/figures/feature-maps-20261118/per-response-features.csv"
OUT = ROOT / "paper/figures/type-correlations-20261213"
MIN_N = 30
TYPES = ("distributional", "committal", "epistemic")
FEATURES = ("mu_early", "mu_mid", "mu_late", "slope", "r2")
PAIRS = (("committal", "epistemic"), ("distributional", "epistemic"), ("distributional", "committal"))


def main():
    df = pd.read_csv(SRC)
    if len(df) != 22573 or df.duplicated(["model", "dataset", "setting", "question_id"]).any():
        raise RuntimeError("The response population changed")
    if df.isna().any().any():
        raise RuntimeError("Missing feature values")
    rows = []
    runs = df.groupby(["model", "dataset", "setting"])
    for (model, dataset, setting), g in runs:
        n = len(g)
        for a, b in PAIRS:
            for f in FEATURES:
                x, y = g[f"{a}_{f}"].to_numpy(float), g[f"{b}_{f}"].to_numpy(float)
                ok = n >= MIN_N and x.std() > 0 and y.std() > 0
                rows.append({"model": model, "dataset": dataset, "setting": setting, "n": n,
                             "pair": f"{a}|{b}", "feature": f, "included": ok,
                             "pearson": float(np.corrcoef(x, y)[0, 1]) if ok else np.nan,
                             "spearman": float(pd.Series(x).rank().corr(pd.Series(y).rank())) if ok else np.nan})
    r = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    r.to_csv(OUT / "correlations.csv", index=False)

    inc = r[r.included]
    summary = {"written_at": datetime.now(timezone.utc).isoformat(), "script": "scripts/analysis/type_correlations.py",
               "source": str(SRC.relative_to(ROOT)), "source_sha256": hashlib.sha256(SRC.read_bytes()).hexdigest(),
               "min_n": MIN_N, "runs": int(runs.ngroups), "runs_included": int(inc.groupby(["model", "dataset", "setting"]).ngroups),
               "runs_left_out": sorted("/".join(k) + f" (n={int(v)})" for k, v in
                                       r[~r.included].groupby(["model", "dataset", "setting"]).n.first().items()),
               "responses_included": int(inc.drop_duplicates(["model", "dataset", "setting"]).n.sum()),
               "table": {}, "by_model": {}}
    for pair in (f"{a}|{b}" for a, b in PAIRS):
        for f in FEATURES:
            for m in ("pearson", "spearman"):
                v = inc[(inc.pair == pair) & (inc.feature == f)][m]
                summary["table"][f"{pair}|{f}|{m}"] = {"median": round(float(v.median()), 3), "q25": round(float(v.quantile(.25)), 3),
                                                      "q75": round(float(v.quantile(.75)), 3), "min": round(float(v.min()), 3),
                                                      "max": round(float(v.max()), 3), "runs": int(len(v))}
        v = inc[inc.pair == pair]
        summary["by_model"][pair] = {k: round(float(x), 3) for k, x in v.groupby("model").pearson.median().items()}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("runs", "runs_included", "runs_left_out", "responses_included", "by_model")}, indent=1))
    for k, v in summary["table"].items():
        print(f"{k:45s} {v['median']:6.3f}  IQR {v['q25']:6.3f} to {v['q75']:6.3f}  range {v['min']:6.3f} to {v['max']:6.3f}")


if __name__ == "__main__":
    main()
