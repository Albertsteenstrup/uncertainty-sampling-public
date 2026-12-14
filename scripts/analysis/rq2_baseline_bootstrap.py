#!/usr/bin/env python3
import argparse
import csv
import importlib.util
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("rq2", ROOT / "scripts/analysis/rq2_classifiers.py")
rq2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rq2)
C = rq2.C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / f"paper/figures/rq2-baselines-{datetime.now():%Y%m%d}"))
    ap.add_argument("--resamples", type=int, default=10_000)
    ap.add_argument("--models", nargs="+", default=list(rq2.MODELS))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    labels, digest, inputs = rq2.load_labels(), rq2.digest_fn(), []
    rows = []
    for model in a.models:
        for ds in rq2.DATASETS:
            for st in rq2.SETTINGS:
                cid = f"{model}_{ds}_{st}"
                data, cov = rq2.cell_data(cid, labels, digest, inputs)
                for cutoff in (None, *C.CUTOFFS):
                    res, models = rq2.fit_cell(data, cutoff, still_running=False)
                    for m in rq2.CLASSIFIERS:
                        for b in rq2.BASELINES:
                            row = {"model": model, "dataset": ds, "setting": st, "cutoff": cutoff or "full",
                                   "classifier": m, "baseline": b, "n": res["n"],
                                   "coverage_complete": cov["with_features"] == cov["labelled_completed"]}
                            if m not in models or "auroc" not in models[b]:
                                rows.append({**row, "verdict": "not estimable"})
                                continue
                            cl, bl = models[m], models[b]
                            bs = C.paired_bootstrap(np.arange(500),
                                                    {"qid": bl["qid"], "y": bl["y"], "score": bl["oof"]},
                                                    {"qid": cl["qid"], "y": cl["y"], "score": cl["oof"]},
                                                    n_resamples=a.resamples)
                            rows.append({**row, "auroc_classifier": cl["auroc_pooled"],
                                         "auroc_classifier_fold_mean": cl["auroc_mean"],
                                         "auroc_baseline": bl["auroc"],
                                         "difference": cl["auroc_pooled"] - bl["auroc"], **bs})
                print(f"[{time.time() - t0:6.0f}s] {cid}: {cov}", flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "baseline_verdicts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps({
        "written_at": datetime.now(timezone.utc).isoformat(), "script": "scripts/analysis/rq2_baseline_bootstrap.py",
        "protocol": "utils/classifiers.py",
        "difference": "AUROC(classifier, pooled out-of-fold) - AUROC(baseline), same traces",
        "resamples": a.resamples,
        "label_files": {str(f.relative_to(ROOT)): rq2.sha(f) for f in rq2.LABEL_FILES + rq2.CORRECTIONS},
        "inputs": inputs, "seconds": round(time.time() - t0)}, indent=1) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
