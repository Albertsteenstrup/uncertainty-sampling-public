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
REFERENCE = ROOT / "paper/figures/rq2-classifiers-20261118b/results.csv"

TYPES = list(C.MEASURES)
MEANS = ("mu_early", "mu_mid", "mu_late")
SHAPE = ("slope", "r2")
GROUPS = {"all": list(C.FEATURES),
          **{f"{m}_only": [f"{m}_{f}" for f in C.PROFILE] for m in TYPES},
          "without_epistemic": [f for f in C.FEATURES if not f.startswith("epistemic_")],
          "means_only": [f"{m}_{f}" for m in TYPES for f in MEANS],
          "shape_only": [f"{m}_{f}" for m in TYPES for f in SHAPE]}


def matrix(data, cutoff):
    feats = [(d, C.profile_features(d[2], cutoff)) for d in data]
    feats = [(d, f) for d, f in feats if f is not None]
    y = np.array([d[1] for d, _ in feats], dtype=int)
    X = np.array([[f[k] for k in C.FEATURES] for _, f in feats]) if feats else np.zeros((0, len(C.FEATURES)))
    return X, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / f"paper/figures/rq2-feature-groups-{datetime.now():%Y%m%d}"))
    ap.add_argument("--models", nargs="+", default=list(rq2.MODELS))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(REFERENCE) as f:
        ref = {(r["model"], r["dataset"], r["setting"], r["cutoff"]): r for r in csv.DictReader(f)
               if r["method"] == "lr" and r["traces"] == "all"}
    t0 = time.time()
    labels, digest, inputs = rq2.load_labels(), rq2.digest_fn(), []
    groups, coefs = [], []
    idx = {k: i for i, k in enumerate(C.FEATURES)}
    for model in a.models:
        for ds in rq2.DATASETS:
            for st in rq2.SETTINGS:
                cid = f"{model}_{ds}_{st}"
                data, cov = rq2.cell_data(cid, labels, digest, inputs)
                for cutoff in (None, *C.CUTOFFS):
                    X, y = matrix(data, cutoff)
                    key = (model, ds, st, str(cutoff or "full"))
                    check = key in ref
                    base = {"model": model, "dataset": ds, "setting": st, "cutoff": cutoff or "full",
                            "n": len(y), "n_correct": int(y.sum()), "n_wrong": int(len(y) - y.sum())}
                    if not C.estimable(y):
                        groups.append({**base, "group": "all", "estimable": False})
                        continue
                    for g, cols in GROUPS.items():
                        cv = C.cross_validate(X[:, [idx[c] for c in cols]], y, "lr")
                        groups.append({**base, "group": g, "features": len(cols), "estimable": True,
                                       "auroc_mean": cv["auroc_mean"], "auroc_sd": cv["auroc_sd"], "auroc_pooled": cv["auroc_pooled"]})
                        if g == "all" and check:
                            r = ref[key]
                            if abs(float(r["auroc_mean"]) - cv["auroc_mean"]) > 1e-9:
                                raise RuntimeError(f"{key}: all-feature AUROC {cv['auroc_mean']} differs from results.csv {r['auroc_mean']}")
                    fit = C.build_model("lr").fit(X, y)
                    w = fit[-1].coef_[0]
                    coefs.append({**base, **{f: float(w[i]) for f, i in idx.items()}})
                print(f"[{time.time() - t0:6.0f}s] {cid}: {cov}", flush=True)
    for name, rows in (("groups.csv", groups), ("coefficients.csv", coefs)):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    (out / "summary.json").write_text(json.dumps({
        "written_at": datetime.now(timezone.utc).isoformat(), "script": "scripts/analysis/rq2_feature_groups.py",
        "protocol": "logistic regression, 5-fold CV",
        "groups": GROUPS, "coefficients": "LogisticRegression(C=1) on StandardScaler features, fit on all rows of the cell",
        "checked_against": str(REFERENCE.relative_to(ROOT)),
        "label_files": {str(f.relative_to(ROOT)): rq2.sha(f) for f in rq2.LABEL_FILES + rq2.CORRECTIONS},
        "inputs": inputs, "seconds": round(time.time() - t0)}, indent=1) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
