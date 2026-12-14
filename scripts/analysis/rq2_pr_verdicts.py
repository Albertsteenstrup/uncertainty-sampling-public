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
POSITIVES = ("correct", "wrong")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / f"paper/figures/rq2-pr-verdicts-{datetime.now():%Y%m%d}"))
    ap.add_argument("--models", nargs="+", default=list(rq2.MODELS))
    ap.add_argument("--resamples", type=int, default=10_000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    labels, digest, inputs = rq2.load_labels(), rq2.digest_fn(), []
    rows = []
    for model in a.models:
        for ds in rq2.DATASETS:
            fits = {}
            for st in rq2.SETTINGS:
                data, _ = rq2.cell_data(f"{model}_{ds}_{st}", labels, digest, inputs)
                for cutoff in (None, *C.CUTOFFS):
                    fits[st, cutoff] = rq2.fit_cell(data, cutoff, still_running=False)[1]
            for st in rq2.SETTINGS[1:]:
                for cutoff in (None, *C.CUTOFFS):
                    g, s = fits["greedy", cutoff], fits[st, cutoff]
                    for m in rq2.CLASSIFIERS:
                        if m in g and m in s:
                            A = {"qid": g[m]["qid"], "y": g[m]["y"], "score": g[m]["oof"]}
                            B = {"qid": s[m]["qid"], "y": s[m]["y"], "score": s[m]["oof"]}
                            rows.append({"model": model, "dataset": ds, "setting": st, "cutoff": cutoff or "full", "method": m, "metric": "auroc",
                                         "positive": "", "difference": s[m]["auroc_pooled"] - g[m]["auroc_pooled"],
                                         **C.paired_bootstrap(np.arange(500), A, B, n_resamples=a.resamples)})
                        else:
                            rows.append({"model": model, "dataset": ds, "setting": st, "cutoff": cutoff or "full", "method": m, "metric": "auroc",
                                         "positive": "", "verdict": "not estimable"})
                        for pos in POSITIVES:
                            base = {"model": model, "dataset": ds, "setting": st, "cutoff": cutoff or "full", "method": m, "metric": "pr_gain", "positive": pos}
                            if m not in g or m not in s:
                                rows.append({**base, "verdict": "not estimable"})
                                continue
                            A = {"qid": g[m]["qid"], "y": g[m]["y"], "score": g[m]["oof"]}
                            B = {"qid": s[m]["qid"], "y": s[m]["y"], "score": s[m]["oof"]}
                            ga = float(C.pr_gain(A["score"], A["y"], np.ones((1, len(A["y"]))), pos)[0])
                            gb = float(C.pr_gain(B["score"], B["y"], np.ones((1, len(B["y"]))), pos)[0])
                            share = lambda y: float(np.mean(y)) if pos == "correct" else float(1 - np.mean(y))
                            bs = C.paired_bootstrap_pr(np.arange(500), A, B, pos, n_resamples=a.resamples)
                            rows.append({**base, "share_greedy": share(A["y"]), "share_setting": share(B["y"]),
                                         "pr_area_greedy": ga + share(A["y"]), "pr_area_setting": gb + share(B["y"]),
                                         "gain_greedy": ga, "gain_setting": gb, "difference": gb - ga, **bs})
                print(f"[{time.time() - t0:6.0f}s] {model} {ds} {st}", flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "pr_verdicts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    full = [r for r in rows if r["cutoff"] == "full"]
    counts = {}
    for m in rq2.CLASSIFIERS:
        for metric, p in (("auroc", ""), ("pr_gain", "correct"), ("pr_gain", "wrong")):
            sel = [r for r in full if r["method"] == m and r["metric"] == metric and r["positive"] == p]
            counts[f"{m}|{metric}|{p or 'none'}"] = {**{v: sum(r["verdict"] == v for r in sel) for v in ("better", "as well", "worse", "inconclusive", "not estimable")},
                                                    "post_hoc_noninferior_90": sum(bool(r.get("noninferior_90")) for r in sel),
                                                    "post_hoc_equivalent_90": sum(bool(r.get("equivalent_90")) for r in sel)}
    (out / "summary.json").write_text(json.dumps({
        "written_at": datetime.now(timezone.utc).isoformat(), "script": "scripts/analysis/rq2_pr_verdicts.py",
        "protocol": "precision-recall gain (average precision minus share of the positive class), setting minus greedy; paired bootstrap over "
                    "question IDs, same seed and band as the AUROC verdict; two positive classes; separate from the AUROC verdict (owner, 23 Nov)",
        "resamples": a.resamples, "full_response_counts": counts,
        "post_hoc": "noninferior_90 = lower end of the 90% interval above -0.05; equivalent_90 = the 90% interval inside +-0.05 (TOST at 5%). "
                    "Not the planned rule (decisions 2026-11-18T08:10 item 32 / 2026-11-18T10:17); reported next to it after the owner called the planned rule too strict (23 Nov).",
        "label_files": {str(f.relative_to(ROOT)): rq2.sha(f) for f in rq2.LABEL_FILES + rq2.CORRECTIONS},
        "inputs": inputs, "seconds": round(time.time() - t0)}, indent=1) + "\n")
    print(json.dumps(counts, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
