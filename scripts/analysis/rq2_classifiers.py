#!/usr/bin/env python3
import argparse
import csv
import gzip
import hashlib
import importlib.util
import io
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from utils import classifiers as C  # noqa: E402

DATA = ROOT / "data/production-20261110"
PARTIAL = ROOT / "data/production-20261110-partial"
QWEN25_NEW = ROOT / "data/production-20261118-qwen25"
EXTRA = ROOT / "data/production-20261118-extra"
GRANITE = ROOT / "data/production-20261118-granite"
GRANITE_LONG = ROOT / "data/production-20261123-granite-long"
MODELS = ("llama-3.2-1b", "qwen2.5-0.5b", "qwen3-0.6b", "deepseek-r1-distill-qwen-1.5b", "granite-4.2-3b")
DATASETS = ("gsm8k", "math-500")
SETTINGS = ("greedy", "topp0.95-t0.6", "topp0.95-t1.0", "topp0.95-t1.5", "nocut-t0.6", "minp0.1-t1.5")
LABEL_FILES = [ROOT / "logs/production-judge-20261113-full-response/final-labels.json",
               ROOT / "logs/production-judge-20261113-deepseek/final-labels.json",
               ROOT / "logs/production-judge-20261118-deepseek42/final-labels.json",
               ROOT / "logs/production-judge-20261118-qwen25/final-labels.json",
               ROOT / "logs/production-judge-20261118-granite/final-labels.json"]
CORRECTIONS = [ROOT / "logs/label-correction-20261118-multibox/corrections.json",
               ROOT / "logs/production-judge-20261118-qwen25/multibox/corrections.json",
               ROOT / "logs/production-judge-20261118-granite/multibox/corrections.json"]
QUALIFIED = ("exact", "judged", "judged_final_text", "judged_final_text_multibox")
CLASSIFIERS = ("lr", "gb")
BASELINES = ("self_certainty", "deepconf_lowest_group")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_labels():
    labels = {}
    for f in LABEL_FILES:
        d = json.loads(f.read_text())
        if d.get("state") != "complete":
            raise RuntimeError(f"{f}: labels not complete")
        for lab in d["labels"]:
            labels[(lab["source_key"], int(lab["question_id"]))] = dict(lab)
    for r in (row for f in CORRECTIONS for row in json.loads(f.read_text())["rows"]):
        lab = labels[(r["source_key"], int(r["question_id"]))]
        if lab["id"] != r["id"] or lab["status"] != r["old_status"]:
            raise RuntimeError(f"correction {r['source_key']} q{r['question_id']} does not match its v2 label")
        lab.update(status=r["new_status"], is_correct=r["new_is_correct"])
    return labels


def digest_fn():
    spec = importlib.util.spec_from_file_location("run_judge", ROOT / "logs/production-judge-20261112/run_judge.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.stable_row_digest


def partial_scored_rows(cid):
    d = PARTIAL / cid
    if not (d / "compact-partial/partial-complete.json").exists():
        return None
    man = json.loads((d / "download-manifest.json").read_text())
    rows, seen = [], set()
    for ptr in sorted((d / "run/chunks/epistemic").glob("epistemic-*.checkpoint.json")):
        art = json.loads(ptr.read_text())["artifact"]
        rel = "run/chunks/epistemic/" + "/".join(art["file"].split("/")[-2:])
        raw = gzip.decompress((d / man["files"][rel]["stored"]).read_bytes())
        if hashlib.sha256(raw).hexdigest() != art["sha256"]:
            raise RuntimeError(f"{cid}: {rel} does not match its checkpoint pointer")
        data = pd.read_pickle(io.BytesIO(raw))
        for r in (data["results"] if isinstance(data, dict) else data).to_dict("records"):
            if int(r["index"]) in seen:
                raise RuntimeError(f"{cid}: duplicate row {r['index']}")
            seen.add(int(r["index"]))
            rows.append(r)
    return rows


def extra_rows(cid, inputs):
    rows = []
    for d in (EXTRA / cid, GRANITE_LONG / cid):
        if not d.exists():
            continue
        files = sorted(d.glob("*.gz"))
        for f in files:
            data = pd.read_pickle(io.BytesIO(gzip.decompress(f.read_bytes())))
            rows += (data["results"] if isinstance(data, dict) else data).to_dict("records")
        inputs.append({"condition": cid, "extra_chunks": len(files), "directory": str(d.relative_to(ROOT))})
    return rows


def with_granite_long(cid, rows, inputs):
    d = GRANITE_LONG / cid
    if not d.exists():
        return rows
    files = sorted(d.glob("*.gz"))
    for f in files:
        data = pd.read_pickle(io.BytesIO(gzip.decompress(f.read_bytes())))
        for r in (data["results"] if isinstance(data, dict) else data).to_dict("records"):
            q = int(r["index"])
            if q in rows and int(rows[q]["reasoning_token_count"]) != int(r["reasoning_token_count"]):
                raise RuntimeError(f"{cid} q{q}: B200 row and production row differ in length")
            rows[q] = r
    inputs.append({"condition": cid, "granite_long_rows": len(files), "directory": str(d.relative_to(ROOT))})
    return rows


def scored_rows(cid, inputs):
    path = DATA / cid / f"{cid}_epistemic.pkl.gz"
    if (QWEN25_NEW / cid).exists():
        path = QWEN25_NEW / cid / f"{cid}_epistemic.pkl.gz"
    if (GRANITE / cid).exists():
        path = GRANITE / cid / f"{cid}_epistemic.pkl.gz"
    if path.exists():
        inputs.append({"condition": cid, "file": str(path.relative_to(ROOT)), "sha256": sha(path)})
        rows = pd.read_pickle(path).to_dict("records")
    else:
        rows = partial_scored_rows(cid) or []
        if rows:
            inputs.append({"condition": cid, "partial": True, "directory": str((PARTIAL / cid).relative_to(ROOT))})
    def scored(r):
        return 0 <= int(r["index"]) < 500 and len((((r.get("segmentations") or {}).get("token") or {}).get("segment_epistemics")) or []) > 0
    out = {int(r["index"]): r for r in rows if scored(r)}
    for r in extra_rows(cid, inputs):
        if scored(r) and int(r["index"]) not in out:
            out[int(r["index"])] = r
    return list(out.values())


def cell_data(cid, labels, digest, inputs):
    lab = {q: l for (k, q), l in labels.items() if k == cid and q < 500}
    eligible = {q for q, l in lab.items() if l["status"] in QUALIFIED}
    rows = scored_rows(cid, inputs) or []
    out = []
    for r in rows:
        q = int(r["index"])
        if q not in eligible:
            continue
        if digest(cid, r) != lab[q]["source_row_sha256"]:
            raise RuntimeError(f"{cid} q{q}: row differs from its labelled row")
        try:
            series = C.trace_series(r)
            base = {c: C.baseline_scores(r, c) for c in (None, *C.CUTOFFS)}
        except RuntimeError:
            continue
        out.append((q, int(bool(lab[q]["is_correct"])), series, int(r["reasoning_token_count"]), base))
    return out, {"labels": len(lab), "labelled_completed": len(eligible), "with_features": len(out)}


def fit_cell(data, cutoff, still_running):
    rows = [d for d in data if not still_running or cutoff is None or d[3] > cutoff]
    feats = [(d, C.profile_features(d[2], cutoff)) for d in rows]
    feats = [(d, f) for d, f in feats if f is not None]
    qid = np.array([d[0] for d, _ in feats])
    y = np.array([d[1] for d, _ in feats])
    X = np.array([[f[k] for k in C.FEATURES] for _, f in feats]) if feats else np.zeros((0, len(C.FEATURES)))
    res = {"n": int(len(y)), "n_correct": int(y.sum()), "n_wrong": int(len(y) - y.sum()),
           "accuracy": float(y.mean()) if len(y) else float("nan"), "estimable": bool(len(y) and C.estimable(y))}
    models = {}
    for m in CLASSIFIERS:
        cv = C.cross_validate(X, y, m) if res["estimable"] else None
        if cv is not None:
            pr = None
            if res["accuracy"] < C.PR_BELOW:
                from sklearn.metrics import average_precision_score
                pr = float(average_precision_score(y, cv["oof"]))
            models[m] = {**cv, "pr_area": pr, "qid": qid, "y": y}
    for b in BASELINES:
        s = np.array([d[4][cutoff][b] for d, _ in feats])
        models[b] = {**C.score_summary(y, s), "qid": qid, "y": y, "oof": s}
    return res, models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / f"paper/figures/rq2-classifiers-{datetime.now():%Y%m%d}"))
    ap.add_argument("--resamples", type=int, default=10_000)
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    labels, digest, inputs = load_labels(), digest_fn(), []
    results, verdicts, coverage, repro = [], [], [], []
    for model in a.models:
        for ds in DATASETS:
            cells = {}
            for st in SETTINGS:
                cid = f"{model}_{ds}_{st}"
                data, cov = cell_data(cid, labels, digest, inputs)
                gap = cov["with_features"] < cov["labelled_completed"]
                coverage.append({"condition": cid, **cov, "complete": not gap})
                cells[st] = {}
                for cutoff in (None, *C.CUTOFFS):
                    for still in (False, True):
                        if cutoff is None and still:
                            continue
                        res, models = fit_cell(data, cutoff, still)
                        cells[st][(cutoff, still)] = models
                        for name, m in models.items():
                            row = {"model": model, "dataset": ds, "setting": st, "cutoff": cutoff or "full",
                                   "traces": "still running" if still else "all", "method": name, **res,
                                   "coverage_complete": not gap}
                            if name in CLASSIFIERS:
                                row.update(auroc_mean=m["auroc_mean"], auroc_sd=m["auroc_sd"],
                                           auroc_pooled=m["auroc_pooled"], pr_area=m["pr_area"])
                            else:
                                row.update(auroc_pooled=m.get("auroc"), pr_area=m.get("pr_area"))
                            results.append(row)
                print(f"[{time.time() - t0:6.0f}s] {cid}: {cov}", flush=True)
            for st in SETTINGS[1:]:
                for cutoff in (None, *C.CUTOFFS):
                    g, s = cells["greedy"].get((cutoff, False), {}), cells[st].get((cutoff, False), {})
                    for m in CLASSIFIERS:
                        if m not in g or m not in s:
                            verdicts.append({"model": model, "dataset": ds, "setting": st, "cutoff": cutoff or "full",
                                             "method": m, "verdict": "not estimable"})
                            continue
                        bs = C.paired_bootstrap(np.arange(500), {"qid": g[m]["qid"], "y": g[m]["y"], "score": g[m]["oof"]},
                                                {"qid": s[m]["qid"], "y": s[m]["y"], "score": s[m]["oof"]},
                                                n_resamples=a.resamples)
                        verdicts.append({"model": model, "dataset": ds, "setting": st, "cutoff": cutoff or "full", "method": m,
                                         "auroc_greedy": g[m]["auroc_pooled"], "auroc_setting": s[m]["auroc_pooled"],
                                         "difference": s[m]["auroc_pooled"] - g[m]["auroc_pooled"], **bs})
            if ds == "gsm8k" and (None, False) in cells["greedy"]:
                for m, paper in (("lr", C.PAPER_TABLE3_LR_GSM8K), ("gb", C.PAPER_TABLE3_GB_GSM8K)):
                    g = cells["greedy"][(None, False)].get(m)
                    if g and model in paper:
                        repro.append({"model": model, "method": m, "ours_mean": g["auroc_mean"], "ours_sd": g["auroc_sd"],
                                      "paper_table3": paper[model], "difference": g["auroc_mean"] - paper[model]})
    for name, rows in (("results", results), ("verdicts", verdicts), ("coverage", coverage), ("reproduction", repro)):
        if rows:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            with open(out / f"{name}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)
    (out / "summary.json").write_text(json.dumps({
        "written_at": datetime.now(timezone.utc).isoformat(), "script": "scripts/analysis/rq2_classifiers.py",
        "protocol": "utils/classifiers.py",
        "resamples": a.resamples, "label_files": {str(f.relative_to(ROOT)): sha(f) for f in LABEL_FILES + CORRECTIONS},
        "inputs": inputs, "seconds": round(time.time() - t0)}, indent=1) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
