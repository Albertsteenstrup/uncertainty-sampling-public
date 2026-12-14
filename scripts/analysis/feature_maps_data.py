#!/usr/bin/env python3
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.analysis import rq2_classifiers as R2  # noqa: E402
from utils import classifiers as C  # noqa: E402
from utils.analysis_inputs import reasoning_token_values  # noqa: E402
from utils.stats_utils import paper_profile_features  # noqa: E402

OUT = ROOT / "paper/figures/feature-maps-20261118"
BINS = 40


def profile(values, bins=BINS):
    parts = np.array_split(np.asarray(values, dtype=float), bins)
    return [float(p.mean()) if len(p) else float("nan") for p in parts]


GRANITE = "granite-4.2-3b"
GRANITE_DATA = ROOT / "data/production-20261118-granite"
GRANITE_LABELS = ROOT / "logs/production-judge-20261118-granite/final-labels.json"
GRANITE_CORR = ROOT / "logs/production-judge-20261118-granite/multibox/corrections.json"


def granite_rows(prof, digest, inputs):
    import pandas as pd
    if not GRANITE_LABELS.exists() or json.loads(GRANITE_LABELS.read_text()).get("state") != "complete":
        print("granite: no complete labels yet; left out", flush=True)
        return []
    labs = {(l["source_key"], int(l["question_id"])): dict(l) for l in json.loads(GRANITE_LABELS.read_text())["labels"]}
    if GRANITE_CORR.exists():
        for r in json.loads(GRANITE_CORR.read_text())["rows"]:
            labs[(r["source_key"], int(r["question_id"]))].update(status=r["new_status"], is_correct=r["new_is_correct"])
    out = []
    for ds in R2.DATASETS:
        for st in R2.SETTINGS:
            cid = f"{GRANITE}_{ds}_{st}"
            path = GRANITE_DATA / cid / f"{cid}_epistemic.pkl.gz"
            if not path.exists():
                continue
            inputs.append({"condition": cid, "file": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
            acc = {"Correct": {m: [] for m in C.MEASURES}, "Wrong": {m: [] for m in C.MEASURES}}
            rows = R2.with_granite_long(cid, {int(r["index"]): r for r in pd.read_pickle(path).to_dict("records")}, inputs)
            for r in rows.values():
                q = int(r["index"])
                lab = labs.get((cid, q))
                if q >= 500 or not lab or lab["status"] not in R2.QUALIFIED:
                    continue
                if digest(cid, r) != lab["source_row_sha256"]:
                    raise RuntimeError(f"{cid} q{q}: row differs from its labelled row")
                feats, ok = {}, True
                for m, key in C.MEASURES.items():
                    try:
                        values = reasoning_token_values(r, key)
                    except RuntimeError:
                        values = None
                    f = paper_profile_features(values, prefix=f"{m}_") if values else {}
                    if len(f) != 5:
                        if m != "epistemic":
                            ok = False
                        f = {f"{m}_{k}": float("nan") for k in C.PROFILE}
                    else:
                        acc["Correct" if lab["is_correct"] else "Wrong"][m].append(profile(values))
                    feats.update(f)
                if not ok:
                    continue
                out.append({"model": GRANITE, "dataset": ds, "setting": st, "question_id": q, "correct": int(bool(lab["is_correct"])),
                            "reasoning_tokens": int(r["reasoning_token_count"]), **feats})
            for cls, by in acc.items():
                for m, ps in by.items():
                    if ps:
                        prof.setdefault(cid, {}).setdefault(m, {})[cls] = {"n": len(ps), "mean": np.nanmean(np.array(ps), axis=0).tolist()}
            print(cid, sum(1 for x in out if x["dataset"] == ds and x["setting"] == st), flush=True)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    labels, digest, inputs = R2.load_labels(), R2.digest_fn(), []
    rows, prof = [], {}
    for model in R2.MODELS:
        if model == GRANITE:
            continue
        for ds in R2.DATASETS:
            for st in R2.SETTINGS:
                cid = f"{model}_{ds}_{st}"
                lab = {q: l for (k, q), l in labels.items() if k == cid and q < 500}
                acc = {"Correct": {m: [] for m in C.MEASURES}, "Wrong": {m: [] for m in C.MEASURES}}
                for r in R2.scored_rows(cid, inputs) or []:
                    q = int(r["index"])
                    if q not in lab or lab[q]["status"] not in R2.QUALIFIED:
                        continue
                    if digest(cid, r) != lab[q]["source_row_sha256"]:
                        raise RuntimeError(f"{cid} q{q}: row differs from its labelled row")
                    try:
                        series = C.trace_series(r)
                    except RuntimeError:
                        continue
                    feats = C.profile_features(series)
                    if feats is None:
                        continue
                    correct = bool(lab[q]["is_correct"])
                    rows.append({"model": model, "dataset": ds, "setting": st, "question_id": q, "correct": int(correct),
                                 "reasoning_tokens": int(r["reasoning_token_count"]), **feats})
                    for m in C.MEASURES:
                        acc["Correct" if correct else "Wrong"][m].append(profile(series[m]))
                for cls, by in acc.items():
                    for m, ps in by.items():
                        if ps:
                            prof.setdefault(cid, {}).setdefault(m, {})[cls] = {"n": len(ps), "mean": np.nanmean(np.array(ps), axis=0).tolist()}
                print(cid, sum(1 for x in rows if x["model"] == model and x["dataset"] == ds and x["setting"] == st), flush=True)
    rows += granite_rows(prof, digest, inputs)
    with open(OUT / "per-response-features.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "profiles.json").write_text(json.dumps({"bins": BINS, "profiles": prof}) + "\n")
    (OUT / "summary.json").write_text(json.dumps({
        "written_at": datetime.now(timezone.utc).isoformat(), "script": "scripts/analysis/feature_maps_data.py",
        "responses": len(rows), "label_files": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in R2.LABEL_FILES + R2.CORRECTIONS},
        "inputs": inputs}, indent=1) + "\n")
    print("wrote", OUT, len(rows), "responses")


if __name__ == "__main__":
    main()
