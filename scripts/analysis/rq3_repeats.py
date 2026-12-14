#!/usr/bin/env python3
import csv
import gzip
import hashlib
import io
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from utils import rq3  # noqa: E402
from utils.analysis_inputs import reasoning_token_values  # noqa: E402
from utils.classifiers import MEASURES, PROFILE  # noqa: E402
from utils.stats_utils import paper_profile_features  # noqa: E402
from utils.repeats import draw_questions  # noqa: E402

SUBSET = os.environ.get("RQ3_SUBSET", "")
EPI = os.environ.get("RQ3_EPI", "")
SUFFIX = {"": "", "epi100": "-q100"}[SUBSET] + {"": "", "all": "-allepi"}[EPI]
FIG = Path(os.environ.get("RQ3_FIG_BASE", str(ROOT / "paper/figures")))
FIG = FIG if FIG.is_absolute() else ROOT / FIG

DATA = ROOT / "data/repeats-20261118"
JUDGE = ROOT / "logs/repeats-judge-20261118"
OUT = FIG / f"rq3-repeats-20261118{SUFFIX}"


def epi_files(run_dir):
    files = sorted(run_dir.glob("*-epi-*.pkl.gz")) + sorted(run_dir.glob("*-epilong-*.pkl.gz"))
    if EPI == "all":
        files += sorted(run_dir.glob("*-epifill-*.pkl.gz")) + sorted(run_dir.glob("*-epifilllong-*.pkl.gz"))
    return files
PROD = ROOT / "paper/figures/feature-maps-20261118/per-response-features.csv"
BATCH = {"llama-3.2-1b": "llama", "qwen2.5-0.5b": "qwen25", "qwen3-0.6b": "qwen3", "deepseek-r1-distill-qwen-1.5b": "deepseek",
         "granite-4.2-3b": "granite"}
QUALIFIED = ("exact", "judged", "judged_final_text", "judged_final_text_multibox")
RESAMPLES = 2000


def read_frames(paths):
    rows = []
    for f in paths:
        df = pd.read_pickle(io.BytesIO(gzip.decompress(f.read_bytes())))
        if SUBSET == "epi100":
            dataset = "math-500" if "_math-500_" in f.name else "gsm8k"
            df = df[df["question_index"].astype(int).isin(set(draw_questions(dataset)[1]))]
        rows += df.to_dict("records")
    return rows


def measure_features(row, measure):
    try:
        feats = paper_profile_features(reasoning_token_values(row, MEASURES[measure]), prefix=f"{measure}_")
    except RuntimeError:
        return None
    return feats if len(feats) == len(PROFILE) else None


def labels_for(model):
    batch = JUDGE / BATCH[model]
    f = batch / "final-labels.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    if d.get("state") != "complete":
        return None
    labs = {(l["source_key"], int(l["question_id"])): dict(l) for l in d["labels"]}
    corr = batch / "multibox/corrections.json"
    if corr.exists():
        for r in json.loads(corr.read_text())["rows"]:
            labs[(r["source_key"], int(r["question_id"]))].update(status=r["new_status"], is_correct=r["new_is_correct"])
    return labs


def directions(model, dataset):
    prod = pd.read_csv(PROD).drop_duplicates()
    cell = prod[(prod.model == model) & (prod.dataset == dataset) & (prod.setting == "topp0.95-t0.6")]
    out = {}
    for m in MEASURES:
        for f in PROFILE:
            k = f"{m}_{f}"
            wrong, right = cell[cell.correct == 0][k].dropna(), cell[cell.correct == 1][k].dropna()
            out[k] = None if wrong.empty or right.empty else (1 if wrong.mean() > right.mean() else -1)
    return out


def analyse(run_dir):
    run = run_dir.name
    model, dataset = run.split("_")[0], run.split("_")[1]
    labs = labels_for(model)
    if labs is None:
        return None
    completed = read_frames(sorted(run_dir.glob("*-completed.pkl.gz")))
    epi = read_frames(epi_files(run_dir))
    dirs = directions(model, dataset)
    recs = {"forward": [], "epistemic": []}
    for source, rows, measures in (("forward", completed, ("distributional", "committal")), ("epistemic", epi, ("epistemic",))):
        for r in rows:
            q, s = int(r["question_index"]), int(r["sample_index"])
            lab = labs.get((run, q * 1000 + s))
            feats = {}
            for m in measures:
                f = measure_features(r, m)
                if f is None:
                    feats = None
                    break
                feats.update(f)
            if feats is None:
                continue
            ok = lab is not None and lab["status"] in QUALIFIED
            recs[source].append({"q": q, "s": s, "labelled": ok, "wrong": (not lab["is_correct"]) if ok else None, **feats})
    icc_rows, within_rows = [], []
    for source, measures in (("forward", ("distributional", "committal")), ("epistemic", ("epistemic",))):
        df = pd.DataFrame(recs[source])
        if df.empty:
            continue
        lab_df = df[df.labelled]
        for m in measures:
            for f in PROFILE:
                k = f"{m}_{f}"
                g, v = df["q"].to_numpy(), df[k].to_numpy()
                est = rq3.icc1(v, g)
                lo, hi = rq3.bootstrap(lambda gg, vv: rq3.icc1(vv, gg), g, [v], n_resamples=RESAMPLES)
                icc_rows.append({"model": model, "dataset": dataset, "measure": m, "feature": f, "icc": est, "lo": lo, "hi": hi,
                                 "samples": len(df), "questions": int(df["q"].nunique())})
                parts = rq3.within_question_parts(lab_df[k].to_numpy(), lab_df["q"].to_numpy(), lab_df["wrong"].astype(bool).to_numpy(),
                                                  1 if dirs[k] is None else dirs[k])
                pairs = int(sum(p[1] for p in parts.values()))
                if dirs[k] is None:
                    within_rows.append({"model": model, "dataset": dataset, "measure": m, "feature": f, "direction": "", "auroc": "",
                                        "lo": "", "hi": "", "mixed_questions": len(parts), "pairs": pairs})
                    continue
                auc = sum(p[0] for p in parts.values()) / pairs if parts else float("nan")
                wlo, whi = rq3.bootstrap_within(parts, n_resamples=RESAMPLES)
                within_rows.append({"model": model, "dataset": dataset, "measure": m, "feature": f, "direction": dirs[k], "auroc": auc,
                                    "lo": wlo, "hi": whi, "mixed_questions": len(parts), "pairs": pairs})
    fw = pd.DataFrame(recs["forward"])
    lab_fw = fw[fw.labelled]
    acc_q = lab_fw.groupby("q")["wrong"].apply(lambda x: 1 - x.astype(bool).mean())
    coverage = {"model": model, "dataset": dataset, "questions": int(fw["q"].nunique()), "completed_samples": len(fw),
                "labelled_samples": len(lab_fw), "correct_share": float(1 - lab_fw["wrong"].astype(bool).mean()),
                "mixed_questions": int(((acc_q > 0) & (acc_q < 1)).sum()), "all_correct_questions": int((acc_q == 1).sum()),
                "all_wrong_questions": int((acc_q == 0).sum()), "epistemic_samples": len(recs["epistemic"]),
                "epistemic_questions": int(pd.DataFrame(recs["epistemic"])["q"].nunique()) if recs["epistemic"] else 0}
    return icc_rows, within_rows, coverage


def write(name, rows):
    if rows:
        with open(OUT / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    icc, within, cov, done = [], [], [], []
    for run_dir in sorted(d for d in DATA.iterdir() if d.is_dir()):
        res = analyse(run_dir)
        if res is None:
            print(run_dir.name, "no complete labels yet; skipped", flush=True)
            continue
        icc += res[0]
        within += res[1]
        cov.append(res[2])
        done.append(run_dir.name)
        print(run_dir.name, res[2], flush=True)
    write("icc.csv", icc)
    write("within.csv", within)
    write("coverage.csv", cov)
    (OUT / "summary.json").write_text(json.dumps({
        "written_at": datetime.now(timezone.utc).isoformat(), "script": "scripts/analysis/rq3_repeats.py", "runs": done, "subset": SUBSET or "all 200 questions", "epistemic_rows": "first 16 completed samples plus the fill chunks" if EPI == "all" else "first 16 completed samples",
        "resamples": RESAMPLES, "production_directions_from": str(PROD.relative_to(ROOT)),
        "label_files": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(JUDGE.glob("*/final-labels.json")) + sorted(JUDGE.glob("*/multibox/corrections.json"))}}, indent=1) + "\n")
    print("wrote", OUT, len(done), "runs")


if __name__ == "__main__":
    main()
