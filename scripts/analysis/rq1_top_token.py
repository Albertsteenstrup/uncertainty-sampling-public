#!/usr/bin/env python3
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.analysis import rq1_shift as S  # noqa: E402
from scripts.analysis import rq2_classifiers as R2  # noqa: E402
from utils.analysis_inputs import reasoning_token_values  # noqa: E402
from utils.stats_utils import paper_profile_features  # noqa: E402

OUT = ROOT / "paper/figures/rq1-top-token-20261204"
GRANITE = "granite-4.2-3b"
GRANITE_DATA = ROOT / "data/production-20261118-granite"
SERIES = {"committal": "segment_ginis", "committaltop": "segment_ginis_top"}


def rows_of(model, ds, st, inputs):
    cid = f"{model}_{ds}_{st}"
    if model == GRANITE:
        path = GRANITE_DATA / cid / f"{cid}_epistemic.pkl.gz"
        if not path.exists():
            return []
        inputs.append({"condition": cid, "file": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        rows = {int(r["index"]): r for r in pd.read_pickle(path).to_dict("records")}
        return list(R2.with_granite_long(cid, rows, inputs).values())
    return list(R2.scored_rows(cid, inputs) or [])


def main():
    start = time.time()
    base = pd.read_csv(S.FEATURES).drop_duplicates()
    base = base[base.question_id < S.QUESTIONS]
    keys = set(zip(base.model, base.dataset, base.setting, base.question_id))
    inputs, out = [], []
    for model in R2.MODELS:
        for ds in R2.DATASETS:
            for st in R2.SETTINGS:
                n = 0
                for r in rows_of(model, ds, st, inputs):
                    q = int(r["index"])
                    if (model, ds, st, q) not in keys:
                        continue
                    feats = {}
                    for m, key in SERIES.items():
                        f = paper_profile_features(reasoning_token_values(r, key), prefix=f"{m}_")
                        if len(f) != 5:
                            raise RuntimeError(f"{model} {ds} {st} q{q}: {m} has no profile")
                        feats.update(f)
                    out.append({"model": model, "dataset": ds, "setting": st, "question_id": q, **feats})
                    n += 1
                print(model, ds, st, n, flush=True)
    new = pd.DataFrame(out)
    frame = base.merge(new, on=["model", "dataset", "setting", "question_id"], suffixes=("", "_recomputed"), validate="1:1")
    if len(frame) != len(base):
        sys.exit(f"joined {len(frame)} of {len(base)} RQ1 responses")
    for f in S.PROFILE:
        a, b = frame[f"committal_{f}"].to_numpy(), frame[f"committal_{f}_recomputed"].to_numpy()
        if not np.allclose(a, b, rtol=1e-9, atol=1e-12, equal_nan=True):
            sys.exit(f"recomputed committal_{f} differs from the RQ1 table")
    greedy = frame[frame.setting == "greedy"]
    greedy_gap = {f: float(((greedy[f"committaltop_{f}"] - greedy[f"committal_{f}"]).abs().median())
                           / greedy[f"committal_{f}"].std()) for f in S.PROFILE}
    print("greedy |top - drawn| median, in SD units:", {k: round(v, 4) for k, v in greedy_gap.items()})
    S.COLUMNS = [f"{m}_{f}" for m in SERIES for f in S.PROFILE]
    rng = np.random.default_rng(S.SEED)
    counts = rng.multinomial(S.QUESTIONS, np.full(S.QUESTIONS, 1 / S.QUESTIONS), size=2000).astype(float)
    shift = S.analyse(frame, counts)
    OUT.mkdir(parents=True, exist_ok=True)
    shift.to_csv(OUT / "shift.csv", index=False)
    main_rows = shift[(shift.reference == "greedy") & (shift.verdict != "not estimable")]
    med = (main_rows.groupby(["class", "measure", "feature", "setting"]).d.median().unstack("setting")
           [list(S.SAMPLED)].round(3))
    verdicts = (main_rows.groupby(["class", "measure", "feature", "verdict"]).size().unstack("verdict", fill_value=0))
    (OUT / "summary.json").write_text(json.dumps({
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "scripts/analysis/rq1_top_token.py",
        "responses": len(frame),
        "check": "recomputed committal features equal the RQ1 table",
        "greedy_top_minus_drawn_median_abs_in_sd": greedy_gap,
        "median_d_over_pairs": {" | ".join(k): row.to_dict() for k, row in med.iterrows()},
        "verdicts": {" | ".join(k): {c: int(v) for c, v in row.items()} for k, row in verdicts.iterrows()},
        "inputs": inputs, "seconds": round(time.time() - start, 1)}, indent=1) + "\n")
    print(med.to_string())
    print(verdicts.to_string())


if __name__ == "__main__":
    main()
