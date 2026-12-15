"""List the completed RQ3 samples of the 100 epistemic questions that still need epistemic scores.

Usage: python logs/repeats-fill-20261203/build_plan.py
"""
import glob
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from utils.repeats import draw_questions  # noqa: E402

MODELS = ("llama-3.2-1b", "qwen2.5-0.5b", "qwen3-0.6b", "deepseek-r1-distill-qwen-1.5b")
RUNS = [f"{m}_{d}_repeats-topp0.95-t0.6" for m in MODELS for d in ("gsm8k", "math-500")]
SHORT_ROWS, LONG_ROWS, LONG_TOKENS = 8, 2, 4096
EXPECTED = {"llama-3.2-1b_gsm8k": 4735, "llama-3.2-1b_math-500": 4310, "qwen2.5-0.5b_gsm8k": 4750, "qwen2.5-0.5b_math-500": 4540,
            "qwen3-0.6b_gsm8k": 3827, "qwen3-0.6b_math-500": 2848, "deepseek-r1-distill-qwen-1.5b_gsm8k": 4793,
            "deepseek-r1-distill-qwen-1.5b_math-500": 3426}


def fit(scored):
    b, la = np.polyfit(np.log(scored.n), np.log(scored.sec), 1)
    a = np.exp(la) * scored.sec.sum() / (np.exp(la) * scored.n ** b).sum()
    return float(a), float(b)


def main():
    plan = {"created_for": "epistemic fill 2026-12-03", "short_rows_per_chunk": SHORT_ROWS, "long_rows_per_chunk": LONG_ROWS,
            "long_tokens": LONG_TOKENS, "runs": {}}
    for run in RUNS:
        d = ROOT / "data/repeats-20261118" / run
        ds = "gsm8k" if "_gsm8k_" in run else "math-500"
        _, epi_q = draw_questions(ds)
        epi_q = set(epi_q)
        scored, shas = [], set()
        for f in sorted(glob.glob(str(d / "*-epi-*.pkl.gz")) + glob.glob(str(d / "*-epilong-*.pkl.gz"))):
            df = pd.read_pickle(gzip.open(f))
            shas |= set(df["uncertainty_settings_sha256"])
            for q, s, p, o, t in zip(df.question_index, df.sample_index, df.prompt_token_ids, df.output_token_ids, df.uncertainty_timing):
                scored.append((int(q), int(s), len(p) + len(o), float(t["epistemic_seconds"]), "-epilong-" in f))
        scored = pd.DataFrame(scored, columns=["q", "s", "n", "sec", "long"])
        done = set(zip(scored.q, scored.s))
        a_s, b_s = fit(scored[~scored.long])
        long_fit = fit(scored[scored.long]) if scored.long.sum() >= 5 else None
        parts, total, n_long, q_left = {}, 0, 0, set()
        for f in sorted(glob.glob(str(d / "*-completed.pkl.gz"))):
            k = int(Path(f).name.split("_part")[1][:2])
            df = pd.read_pickle(gzip.open(f))
            df = df[df.question_index.isin(epi_q)]
            sel = df.epistemic_selected.astype(bool)
            pairs = list(zip(df.question_index.astype(int), df.sample_index.astype(int)))
            if any((p in done) != bool(x) for p, x in zip(pairs, sel)):
                raise SystemExit(f"{run} part {k}: scored rows differ from epistemic_selected")
            fill = df[~sel]
            n = (fill.prompt_token_ids.map(len) + fill.output_token_ids.map(len)).astype(int)
            fill = pd.DataFrame({"q": fill.question_index.astype(int), "s": fill.sample_index.astype(int), "n": n}).sort_values(["q", "s"])
            is_long = (fill.n > LONG_TOKENS) if run.startswith("deepseek") else (fill.n < 0)
            chunks = []
            for tag, sub, size in (("epifill", fill[~is_long], SHORT_ROWS), ("epifilllong", fill[is_long], LONG_ROWS)):
                a, b = (a_s, b_s) if tag == "epifill" else (long_fit or (a_s, b_s))
                for i in range(0, len(sub), size):
                    c = sub.iloc[i:i + size]
                    chunks.append({"file": f"{run}_part{k:02d}of08-{tag}-{i // size:03d}.pkl", "long": tag == "epifilllong",
                                   "rows": [[int(q), int(s)] for q, s in zip(c.q, c.s)], "tokens": [int(x) for x in c.n],
                                   "forecast_seconds": round(float((a * c.n ** b).sum()), 1)})
            parts[f"{k:02d}"] = {"source": f"{run}_part{k:02d}of08.pkl", "fill_rows": int(len(fill)), "chunks": chunks}
            total += len(fill); n_long += int(is_long.sum()); q_left |= set(fill.q)
        key = run.split("_repeats")[0]
        if total != EXPECTED[key]:
            raise SystemExit(f"{run}: {total} fill rows, the brief says {EXPECTED[key]}")
        plan["runs"][run] = {"epistemic_questions": sorted(epi_q), "questions_complete_before": sorted(epi_q - q_left),
                             "fill_rows": total, "long_rows": n_long, "existing_settings_sha256": sorted(shas),
                             "fit_short": [a_s, b_s], "fit_long": long_fit, "parts": parts}
        print(f"{run}: {total} rows ({n_long} long), {sum(len(p['chunks']) for p in parts.values())} chunks,"
              f" {len(epi_q - q_left)} of 100 questions complete now", flush=True)
    out = Path(__file__).with_name("fill-plan.json")
    out.write_text(json.dumps(plan, separators=(",", ":")) + "\n")
    print("wrote", out, hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
