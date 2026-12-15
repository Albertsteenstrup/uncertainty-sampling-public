"""The same list as build_plan.py for Granite on GSM8K.

Usage: python logs/repeats-fill-20261203/build_plan_granite.py
"""
import glob
import gzip
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.repeats import draw_questions  # noqa: E402
from build_plan import fit  # noqa: E402

RUN = "granite-4.2-3b_gsm8k_repeats-topp0.95-t0.6"
ROWS, LONG_TOKENS = 1, 1536


def main():
    d = ROOT / "data/repeats-20261118" / RUN
    _, epi_q = draw_questions("gsm8k")
    epi_q = set(epi_q)
    scored, shas = [], set()
    for f in sorted(glob.glob(str(d / "*-epi-*.pkl.gz")) + glob.glob(str(d / "*-epilong-*.pkl.gz"))):
        df = pd.read_pickle(gzip.open(f))
        shas |= set(df["uncertainty_settings_sha256"])
        for q, s, p, o, t in zip(df.question_index, df.sample_index, df.prompt_token_ids, df.output_token_ids, df.uncertainty_timing):
            scored.append((int(q), int(s), len(p) + len(o), float(t["epistemic_seconds"]), "-epilong-" in f))
    scored = pd.DataFrame(scored, columns=["q", "s", "n", "sec", "long"])
    if (scored.long != (scored.n > LONG_TOKENS)).any():
        raise SystemExit("the 24 Nov long/short split is not prompt + output > 1,536 tokens")
    done = set(zip(scored.q, scored.s))
    fit_short, fit_long = fit(scored[~scored.long]), fit(scored[scored.long])
    parts, total, n_long, q_left = {}, 0, 0, set()
    for f in sorted(glob.glob(str(d / "*-completed.pkl.gz"))):
        k = int(Path(f).name.split("_part")[1][:2])
        df = pd.read_pickle(gzip.open(f))
        df = df[df.question_index.isin(epi_q)]
        sel = df.epistemic_selected.astype(bool)
        pairs = list(zip(df.question_index.astype(int), df.sample_index.astype(int)))
        if any((p in done) != bool(x) for p, x in zip(pairs, sel)):
            raise SystemExit(f"part {k}: scored rows differ from epistemic_selected")
        fill = df[~sel]
        n = (fill.prompt_token_ids.map(len) + fill.output_token_ids.map(len)).astype(int)
        fill = pd.DataFrame({"q": fill.question_index.astype(int), "s": fill.sample_index.astype(int), "n": n}).sort_values(["q", "s"])
        is_long = fill.n > LONG_TOKENS
        chunks = []
        for tag, sub, (a, b) in (("epifill", fill[~is_long], fit_short), ("epifilllong", fill[is_long], fit_long)):
            for i in range(0, len(sub), ROWS):
                c = sub.iloc[i:i + ROWS]
                chunks.append({"file": f"{RUN}_part{k:02d}of08-{tag}-{i // ROWS:04d}.pkl", "long": tag == "epifilllong",
                               "rows": [[int(q), int(s)] for q, s in zip(c.q, c.s)], "tokens": [int(x) for x in c.n],
                               "forecast_seconds": round(float((a * c.n ** b).sum()), 1)})
        parts[f"{k:02d}"] = {"source": f"{RUN}_part{k:02d}of08.pkl", "fill_rows": int(len(fill)), "chunks": chunks}
        total += len(fill); n_long += int(is_long.sum()); q_left |= set(fill.q)
    short_h = sum(c["forecast_seconds"] for p in parts.values() for c in p["chunks"] if not c["long"]) / 3600
    long_h = sum(c["forecast_seconds"] for p in parts.values() for c in p["chunks"] if c["long"]) / 3600
    plan = {"created_for": "epistemic fill 2026-12-03, Granite GSM8K", "rows_per_chunk": ROWS,
            "long_tokens": LONG_TOKENS, "runs": {RUN: {
                "epistemic_questions": sorted(epi_q), "questions_complete_before": sorted(epi_q - q_left), "fill_rows": total,
                "long_rows": n_long, "existing_settings_sha256": sorted(shas), "fit_short": list(fit_short), "fit_long": list(fit_long),
                "scored_rows_24nov": {"short": int((~scored.long).sum()), "long": int(scored.long.sum()),
                                      "short_hours": round(scored[~scored.long].sec.sum() / 3600, 1),
                                      "long_hours": round(scored[scored.long].sec.sum() / 3600, 1)},
                "forecast_process_hours": {"short": round(short_h, 1), "long": round(long_h, 1)}, "parts": parts}}}
    out = Path(__file__).with_name("granite-plan.json")
    out.write_text(json.dumps(plan, separators=(",", ":")) + "\n")
    print(f"{RUN}: {total} rows ({n_long} long), {sum(len(p['chunks']) for p in parts.values())} chunks, "
          f"{len(epi_q - q_left)} of 100 questions complete now; settings hashes {sorted(shas)}")
    print(f"forecast epistemic process-hours: short {short_h:.1f}, long {long_h:.1f}; 24 Nov rows: "
          f"{plan['runs'][RUN]['scored_rows_24nov']}")
    print("wrote", out, hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
