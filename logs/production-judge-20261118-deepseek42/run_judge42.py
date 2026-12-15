#!/usr/bin/env python3
"""LM judge, steps 2 and 3, for DeepSeek on GSM8K at top-p 0.95, T 1.5.

Usage: python logs/production-judge-20261118-deepseek42/run_judge42.py
           v1-prepare | v1-run | v1-labels | v2-prepare | v2-run | v2-labels
"""
from decimal import Decimal
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
CID = "deepseek-r1-distill-qwen-1.5b_gsm8k_topp0.95-t1.5"
SOURCE = REPO / f"data/production-20261110-partial/{CID}/run/forward.pkl.gz"
V1, V2 = HERE / "v1", HERE / "v2"
OVERRIDE = REPO / "logs/production-judge-20261113-deepseek/v2/agreement-override.json"
DS_CHECK = REPO / "logs/production-judge-20261113-deepseek/v2/agreement-check.json"
EARLIER_LEDGERS = ["logs/production-judge-20261112/spending.jsonl",
                   "logs/production-judge-20261113-full-response/spending.jsonl",
                   "logs/production-judge-20261113-deepseek/v1/spending.jsonl",
                   "logs/production-judge-20261113-deepseek/v2/spending.jsonl",
                   "logs/label-correction-20261118-multibox/spending.jsonl"]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ledger_total(path):
    recs = {}
    if not path.exists():
        return Decimal(0)
    for line in path.read_text().splitlines():
        e = json.loads(line)
        recs.setdefault(e["request_id"], {}).update(e)
    t = Decimal(0)
    for r in recs.values():
        if r.get("state") == "complete" or r.get("cost_usd") is not None:
            t += Decimal(str(r.get("cost_usd", "0")))
        elif r.get("state") in ("reserved", "uncertain"):
            t += Decimal(str(r["reserved_usd"]))
    return t


def sources():
    import pandas as pd
    rows = [r for r in pd.read_pickle(SOURCE).to_dict("records") if 0 <= int(r["index"]) < 500 and int(r["index"]) != 461]
    ids = {int(r["index"]) for r in rows}
    if ids != set(range(500)) - {461} or len(rows) != 499:
        raise SystemExit(f"{CID}: expected question ids 0..499 except 461, got {len(rows)} rows")
    return [(CID, SOURCE, "question ids 0..499 except 461 of the verified forward.pkl (fix42-20261115)", rows)]


PRIOR = Decimal("0.2037048") + sum(ledger_total(REPO / p) for p in EARLIER_LEDGERS)
rj = load(REPO / "logs/production-judge-20261112/run_judge.py", "run_judge_42")
rj.HERE, rj.PLAN, rj.LEDGER, rj.LABELS, rj.EVENTS = V1, V1 / "plan.json", V1 / "spending.jsonl", V1 / "final-labels.json", HERE / "events.log"
rj.PRIOR_PROJECT_USD = PRIOR
rj.condition_sources = sources


def full_response():
    fj = load(REPO / "logs/production-judge-20261113-full-response/run_full_response_judge.py", "fj_42")
    fj.HERE, fj.PLAN, fj.LEDGER, fj.EVENTS = V2, V2 / "plan.json", V2 / "spending.jsonl", HERE / "events.log"
    fj.LABELS = HERE / "final-labels.json"
    fj.OLD_LABELS, fj.OLD_LEDGER = V1 / "final-labels.json", V1 / "spending.jsonl"
    fj.PRIOR_PROJECT_USD = PRIOR
    fj.CHECK = DS_CHECK
    fj.CHECK_STRATA = []
    fj.rj.condition_sources = sources
    fj.Ledger.__init__.__defaults__ = (V2 / "spending.jsonl",)
    override = json.loads(OVERRIDE.read_text())
    check = json.loads(DS_CHECK.read_text())
    if (check["agree"], check["threshold"], check["passed"]) != (override["agree"], override["threshold"], False):
        raise SystemExit("agreement check differs from the recorded override")
    fj.CHECK_MIN_AGREE = override["agree"]
    return fj


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "v1-prepare":
        rj.prepare()
        rj.log(f"earlier project spending counted: {PRIOR} USD")
    elif cmd == "v1-run":
        sys.exit(rj.run(32, 0))
    elif cmd == "v1-labels":
        rj.write_labels()
    elif cmd == "v2-prepare":
        full_response().prepare()
    elif cmd == "v2-run":
        fj = full_response()
        fj.log(f"override of the DeepSeek agreement limit applied to #42: {fj.CHECK_MIN_AGREE}/100 accepted")
        sys.exit(fj.run("unparsed", 32))
    elif cmd == "v2-labels":
        full_response().labels()
    else:
        raise SystemExit(__doc__)
