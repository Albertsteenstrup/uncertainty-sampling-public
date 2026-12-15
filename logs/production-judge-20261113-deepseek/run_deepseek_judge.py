#!/usr/bin/env python3
"""LM judge, steps 2 and 3, for the DeepSeek runs.

Usage: python logs/production-judge-20261113-deepseek/run_deepseek_judge.py
           v1-prepare | v1-run | v2-prepare | v2-check | v2-report | v2-run | v2-run-override | labels
"""
from decimal import Decimal
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
OLD_V1 = REPO / "logs/production-judge-20261112"
OLD_V2 = REPO / "logs/production-judge-20261113-full-response"
COMPLETE = REPO / "data/production-20261110"
PARTIAL = REPO / "data/production-20261110-partial"
MODEL_KEY = "deepseek-r1-distill-qwen-1.5b"
V1, V2 = HERE / "v1", HERE / "v2"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ledger_total(path):
    records = {}
    for line in path.read_text().splitlines():
        e = json.loads(line)
        records.setdefault(e["request_id"], {}).update(e)
    total = Decimal(0)
    for r in records.values():
        if r.get("state") == "complete" or r.get("cost_usd") is not None:
            total += Decimal(str(r.get("cost_usd", "0")))
        elif r.get("state") in ("reserved", "uncertain"):
            total += Decimal(str(r["reserved_usd"]))
    return total


def sources():
    import pandas as pd
    out = []
    for base, scope in ((COMPLETE, "the 500 rows of the finished compact backup"),
                        (PARTIAL, "fixed 500 questions of forward.pkl (generation final; epistemic scoring not finished)")):
        for d in sorted(base.iterdir()):
            cid = d.name
            if not d.is_dir() or not cid.startswith(MODEL_KEY) or (base == PARTIAL and (COMPLETE / cid).exists()):
                continue
            p = d / f"{cid}_epistemic.pkl.gz" if base == COMPLETE else d / "run/forward.pkl.gz"
            if not p.exists():
                continue
            rows = [r for r in pd.read_pickle(p).to_dict("records") if 0 <= int(r["index"]) < 500]
            if {int(r["index"]) for r in rows} != set(range(500)) or len(rows) != 500:
                raise SystemExit(f"{cid}: the fixed 500 questions are not all present")
            out.append((cid, p, scope, rows))
    return out


V1.mkdir(exist_ok=True)
V2.mkdir(exist_ok=True)
EARLIER = Decimal("0.2037048") + ledger_total(OLD_V1 / "spending.jsonl") + ledger_total(OLD_V2 / "spending.jsonl")
rj = load(OLD_V1 / "run_judge.py", "run_judge_deepseek")
rj.HERE, rj.PLAN, rj.LEDGER, rj.LABELS, rj.EVENTS = V1, V1 / "plan.json", V1 / "spending.jsonl", V1 / "final-labels.json", HERE / "events.log"
rj.PRIOR_PROJECT_USD = EARLIER
rj.condition_sources = sources


def full_response():
    fj = load(OLD_V2 / "run_full_response_judge.py", "full_response_judge_deepseek")
    fj.HERE, fj.PLAN, fj.LEDGER, fj.CHECK, fj.EVENTS = V2, V2 / "plan.json", V2 / "spending.jsonl", V2 / "agreement-check.json", HERE / "events.log"
    fj.LABELS = HERE / "final-labels.json"
    fj.OLD_LABELS, fj.OLD_LEDGER = V1 / "final-labels.json", V1 / "spending.jsonl"
    fj.PRIOR_PROJECT_USD = EARLIER
    fj.CHECK_STRATA = [(MODEL_KEY, "gsm8k"), (MODEL_KEY, "math-500")]
    fj.CHECK_PER_STRATUM = {"Correct": 25, "Wrong": 25}
    fj.rj.condition_sources = sources
    fj.Ledger.__init__.__defaults__ = (V2 / "spending.jsonl",)
    return fj


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "v1-prepare":
        rj.prepare()
        plan = json.loads(rj.PLAN.read_text())
        plan["excluded_now"] = "none; DeepSeek only. GSM8K top-p T1.5 has no generations."
        rj.PLAN.write_text(json.dumps(plan, indent=1) + "\n")
        rj.log(f"earlier project spending counted: {EARLIER} USD")
    elif cmd == "v1-run":
        sys.exit(rj.run(32, 0))
    elif cmd == "v2-prepare":
        full_response().prepare()
    elif cmd == "v2-check":
        sys.exit(full_response().run("check", 32))
    elif cmd == "v2-report":
        full_response().check_report()
    elif cmd == "v2-run":
        sys.exit(full_response().run("unparsed", 32))
    elif cmd == "v2-run-override":
        override = json.loads((V2 / "agreement-override.json").read_text())
        check = json.loads((V2 / "agreement-check.json").read_text())
        if (check["agree"], check["threshold"], check["passed"]) != (override["agree"], override["threshold"], False):
            raise SystemExit("agreement check differs from the recorded override")
        fj = full_response()
        fj.CHECK_MIN_AGREE = override["agree"]
        fj.log(f"override of the agreement limit: {override['agree']}/100 accepted (limit {override['threshold']})")
        sys.exit(fj.run("unparsed", 32))
    elif cmd == "labels":
        full_response().labels()
    else:
        raise SystemExit(__doc__)
