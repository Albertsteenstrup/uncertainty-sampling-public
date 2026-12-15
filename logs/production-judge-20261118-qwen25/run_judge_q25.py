#!/usr/bin/env python3
"""LM judge, steps 2 to 4, for ten Qwen2.5 runs.

Usage: python logs/production-judge-20261118-qwen25/run_judge_q25.py
           v1-prepare | v1-run | v1-labels | v2-prepare | v2-run | v2-labels | mb-prepare | mb-run | mb-corrections
"""
from decimal import Decimal
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
SRC = REPO / "data/production-20261118-qwen25"
V1, V2, MB = HERE / "v1", HERE / "v2", HERE / "multibox"
EARLIER = ["logs/production-judge-20261112/spending.jsonl", "logs/production-judge-20261113-full-response/spending.jsonl",
           "logs/production-judge-20261113-deepseek/v1/spending.jsonl", "logs/production-judge-20261113-deepseek/v2/spending.jsonl",
           "logs/label-correction-20261118-multibox/spending.jsonl", "logs/production-judge-20261118-deepseek42/v1/spending.jsonl",
           "logs/production-judge-20261118-deepseek42/v2/spending.jsonl"]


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


def sources(dataset=None):
    import pandas as pd
    out = []
    for d in sorted(SRC.iterdir()):
        if not d.is_dir() or (dataset and f"_{dataset}_" not in d.name):
            continue
        p = d / f"{d.name}_epistemic.pkl.gz"
        rows = [r for r in pd.read_pickle(p).to_dict("records") if 0 <= int(r["index"]) < 500]
        if sorted(int(r["index"]) for r in rows) != list(range(500)):
            raise SystemExit(f"{d.name}: question ids 0..499 are not all present")
        out.append((d.name, p, "question ids 0..499 of the verified epistemic.pkl (qwen25-regen-20261118)", rows))
    return out


PRIOR = Decimal("0.2037048") + sum(ledger_total(REPO / p) for p in EARLIER)
rj = load(REPO / "logs/production-judge-20261112/run_judge.py", "run_judge_q25")
rj.HERE, rj.PLAN, rj.LEDGER, rj.LABELS, rj.EVENTS = V1, V1 / "plan.json", V1 / "spending.jsonl", V1 / "final-labels.json", HERE / "events.log"
rj.PRIOR_PROJECT_USD = PRIOR
rj.condition_sources = sources


def full_response():
    fj = load(REPO / "logs/production-judge-20261113-full-response/run_full_response_judge.py", "fj_q25")
    fj.HERE, fj.PLAN, fj.LEDGER, fj.EVENTS = V2, V2 / "plan.json", V2 / "spending.jsonl", HERE / "events.log"
    fj.LABELS = HERE / "final-labels.json"
    fj.OLD_LABELS, fj.OLD_LEDGER = V1 / "final-labels.json", V1 / "spending.jsonl"
    fj.PRIOR_PROJECT_USD = PRIOR
    fj.CHECK = REPO / "logs/production-judge-20261113-full-response/agreement-check.json"
    fj.CHECK_STRATA = []
    fj.rj.condition_sources = sources
    fj.Ledger.__init__.__defaults__ = (V2 / "spending.jsonl",)
    return fj


def multibox():
    mb = load(REPO / "logs/label-correction-20261118-multibox/run_multibox_judge.py", "mb_q25")
    mb.PLAN, mb.LEDGER, mb.EVENTS, mb.OUT = MB / "plan.json", MB / "spending.jsonl", HERE / "events.log", MB / "corrections.json"
    mb.fj.PLAN, mb.fj.LEDGER, mb.fj.EVENTS = mb.PLAN, mb.LEDGER, mb.EVENTS
    mb.fj.Ledger.__init__.__defaults__ = (mb.LEDGER,)
    mb.fj.PRIOR_PROJECT_USD = PRIOR + ledger_total(V1 / "spending.jsonl") + ledger_total(V2 / "spending.jsonl")
    mb.LABEL_FILES = [HERE / "final-labels.json"]
    mb.sources = lambda: ((cid, p, rows) for cid, p, _, rows in sources("math-500"))
    return mb


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    steps = {"v1-prepare": lambda: rj.prepare(), "v1-run": lambda: sys.exit(rj.run(32, 0)), "v1-labels": lambda: rj.write_labels(),
             "v2-prepare": lambda: full_response().prepare(), "v2-run": lambda: sys.exit(full_response().run("unparsed", 32)),
             "v2-labels": lambda: full_response().labels(), "mb-prepare": lambda: multibox().prepare(),
             "mb-run": lambda: sys.exit(multibox().fj.run("multibox", 32)), "mb-corrections": lambda: multibox().corrections()}
    if cmd not in steps:
        raise SystemExit(__doc__)
    steps[cmd]()
