#!/usr/bin/env python3
"""LM judge, steps 2 to 4, for the Granite runs.

Granite has no unparsed response, so step 3 had no rows and `final` copies the step 2 labels.

Usage: python logs/production-judge-20261118-granite/run_judge_granite.py v1 | check | v2 | final | mb
"""
from decimal import Decimal
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
SRC = REPO / "data/production-20261118-granite"
V1, V2, MB = HERE / "v1", HERE / "v2", HERE / "multibox"
MODEL = "granite-4.2-3b"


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


OWN = [V1 / "spending.jsonl", V2 / "spending.jsonl", MB / "spending.jsonl"]
PRIOR = Decimal("0.2037048") + sum(ledger_total(p) for p in sorted(REPO.glob("logs/**/spending.jsonl"))
                                   if "pilot-judge" not in str(p) and p.resolve() not in {o.resolve() for o in OWN})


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
        out.append((d.name, p, "question ids 0..499 of the verified epistemic.pkl (granite-20261115)", rows))
    return out


rj = load(REPO / "logs/production-judge-20261112/run_judge.py", "rj_granite")
rj.HERE, rj.PLAN, rj.LEDGER, rj.LABELS, rj.EVENTS = V1, V1 / "plan.json", V1 / "spending.jsonl", V1 / "final-labels.json", HERE / "events.log"
rj.PRIOR_PROJECT_USD = PRIOR
rj.condition_sources = sources


def fj():
    m = load(REPO / "logs/production-judge-20261113-full-response/run_full_response_judge.py", "fj_granite")
    m.HERE, m.PLAN, m.LEDGER, m.EVENTS, m.CHECK = V2, V2 / "plan.json", V2 / "spending.jsonl", HERE / "events.log", V2 / "agreement-check.json"
    m.LABELS = HERE / "final-labels.json"
    m.OLD_LABELS, m.OLD_LEDGER = V1 / "final-labels.json", V1 / "spending.jsonl"
    m.PRIOR_PROJECT_USD = PRIOR
    m.CHECK_STRATA = [(MODEL, "gsm8k"), (MODEL, "math-500")]
    m.CHECK_PER_STRATUM = {"Correct": 25, "Wrong": 25}
    m.rj.condition_sources = sources
    m.Ledger.__init__.__defaults__ = (V2 / "spending.jsonl",)
    return m


def mbx():
    m = load(REPO / "logs/label-correction-20261118-multibox/run_multibox_judge.py", "mb_granite")
    m.PLAN, m.LEDGER, m.EVENTS, m.OUT = MB / "plan.json", MB / "spending.jsonl", HERE / "events.log", MB / "corrections.json"
    m.fj.PLAN, m.fj.LEDGER, m.fj.EVENTS = m.PLAN, m.LEDGER, m.EVENTS
    m.fj.Ledger.__init__.__defaults__ = (m.LEDGER,)
    m.fj.PRIOR_PROJECT_USD = PRIOR + ledger_total(V1 / "spending.jsonl")
    m.fj.OLD_LEDGER = V2 / "spending.jsonl"
    m.LABEL_FILES = [HERE / "final-labels.json"]
    m.sources = lambda: ((cid, p, rows) for cid, p, _, rows in sources("math-500"))
    return m


def step(name):
    if name == "v1":
        rj.prepare(); rc = rj.run(32, 0); rj.write_labels(); return rc
    if name == "check":
        m = fj(); m.prepare(); rc = m.run("check", 32); m.check_report(); return rc
    if name == "v2":
        m = fj()
        rep = json.loads(m.CHECK.read_text())
        if not rep["passed"]:
            raise SystemExit(f"Granite agreement check {rep['agree']}/100 is below 95: the final-text step does not run")
        rc = m.run("unparsed", 32); m.labels(); return rc
    if name == "final":
        import hashlib
        from datetime import datetime, timezone
        old_path = V1 / "final-labels.json"
        old = json.loads(old_path.read_text())
        if old.get("state") != "complete" or any(l["status"] == "unparsed_excluded" for l in old["labels"]):
            raise SystemExit("v1 labels are not complete or have unparsed rows: run check and v2 instead")
        out = {**old, "protocol": "production_final_labels_v2", "base_labels": str(old_path.relative_to(REPO)),
               "base_labels_sha256": hashlib.sha256(old_path.read_bytes()).hexdigest(),
               "judge_protocols": {"judged": "extracted_answer_equivalence_v1"},
               "note": "No unparsed responses: the final-text step had no rows, so these labels equal the v1 labels. "
                       "Agreement check not drawn (MATH-500 completed responses have 2 wrong labels; the check samples 25).",
               "written_at": datetime.now(timezone.utc).isoformat()}
        (HERE / "final-labels.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
        print("final labels written", out["counts"])
        return 0
    if name == "mb":
        m = mbx(); m.prepare(); rc = m.fj.run("multibox", 32); m.corrections(); return rc
    raise SystemExit(__doc__)


if __name__ == "__main__":
    names = ["v1", "check", "v2", "mb"] if sys.argv[1] == "all" else [sys.argv[1]]
    for n in names:
        rc = step(n)
        if rc:
            raise SystemExit(f"{n} stopped with {rc}")
