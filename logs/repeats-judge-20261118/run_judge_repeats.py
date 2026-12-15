#!/usr/bin/env python3
"""LM judge, steps 2 to 4, for the RQ3 repeated samples.

A sample's label key is its run ID and question_index * 1000 + sample_index.

Usage: python logs/repeats-judge-20261118/run_judge_repeats.py BATCH STEP
  BATCH = llama | qwen25 | qwen3 | deepseek | granite
  STEP = v1-prepare | v1-run | v1-labels | v2-prepare | v2-run | v2-labels |
         mb-prepare | mb-run | mb-corrections | all
"""
from decimal import Decimal
import gzip
import importlib.util
import io
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
DATA = REPO / "data/repeats-20261118"
MODELS = {"llama": "llama-3.2-1b", "qwen25": "qwen2.5-0.5b", "qwen3": "qwen3-0.6b", "deepseek": "deepseek-r1-distill-qwen-1.5b",
          "granite": "granite-4.2-3b"}
QWEN_CHECK = REPO / "logs/production-judge-20261113-full-response/agreement-check.json"
DS_CHECK = REPO / "logs/production-judge-20261113-deepseek/v2/agreement-check.json"
DS_OVERRIDE = REPO / "logs/production-judge-20261113-deepseek/v2/agreement-override.json"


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


def ledgers_except(paths):
    skip = {p.resolve() for p in paths}
    return [p for p in sorted(REPO.glob("logs/**/spending.jsonl")) if "pilot-judge" not in str(p) and p.resolve() not in skip]


def runs(batch, dataset=None):
    return [d for d in sorted(DATA.glob(f"{MODELS[batch]}_*_repeats-*")) if d.is_dir() and (dataset is None or f"_{dataset}_" in d.name)]


def sources_for(batch, dataset=None):
    import pandas as pd

    def sources():
        out = []
        for d in runs(batch, dataset):
            rows = []
            for f in sorted(d.glob("*-completed.pkl.gz")):
                for r in pd.read_pickle(io.BytesIO(gzip.decompress(f.read_bytes()))).to_dict("records"):
                    r["index"] = int(r["question_index"]) * 1000 + int(r["sample_index"])
                    rows.append(r)
            if len({r["index"] for r in rows}) != len(rows):
                raise SystemExit(f"{d.name}: duplicate samples")
            out.append((d.name, d / "download-manifest.json", f"completed samples of 8 blocks ({len(rows)} rows)", rows))
        return out
    return sources


def setup(batch):
    out = HERE / batch
    v1, v2, mb = out / "v1", out / "v2", out / "multibox"
    for d in (v1, v2, mb):
        d.mkdir(parents=True, exist_ok=True)
    own = [v1 / "spending.jsonl", v2 / "spending.jsonl", mb / "spending.jsonl"]
    prior = Decimal("0.2037048") + sum(ledger_total(p) for p in ledgers_except(own))
    rj = load(REPO / "logs/production-judge-20261112/run_judge.py", f"rj_rep_{batch}")
    rj.HERE, rj.PLAN, rj.LEDGER, rj.LABELS, rj.EVENTS = v1, v1 / "plan.json", v1 / "spending.jsonl", v1 / "final-labels.json", out / "events.log"
    rj.PRIOR_PROJECT_USD = prior
    rj.condition_sources = sources_for(batch)

    def fj():
        m = load(REPO / "logs/production-judge-20261113-full-response/run_full_response_judge.py", f"fj_rep_{batch}")
        m.HERE, m.PLAN, m.LEDGER, m.EVENTS = v2, v2 / "plan.json", v2 / "spending.jsonl", out / "events.log"
        m.LABELS = out / "final-labels.json"
        m.OLD_LABELS, m.OLD_LEDGER = v1 / "final-labels.json", v1 / "spending.jsonl"
        m.PRIOR_PROJECT_USD = prior
        m.CHECK_STRATA = []
        m.rj.condition_sources = sources_for(batch)
        m.Ledger.__init__.__defaults__ = (v2 / "spending.jsonl",)
        if batch == "deepseek":
            override, check = json.loads(DS_OVERRIDE.read_text()), json.loads(DS_CHECK.read_text())
            if (check["agree"], check["threshold"], check["passed"]) != (override["agree"], override["threshold"], False):
                raise SystemExit("agreement check differs from the recorded override")
            m.CHECK, m.CHECK_MIN_AGREE = DS_CHECK, override["agree"]
        else:
            m.CHECK = QWEN_CHECK
        return m

    def mbx():
        m = load(REPO / "logs/label-correction-20261118-multibox/run_multibox_judge.py", f"mb_rep_{batch}")
        m.PLAN, m.LEDGER, m.EVENTS, m.OUT = mb / "plan.json", mb / "spending.jsonl", out / "events.log", mb / "corrections.json"
        m.fj.PLAN, m.fj.LEDGER, m.fj.EVENTS = m.PLAN, m.LEDGER, m.EVENTS
        m.fj.Ledger.__init__.__defaults__ = (m.LEDGER,)
        m.fj.PRIOR_PROJECT_USD = prior + ledger_total(v1 / "spending.jsonl")
        m.fj.OLD_LEDGER = v2 / "spending.jsonl"
        m.LABEL_FILES = [out / "final-labels.json"]
        m.sources = lambda: ((cid, p, rows) for cid, p, _, rows in sources_for(batch, "math-500")())
        return m
    return rj, fj, mbx


if __name__ == "__main__":
    batch, step = sys.argv[1], sys.argv[2]
    rj, fj, mbx = setup(batch)
    steps = {"v1-prepare": lambda: rj.prepare(), "v1-run": lambda: rj.run(32, 0), "v1-labels": lambda: rj.write_labels(),
             "v2-prepare": lambda: fj().prepare(), "v2-run": lambda: fj().run("unparsed", 32), "v2-labels": lambda: fj().labels(),
             "mb-prepare": lambda: mbx().prepare(), "mb-run": lambda: mbx().fj.run("multibox", 32), "mb-corrections": lambda: mbx().corrections()}
    if step == "all":
        for s in steps:
            if s.startswith("mb") and not runs(batch, "math-500"):
                continue
            rc = steps[s]()
            if s.endswith("-run") and rc:
                raise SystemExit(f"{s} stopped with {rc}")
    elif step in steps:
        rc = steps[step]()
        sys.exit(rc if isinstance(rc, int) else 0)
    else:
        raise SystemExit(__doc__)
