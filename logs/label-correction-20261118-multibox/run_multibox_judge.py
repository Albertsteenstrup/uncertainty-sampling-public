#!/usr/bin/env python3
"""LM judge, step 4: MATH-500 responses with several different boxed answers.

A label changes only from wrong to correct.

Usage: python logs/label-correction-20261118-multibox/run_multibox_judge.py prepare | run | corrections
"""
from collections import Counter
from decimal import Decimal
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from utils.text_parsing import _post_thinking_region  # noqa: E402

COMPLETE, PARTIAL = REPO / "data/production-20261110", REPO / "data/production-20261110-partial"
MODELS = ("llama-3.2-1b", "qwen2.5-0.5b", "qwen3-0.6b", "deepseek-r1-distill-qwen-1.5b")
LABEL_FILES = [REPO / "logs/production-judge-20261113-full-response/final-labels.json",
               REPO / "logs/production-judge-20261113-deepseek/final-labels.json"]
PLAN, LEDGER, EVENTS, OUT = HERE / "plan.json", HERE / "spending.jsonl", HERE / "events.log", HERE / "corrections.json"

spec = importlib.util.spec_from_file_location("fj_multibox", REPO / "logs/production-judge-20261113-full-response/run_full_response_judge.py")
fj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fj)
fj.PLAN, fj.LEDGER, fj.EVENTS = PLAN, LEDGER, EVENTS
fj.Ledger.__init__.__defaults__ = (LEDGER,)


def ledger_total(path):
    recs = {}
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


fj.PRIOR_PROJECT_USD = Decimal("0.2037048") + sum(ledger_total(REPO / p) for p in (
    "logs/production-judge-20261113-full-response/spending.jsonl",
    "logs/production-judge-20261113-deepseek/v1/spending.jsonl",
    "logs/production-judge-20261113-deepseek/v2/spending.jsonl"))


def boxes(text):
    out, i, needle = [], 0, "\\boxed{"
    while (j := text.find(needle, i)) >= 0:
        k, depth = j + len(needle), 1
        while k < len(text) and depth:
            depth += (text[k] == "{") - (text[k] == "}")
            k += 1
        if depth == 0:
            out.append(text[j + len(needle):k - 1].strip())
        i = k
    return list(dict.fromkeys(out))


def sources():
    import pandas as pd
    for base, pat in ((COMPLETE, "{c}/{c}_epistemic.pkl.gz"), (PARTIAL, "{c}/run/forward.pkl.gz")):
        for d in sorted(base.iterdir()):
            c = d.name
            if not d.is_dir() or "_math-500_" not in c or c.split("_")[0] not in MODELS:
                continue
            if base == PARTIAL and (COMPLETE / c).exists():
                continue
            p = base / pat.format(c=c)
            if p.exists():
                yield c, p, [r for r in pd.read_pickle(p).to_dict("records") if 0 <= int(r["index"]) < 500]


def prepare():
    if PLAN.exists():
        raise SystemExit("plan.json exists; refusing to overwrite")
    labels = {}
    for f in LABEL_FILES:
        for lab in json.loads(f.read_text())["labels"]:
            labels[(lab["source_key"], int(lab["question_id"]))] = lab
    rows, srcs = [], []
    for c, p, data in sources():
        srcs.append({"condition": c, "file": str(p.relative_to(REPO)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
        for r in data:
            lab = labels.get((c, int(r["index"])))
            if lab is None or lab["status"] != "judged" or lab["is_correct"]:
                continue
            if fj.rj.stable_row_digest(c, r) != lab["source_row_sha256"]:
                raise SystemExit(f"{c} q{r['index']}: row differs from the labelled row")
            region, err = _post_thinking_region(str(r.get("model_response") or ""))
            if err or not region or len(b := boxes(region)) < 2:
                continue
            rows.append({"id": lab["id"], "source_key": c, "question_id": int(r["index"]),
                         "source_row_sha256": lab["source_row_sha256"], "old_status": lab["status"],
                         "old_is_correct": lab["is_correct"], "question": r["question"],
                         "reference_answer": str(r["reference_answer"]), "boxed_answers": b,
                         "set": "multibox", "action": "judge", "response_final_text": region})
    plan = {"protocol": fj.PROTOCOL, "purpose": "multibox_label_correction_v1", "pinned_model": fj.PINNED_MODEL,
            "created_at": fj.now(), "label_files": {str(f.relative_to(REPO)): hashlib.sha256(f.read_bytes()).hexdigest()
                                                    for f in LABEL_FILES},
            "instructions": fj.INSTRUCTIONS, "response_format": fj.FORMAT, "sources": srcs, "rows": rows}
    PLAN.write_text(json.dumps(plan, indent=1, ensure_ascii=False) + "\n")
    fj.log(f"prepared {len(rows)} rows: {dict(Counter(r['source_key'].split('_')[0] for r in rows))}")


def corrections():
    plan = json.loads(PLAN.read_text())
    for f, sha in plan["label_files"].items():
        if hashlib.sha256((REPO / f).read_bytes()).hexdigest() != sha:
            raise SystemExit(f"{f} changed since the plan was prepared")
    ledger = fj.Ledger()
    limits = {"max_price": {"prompt": 0, "completion": 0, "request": 0}}
    out, c = [], Counter()
    for row in plan["rows"]:
        rec = fj.verdict(row, ledger, limits)
        if rec is None:
            raise SystemExit("run is not finished")
        ok = rec.get("state") == "complete"
        flip = ok and rec["final_answer_stated"] and rec["equivalent"]
        c[("flipped_to_correct" if flip else "kept_wrong")] += 1
        out.append({"id": row["id"], "source_key": row["source_key"], "question_id": row["question_id"],
                    "reference_answer": row["reference_answer"], "boxed_answers": row["boxed_answers"],
                    "judge_state": rec.get("state"), "final_answer_stated": rec.get("final_answer_stated"),
                    "stated_answer": rec.get("stated_answer"), "equivalent": rec.get("equivalent"),
                    "old_status": row["old_status"], "old_is_correct": row["old_is_correct"],
                    "new_status": "judged_final_text_multibox" if flip else row["old_status"],
                    "new_is_correct": True if flip else row["old_is_correct"]})
    OUT.write_text(json.dumps({"protocol": "multibox_label_correction_v1", "judge_protocol": fj.PROTOCOL,
                               "pinned_model": fj.PINNED_MODEL, "rule": "wrong -> correct only when the judge finds "
                               "one stated final answer equivalent to the reference; otherwise the v2 label stays",
                               "label_files": plan["label_files"],
                               "plan_sha256": hashlib.sha256(PLAN.read_bytes()).hexdigest(), "written_at": fj.now(),
                               "counts": dict(c), "rows": out}, indent=1, ensure_ascii=False) + "\n")
    fj.log(f"corrections written: {dict(c)}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "prepare":
        prepare()
    elif cmd == "run":
        sys.exit(fj.run("multibox", 32))
    elif cmd == "corrections":
        corrections()
    else:
        raise SystemExit(__doc__)
