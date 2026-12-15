#!/usr/bin/env python3
"""LM judge, step 2: parsed answers that differ from the reference answer.

Usage: python logs/production-judge-20261112/run_judge.py prepare
       python logs/production-judge-20261112/run_judge.py run [--workers 32] [--limit N]
       python logs/production-judge-20261112/run_judge.py labels
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from utils.correctness_judge import (MODEL, PINNED_MODEL, PROTOCOL, digest, model_limits,  # noqa: E402
                                     money, request_for)

PLAN = HERE / "plan.json"
LEDGER = HERE / "spending.jsonl"
LABELS = HERE / "final-labels.json"
EVENTS = HERE / "events.log"
CAP_USD = Decimal("5.00")
PRIOR_PROJECT_USD = Decimal("0.2037048")
CREDIT_STOP_USD = Decimal("0.25")
COMPLETE = REPO / "data/production-20261110"
PARTIAL = REPO / "data/production-20261110-partial"
ALREADY_LABELLED = {
    f"qwen2.5-0.5b_{d}_{s}" for d in ("gsm8k", "math-500")
    for s in ("greedy", "topp0.95-t0.6", "topp0.95-t1.0", "nocut-t0.6", "minp0.1-t1.5")}


def now():
    return datetime.now(timezone.utc).isoformat()


def log(msg):
    line = f"{now()} {msg}"
    print(line, flush=True)
    with EVENTS.open("a") as f:
        f.write(line + "\n")


def openrouter_key():
    for line in (REPO / ".env").read_text().splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[7:]
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("OPENROUTER_API_KEY missing in .env")


def http_json(url, key=None, body=None, timeout=120):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body, allow_nan=False).encode(),
                                 headers=headers, method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def credits_left(key):
    d = http_json("https://openrouter.ai/api/v1/credits", key, timeout=30)["data"]
    return Decimal(str(d["total_credits"])) - Decimal(str(d["total_usage"]))


def stable_row_digest(cid, r):
    return digest({"condition": cid, "index": int(r["index"]), "question": r.get("question"),
                   "reference_answer": str(r.get("reference_answer")),
                   "predicted_answer": None if r.get("predicted_answer") is None else str(r["predicted_answer"]),
                   "answer_parse_status": r.get("answer_parse_status"), "is_correct": bool(r.get("is_correct")),
                   "truncated": bool(r.get("truncated")),
                   "model_response_sha256": hashlib.sha256(str(r.get("model_response")).encode()).hexdigest()})


def condition_sources():
    import pandas as pd
    out = []
    for d in sorted(COMPLETE.iterdir()):
        cid = d.name
        if cid.startswith("deepseek") or cid in ALREADY_LABELLED:
            continue
        p = d / f"{cid}_epistemic.pkl.gz"
        df = pd.read_pickle(p)
        rows = [r for r in df.to_dict("records")
                if isinstance(r.get("segmentations"), dict)
                and len(((r["segmentations"].get("token") or {}).get("segment_epistemics")) or []) > 0]
        out.append((cid, p, "epistemic-selected rows of the finished compact backup", rows))
    for d in sorted(PARTIAL.iterdir()):
        cid = d.name
        if not d.is_dir() or cid.startswith("deepseek") or (COMPLETE / cid).exists():
            continue
        p = d / "run/forward.pkl.gz"
        rows = pd.read_pickle(p).to_dict("records")
        out.append((cid, p, "all rows of forward.pkl (generation final; epistemic still running)", rows))
    return out


def prepare():
    if PLAN.exists():
        raise SystemExit("plan.json exists; refusing to overwrite")
    sources, rows = [], []
    for cid, path, scope, data in condition_sources():
        sources.append({"condition": cid, "file": str(path.relative_to(REPO)), "scope": scope, "rows": len(data),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        for r in sorted(data, key=lambda r: int(r["index"])):
            parsed = r.get("answer_parse_status") == "parsed" and r.get("predicted_answer") is not None
            truncated = bool(r.get("truncated"))
            if truncated:
                status = "truncated_excluded"
            elif parsed and bool(r.get("is_correct")):
                status = "exact"
            elif not parsed:
                status = "unparsed_excluded"
            else:
                status = "needs_judge"
            srd = stable_row_digest(cid, r)
            rows.append({"id": digest({"condition": cid, "question_id": int(r["index"]), "row": srd}),
                         "source_key": cid, "question_id": int(r["index"]), "source_row_sha256": srd,
                         "status": status, "question": r["question"],
                         "reference_answer": str(r["reference_answer"]),
                         "predicted_answer": None if r.get("predicted_answer") is None else str(r["predicted_answer"])})
    plan = {"protocol": "production_final_labels_v1", "judge_protocol": PROTOCOL, "judge_model": MODEL,
            "pinned_model": PINNED_MODEL, "created_at": now(), "sources": sources, "rows": rows,
            "excluded_now": "DeepSeek and the 10 already-labelled original Qwen2.5 conditions"}
    PLAN.write_text(json.dumps(plan, indent=1) + "\n")
    from collections import Counter
    c = Counter(r["status"] for r in rows)
    uniq = len({digest([r["question"], r["reference_answer"], r["predicted_answer"]]) for r in rows if r["status"] == "needs_judge"})
    log(f"prepared {len(sources)} conditions, {len(rows)} rows: {dict(c)}; unique judge requests {uniq}")


class Ledger:
    def __init__(self):
        self.lock = threading.Lock()
        self.records = {}
        if LEDGER.exists():
            for line in LEDGER.read_text().splitlines():
                e = json.loads(line)
                rec = self.records.setdefault(e["request_id"], {})
                rec.update(e)

    def append(self, event):
        with self.lock:
            event = {"at": now(), **event}
            with LEDGER.open("a") as f:
                f.write(json.dumps(event, default=str) + "\n")
            self.records.setdefault(event["request_id"], {}).update(event)

    def charged_and_reserved(self):
        total = Decimal(0)
        for r in self.records.values():
            if r.get("state") == "complete" or r.get("cost_usd") is not None:
                total += money(r.get("cost_usd", "0"))
            elif r.get("state") in ("reserved", "uncertain"):
                total += money(r["reserved_usd"])
        return total


def run(workers, limit):
    plan = json.loads(PLAN.read_text())
    key = openrouter_key()
    catalog = http_json("https://openrouter.ai/api/v1/models", timeout=30)
    limits = model_limits(catalog)
    pricing = limits["max_price"]
    p_price = Decimal(str(pricing["prompt"])) / Decimal(1000000)
    c_price = Decimal(str(pricing["completion"])) / Decimal(1000000)
    r_price = Decimal(str(pricing["request"]))
    max_out = Decimal(limits["model"]["top_provider"]["max_completion_tokens"])
    ledger = Ledger()

    todo = {}
    for row in plan["rows"]:
        if row["status"] != "needs_judge":
            continue
        payload = request_for({"question": row["question"], "reference_answer": row["reference_answer"],
                               "predicted_answer": row["predicted_answer"]}, limits)
        rid = digest({"protocol": PROTOCOL, "model": payload["model"], "messages": payload["messages"],
                      "response_format": payload["response_format"]})
        todo.setdefault(rid, payload)
    pending = [rid for rid in todo if ledger.records.get(rid, {}).get("state") not in
               ("complete", "invalid", "failed", "uncertain")]
    if limit:
        pending = pending[:limit]
    budget_lock = threading.Lock()
    stop = threading.Event()
    state = {"credits": credits_left(key), "credits_at": time.time(), "inflight": Decimal(0)}
    log(f"start: {len(todo)} unique requests, {len(pending)} pending, workers {workers}, "
        f"project charged+reserved {PRIOR_PROJECT_USD + ledger.charged_and_reserved()}, credits left {state['credits']}")
    if state["credits"] < CREDIT_STOP_USD:
        log("CREDITS_LOW before start; nothing sent")
        return 3

    def reservation(payload):
        nbytes = len(json.dumps(payload["messages"], ensure_ascii=False).encode())
        return Decimal(nbytes + 256) * p_price + max_out * c_price + r_price

    def acquire(res, rid, payload):
        while not stop.is_set():
            with budget_lock:
                if time.time() - state["credits_at"] > 60:
                    try:
                        state["credits"] = credits_left(key)
                        state["credits_at"] = time.time()
                    except Exception as e:
                        log(f"credit check failed: {type(e).__name__}")
                    if state["credits"] < CREDIT_STOP_USD:
                        log(f"CREDITS_LOW: {state['credits']} USD left on the OpenRouter account; stopping new requests")
                        stop.set()
                        return False
                project_used = PRIOR_PROJECT_USD + ledger.charged_and_reserved()
                headroom = min(CAP_USD - project_used, state["credits"] - CREDIT_STOP_USD)
                if res <= headroom:
                    ledger.append({"request_id": rid, "state": "reserved", "reserved_usd": str(res),
                                   "payload_sha256": digest(payload), "model": PINNED_MODEL})
                    return True
            time.sleep(0.5)
        return False

    def one(rid):
        payload = todo[rid]
        res = reservation(payload)
        if not acquire(res, rid, payload):
            return "stopped"
        for attempt in range(8):
            try:
                resp = http_json("https://openrouter.ai/api/v1/chat/completions", key, payload, timeout=120)
                break
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    time.sleep(min(60, 2 ** attempt + random.random()))
                    continue
                if e.code == 402:
                    ledger.append({"request_id": rid, "state": "failed", "http": 402, "cost_usd": "0"})
                    log("CREDITS_EXHAUSTED: OpenRouter returned 402; stopping new requests")
                    stop.set()
                    return "402"
                state_name = "failed" if 400 <= e.code < 500 else "uncertain"
                ledger.append({"request_id": rid, "state": state_name, "http": e.code,
                               **({"cost_usd": "0"} if state_name == "failed" else {})})
                return state_name
            except Exception as e:
                ledger.append({"request_id": rid, "state": "uncertain", "error": type(e).__name__})
                return "uncertain"
        else:
            ledger.append({"request_id": rid, "state": "failed", "http": 429, "cost_usd": "0"})
            return "failed"
        try:
            cost = money(resp["usage"]["cost"])
        except Exception:
            ledger.append({"request_id": rid, "state": "uncertain", "response": resp, "error": "no cost receipt"})
            return "uncertain"
        try:
            choice = resp["choices"][0]
            if resp.get("model") not in (MODEL, PINNED_MODEL) or choice["finish_reason"] != "stop":
                raise ValueError("wrong model or incomplete response")
            value = json.loads(choice["message"]["content"])
            if set(value) != {"equivalent"} or type(value["equivalent"]) is not bool:
                raise ValueError("verdict is not a strict boolean")
        except Exception as e:
            ledger.append({"request_id": rid, "state": "invalid", "cost_usd": str(cost), "response": resp,
                           "error": str(e)[:200]})
            return "invalid"
        flag = {"cost_exceeds_reservation": True} if cost > res else {}
        ledger.append({"request_id": rid, "state": "complete", "cost_usd": str(cost),
                       "equivalent": value["equivalent"], "response_model": resp.get("model"), **flag})
        return "complete"

    from collections import Counter
    outcomes = Counter()
    t0 = time.time()
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(one, rid) for rid in pending]
        for i, f in enumerate(cf.as_completed(futs), 1):
            outcomes[f.result()] += 1
            if i % 250 == 0 or i == len(futs):
                log(f"progress {i}/{len(futs)} {dict(outcomes)} project used "
                    f"{PRIOR_PROJECT_USD + ledger.charged_and_reserved():.6f} USD, {time.time() - t0:.0f}s")
    write_labels()
    if stop.is_set():
        log("STOPPED_FOR_CREDITS")
        return 2
    log(f"done {dict(outcomes)}")
    return 0


def write_labels():
    plan = json.loads(PLAN.read_text())
    ledger = Ledger()
    limits = {"max_price": {"prompt": 0, "completion": 0, "request": 0}}
    labels = []
    from collections import Counter
    c = Counter()
    for row in plan["rows"]:
        lab = {k: row[k] for k in ("id", "source_key", "question_id", "source_row_sha256")}
        if row["status"] == "exact":
            lab.update(status="exact", is_correct=True)
        elif row["status"] in ("truncated_excluded", "unparsed_excluded"):
            lab.update(status=row["status"], is_correct=None)
        else:
            payload = request_for({"question": row["question"], "reference_answer": row["reference_answer"],
                                   "predicted_answer": row["predicted_answer"]}, limits)
            rid = digest({"protocol": PROTOCOL, "model": payload["model"], "messages": payload["messages"],
                          "response_format": payload["response_format"]})
            rec = ledger.records.get(rid, {})
            if rec.get("state") == "complete":
                lab.update(status="judged", is_correct=rec["equivalent"], request_id=rid)
            elif rec.get("state") in ("failed", "invalid", "uncertain"):
                lab.update(status="judge_failed_excluded", is_correct=None, request_id=rid)
            else:
                lab.update(status="pending", is_correct=None)
        c[lab["status"]] += 1
        labels.append(lab)
    out = {"protocol": "production_final_labels_v1", "judge_protocol": PROTOCOL, "pinned_model": PINNED_MODEL,
           "source_plan_sha256": hashlib.sha256(PLAN.read_bytes()).hexdigest(),
           "state": "complete" if c["pending"] == 0 else "partial", "written_at": now(),
           "counts": dict(c), "labels": labels}
    LABELS.write_text(json.dumps(out, indent=1) + "\n")
    log(f"labels written: {dict(c)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "run", "labels"])
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare()
    elif a.cmd == "run":
        sys.exit(run(a.workers, a.limit))
    else:
        write_labels()
