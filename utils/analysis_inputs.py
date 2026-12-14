import hashlib
import json
import math
from numbers import Integral
from pathlib import Path


def reasoning_token_values(row, key):
    count = row.get("reasoning_token_count")
    segmentation = row.get("segmentations")
    token = segmentation.get("token") if isinstance(segmentation, dict) else None
    values = token.get(key) if isinstance(token, dict) else None
    if (isinstance(count, bool) or not isinstance(count, Integral) or count < 1
            or not isinstance(values, (list, tuple)) or len(values) != count + 1):
        raise RuntimeError(f"Missing or malformed token trace: {key}")
    values = list(values[:count])
    try:
        finite = all(not isinstance(v, bool) and math.isfinite(v) for v in values)
    except (TypeError, ValueError):
        finite = False
    if not finite:
        raise RuntimeError(f"Non-finite or nonnumeric token trace: {key}")
    return values


def join_final_labels(frame, source_path, plan_path, labels_path):
    import pandas as pd
    from utils.correctness_judge import PINNED_MODEL, PROTOCOL, digest

    source_path = Path(source_path).resolve()
    plan = json.loads(Path(plan_path).read_text())
    result = json.loads(Path(labels_path).read_text())
    if (plan.get("protocol") != PROTOCOL or result.get("protocol") != PROTOCOL
            or plan.get("pinned_model") != PINNED_MODEL
            or result.get("pinned_model") != PINNED_MODEL
            or plan.get("gpt5_comparison") is not False
            or result.get("gpt5_comparison") is not False
            or result.get("state") != "complete"
            or result.get("source_plan_sha256") != digest(plan)):
        raise ValueError("Final labels do not complete the approved immutable plan")

    sources = [s for s in plan["sources"] if Path(s["file"]).resolve() == source_path]
    if len(sources) != 1:
        raise ValueError("The source must occur exactly once in the judge plan")
    source = sources[0]
    for path, expected in ((source_path, source["sha256"]),
                           (Path(source["metadata_file"]), source["metadata_sha256"])):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("A source artifact changed after judgment")

    plans = {r["id"]: r for r in plan["rows"]}
    labels = {r["id"]: r for r in result["labels"]}
    if (len(plans) != len(plan["rows"]) or len(labels) != len(result["labels"])
            or set(plans) != set(labels)):
        raise ValueError("Final-label identities are duplicate or incomplete")
    selected = [r for r in plan["rows"] if Path(r["source_file"]).resolve() == source_path]
    by_ordinal = {r["ordinal"]: r for r in selected}
    if len(selected) != len(frame) or set(by_ordinal) != set(range(len(frame))):
        raise ValueError("Join requires the complete source in original row order")

    joined, eligibility, statuses, identities = [], [], [], []
    for ordinal, row in enumerate(frame.to_dict("records")):
        planned = by_ordinal[ordinal]
        row_hash = digest(row)
        identity = digest({"source": source["sha256"], "ordinal": ordinal, "row": row_hash})
        parsed = row.get("answer_parse_status") == "parsed" and row.get("predicted_answer") is not None
        if (planned["id"] != identity or planned["source_row_sha256"] != row_hash
                or planned["question"] != row["question"]
                or planned["reference_answer"] != str(row["reference_answer"])
                or planned["predicted_answer"] != (None if row.get("predicted_answer") is None
                                                   else str(row["predicted_answer"]))
                or planned["base_is_correct"] != bool(row["is_correct"])
                or planned["parsed"] != parsed or planned["truncated"] != bool(row["truncated"])):
            raise ValueError("A source row or judge input differs from its immutable identity")
        label = labels[identity]
        if (label["source_file"] != planned["source_file"] or label["ordinal"] != ordinal
                or label["source_row_sha256"] != row_hash):
            raise ValueError("A final label belongs to a different source row")
        status, correct = label["status"], label["is_correct"]
        if row["is_correct"]:
            valid = status == "exact" and correct is True
        elif not parsed:
            valid = status == "unparsed_excluded" and correct is None
        else:
            valid = status == "judged" and type(correct) is bool
        if not valid:
            raise ValueError("A final label violates the exact/parsed judgment protocol")
        joined.append(correct)
        eligibility.append(parsed and not bool(row["truncated"]))
        statuses.append(status)
        identities.append(identity)

    output = frame.copy()
    output["is_correct_provisional"] = output["is_correct"]
    output["is_correct"] = pd.array(joined, dtype="boolean")
    output["analysis_eligible"] = eligibility
    output["final_label_status"] = statuses
    output["final_label_id"] = identities
    output["source_ordinal"] = range(len(output))
    output.attrs["final_label_provenance"] = {
        "source_sha256": source["sha256"], "source_plan_sha256": digest(plan),
        "labels_sha256": hashlib.sha256(Path(labels_path).read_bytes()).hexdigest(),
        "pinned_model": PINNED_MODEL, "protocol": PROTOCOL,
    }
    return output
