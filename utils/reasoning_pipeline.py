import re
from typing import Any

from utils.prompts import build_prompt
from utils.reasoning_types import EvaluationResult, GenerationResult, TRUNCATION_POLICY
from utils.answer_extraction import extract_final_answer
from utils.text_parsing import (
    compare_boxed_math_answers,
    compare_math_answers,
)


def normalise_ground_truth(answer: Any, task_type: str) -> Any:
    if task_type == "math" and isinstance(answer, str) and "####" in answer:
        return answer.split("####")[-1].strip()
    return answer


def prepare_sample(idx: int, item: dict, dataset_config: dict) -> dict:
    task_type = dataset_config.get("task_type", "math")
    question = item[dataset_config["question_key"]]
    ground_truth = normalise_ground_truth(
        item[dataset_config["answer_key"]], task_type
    )

    return {
        "index": idx,
        "question": question,
        "ground_truth": ground_truth,
        "reference_answer": ground_truth,
        "prompt": build_prompt(question, task_type, reference_answer=ground_truth),
        "task_type": task_type,
        "extra": {
            key: item.get(key)
            for key in dataset_config.get("result_columns", [])
        },
    }


def evaluate_response(
    response_text: str,
    ground_truth: Any,
    task_type: str,
    model_name: str,
    *,
    truncated: bool = False,
) -> EvaluationResult:
    extracted = extract_final_answer(response_text, task_type, truncated=truncated)
    predicted, status = extracted.answer, extracted.status
    is_correct = predicted is not None and compare_boxed_math_answers(predicted, str(ground_truth))

    return EvaluationResult(
        predicted_answer=predicted,
        is_correct=bool(is_correct),
        answer_parse_status=status,
        answer_extraction_protocol=extracted.protocol,
        answer_extraction_evidence=extracted.evidence(),
    )


def generation_limit_fields(finish_reason, forced_positions):
    reasons = []
    if forced_positions:
        reasons.append("thinking_budget")
    if finish_reason == "length":
        reasons.append("total_length")
    fields = {
        "truncated": bool(reasons), "truncation_reasons": reasons,
        "truncation_policy": TRUNCATION_POLICY if forced_positions is not None else "total_length_legacy",
    }
    if forced_positions is not None:
        fields["thinking_budget_forced_positions"] = forced_positions
    return fields


def build_result_entry(
    sample: dict,
    generation: GenerationResult,
    evaluation: EvaluationResult,
    dataset_config: dict,
) -> dict:
    entry = {
        "index": sample["index"],
        "question": sample["question"],
        "ground_truth": sample["ground_truth"],
        "reference_answer": sample["reference_answer"],
        "prompt": sample["prompt"],
        "model_response": generation.text,
        "finish_reason": generation.finish_reason,
        "generated_token_count": generation.generated_token_count,
        **generation_limit_fields(generation.finish_reason, generation.thinking_budget_forced_positions),
        "predicted_answer": evaluation.predicted_answer,
        "is_correct": evaluation.is_correct,
        "answer_parse_status": evaluation.answer_parse_status,
    }
    entry.update(sample.get("extra") or {})
    if evaluation.answer_extraction_protocol is not None:
        entry["answer_extraction_protocol"] = evaluation.answer_extraction_protocol
        entry["answer_extraction_evidence"] = evaluation.answer_extraction_evidence
    for name in ("prompt_token_ids", "output_token_ids", "generation_greedy_logprobs",
                 "thinking_budget_forced_positions"):
        value = getattr(generation, name)
        if value is not None:
            entry[name] = value
    return entry


def build_generation_audit(results: list[dict]) -> dict:
    total = len(results)
    if total == 0:
        return {"total": 0}

    truncated = sum(1 for r in results if r.get("truncated"))
    parse_statuses: dict[str, int] = {}
    for r in results:
        status = r.get("answer_parse_status") or "unknown"
        parse_statuses[status] = parse_statuses.get(status, 0) + 1

    token_counts = [
        r.get("generated_token_count") or 0
        for r in results
        if r.get("generated_token_count") is not None
    ]
    completed = [r for r in results if not r.get("truncated")]
    completed_correct = sum(1 for r in completed if r.get("is_correct"))

    return {
        "total": total,
        "truncated": truncated,
        "truncation_rate": truncated / total,
        "truncation_reasons": {
            "thinking_budget": sum("thinking_budget" in r.get("truncation_reasons", []) for r in results),
            "total_length": sum(r.get("finish_reason") == "length" for r in results),
            "thinking_budget_evidence_rows": sum(r.get("truncation_policy") == TRUNCATION_POLICY for r in results),
        },
        "finish_reasons": {
            reason: sum(1 for r in results if r.get("finish_reason") == reason)
            for reason in {r.get("finish_reason") for r in results}
        },
        "answer_parse_status": parse_statuses,
        "parse_rate": parse_statuses.get("parsed", 0) / total,
        "generated_tokens": {
            "mean": sum(token_counts) / len(token_counts) if token_counts else 0,
            "max": max(token_counts) if token_counts else 0,
            "min": min(token_counts) if token_counts else 0,
        },
        "completed": len(completed),
        "completed_correct": completed_correct,
        "completed_accuracy": (
            completed_correct / len(completed) if completed else 0.0
        ),
    }


def build_dataset_metrics(results: list[dict], task_type: str) -> dict | None:
    if not results:
        return None
    by_status: dict[str, dict[str, int]] = {}
    for r in results:
        status = r.get("answer_parse_status") or "unknown"
        bucket = by_status.setdefault(status, {"n": 0, "correct": 0})
        bucket["n"] += 1
        bucket["correct"] += int(bool(r.get("is_correct")))
    return {"task_type": task_type, "by_parse_status": by_status}
