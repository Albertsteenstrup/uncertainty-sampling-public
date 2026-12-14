from dataclasses import dataclass
from typing import Any


DEFAULT_MAX_NEW_TOKENS = 3072

DEFAULT_ANSWER_BUDGET = 1024

TRUNCATION_POLICY = "thinking_or_total_length_v1"


def supports_thinking_budget(model_name: str) -> bool:
    return model_name.startswith(("qwen3", "deepseek-r1", "granite-4.2"))


@dataclass(frozen=True)
class GenerationResult:

    text: str
    finish_reason: str | None
    generated_token_count: int
    prompt_token_ids: list[int] | None = None
    output_token_ids: list[int] | None = None
    generation_greedy_logprobs: list[dict] | None = None
    thinking_budget_forced_positions: list[int] | None = None


@dataclass(frozen=True)
class EvaluationResult:

    predicted_answer: Any
    is_correct: bool
    answer_parse_status: str | None
    answer_extraction_protocol: str | None = None
    answer_extraction_evidence: dict | None = None
