import json
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Mapping

import numpy as np

from utils.config import (
    SegmentBoundary,
    SegmentResult,
    SegmentSpan,
    SegmentStrategy,
    SplitResult,
    get_model_family,
)


def get_token_offsets(text: str, tokenizer) -> tuple[list[int], list[tuple[int, int]]]:
    encoding = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    token_ids = encoding.input_ids[0].tolist()
    offset_mapping = encoding.offset_mapping[0].tolist()
    return token_ids, offset_mapping


def char_position_to_token_index(
    char_pos: int, offset_mapping: list[tuple[int, int]], mode: str = "at_or_after"
) -> int:
    if not offset_mapping:
        return 0

    for i, (start, end) in enumerate(offset_mapping):
        if mode == "containing":
            if start <= char_pos < end:
                return i
        else:
            if start >= char_pos:
                return i
            if start <= char_pos < end:
                return i

    return len(offset_mapping)


def char_positions_to_token_indices(
    char_positions: list[int],
    offset_mapping: list[tuple[int, int]],
    mode: str = "at_or_after",
) -> list[int]:
    return [
        char_position_to_token_index(pos, offset_mapping, mode)
        for pos in char_positions
    ]


_NUMERIC_PATTERN = re.compile(r"[+-]?\d+(?:\.\d+)?")


def _strip_numeric_wrappers(text: str) -> str:
    value = text.strip()

    while value:
        previous = value

        for opening, closing in ((r"\(", r"\)"), (r"\[", r"\]"), ("$", "$")):
            if value.startswith(opening) and value.endswith(closing):
                value = value[len(opening) : -len(closing)].strip()

        if value.startswith(r"\boxed{"):
            boxed = _extract_boxed(value)
            if boxed is not None and value == rf"\boxed{{{boxed}}}":
                value = boxed.strip()

        if value == previous:
            break

    return value


def normalize_numeric(text: str) -> str | None:
    if not isinstance(text, str) or not text.strip():
        return None

    value = _strip_numeric_wrappers(text)
    return value if _NUMERIC_PATTERN.fullmatch(value) else None


def compare_numeric(predicted: str, expected: str) -> bool:
    predicted_value = normalize_numeric(predicted)
    expected_value = normalize_numeric(expected)
    if predicted_value is None or expected_value is None:
        return False

    try:
        return Decimal(predicted_value) == Decimal(expected_value)
    except InvalidOperation:
        return False


def _post_thinking_region(text: str) -> tuple[str | None, str | None]:
    last_think_start = text.rfind("<think>")
    if last_think_start != -1:
        matching_end = text.find(
            "</think>", last_think_start + len("<think>")
        )
        if matching_end == -1:
            return None, "missing_reasoning_end"
        return text[matching_end + len("</think>") :], None

    first_think_end = text.find("</think>")
    if first_think_end != -1:
        return text[first_think_end + len("</think>") :], None
    return text, None


def _extract_boxed(text: str) -> str | None:
    matches = []
    idx = 0
    needle = r"\boxed{"
    while True:
        start = text.find(needle, idx)
        if start == -1:
            break
        i = start + len(needle)
        depth = 1
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            matches.append(text[start + len(needle) : i - 1])
        idx = i
    return matches[-1] if matches else None


def extract_final_boxed_answer(text: str) -> tuple[str | None, str]:
    answer, status, _ = extract_final_boxed_answer_with_span(text)
    return answer, status


def extract_final_boxed_answer_with_span(text: str):
    if not isinstance(text, str) or not text.strip():
        return None, "empty_response", None

    final_region, thinking_error = _post_thinking_region(text)
    if thinking_error is not None:
        return None, thinking_error, None
    assert final_region is not None

    needle = r"\boxed{"
    idx = 0
    last_complete = None
    last_span = None
    offset = len(text) - len(final_region)
    while True:
        start = final_region.find(needle, idx)
        if start == -1:
            break

        i = start + len(needle)
        depth = 1
        while i < len(final_region) and depth > 0:
            if final_region[i] == "{":
                depth += 1
            elif final_region[i] == "}":
                depth -= 1
            i += 1

        if depth != 0:
            return None, "incomplete_box", None

        last_complete = final_region[start + len(needle) : i - 1].strip()
        if not last_complete:
            return None, "missing_box", None
        content_start = start + len(needle)
        leading = len(final_region[content_start:i - 1]) - len(final_region[content_start:i - 1].lstrip())
        absolute = offset + content_start + leading
        last_span = (absolute, absolute + len(last_complete))
        idx = i

    if last_complete is None:
        return None, "missing_box", None
    return last_complete, "parsed", last_span


def _normalize_math(answer: str) -> str:
    s = answer.strip()
    s = re.sub(r"\\text\{(.+?)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{(.+?)\}", r"\1", s)
    s = s.replace("$", "").strip()
    s = s.rstrip(".,?!;:")
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    return s


def extract_math_answer(text: str) -> str | None:
    boxed = _extract_boxed(text)
    if boxed is not None:
        return boxed.strip()

    match = re.search(
        r"(?:(?:the\s+)?(?:final\s+)?answer)\s*(?:is\s*:?|:)\s*(.+?)(?:\.|\n|$)",
        text,
        re.IGNORECASE,
    )
    if match:
        return match.group(1).strip().strip("$")

    return None


def compare_math_answers(predicted: str, expected: str) -> bool:
    if predicted is None or expected is None:
        return False
    return _normalize_math(predicted) == _normalize_math(expected)


def compare_boxed_math_answers(predicted: str, expected: str) -> bool:
    if predicted is None or expected is None:
        return False

    predicted_numeric = normalize_numeric(str(predicted))
    expected_numeric = normalize_numeric(str(expected))
    if predicted_numeric is not None and expected_numeric is not None:
        return compare_numeric(predicted_numeric, expected_numeric)

    return compare_math_answers(str(predicted), str(expected))


def _split_last_paragraph(response: str) -> tuple[str, str, bool, int]:
    matches = list(re.finditer(r"\n\s*\n", response))

    if matches:
        last_break = matches[-1]
        split_pos = last_break.end()
        reasoning = response[:split_pos]
        final_answer = response[split_pos:]
        return reasoning, final_answer, True, split_pos

    last_newline = response.rfind("\n")
    if last_newline > 0:
        split_pos = last_newline + 1
        reasoning = response[:split_pos]
        final_answer = response[split_pos:]
        return reasoning, final_answer, True, split_pos

    return response, "", False, len(response)


def split_qwen25(response: str) -> SplitResult:
    reasoning, final_answer, success, split_pos = _split_last_paragraph(response)

    assert reasoning + final_answer == response, "Split must preserve original text"

    if success:
        return SplitResult(
            reasoning_trace=reasoning,
            final_answer=final_answer,
            model_family="qwen2.5",
            success=True,
            metadata={"split_pos": split_pos},
        )
    else:
        return SplitResult(
            reasoning_trace=response,
            final_answer="",
            model_family="qwen2.5",
            success=False,
            metadata={"error": "No paragraph breaks found"},
        )


def split_qwen3(response: str) -> SplitResult:
    think_end_match = re.search(r"</think>", response)

    if not think_end_match:
        result = split_qwen25(response)
        return SplitResult(
            reasoning_trace=result.reasoning_trace,
            final_answer=result.final_answer,
            model_family="qwen3",
            success=result.success,
            metadata={
                **(result.metadata or {}),
                "think_tag_missing": True,
                "fallback": "last_paragraph",
            },
        )

    think_end_pos = think_end_match.end()
    after_think = response[think_end_pos:]

    if not after_think.strip():
        return SplitResult(
            reasoning_trace=response,
            final_answer="",
            model_family="qwen3",
            success=False,
            metadata={"error": "Nothing after </think> tag"},
        )

    answer_patterns = [
        r"\*\*\s*Final\s+Answer\s*\*\*[:\s]",
        r"#{1,3}\s*Final\s+Answer[:\s]",
        r"Final\s+Answer[:\s]",
        r"\*\*\s*Answer\s*\*\*\s*:",
        r"Answer\s*:",
        r"(?:Thus|So|Therefore|Hence),?\s+the\s+answer\s+is",
    ]

    last_match = None
    matched_pattern = None

    for pattern in answer_patterns:
        for match in re.finditer(pattern, after_think, re.IGNORECASE):
            if last_match is None or match.start() > last_match.start():
                last_match = match
                matched_pattern = pattern

    if last_match:
        split_pos = think_end_pos + last_match.end()
        reasoning = response[:split_pos]
        final_answer = response[split_pos:]
        answer_pattern = _detect_answer_pattern(
            response[think_end_pos + last_match.start() :]
        )

        assert reasoning + final_answer == response, "Split must preserve original text"

        return SplitResult(
            reasoning_trace=reasoning,
            final_answer=final_answer,
            model_family="qwen3",
            success=True,
            metadata={"answer_pattern": answer_pattern, "split_pos": split_pos},
        )
    else:
        result = _split_last_paragraph(response)
        return SplitResult(
            reasoning_trace=result[0],
            final_answer=result[1],
            model_family="qwen3",
            success=result[2],
            metadata={
                "fallback": "last_paragraph",
                "no_answer_declaration": True,
                "split_pos": result[3],
            },
        )


def _detect_answer_pattern(text: str) -> str:
    if re.search(r"\*\*\s*Final\s+Answer", text, re.IGNORECASE):
        return "final_answer_bold"
    if re.search(r"#{1,3}\s*Final\s+Answer", text, re.IGNORECASE):
        return "final_answer_header"
    if re.search(r"Final\s+Answer", text, re.IGNORECASE):
        return "final_answer"

    if re.search(r"\*\*\s*Answer\s*\*\*\s*:", text, re.IGNORECASE):
        return "answer_bold"
    if re.search(r"Answer\s*:", text, re.IGNORECASE):
        return "answer"

    if re.search(
        r"(?:Thus|So|Therefore|Hence),?\s+the\s+answer\s+is", text, re.IGNORECASE
    ):
        return "answer_is"

    if re.search(r"\\boxed\{[^}]+\}", text):
        return "boxed_only"

    return "other"


def split_deepseek(response: str) -> SplitResult:
    result = split_qwen3(response)
    return SplitResult(
        reasoning_trace=result.reasoning_trace,
        final_answer=result.final_answer,
        model_family="deepseek",
        success=result.success,
        metadata=result.metadata,
    )


def split_llama(response: str) -> SplitResult:
    reasoning, final_answer, success, split_pos = _split_last_paragraph(response)

    assert reasoning + final_answer == response, "Split must preserve original text"

    if success:
        return SplitResult(
            reasoning_trace=reasoning,
            final_answer=final_answer,
            model_family="llama",
            success=True,
            metadata={"split_pos": split_pos},
        )
    else:
        return SplitResult(
            reasoning_trace=response,
            final_answer="",
            model_family="llama",
            success=False,
            metadata={"error": "No paragraph breaks found"},
        )


def split_phi4(response: str) -> SplitResult:
    reasoning, final_answer, success, split_pos = _split_last_paragraph(response)

    assert reasoning + final_answer == response, "Split must preserve original text"

    if success:
        return SplitResult(
            reasoning_trace=reasoning,
            final_answer=final_answer,
            model_family="phi4",
            success=True,
            metadata={"split_pos": split_pos},
        )
    else:
        return SplitResult(
            reasoning_trace=response,
            final_answer="",
            model_family="phi4",
            success=False,
            metadata={"error": "No paragraph breaks found"},
        )


def split_unknown(response: str) -> SplitResult:
    success, reasoning, answer, split_pos = _extract_answer_section(response)
    return SplitResult(
        reasoning_trace=reasoning,
        final_answer=answer,
        model_family="unknown",
        success=success,
        metadata=(
            {
                "warning": "Unknown model family, using fallback heuristics",
                "split_pos": split_pos,
            }
            if success
            else {"warning": "Unknown model family, using fallback heuristics"}
        ),
    )


def _extract_answer_section(response: str) -> tuple[bool, str, str, int]:
    patterns = [
        r"####\s*-?[\d,]+",
        r"(?:the\s+)?(?:final\s+)?answer\s+is[:\s]*-?[\d,]+",
        r"final\s+answer[:\s]*",
        r"\\boxed\{[^}]+\}",
        r"answer[:\s]*-?[\d,]+",
        r"(?:therefore|thus|so|hence)[,\s]+(?:the\s+)?(?:answer\s+is\s+)?-?[\d,]+",
    ]

    last_match = None
    for pattern in patterns:
        for match in re.finditer(pattern, response, re.IGNORECASE):
            if last_match is None or match.start() > last_match.start():
                last_match = match

    if last_match:
        split_pos = last_match.start()
        reasoning = response[:split_pos]
        answer = response[split_pos:]
        return True, reasoning, answer, split_pos

    return False, response, "", len(response)


MODEL_SPLIT_FUNCTIONS: dict[str, Callable[[str], SplitResult]] = {
    "qwen2.5": split_qwen25,
    "qwen3": split_qwen3,
    "deepseek": split_deepseek,
    "llama": split_llama,
    "phi4": split_phi4,
    "unknown": split_unknown,
}


def split_response(response: str, model_name: str) -> SplitResult:
    model_family = get_model_family(model_name)
    split_func = MODEL_SPLIT_FUNCTIONS.get(model_family, split_unknown)
    return split_func(response)


def get_split_function(model_name: str) -> Callable[[str], SplitResult]:
    model_family = get_model_family(model_name)
    return MODEL_SPLIT_FUNCTIONS.get(model_family, split_unknown)


def segment_token(num_tokens: int, **kwargs) -> SegmentResult:
    indices = list(range(num_tokens + 1))
    labels = [f"token_{i}" for i in indices]

    return SegmentResult(
        indices=indices,
        labels=labels,
        strategy="token",
        num_segments=len(indices),
    )


def segment_percentage(num_tokens: int, steps: int = 11, **kwargs) -> SegmentResult:
    if num_tokens == 0:
        return SegmentResult(
            indices=[0], labels=["0%"], strategy="percentage", num_segments=1
        )

    percentages = [i / (steps - 1) for i in range(steps)]
    indices = [int(p * num_tokens) for p in percentages]
    seen = set()
    unique_indices = []
    unique_labels = []
    for i, p in zip(indices, percentages):
        if i not in seen:
            seen.add(i)
            unique_indices.append(i)
            unique_labels.append(f"{int(p * 100)}%")

    return SegmentResult(
        indices=unique_indices,
        labels=unique_labels,
        strategy="percentage",
        num_segments=len(unique_indices),
    )


def segment_sentence(
    num_tokens: int, reasoning_text: str = "", tokenizer=None, token_ids=None, **kwargs
) -> SegmentResult:
    if not reasoning_text or num_tokens == 0 or tokenizer is None:
        return SegmentResult(
            indices=[0],
            labels=["start"],
            strategy="sentence",
            num_segments=1,
        )

    if token_ids is None:
        token_ids = tokenizer(
            reasoning_text, return_tensors="pt", add_special_tokens=False
        ).input_ids[0].tolist()

    indices = [0]
    labels = ["start"]

    for i, tid in enumerate(token_ids):
        token_text = tokenizer.decode([tid], skip_special_tokens=False)

        is_boundary = (
            token_text.rstrip().endswith((".", "!", "?")) or "\n" in token_text
        )

        if is_boundary:
            boundary_idx = i + 1
            if boundary_idx <= num_tokens and boundary_idx not in indices:
                indices.append(boundary_idx)
                labels.append(f"sent_{len(indices) - 1}")

    if num_tokens not in indices:
        indices.append(num_tokens)
        labels.append("end")

    return SegmentResult(
        indices=indices,
        labels=labels,
        strategy="sentence",
        num_segments=len(indices),
    )


def segment_paragraph(
    num_tokens: int, reasoning_text: str = "", tokenizer=None, token_ids=None, **kwargs
) -> SegmentResult:
    if not reasoning_text or num_tokens == 0 or tokenizer is None:
        return SegmentResult(
            indices=[0],
            labels=["start"],
            strategy="paragraph",
            num_segments=1,
        )

    if token_ids is None:
        token_ids = tokenizer(
            reasoning_text, return_tensors="pt", add_special_tokens=False
        ).input_ids[0].tolist()

    token_texts = [
        tokenizer.decode([tid], skip_special_tokens=False) for tid in token_ids
    ]

    indices = [0]
    labels = ["start"]

    pending_newline_idx = None

    for i, token_text in enumerate(token_texts):
        if "\n\n" in token_text or "\n \n" in token_text or "\n\t\n" in token_text:
            boundary_idx = i + 1
            if boundary_idx <= num_tokens and boundary_idx not in indices:
                indices.append(boundary_idx)
                labels.append(f"para_{len(indices) - 1}")
            pending_newline_idx = None
            continue

        has_newline = "\n" in token_text
        is_whitespace_only = token_text.strip() == ""

        if pending_newline_idx is not None:
            if has_newline:
                boundary_idx = i + 1
                if boundary_idx <= num_tokens and boundary_idx not in indices:
                    indices.append(boundary_idx)
                    labels.append(f"para_{len(indices) - 1}")
                pending_newline_idx = None
            elif not is_whitespace_only:
                pending_newline_idx = None

        if token_text.rstrip(" \t").endswith("\n"):
            pending_newline_idx = i + 1

    if num_tokens not in indices:
        indices.append(num_tokens)
        labels.append("end")

    return SegmentResult(
        indices=indices,
        labels=labels,
        strategy="paragraph",
        num_segments=len(indices),
    )


def segment_reasoning_step(
    num_tokens: int, reasoning_text: str = "", tokenizer=None, token_ids=None, **kwargs
) -> SegmentResult:
    if not reasoning_text or num_tokens == 0 or tokenizer is None:
        return SegmentResult(
            indices=[0],
            labels=["start"],
            strategy="reasoning_step",
            num_segments=1,
        )

    if token_ids is None:
        token_ids = tokenizer(
            reasoning_text, return_tensors="pt", add_special_tokens=False
        ).input_ids[0].tolist()

    token_texts = [
        tokenizer.decode([tid], skip_special_tokens=False) for tid in token_ids
    ]

    char_to_token = []
    for i, text in enumerate(token_texts):
        char_to_token.extend([i] * len(text))

    reconstructed = "".join(token_texts)

    step_patterns = [
        r"(?:^|\n)\s*(?:step\s+)?(\d+)[.:)\s]",
        r"(?:^|\n)\s*(first|second|third|fourth|fifth|finally)[,:\s]",
        r"(?:^|\n)\s*(therefore|thus|hence|so|consequently)[,:\s]",
        r"(?:^|\n)\s*(let's|let us|now|next|then)[,:\s]",
        r"(?:^|\n)\s*(wait|hmm|actually|but)[,:\s]",
        r"(?:^|\n)\s*[-*•]\s+",
    ]

    char_positions = {0}
    for pattern in step_patterns:
        for match in re.finditer(pattern, reconstructed, re.IGNORECASE):
            char_positions.add(match.start())

    token_indices = set()
    for char_pos in char_positions:
        if char_pos < len(char_to_token):
            token_indices.add(char_to_token[char_pos])
        else:
            token_indices.add(len(token_ids))

    sorted_indices = sorted(token_indices)

    indices = []
    labels = []

    for i, tok_idx in enumerate(sorted_indices):
        tok_idx = min(tok_idx, num_tokens)
        if tok_idx not in indices:
            indices.append(tok_idx)
            if i == 0:
                labels.append("start")
            else:
                labels.append(f"step_{len(indices) - 1}")

    if num_tokens not in indices:
        indices.append(num_tokens)
        labels.append("end")

    return SegmentResult(
        indices=indices,
        labels=labels,
        strategy="reasoning_step",
        num_segments=len(indices),
    )


def segment_exponential(
    num_tokens: int, num_points: int = 20, **kwargs
) -> SegmentResult:
    if num_tokens == 0:
        return SegmentResult(
            indices=[0],
            labels=["0%"],
            strategy="exponential",
            num_segments=1,
        )

    x = np.linspace(0, 5, num_points)
    fractions = 1 - np.exp(-x)
    fractions = fractions / fractions[-1]

    fractions[0] = 0
    fractions[-1] = 1

    indices = [int(f * num_tokens) for f in fractions]

    seen = set()
    unique_indices = []
    unique_labels = []
    for i, f in zip(indices, fractions):
        if i not in seen:
            seen.add(i)
            unique_indices.append(i)
            unique_labels.append(f"{f * 100:.1f}%")

    return SegmentResult(
        indices=unique_indices,
        labels=unique_labels,
        strategy="exponential",
        num_segments=len(unique_indices),
    )


SEGMENT_FUNCTIONS: dict[SegmentStrategy, Callable] = {
    SegmentStrategy.TOKEN: segment_token,
    SegmentStrategy.PERCENTAGE: segment_percentage,
    SegmentStrategy.SENTENCE: segment_sentence,
    SegmentStrategy.PARAGRAPH: segment_paragraph,
    SegmentStrategy.REASONING_STEP: segment_reasoning_step,
    SegmentStrategy.EXPONENTIAL: segment_exponential,
}


def compute_segment_tokens(
    reasoning_text: str,
    token_indices: list[int],
    tokenizer,
    token_ids=None,
) -> list[list[str]]:
    if not reasoning_text or tokenizer is None or len(token_indices) < 2:
        return []

    if token_ids is None:
        token_ids = tokenizer(
            reasoning_text, return_tensors="pt", add_special_tokens=False
        ).input_ids[0].tolist()

    segment_tokens = []
    for i in range(len(token_indices) - 1):
        start_idx = token_indices[i]
        end_idx = token_indices[i + 1]

        segment_ids = token_ids[start_idx:end_idx]

        decoded_tokens = [
            tokenizer.decode([tid], skip_special_tokens=False) for tid in segment_ids
        ]
        segment_tokens.append(decoded_tokens)

    return segment_tokens


def tokenize_to_strings(
    text: str,
    tokenizer,
) -> list[str]:
    if not text or tokenizer is None:
        return []

    encoding = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False,
    )
    token_ids = encoding.input_ids[0].tolist()

    return [tokenizer.decode([tid], skip_special_tokens=False) for tid in token_ids]


def compute_char_positions(
    reasoning_text: str,
    token_indices: list[int],
    tokenizer,
) -> list[int]:
    if not reasoning_text or tokenizer is None:
        return [0] * len(token_indices)

    try:
        _, offset_mapping = get_token_offsets(reasoning_text, tokenizer)
    except Exception:
        return _compute_char_positions_legacy(reasoning_text, token_indices, tokenizer)

    char_positions = []
    for tok_idx in token_indices:
        if tok_idx >= len(offset_mapping):
            char_positions.append(len(reasoning_text))
        elif tok_idx == 0:
            char_positions.append(0)
        else:
            char_positions.append(offset_mapping[tok_idx][0])

    return char_positions


def _compute_char_positions_legacy(
    reasoning_text: str,
    token_indices: list[int],
    tokenizer,
) -> list[int]:
    char_positions = []
    for tok_idx in token_indices:
        if tok_idx == 0:
            char_positions.append(0)
        else:
            encoding = tokenizer(
                reasoning_text,
                return_tensors="pt",
                add_special_tokens=False,
            )
            token_ids = encoding.input_ids[0][:tok_idx].tolist()
            decoded = tokenizer.decode(token_ids, skip_special_tokens=False)
            char_positions.append(len(decoded))

    return char_positions


def compute_boundaries(
    reasoning_text: str,
    token_indices: list[int],
    char_positions: list[int],
    labels: list[str],
    preview_length: int = 50,
) -> list[SegmentBoundary]:
    boundaries = []
    for i, (tok_idx, char_pos, label) in enumerate(
        zip(token_indices, char_positions, labels)
    ):
        preview = reasoning_text[char_pos : char_pos + preview_length]
        if len(reasoning_text) > char_pos + preview_length:
            preview += "..."

        boundaries.append(
            SegmentBoundary(
                token_index=tok_idx,
                char_position=char_pos,
                label=label,
                text_preview=preview,
            )
        )

    return boundaries


def compute_segment_spans(
    reasoning_text: str,
    token_indices: list[int],
    char_positions: list[int],
    labels: list[str],
    include_text: bool = True,
    max_text_length: int = 500,
) -> list[SegmentSpan]:
    spans = []
    for i in range(len(token_indices) - 1):
        start_tok = token_indices[i]
        end_tok = token_indices[i + 1]
        start_char = char_positions[i]
        end_char = char_positions[i + 1]

        label = f"{labels[i]}_to_{labels[i + 1]}"

        text = None
        if include_text:
            text = reasoning_text[start_char:end_char]
            if len(text) > max_text_length:
                text = text[:max_text_length] + "..."

        spans.append(
            SegmentSpan(
                start_token=start_tok,
                end_token=end_tok,
                start_char=start_char,
                end_char=end_char,
                label=label,
                text=text,
            )
        )

    return spans


def add_text_mapping(
    result: SegmentResult,
    reasoning_text: str,
    tokenizer,
    include_boundaries: bool = False,
    include_spans: bool = False,
    include_full_tokens: bool = False,
    include_segment_tokens: bool = True,
    boundary_preview_length: int = 50,
    max_span_text_length: int = 500,
    token_ids=None,
    token_offsets=None,
) -> SegmentResult:
    char_positions = None
    if include_boundaries or include_spans:
        if token_offsets is not None:
            char_positions = [
                token_offsets[i][0] if i < len(token_offsets) else len(reasoning_text)
                for i in result.indices
            ]
        else:
            char_positions = compute_char_positions(
                reasoning_text=reasoning_text,
                token_indices=result.indices,
                tokenizer=tokenizer,
            )
        result.char_positions = char_positions

    if include_segment_tokens and reasoning_text and len(result.indices) > 1:
        result.segment_tokens = compute_segment_tokens(
            reasoning_text=reasoning_text,
            token_indices=result.indices,
            tokenizer=tokenizer,
            token_ids=token_ids,
        )

    if include_boundaries and reasoning_text:
        if char_positions is None:
            char_positions = compute_char_positions(
                reasoning_text=reasoning_text,
                token_indices=result.indices,
                tokenizer=tokenizer,
            )
            result.char_positions = char_positions
        result.boundaries = compute_boundaries(
            reasoning_text=reasoning_text,
            token_indices=result.indices,
            char_positions=char_positions,
            labels=result.labels,
            preview_length=boundary_preview_length,
        )

    if include_spans and reasoning_text and len(result.indices) > 1:
        if char_positions is None:
            char_positions = compute_char_positions(
                reasoning_text=reasoning_text,
                token_indices=result.indices,
                tokenizer=tokenizer,
            )
            result.char_positions = char_positions
        result.segment_spans = compute_segment_spans(
            reasoning_text=reasoning_text,
            token_indices=result.indices,
            char_positions=char_positions,
            labels=result.labels,
            include_text=True,
            max_text_length=max_span_text_length,
        )

    if include_full_tokens:
        try:
            result.token_ids, offset_mapping = get_token_offsets(
                reasoning_text, tokenizer
            )
            result.token_offsets = offset_mapping
        except Exception:
            encoding = tokenizer(
                reasoning_text,
                return_tensors="pt",
                add_special_tokens=False,
            )
            result.token_ids = encoding.input_ids[0].tolist()
            result.token_offsets = None

    return result
