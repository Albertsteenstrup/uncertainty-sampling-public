from dataclasses import dataclass
import re

from utils.text_parsing import (
    _post_thinking_region, extract_final_boxed_answer_with_span, normalize_numeric,
)

EXTRACTION_PROTOCOL = "final_answer_extraction_v2"
_NUMBER = re.compile(r"(?<![\w.])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\w|\.\d)")
_DECLARATION = re.compile(r"(?:the\s+)?(?:final\s+)?answer\s*(?:is\b\s*:?|:)\s*", re.I)
_CONCLUSION = re.compile(r"(?:therefore|thus|hence|so)\b[,\s]+", re.I)
_UNCERTAIN = re.compile(
    r"\b(?:not|maybe|perhaps|either|or|approximately|roughly|about|could|might|"
    r"but|if|unless|assuming|check|between|at\s+least|at\s+most)\b", re.I)
_NONSCALAR = re.compile(
    r"\b(?:less|greater|more|fewer)\s+than\b|\b(?:under|over)\s+\$?[+-]?\d|"
    r"\b(?:hundred|thousand|million|billion|trillion|dozen|squared|cubed|factorial)\b",
    re.I,
)


@dataclass(frozen=True)
class AnswerExtraction:
    answer: str | None
    status: str
    method: str | None = None
    start: int | None = None
    end: int | None = None
    protocol: str = EXTRACTION_PROTOCOL

    def evidence(self):
        if self.answer is None:
            return None
        return {"text": self.answer, "start": self.start, "end": self.end,
                "method": self.method}


def extract_final_answer(text: str, task_type: str, *, truncated: bool = False) -> AnswerExtraction:
    if task_type not in ("math", "math_boxed"):
        raise ValueError(f"No answer extractor for task_type '{task_type}'")
    if truncated:
        return AnswerExtraction(None, "truncated")
    if not isinstance(text, str) or not text.strip():
        return AnswerExtraction(None, "empty_response")
    region, error = _post_thinking_region(text)
    if error:
        return AnswerExtraction(None, error)
    offset = len(text) - len(region)

    if task_type == "math_boxed" or r"\boxed{" in region:
        answer, status, span = extract_final_boxed_answer_with_span(text)
        if status != "parsed":
            return AnswerExtraction(None, status)
        return AnswerExtraction(answer, "parsed", "final_box", span[0], span[1])

    breaks = list(re.finditer(r"\n\s*\n", region.rstrip()))
    start = breaks[-1].end() if breaks else 0
    paragraph = region[start:]
    start += len(paragraph) - len(paragraph.lstrip())
    paragraph = paragraph.strip()
    offset += start

    bare = normalize_numeric(paragraph.rstrip(".!"))
    if bare is not None:
        start = offset + paragraph.index(bare)
        return AnswerExtraction(bare, "parsed", "scalar_final_paragraph", start, start + len(bare))

    declaration = _DECLARATION.match(paragraph)
    conclusion = _CONCLUSION.match(paragraph)
    if declaration is None and conclusion is None:
        return AnswerExtraction(None, "missing_answer")
    candidates = list(_NUMBER.finditer(paragraph))
    if len(candidates) != 1:
        return AnswerExtraction(None, "ambiguous_answer" if candidates else "missing_answer")
    candidate = candidates[0]
    remainder = paragraph[:candidate.start()] + paragraph[candidate.end():]
    if (_UNCERTAIN.search(paragraph) or _NONSCALAR.search(paragraph)
            or re.search(r"[^A-Za-z\s,.'’\"$!:;]", remainder)
            or re.search(r"\b(?:pi|sqrt|percent)\b", remainder, re.I)):
        return AnswerExtraction(None, "ambiguous_answer")
    answer = candidate.group()
    start = offset + candidate.start()
    return AnswerExtraction(answer, "parsed", "scalar_final_conclusion", start, start + len(answer))
