from dataclasses import dataclass, field
from enum import Enum

MODEL_PATHS = {
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",
    "qwen3-1.7b": "Qwen/Qwen3-1.7B",
    "qwen3-4b": "Qwen/Qwen3-4B",
    "qwen3-8b": "Qwen/Qwen3-8B",
    "qwen3-14b": "Qwen/Qwen3-14B",
    "qwen3-32b": "Qwen/Qwen3-32B",
    "qwen3.5-2b": "Qwen/Qwen3.5-2B",
    "qwen3.5-9b": "Qwen/Qwen3.5-9B",
    "qwen3.5-27b": "Qwen/Qwen3.5-27B",
    "qwen3.6-35b": "Qwen/Qwen3.6-35B-A3B",
    "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen2.5-3b": "Qwen/Qwen2.5-3B-Instruct",
    "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen2.5-32b": "Qwen/Qwen2.5-32B-Instruct",
    "qwen2.5-72b": "Qwen/Qwen2.5-72B-Instruct",
    "deepseek-r1-distill-qwen-1.5b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "deepseek-r1-distill-qwen-7b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    "deepseek-r1-distill-qwen-32b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
    "llama-3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",
    "llama-3.1-70b": "meta-llama/Llama-3.1-70B-Instruct",
    "llama-3.2-1b": "meta-llama/Llama-3.2-1B-Instruct",
    "llama-3.2-3b": "meta-llama/Llama-3.2-3B-Instruct",
    "phi4-mini": "microsoft/Phi-4-mini-instruct",
    "granite-4.2-3b": "ibm-granite/granite-4.2-3b",
}


MODEL_FAMILIES = {
    "qwen2.5": [
        "qwen2.5-0.5b",
        "qwen2.5-1.5b",
        "qwen2.5-3b",
        "qwen2.5-7b",
        "qwen2.5-32b",
        "qwen2.5-72b",
    ],
    "qwen3": [
        "qwen3-0.6b",
        "qwen3-1.7b",
        "qwen3-4b",
        "qwen3-8b",
        "qwen3-14b",
        "qwen3-32b",
        "qwen3.5-2b",
        "qwen3.5-9b",
        "qwen3.5-27b",
        "qwen3.6-35b",
        "granite-4.2-3b",
    ],
    "deepseek": [
        "deepseek-r1-distill-qwen-1.5b",
        "deepseek-r1-distill-qwen-7b",
        "deepseek-r1-distill-qwen-32b",
    ],
    "llama": ["llama-3.2-1b", "llama-3.2-3b", "llama-3.1-8b", "llama-3.1-70b"],
    "phi4": ["phi4-mini"],
}


MULTIMODAL_MODELS = {"qwen3.5-2b", "qwen3.5-9b", "qwen3.5-27b", "qwen3.6-35b"}


MARKDOWN_ANSWER_MODELS = {"qwen3.5-9b", "qwen3.5-27b", "qwen3.6-35b"}

APPROVED_SCORING_DTYPES = ("bfloat16",)
DEFAULT_SCORING_DTYPE = "bfloat16"

EPISTEMIC_STRIDE_OPTIONS = (1, 4, 8)
APPROVED_EPISTEMIC_STRIDES = (1,)
DEFAULT_EPISTEMIC_STRIDE = 1

EPISTEMIC_SKIP_BOUNDS = (0.01, 0.99)
DEFAULT_EPISTEMIC_SKIP_RULE = False


def get_model_family(model_name: str) -> str:
    for family, models in MODEL_FAMILIES.items():
        if model_name in models:
            return family
    return "unknown"


DATASET_CONFIGS = {
    "omni-math-2": {
        "path": "martheballon/Omni-MATH-2",
        "name": None,
        "split": "train",
        "question_key": "problem",
        "answer_key": "answer",
        "task_type": "math_boxed",
        "dataset_filter": "omni_math_2",
        "shuffle_seed": 20260930,
        "shuffle_key": "id",
        "result_columns": ["id", "domain", "difficulty", "tags", "source"],
    },
    "math-500": {
        "path": "HuggingFaceH4/MATH-500",
        "name": None,
        "split": "test",
        "question_key": "problem",
        "answer_key": "answer",
        "task_type": "math_boxed",
        "result_columns": ["unique_id", "subject", "level"],
    },
    "gsm8k": {
        "path": "openai/gsm8k",
        "name": "main",
        "split": "test",
        "question_key": "question",
        "answer_key": "answer",
        "task_type": "math",
    },
}


class SegmentStrategy(Enum):

    TOKEN = "token"
    PERCENTAGE = "percentage"
    SENTENCE = "sentence"
    PARAGRAPH = "paragraph"
    REASONING_STEP = "reasoning_step"
    EXPONENTIAL = "exponential"


class UncertaintyMetric(Enum):

    GINI = "gini"
    GINI_TOP = "gini_top"
    ENTROPY = "entropy"
    ENTROPY_SCALED = "entropy_scaled"
    ENTROPY_EFFECTIVE = "entropy_effective"
    SELF_CERTAINTY = "self_certainty"
    DEEPCONF = "deepconf"
    EPISTEMIC = "epistemic"


@dataclass
class SplitResult:

    reasoning_trace: str
    final_answer: str
    model_family: str
    success: bool
    metadata: dict | None = None


@dataclass
class SegmentBoundary:

    token_index: int
    char_position: int
    label: str
    text_preview: str | None = None


@dataclass
class SegmentSpan:

    start_token: int
    end_token: int
    start_char: int
    end_char: int
    label: str
    text: str | None = None

    @property
    def token_count(self) -> int:
        return self.end_token - self.start_token

    @property
    def char_count(self) -> int:
        return self.end_char - self.start_char


@dataclass
class SegmentResult:

    indices: list[int]
    labels: list[str]
    strategy: str
    num_segments: int

    char_positions: list[int] | None = None
    """Character positions corresponding to each token index.

    char_positions[i] is the character position in the original text that
    corresponds to token indices[i]. This allows easy text slicing:

        text_up_to_segment_i = reasoning_trace[:char_positions[i]]
        text_of_segment_i = reasoning_trace[char_positions[i]:char_positions[i+1]]
    """

    boundaries: list[SegmentBoundary] | None = None
    """Detailed information about each boundary point with text previews.

    boundaries[i] corresponds to indices[i] with additional metadata.
    """

    segment_spans: list[SegmentSpan] | None = None
    """Detailed information about each segment (text between boundaries).

    segment_spans[i] represents the text between indices[i] and indices[i+1].
    Length is len(indices) - 1.
    """

    segment_tokens: list[list[str]] | None = None
    """Decoded token texts for each segment.

    segment_tokens[i] contains the list of decoded token strings for the segment
    between indices[i] and indices[i+1]. Length is len(indices) - 1.

    This allows easy reconstruction of reasoning trace:
        full_text = ''.join(token for segment in segment_tokens for token in segment)

    And easy access to tokens within any segment for analysis.
    """

    token_ids: list[int] | None = None
    """Full token ID sequence for the reasoning trace."""

    token_offsets: list[tuple[int, int]] | None = None
    """Character offsets for each token: (start_char, end_char)."""
