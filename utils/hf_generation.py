import torch
from transformers import LogitsProcessor, LogitsProcessorList

from utils.reasoning_types import DEFAULT_ANSWER_BUDGET, GenerationResult
from utils.sampling import (
    SamplerConfig,
    apply_temperature,
    apply_truncation,
)

TRUNCATION_REFERENCE = "utils.sampling"


class SamplerTruncation(LogitsProcessor):

    def __init__(self, sampler: SamplerConfig):
        self.sampler = sampler

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        scaled = apply_temperature(scores.float(), self.sampler.temperature)
        return apply_truncation(scaled, self.sampler)


def generate_hf_responses(
    prompts: list[str],
    *,
    model,
    tokenizer,
    device,
    sampler: SamplerConfig,
    max_new_tokens: int = 2048,
    answer_budget: int = DEFAULT_ANSWER_BUDGET,
    enable_thinking: bool = True,
    model_type: str = "other",
    batch_size: int = 8,
    n: int = 1,
) -> tuple[list[list[GenerationResult]], dict]:
    if n < 1:
        raise ValueError("n must be at least 1")
    if n > 1 and sampler.is_greedy:
        raise ValueError(
            "n > 1 under greedy decoding yields n identical completions."
        )

    import transformers

    total_budget = max_new_tokens + answer_budget
    generation_metadata = {
        "transformers_version": transformers.__version__,
        "total_token_budget": total_budget,
        "sampling": sampler.provenance(truncation_reference=TRUNCATION_REFERENCE),
        "n_per_prompt": n,
        "batch_size": batch_size,
    }
    if not prompts:
        return [], generation_metadata

    if sampler.seed is not None:
        torch.manual_seed(sampler.seed)

    template_kwargs = {"tokenize": False, "add_generation_prompt": True}
    if model_type == "qwen3":
        template_kwargs["enable_thinking"] = enable_thinking
    texts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], **template_kwargs
        )
        for prompt in prompts
    ]

    original_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    gen_kwargs = {
        "max_new_tokens": total_budget,
        "pad_token_id": tokenizer.pad_token_id,
        "num_return_sequences": n,
    }
    if sampler.is_greedy:
        gen_kwargs["do_sample"] = False
    else:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = 1.0
        gen_kwargs["top_k"] = 0
        gen_kwargs["top_p"] = 1.0
        gen_kwargs["logits_processor"] = LogitsProcessorList(
            [SamplerTruncation(sampler)]
        )

    model.eval()
    responses: list[list[GenerationResult]] = []
    try:
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            inputs = tokenizer(
                batch, return_tensors="pt", padding=True, add_special_tokens=False
            ).to(device)
            input_len = inputs["input_ids"].shape[1]

            with torch.no_grad():
                outputs = model.generate(**inputs, **gen_kwargs)

            for row in range(len(batch)):
                completions = []
                for j in range(n):
                    sequence = outputs[row * n + j]
                    generated = sequence[input_len:]
                    keep = generated
                    eos_positions = (keep == tokenizer.eos_token_id).nonzero()
                    finished = len(eos_positions) > 0
                    if finished:
                        keep = keep[: eos_positions[0, 0]]
                    completions.append(
                        GenerationResult(
                            text=tokenizer.decode(keep, skip_special_tokens=True),
                            finish_reason="stop" if finished else "length",
                            generated_token_count=int(keep.shape[0]),
                        )
                    )
                responses.append(completions)
            print(
                f"  generated {min(start + batch_size, len(texts))}/{len(texts)}"
            )
    finally:
        tokenizer.padding_side = original_side

    return responses, generation_metadata
