import hashlib
import os
import time
from importlib import metadata
from pathlib import Path
from typing import Any

from packaging.version import Version

from utils.reasoning_types import (
    DEFAULT_ANSWER_BUDGET,
    GenerationResult,
    TRUNCATION_POLICY,
    supports_thinking_budget,
)
from utils.sampling import SamplerConfig
from utils.token_replay import encode_tokens, forced_end_positions

MIN_VLLM_VERSION = "0.18.2"


def _thinking_budget_source() -> dict | None:
    relative = "vllm/v1/sample/thinking_budget_state.py"
    try:
        source = Path(metadata.distribution("vllm").locate_file(relative))
        return {"path": relative, "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    except (metadata.PackageNotFoundError, FileNotFoundError):
        return None


def _accepts(target, name: str) -> bool:
    import dataclasses
    import inspect

    if dataclasses.is_dataclass(target):
        if name in {f.name for f in dataclasses.fields(target)}:
            return True
    try:
        signature = inspect.signature(target)
    except (TypeError, ValueError):
        return False
    parameters = signature.parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return True
    return name in parameters


def _load_vllm() -> tuple[type, type, type, str]:
    try:
        from vllm import LLM, SamplingParams
        from vllm.config import ReasoningConfig
    except ImportError as exc:
        raise ImportError(
            "The vLLM backend requires vllm>=0.18.2. Install the optional "
            "dependency with: pip install -r requirements-vllm.txt"
        ) from exc

    installed_version = metadata.version("vllm")
    if Version(installed_version) < Version(MIN_VLLM_VERSION):
        raise ImportError(
            f"The vLLM backend requires vllm>={MIN_VLLM_VERSION}; "
            f"found {installed_version}."
        )

    return LLM, SamplingParams, ReasoningConfig, installed_version


def generate_vllm_responses(
    prompts: list[str],
    *,
    model_name: str,
    model_path: str,
    sampler: SamplerConfig,
    quant_bits: int = 0,
    max_new_tokens: int = 2048,
    answer_budget: int = DEFAULT_ANSWER_BUDGET,
    enable_thinking: bool = True,
    model_type: str = "other",
    hf_token: str | None = None,
    n: int = 1,
    enforce_eager: bool = False,
    gpu_memory_utilization: float | None = None,
    max_model_len: int | None = None,
    seeds: list[int] | None = None,
) -> tuple[list[list[GenerationResult]], dict[str, Any]]:
    if quant_bits != 0:
        raise ValueError(
            "The vLLM backend currently supports only full-precision inference "
            "(--quantization=0)."
        )
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    if answer_budget <= 0:
        raise ValueError("answer_budget must be positive")
    if n < 1:
        raise ValueError("n must be at least 1")
    if n > 1 and sampler.is_greedy:
        raise ValueError(
            "n > 1 under greedy decoding yields n identical completions."
        )
    if seeds is not None:
        if n != 1 or sampler.is_greedy:
            raise ValueError("Per-request seeds need n=1 and a stochastic sampler.")
        if len(seeds) != len(prompts) or len(set(seeds)) != len(seeds):
            raise ValueError("Give exactly one unique seed per prompt.")

    thinking_budget_enabled = enable_thinking and supports_thinking_budget(
        model_name
    )
    if thinking_budget_enabled:
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"

    LLM, SamplingParams, ReasoningConfig, vllm_version = _load_vllm()
    thinking_token_budget = max_new_tokens if thinking_budget_enabled else None
    total_token_budget = (
        max_new_tokens + answer_budget
        if thinking_budget_enabled
        else max_new_tokens
    )

    generation_metadata = {
        "vllm_version": vllm_version,
        "thinking_token_budget": thinking_token_budget,
        "answer_token_budget": answer_budget if thinking_budget_enabled else 0,
        "total_token_budget": total_token_budget,
        "sampling": sampler.provenance(),
        "token_provenance_version": 1,
        "greedy_logprobs_mode": "raw_logprobs" if sampler.is_greedy else None,
        "truncation_policy": TRUNCATION_POLICY,
        "thinking_budget_source": _thinking_budget_source() if thinking_budget_enabled else None,
    }
    if not prompts:
        return [], generation_metadata

    llm_kwargs: dict[str, Any] = {
        "model": model_path,
        "trust_remote_code": True,
    }
    if enforce_eager:
        llm_kwargs["enforce_eager"] = True
    if gpu_memory_utilization is not None:
        llm_kwargs["gpu_memory_utilization"] = gpu_memory_utilization
    if max_model_len is not None:
        llm_kwargs["max_model_len"] = max_model_len
    if hf_token:
        os.environ.setdefault("HF_TOKEN", hf_token)

    dropped: list[str] = []
    for name, value in (("gdn_prefill_backend", "triton"),):
        if _accepts(LLM, name):
            llm_kwargs[name] = value
        else:
            dropped.append(name)

    if thinking_budget_enabled:
        llm_kwargs["reasoning_config"] = ReasoningConfig(
            reasoning_start_str="<think>",
            reasoning_end_str="</think>",
        )

    sampling_kwargs: dict[str, Any] = {
        **sampler.to_vllm_kwargs(),
        "n": n,
        "max_tokens": total_token_budget,
    }
    if sampler.is_greedy:
        sampling_kwargs["logprobs"] = 1
    if thinking_token_budget is not None:
        if _accepts(SamplingParams, "thinking_token_budget"):
            sampling_kwargs["thinking_token_budget"] = thinking_token_budget
        else:
            dropped.append("thinking_token_budget")
            thinking_token_budget = None
            generation_metadata["thinking_token_budget"] = None
            generation_metadata["answer_token_budget"] = 0

    if dropped:
        print(
            f"  NOTE: vllm {vllm_version} does not accept {sorted(dropped)}; "
            "proceeding without. Recorded in metadata as "
            "`unsupported_vllm_options`."
        )
        generation_metadata["unsupported_vllm_options"] = sorted(dropped)

    generation_metadata["vllm_sampling_params"] = dict(sampling_kwargs)
    if seeds is not None:
        generation_metadata["vllm_sampling_params"]["seed"] = "per request"
        generation_metadata["per_request_seeds"] = True
    generation_metadata["vllm_engine_args"] = {
        k: v for k, v in llm_kwargs.items() if k != "reasoning_config"
    }

    print(
        f"  Starting vLLM engine (version {vllm_version}). Loading weights, "
        "profiling memory and allocating the KV cache takes a few minutes on "
        "a cold cache; --eager and --max_model_len cut most of it."
    )
    engine_start = time.time()
    llm = LLM(**llm_kwargs)
    print(f"  Engine ready in {time.time() - engine_start:.1f}s")
    if seeds is None:
        sampling_params = SamplingParams(**sampling_kwargs)
    else:
        sampling_params = [SamplingParams(**{**sampling_kwargs, "seed": int(s)}) for s in seeds]
    start_ids = end_ids = []
    if thinking_token_budget is not None:
        budget_tokenizer = llm.get_tokenizer()
        start_ids = encode_tokens(budget_tokenizer, "<think>")
        end_ids = encode_tokens(budget_tokenizer, "</think>")
    conversations = [
        [{"role": "user", "content": prompt}] for prompt in prompts
    ]
    chat_template_kwargs = (
        {"enable_thinking": enable_thinking} if model_type == "qwen3" else None
    )
    print(f"  Generating {len(conversations)} prompts x n={n}...")
    generate_start = time.time()
    outputs = llm.chat(
        conversations,
        sampling_params=sampling_params,
        use_tqdm=True,
        chat_template_kwargs=chat_template_kwargs,
    )
    generate_seconds = time.time() - generate_start
    total_tokens = sum(
        len(c.token_ids) for o in outputs for c in o.outputs
    )
    print(
        f"  Generated {total_tokens} tokens in {generate_seconds:.1f}s "
        f"({total_tokens / max(generate_seconds, 1e-9):.0f} tok/s)"
    )
    generation_metadata["generate_seconds"] = generate_seconds
    generation_metadata["engine_startup_seconds"] = generate_start - engine_start

    if len(outputs) != len(prompts):
        raise RuntimeError(
            f"vLLM returned {len(outputs)} responses for {len(prompts)} prompts."
        )

    responses = []
    for output in outputs:
        if len(output.outputs) != n:
            raise RuntimeError(
                f"vLLM returned {len(output.outputs)} completions for a "
                f"request asking for {n}."
            )
        responses.append(
            [
                GenerationResult(
                    text=completion.text,
                    finish_reason=completion.finish_reason,
                    generated_token_count=len(completion.token_ids),
                    prompt_token_ids=list(output.prompt_token_ids),
                    output_token_ids=list(completion.token_ids),
                    generation_greedy_logprobs=(
                        [
                            {"token_id": int(tid),
                             "selected_logprob": float(probs[tid].logprob),
                             "top_logprob": float(max(p.logprob for p in probs.values()))}
                            for tid, probs in zip(completion.token_ids, completion.logprobs)
                        ] if sampler.is_greedy else None
                    ),
                    thinking_budget_forced_positions=forced_end_positions(
                        list(output.prompt_token_ids), list(completion.token_ids),
                        start_ids, end_ids, thinking_token_budget,
                    ),
                )
                for completion in output.outputs
            ]
        )
    generation_metadata["n_per_prompt"] = n
    return responses, generation_metadata
