#!/usr/bin/env python3

import argparse
import os
import sys
import time
from datetime import datetime, timedelta

import pandas as pd
from datasets import Dataset, load_dataset
from huggingface_hub import get_token

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import DATASET_CONFIGS, MODEL_PATHS
from utils.dataset_utils import (
    apply_dataset_filters,
    order_for_sampling,
    prompt_set_fingerprint,
)
from utils.io_utils import load_results, save_results
from utils.model_utils import get_model_type
from utils.prompts import PROMPT_VERSION
from utils.reasoning_pipeline import (
    build_dataset_metrics,
    build_generation_audit,
    build_result_entry,
    evaluate_response,
    prepare_sample,
)
from utils.reasoning_types import (
    DEFAULT_ANSWER_BUDGET,
    DEFAULT_MAX_NEW_TOKENS,
    supports_thinking_budget,
)
from utils.sampling import add_sampler_arguments, sampler_from_args


def build_run_id(model_name: str, dataset_name: str, sampler_name: str, tag: str = "") -> str:
    parts = [model_name, dataset_name, sampler_name]
    if tag:
        parts.append(tag)
    return "_".join(parts)


def load_raw_dataset(dataset_config: dict, hf_token: str | None):
    if "hf_configs" in dataset_config:
        difficulty_col = dataset_config.get("difficulty_column", "subject")
        merged = []
        for config_name, difficulty in dataset_config["hf_configs"]:
            subset = load_dataset(
                dataset_config["path"],
                config_name,
                token=hf_token,
                revision=dataset_config.get("revision"),
            )[dataset_config["split"]]
            print(
                f"  {config_name}: {len(subset)} entries "
                f"({difficulty_col}={difficulty})"
            )
            for entry in subset:
                entry = dict(entry)
                entry[difficulty_col] = difficulty
                merged.append(entry)
        print(f"Loaded {len(merged)} entries across "
              f"{len(dataset_config['hf_configs'])} configs")
        return Dataset.from_list(merged)

    if dataset_config.get("name"):
        dataset = load_dataset(
            dataset_config["path"],
            dataset_config["name"],
            token=hf_token,
            revision=dataset_config.get("revision"),
        )
    else:
        dataset = load_dataset(
            dataset_config["path"],
            token=hf_token,
            revision=dataset_config.get("revision"),
        )
    return dataset[dataset_config["split"]]


def generate(args, prompts, sampler, model_name, model_path, model_type):
    if args.backend == "vllm":
        from utils.vllm_utils import generate_vllm_responses

        return generate_vllm_responses(
            prompts,
            model_name=model_name,
            model_path=model_path,
            sampler=sampler,
            quant_bits=args.quantization,
            max_new_tokens=args.max_new_tokens,
            answer_budget=args.answer_budget,
            enable_thinking=not args.no_thinking,
            model_type=model_type,
            hf_token=args.hf_token,
            enforce_eager=args.eager,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len or (8192 if model_name.startswith("granite-4.2") else None),
        )

    from utils.hf_generation import generate_hf_responses
    from utils.model_utils import load_model

    print("Loading model with transformers (local backend - slow)...")
    model, tokenizer, device = load_model(
        model_name, args.quantization, hf_token=args.hf_token
    )
    print(f"Device: {device}")
    return generate_hf_responses(
        prompts,
        model=model,
        tokenizer=tokenizer,
        device=device,
        sampler=sampler,
        max_new_tokens=args.max_new_tokens,
        answer_budget=args.answer_budget,
        enable_thinking=not args.no_thinking,
        model_type=model_type,
        batch_size=args.batch_size,
    )


def main(args):
    model_name = args.model
    dataset_name = args.dataset
    sample_size = args.sample_size
    enable_thinking = not args.no_thinking
    quant_bits = args.quantization
    max_new_tokens = args.max_new_tokens
    answer_budget = args.answer_budget

    sampler = sampler_from_args(args)
    run_id = args.run_id or build_run_id(
        model_name, dataset_name, sampler.name, args.tag
    )
    output_path = os.path.join(args.data_dir, f"{run_id}.pkl")

    if quant_bits != 0 and args.backend == "vllm":
        raise ValueError("The vLLM backend currently requires --quantization=0.")
    if max_new_tokens <= 0:
        raise ValueError("--max_new_tokens must be positive.")
    if answer_budget <= 0:
        raise ValueError("--answer_budget must be positive.")
    if model_name not in MODEL_PATHS:
        raise ValueError(
            f"Model '{model_name}' not recognized. "
            f"Available: {list(MODEL_PATHS.keys())}"
        )
    if dataset_name not in DATASET_CONFIGS:
        raise ValueError(
            f"Dataset '{dataset_name}' not recognized. "
            f"Available: {list(DATASET_CONFIGS.keys())}"
        )

    if os.path.exists(output_path) and not args.overwrite:
        existing = load_results(output_path) or {}
        existing_sampler = (existing.get("metadata", {}) or {}).get("sampling", {})
        print(f"Refusing to overwrite existing results: {output_path}")
        print(f"  existing sampler: {existing_sampler.get('sampler')}, "
              f"seed={existing_sampler.get('seed')}")
        print("  Pass --overwrite to regenerate this condition.")
        sys.exit(1)

    model_path = MODEL_PATHS[model_name]
    dataset_config = DATASET_CONFIGS[dataset_name]
    task_type = dataset_config.get("task_type", "math")
    model_type = get_model_type(model_name)
    thinking_budget_enabled = enable_thinking and supports_thinking_budget(model_name)
    effective_total_token_budget = (
        max_new_tokens + answer_budget if thinking_budget_enabled else max_new_tokens
    )

    print(f"Run: {run_id}")
    print(f"Backend: {args.backend}")
    print(f"Model: {model_name} ({model_path})")
    print(f"Dataset: {dataset_name} (task_type={task_type})")
    print(
        f"Sampler: {sampler.name} temperature={sampler.temperature} "
        f"top_k={sampler.top_k} top_p={sampler.top_p} min_p={sampler.min_p} "
        f"seed={sampler.seed}"
    )
    print(f"Sample size: {sample_size if sample_size > 0 else 'all'}")
    print(f"Thinking enabled: {enable_thinking}")
    print(f"Token budget: {max_new_tokens} thinking + {answer_budget} answer "
          f"= {effective_total_token_budget}")
    print(f"Output: {output_path}")

    hf_token = os.getenv("HF_API_TOKEN") or get_token()
    if hf_token is None and model_path.startswith("meta-llama/"):
        raise ValueError(
            "API key not found. Please set the HF_TOKEN environment variable."
        )
    args.hf_token = hf_token

    dataset_filter_stats = dataset_order = None
    prepared_file = getattr(args, "prepared_inputs", None)
    if prepared_file:
        from utils.production_plan import load_frozen_inputs
        frozen = load_frozen_inputs(prepared_file, dataset_name)
        prepared_samples = frozen["rows"]
        if sample_size not in (0, len(prepared_samples)):
            raise ValueError("Prepared inputs already select exact questions")
        data = prepared_samples
    else:
        print(f"\nLoading {dataset_name} dataset...", flush=True)
        dataset_start = time.time()
        data = load_raw_dataset(dataset_config, hf_token)
        print(f"  Loaded {len(data)} rows in {time.time() - dataset_start:.1f}s")

        data, dataset_filter_stats = apply_dataset_filters(data, dataset_config)
        if dataset_filter_stats is not None:
            excluded = (
                dataset_filter_stats["original_rows"]
                - dataset_filter_stats["eligible_rows"]
            )
            print(
                f"Dataset filter: {dataset_filter_stats['original_rows']} original, "
                f"{excluded} excluded, {dataset_filter_stats['eligible_rows']} eligible"
            )

        data, dataset_order = order_for_sampling(data, dataset_config)
        if dataset_order is not None:
            print(
                f"Question order: sha256 of {dataset_order['shuffle_key']} "
                f"(seed {dataset_order['shuffle_seed']}), not stored order"
            )

        if 0 < sample_size < len(data):
            data = data.select(range(sample_size))
            print(f"Using first {sample_size} samples")
        else:
            print(f"Using all {len(data)} samples")

        prepared_samples = [
            prepare_sample(idx, item, dataset_config) for idx, item in enumerate(data)
        ]
    fingerprint = prompt_set_fingerprint([s["prompt"] for s in prepared_samples])
    print(f"Prompt set: {len(prepared_samples)} prompts, sha256 {fingerprint[:16]}")

    start_time = time.time()
    print(f"\nGenerating {len(prepared_samples)} responses...", flush=True)
    generations, backend_metadata = generate(
        args,
        [sample["prompt"] for sample in prepared_samples],
        sampler,
        model_name,
        model_path,
        model_type,
    )

    results = []
    correct_count = 0
    for sample, (generation,) in zip(prepared_samples, generations):
        evaluation = evaluate_response(
            generation.text, sample["ground_truth"], task_type, model_name,
            truncated=bool(generation.finish_reason == "length"
                           or generation.thinking_budget_forced_positions),
        )
        correct_count += int(evaluation.is_correct)
        results.append(
            build_result_entry(sample, generation, evaluation, dataset_config)
        )

        if args.debug:
            print(f"\n{'=' * 60}\nSample {sample['index']}")
            print(f"Question: {str(sample['question'])[:100]}...")
            print(f"Ground truth: {sample['ground_truth']}")
            print(f"Predicted: {evaluation.predicted_answer}")
            print(f"Correct: {evaluation.is_correct}")
            print(f"Parse status: {evaluation.answer_parse_status}")
            print(f"Finish reason: {generation.finish_reason}")

    print("\nEvaluating responses...", flush=True)
    total_time = time.time() - start_time
    accuracy = 100 * correct_count / len(results) if results else 0
    audit = build_generation_audit(results)

    metadata = {
        "model": model_name,
        "model_path": model_path,
        "inference_backend": args.backend,
        "dataset": dataset_name,
        "task_type": task_type,
        "run_id": run_id,
        "prompt_version": PROMPT_VERSION,
        "dataset_revision": dataset_config.get("revision"),
        "prompt_set_sha256": fingerprint,
        "quantization": None,
        "thinking_enabled": enable_thinking,
        "max_new_tokens": max_new_tokens,
        "answer_budget": answer_budget,
        "effective_total_token_budget": effective_total_token_budget,
        "sample_size": sample_size if sample_size > 0 else len(data),
        "total_samples": len(data),
        "samples_processed": len(results),
        "correct_count": correct_count,
        "accuracy": accuracy,
        "total_time_seconds": total_time,
        "generated_at": datetime.now().isoformat(),
        "generation_audit": audit,
    }
    metadata.update(backend_metadata)
    if prepared_file:
        metadata["prepared_inputs_sha256"] = frozen["inputs_sha256"]
    if dataset_filter_stats is not None:
        metadata["dataset_filter"] = dataset_filter_stats
    if dataset_order is not None:
        metadata["dataset_order"] = dataset_order
    dataset_metrics = build_dataset_metrics(results, task_type)
    if dataset_metrics is not None:
        metadata["dataset_metrics"] = dataset_metrics

    os.makedirs(args.data_dir, exist_ok=True)
    save_results({"metadata": metadata, "results": pd.DataFrame(results)}, output_path)

    print(f"\n{'=' * 60}\nFINAL RESULTS - {run_id}\n{'=' * 60}")
    print(f"Samples processed: {len(results)}")
    print(f"Correct: {correct_count}  Accuracy: {accuracy:.2f}%")
    print(
        f"Truncated: {audit['truncated']}/{audit['total']} "
        f"({100 * audit['truncation_rate']:.1f}%)"
    )
    print(
        f"Accuracy on completed only: "
        f"{100 * audit['completed_accuracy']:.2f}% (n={audit['completed']})"
    )
    print(f"Parse rate: {100 * audit['parse_rate']:.1f}%")
    print(f"Time: {timedelta(seconds=int(total_time))}")
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate reasoning traces for one sampler condition"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="qwen2.5-0.5b",
        choices=list(MODEL_PATHS.keys()),
        help="Model to use (default: qwen2.5-0.5b)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="omni-math-2",
        choices=list(DATASET_CONFIGS.keys()),
        help="Dataset to use (default: omni-math-2)",
    )
    parser.add_argument(
        "--backend",
        choices=["vllm", "transformers"],
        default="vllm",
        help="Generation backend. vllm for real runs; transformers is a slow "
             "local fallback for machines without CUDA (same truncation code).",
    )
    parser.add_argument(
        "--batch_size", type=int, default=8,
        help="Prompts per batch, transformers backend only (default: 8)",
    )
    engine = parser.add_argument_group(
        "vllm engine",
        "Startup-time knobs. None of them changes what is generated - only how "
        "long the engine takes to become ready. Worth setting for a short run, "
        "worth leaving alone for a sweep.",
    )
    engine.add_argument(
        "--eager", action="store_true",
        help="Skip CUDA-graph capture and compilation. Much faster startup, "
             "lower throughput - the right trade for a smoke test.",
    )
    engine.add_argument(
        "--gpu_memory_utilization", type=float, default=None,
        help="Fraction of GPU memory for the engine (vLLM default 0.9). Lower "
             "it on a shared GPU.",
    )
    engine.add_argument(
        "--max_model_len", type=int, default=None,
        help="Cap the context window, and so the KV cache vLLM allocates at "
             "startup. Must be >= prompt + max_new_tokens + answer_budget.",
    )
    add_sampler_arguments(parser)
    parser.add_argument(
        "--sample_size", type=int, default=0,
        help="Number of samples to process (0 for all)",
    )
    parser.add_argument(
        "--run_id", type=str, default=None,
        help="Override the derived {model}_{dataset}_{sampler} run id",
    )
    parser.add_argument(
        "--tag", type=str, default="",
        help="Suffix appended to the derived run id (e.g. 'pilot')",
    )
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument(
        "--no_thinking", action="store_true",
        help="Disable thinking mode (only applies to Qwen3 models)",
    )
    parser.add_argument(
        "--quantization", type=int, default=0, choices=[0, 4, 8],
        help="Quantization bits. The vLLM backend requires 0 (full precision).",
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS,
        help=f"Thinking-token budget (default: {DEFAULT_MAX_NEW_TOKENS})",
    )
    parser.add_argument(
        "--answer_budget", type=int, default=DEFAULT_ANSWER_BUDGET,
        help=f"Tokens reserved for the final answer (default: {DEFAULT_ANSWER_BUDGET})",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Regenerate a condition whose output file already exists",
    )
    parser.add_argument("--prepared-inputs", help="Validated frozen production questions/prompts")
    parser.add_argument("--debug", action="store_true")

    main(parser.parse_args())
