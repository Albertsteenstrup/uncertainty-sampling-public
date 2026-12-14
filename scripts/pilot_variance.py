#!/usr/bin/env python3

import argparse
import os
import statistics
import sys
import time
from datetime import datetime

import pandas as pd
from huggingface_hub import get_token

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import DATASET_CONFIGS, MODEL_PATHS
from utils.dataset_utils import apply_dataset_filters, order_for_sampling, prompt_set_fingerprint
from utils.io_utils import save_results
from utils.model_utils import get_model_type
from utils.prompts import PROMPT_VERSION
from utils.reasoning_pipeline import (
    build_result_entry,
    evaluate_response,
    prepare_sample,
)
from utils.reasoning_types import DEFAULT_ANSWER_BUDGET, DEFAULT_MAX_NEW_TOKENS
from utils.repeats import (DRAW_SEEDS, EPISTEMIC_SAMPLES, POPULATION, QUESTIONS, SAMPLES, SEED_BASE,
                           draw_questions, epistemic_selection, question_chunk, sample_seed, token_limit)
from utils.sampling import REPEATS_SAMPLER, add_sampler_arguments, sampler_from_args
from utils.vllm_utils import generate_vllm_responses

from scripts.reasoning import load_raw_dataset


def summarise_within_prompt(rows: list[dict], n: int) -> dict:
    by_question: dict[int, list[dict]] = {}
    for row in rows:
        by_question.setdefault(row["question_index"], []).append(row)

    accuracy_spread = []
    length_spread = []
    unanimous = 0
    for group in by_question.values():
        correct = [int(bool(r["is_correct"])) for r in group]
        lengths = [r["generated_token_count"] or 0 for r in group]
        accuracy_spread.append(statistics.pstdev(correct))
        length_spread.append(statistics.pstdev(lengths))
        unanimous += int(len(set(correct)) == 1)

    n_questions = len(by_question)
    return {
        "n_per_prompt": n,
        "questions": n_questions,
        "mean_within_prompt_accuracy_sd": (
            statistics.fmean(accuracy_spread) if accuracy_spread else 0.0
        ),
        "mean_within_prompt_length_sd": (
            statistics.fmean(length_spread) if length_spread else 0.0
        ),
        "unanimous_questions": unanimous,
        "unanimous_fraction": unanimous / n_questions if n_questions else 0.0,
    }


def main(args):
    sampler = sampler_from_args(args)
    if sampler.is_greedy:
        print(
            "Greedy decoding is deterministic - n completions would be "
            "identical. Pick a stochastic sampler for the pilot."
        )
        sys.exit(1)

    run_id = f"{args.model}_{args.dataset}_repeats-{sampler.name}"
    chunk, chunks = getattr(args, "chunk", None), getattr(args, "chunks", None)
    part = "" if chunk is None else f"_part{chunk:02d}of{chunks:02d}"
    output_path = os.path.join(args.data_dir, f"{run_id}{part}.pkl")
    if os.path.exists(output_path) and not args.overwrite:
        print(f"Refusing to overwrite existing results: {output_path}")
        print("  Pass --overwrite to regenerate.")
        sys.exit(1)

    dataset_config = DATASET_CONFIGS[args.dataset]
    task_type = dataset_config.get("task_type", "math")
    model_path = MODEL_PATHS[args.model]

    print(f"Run: {run_id}")
    print(f"Sampler: {sampler.name} (seed={sampler.seed}), n={args.n} per prompt")
    print(f"Output: {output_path}")

    hf_token = os.getenv("HF_API_TOKEN") or get_token()
    if hf_token is None and model_path.startswith("meta-llama/"):
        raise ValueError("Set HF_TOKEN or HF_API_TOKEN.")

    rq3 = bool(getattr(args, "rq3_design", False))
    if rq3:
        expected = token_limit(args.model, args.dataset, getattr(args, "qwen25_limit", None))
        if args.max_new_tokens != expected:
            raise SystemExit(f"--max_new_tokens must be {expected} for {args.model} on {args.dataset}")
        if args.n != SAMPLES or args.sample_size != QUESTIONS or sampler.name != REPEATS_SAMPLER:
            raise SystemExit(f"RQ3 design: n={SAMPLES}, sample_size={QUESTIONS}, sampler {REPEATS_SAMPLER}")
        if (chunk is None) != (chunks is None) or (chunk is not None and not 0 <= chunk < chunks):
            raise SystemExit("--chunk and --chunks go together, with 0 <= chunk < chunks")
    elif chunk is not None:
        raise SystemExit("--chunk needs --rq3_design")

    data = load_raw_dataset(dataset_config, hf_token)
    data, filter_stats = apply_dataset_filters(data, dataset_config)
    data, dataset_order = order_for_sampling(data, dataset_config)
    if rq3:
        question_ids, epistemic_ids = draw_questions(args.dataset)
        part_ids = question_chunk(question_ids, chunk, chunks) if chunk is not None else question_ids
        data = data.select(range(min(POPULATION, len(data))))
        prepared = [prepare_sample(i, data[i], dataset_config) for i in part_ids]
    else:
        data = data.select(range(min(args.sample_size, len(data))))
        prepared = [
            prepare_sample(idx, item, dataset_config) for idx, item in enumerate(data)
        ]
    print(f"Prompts: {len(prepared)}")

    start = time.time()
    common = dict(
        model_name=args.model,
        model_path=model_path,
        sampler=sampler,
        max_new_tokens=args.max_new_tokens,
        answer_budget=args.answer_budget,
        enable_thinking=not args.no_thinking,
        model_type=get_model_type(args.model),
        hf_token=hf_token,
    )
    if args.model.startswith("granite-4.2"):
        common["max_model_len"] = 8192
    if rq3:
        seeds = [sample_seed(args.dataset, s["index"], k) for s in prepared for k in range(args.n)]
        flat, backend_metadata = generate_vllm_responses(
            [s["prompt"] for s in prepared for _ in range(args.n)], n=1, seeds=seeds, **common)
        generations = [[flat[i * args.n + k][0] for k in range(args.n)] for i in range(len(prepared))]
    else:
        generations, backend_metadata = generate_vllm_responses(
            [s["prompt"] for s in prepared], n=args.n, **common)

    rows = []
    for sample, completions in zip(prepared, generations):
        for sample_index, generation in enumerate(completions):
            evaluation = evaluate_response(
                generation.text, sample["ground_truth"], task_type, args.model,
                truncated=bool(generation.finish_reason == "length"
                               or generation.thinking_budget_forced_positions),
            )
            row = build_result_entry(
                sample, generation, evaluation, dataset_config
            )
            row.pop("index")
            row["question_index"] = sample["index"]
            row["sample_index"] = sample_index
            if rq3:
                row["seed"] = sample_seed(args.dataset, sample["index"], sample_index)
            rows.append(row)

    if rq3:
        selected = set(epistemic_selection(rows, epistemic_ids))
        for row in rows:
            row["epistemic_selected"] = (row["question_index"], row["sample_index"]) in selected

    summary = summarise_within_prompt(rows, args.n)
    metadata = {
        "model": args.model,
        "model_path": model_path,
        "dataset": args.dataset,
        "task_type": task_type,
        "run_id": run_id,
        "kind": "repeats",
        "primary_key": ["question_index", "sample_index"],
        "prompt_version": PROMPT_VERSION,
        "prompt_set_sha256": prompt_set_fingerprint([s["prompt"] for s in prepared]),
        "thinking_enabled": not args.no_thinking,
        "max_new_tokens": args.max_new_tokens,
        "answer_budget": args.answer_budget,
        "total_time_seconds": time.time() - start,
        "generated_at": datetime.now().isoformat(),
        "within_prompt_variance": summary,
    }
    metadata.update(backend_metadata)
    if rq3:
        metadata["rq3_design"] = {
            "protocol": "RQ3 repeated samples",
            "question_draw": {"seed": DRAW_SEEDS[args.dataset], "population": POPULATION,
                              "question_ids": question_ids, "epistemic_question_ids": epistemic_ids},
            "seed_rule": f"{SEED_BASE[args.dataset]} + 1000 * question_index + sample_index (one request per sample)",
            "epistemic_rule": f"first {EPISTEMIC_SAMPLES} completed samples of each epistemic question",
            "epistemic_selected": int(sum(r["epistemic_selected"] for r in rows)),
            "chunk": None if chunk is None else {"index": chunk, "of": chunks, "question_ids": part_ids},
        }
    if filter_stats is not None:
        metadata["dataset_filter"] = filter_stats
    if dataset_order is not None:
        metadata["dataset_order"] = dataset_order

    os.makedirs(args.data_dir, exist_ok=True)
    save_results({"metadata": metadata, "results": pd.DataFrame(rows)}, output_path)

    print(f"\n{'=' * 60}\nWITHIN-PROMPT VARIANCE - {run_id}\n{'=' * 60}")
    print(f"Questions: {summary['questions']}, n={summary['n_per_prompt']}")
    print(
        f"Mean within-prompt SD of correctness: "
        f"{summary['mean_within_prompt_accuracy_sd']:.4f}"
    )
    print(
        f"Mean within-prompt SD of trace length: "
        f"{summary['mean_within_prompt_length_sd']:.1f} tokens"
    )
    print(
        f"Prompts where all {args.n} completions agree: "
        f"{summary['unanimous_questions']}/{summary['questions']} "
        f"({100 * summary['unanimous_fraction']:.1f}%)"
    )
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Measure within-prompt variance on a subset, n>1"
    )
    parser.add_argument(
        "--model", default="qwen2.5-0.5b", choices=list(MODEL_PATHS.keys())
    )
    parser.add_argument(
        "--dataset", default="omni-math-2", choices=list(DATASET_CONFIGS.keys())
    )
    add_sampler_arguments(parser)
    parser.set_defaults(sampler=REPEATS_SAMPLER)
    parser.add_argument(
        "--n", type=int, default=64,
        help="Completions generated and scored per prompt (default: 64)",
    )
    parser.add_argument(
        "--sample_size", type=int, default=200,
        help="Prompts to sample, taken as the sweep's leading slice (default: 200)",
    )
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--no_thinking", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--answer_budget", type=int, default=DEFAULT_ANSWER_BUDGET)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--rq3_design", action="store_true",
        help="Decision round 18 Nov 2026: random 200 of the 500 questions, one seed per sample, "
             "the model's setting-2 token limit, epistemic subset marked (utils/repeats.py)",
    )
    parser.add_argument("--qwen25_limit", type=int, choices=(3072, 4096),
                        help="Qwen-2.5 only: token limit of its new production setting-2 run")
    parser.add_argument("--chunk", type=int, help="RQ3: which block of the 200 drawn questions (0-based)")
    parser.add_argument("--chunks", type=int, help="RQ3: number of equal blocks (8 = 25 questions each)")

    main(parser.parse_args())
