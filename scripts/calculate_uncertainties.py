#!/usr/bin/env python3

import argparse
import math
import os
import sys
import time
from datetime import datetime

import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import (
    APPROVED_EPISTEMIC_STRIDES,
    APPROVED_SCORING_DTYPES,
    DATASET_CONFIGS,
    DEFAULT_EPISTEMIC_SKIP_RULE,
    DEFAULT_EPISTEMIC_STRIDE,
    DEFAULT_SCORING_DTYPE,
    EPISTEMIC_SKIP_BOUNDS,
    MODEL_PATHS,
    SegmentStrategy,
    get_model_family,
)
from utils.io_utils import check_runtime_limit, find_files, load_results, save_results, scoring_settings_digest
from utils.model_utils import get_model_type, load_model
from utils.prompts import PROMPT_VERSION, build_prompt
from utils.sampling import ENTROPY_CONVENTION, SamplerConfig
from utils.text_parsing import SEGMENT_FUNCTIONS, add_text_mapping
from utils.token_replay import encode_tokens, forced_end_positions, response_tokens, validate_generation_greedy
from utils.uncertainty import (
    EFFECTIVE_ENTROPY_CONSTRAINTS,
    GRADIENT_METRICS,
    SAMPLER_DEPENDENT_METRICS,
    TOKEN_METRIC_KEYS,
    TOKEN_METRIC_WORKSPACE_ROWS,
    compute_epistemic,
    compute_token_metrics,
    segment_means,
)

ALL_METRICS = list(TOKEN_METRIC_KEYS)


def epistemic_backward_batch_size():
    size = int(os.environ.get("EPISTEMIC_BACKWARD_BATCH_SIZE", "1"))
    if size < 1:
        raise ValueError("EPISTEMIC_BACKWARD_BATCH_SIZE must be positive")
    return size


def resolve_sampler(metadata: dict, metrics: set) -> tuple[SamplerConfig | None, dict]:
    wanted = metrics & SAMPLER_DEPENDENT_METRICS
    block = metadata.get("sampling") or {}
    resolution = {"mode": None, "reason": None, "dropped_metrics": []}

    try:
        sampler = SamplerConfig.from_provenance(block)
    except KeyError:
        resolution["mode"] = "unavailable"
        resolution["reason"] = "no_sampler_provenance"
        resolution["dropped_metrics"] = sorted(wanted)
        return None, resolution

    resolution["mode"] = "from_metadata"
    resolution["reason"] = "ok"
    resolution["sampler"] = sampler.name
    return sampler, resolution


def greedy_invariant_violations(
    per_token: dict, log_probs_at_target: torch.Tensor, tolerance: float = 1e-4
) -> int:
    if "entropy" not in per_token:
        return 0
    nll = -log_probs_at_target
    return int((nll > per_token["entropy"] + tolerance).sum().item())


def resolve_context_mode(
    metadata: dict,
    entries: list,
    tokenizer,
    dataset_override: str | None = None,
    legacy: bool = False,
) -> dict:
    ctx = {
        "mode": "question",
        "reason": None,
        "task_type": None,
        "enable_thinking": bool(metadata.get("thinking_enabled", True)),
        "probe_index": None,
        "dataset": None,
        "thinking_token_budget": metadata.get("thinking_token_budget"),
    }

    if legacy:
        ctx["reason"] = "legacy_flag_set"
        return ctx

    dataset = dataset_override or metadata.get("dataset") or ""
    ctx["dataset"] = dataset or None
    ctx["dataset_source"] = (
        "override" if dataset_override else ("metadata" if dataset else None)
    )

    if not dataset:
        ctx["reason"] = "missing_dataset"
        return ctx
    if dataset not in DATASET_CONFIGS:
        ctx["reason"] = f"unknown_dataset:{dataset}"
        return ctx
    if getattr(tokenizer, "chat_template", None) is None:
        ctx["reason"] = "no_chat_template"
        return ctx

    task_type = DATASET_CONFIGS[dataset].get("task_type", "math")
    ctx["task_type"] = task_type

    for idx, entry in enumerate(entries):
        if not entry.get("question"):
            continue
        try:
            build_prompt(
                str(entry["question"]),
                task_type,
                reference_answer=entry.get("reference_answer"),
            )
        except Exception as exc:
            ctx["reason"] = f"build_prompt_failed:{type(exc).__name__}"
            return ctx
        ctx["mode"] = "full_prompt"
        ctx["reason"] = "ok"
        ctx["probe_index"] = idx
        return ctx

    ctx["reason"] = "no_probe_entry"
    return ctx


def build_context_ids(entry: dict, tokenizer, ctx: dict, model_type: str):
    question = entry.get("question", "")

    if ctx["mode"] != "full_prompt":
        return tokenizer(
            question, return_tensors="pt", add_special_tokens=True
        ).input_ids

    prompt = build_prompt(
        str(question),
        ctx["task_type"],
        reference_answer=entry.get("reference_answer"),
    )
    template_kwargs = {"tokenize": False, "add_generation_prompt": True}
    if model_type == "qwen3":
        template_kwargs["enable_thinking"] = ctx["enable_thinking"]
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], **template_kwargs
    )
    return tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids


def group_confidences(confs: torch.Tensor, window_size: int) -> torch.Tensor:
    n = confs.shape[0]
    if n == 0:
        return confs.new_empty(0)
    if n <= window_size:
        return confs.mean().unsqueeze(0)
    cumsum = torch.cat([confs.new_zeros(1), confs.cumsum(0)])
    return (cumsum[window_size:] - cumsum[:-window_size]) / window_size


def deepconf_baseline(confs, n_reasoning, top_k, window_sizes, tail_sizes) -> dict:

    def _mean(x):
        return x.mean().item() if x.shape[0] else float("nan")

    out = {
        "top_k": top_k,
        "num_tokens": {
            "full": int(confs.shape[0]),
            "reasoning": int(n_reasoning),
            "answer": int(confs.shape[0] - n_reasoning),
        },
        "avg_confidence": {
            "full": _mean(confs),
            "reasoning": _mean(confs[:n_reasoning]),
            "answer": _mean(confs[n_reasoning:]),
        },
        "tail_confidence": {},
        "group_confidence": {},
    }
    for tail in tail_sizes:
        out["tail_confidence"][str(tail)] = _mean(
            confs[-min(tail, confs.shape[0]):] if confs.shape[0] else confs
        )
    for window in window_sizes:
        groups = group_confidences(confs, window)
        if groups.shape[0] == 0:
            out["group_confidence"][str(window)] = {
                "bottom10": float("nan"), "lowest": float("nan"), "num_groups": 0,
            }
            continue
        n_bottom = max(1, int(0.1 * groups.shape[0]))
        out["group_confidence"][str(window)] = {
            "bottom10": groups.sort().values[:n_bottom].mean().item(),
            "lowest": groups.min().item(),
            "num_groups": int(groups.shape[0]),
        }
    return out


def process_entry(
    entry: dict,
    model,
    tokenizer,
    device,
    ctx: dict,
    model_type: str,
    segment_strategies: list,
    metrics: set,
    top_k: int = 20,
    window_sizes=(128, 2048),
    tail_sizes=(128, 2048),
    store_text_mapping: bool = True,
    store_segment_spans: bool = False,
    debug: bool = False,
    sampler=None,
    epistemic_stride: int = DEFAULT_EPISTEMIC_STRIDE,
    epistemic_skip_bounds=None,
    record_timing: bool = False,
) -> dict | None:
    question = entry.get("question", "")
    split_result = entry.get("split_result")
    reasoning_trace = entry.get("reasoning_trace", "")
    final_answer = entry.get("final_answer", "")

    if not question:
        return {"error": "Missing question"}
    if split_result is None:
        return {"error": "No split_result - run split_responses.py first"}
    if not split_result.get("success") and not reasoning_trace:
        return {"error": "Split failed and no reasoning_trace to profile"}

    try:
        context_ids = build_context_ids(entry, tokenizer, ctx, model_type)
        replay = response_tokens(
            entry, tokenizer, context_ids[0].tolist(),
            model_eos_token_ids=getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        )
        budget = ctx.get("thinking_token_budget")
        forcing_known = budget is None or replay.provenance["mode"] == "generation_ids"
        forced = forced_end_positions(
            entry["prompt_token_ids"], entry["output_token_ids"],
            encode_tokens(tokenizer, "<think>"), encode_tokens(tokenizer, "</think>"), budget,
        ) if budget is not None and forcing_known else []
        if isinstance(entry.get("thinking_budget_forced_positions"), list) and forced != entry["thinking_budget_forced_positions"]:
            raise ValueError("Saved forcing positions differ from exact budget replay")
        greedy_audit = None
        if sampler is not None and sampler.is_greedy:
            greedy_audit = validate_generation_greedy(
                entry, tokenizer, ctx.get("thinking_token_budget")
            )
    except Exception as exc:
        return {"error": f"token replay failed: {type(exc).__name__}: {exc}"}

    n_context = context_ids.shape[1]
    n_reasoning = replay.reasoning_count
    n_answer = len(replay.ids) - n_reasoning
    if n_reasoning + n_answer == 0:
        return {"error": "Empty generation"}

    response_ids = torch.tensor([replay.ids], dtype=torch.long)
    full_ids = torch.cat([context_ids, response_ids], dim=1).to(device)

    if debug:
        print(f"    context={n_context} reasoning={n_reasoning} answer={n_answer}")

    def clock():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    forward_start = clock() if record_timing else None
    try:
        model.eval()
        with torch.no_grad():
            logits = model(input_ids=full_ids).logits[0]
        response_logits = logits[
            n_context - 1: n_context + n_reasoning + n_answer - 1
        ]
        target_ids = full_ids[0, n_context:]
        per_token = compute_token_metrics(
            response_logits,
            target_ids,
            top_k=top_k,
            metrics=metrics,
            sampler=sampler,
        )
        if "entropy_effective" in per_token and forced:
            if any(i < 0 or i >= len(replay.ids) for i in forced):
                raise ValueError("A forced token lies outside the scored response")
            per_token["entropy_effective"][forced] = 0.0
        violations = None
        if sampler is not None and sampler.is_greedy and "entropy" in per_token:
            log_probs_at_target = (
                torch.log_softmax(response_logits.float(), dim=-1)
                .gather(-1, target_ids.unsqueeze(-1))
                .squeeze(-1)
            )
            violations = greedy_invariant_violations(per_token, log_probs_at_target)
            del log_probs_at_target
        del logits, response_logits
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}

    forward_seconds = clock() - forward_start if record_timing else None
    epistemic_start = clock() if record_timing else None
    if metrics & GRADIENT_METRICS:
        try:
            per_token["epistemic"] = compute_epistemic(
                model, full_ids, n_context, stride=epistemic_stride,
                skip_bounds=epistemic_skip_bounds,
                backward_batch_size=epistemic_backward_batch_size(),
            )
        except Exception as exc:
            return {"error": f"epistemic: {type(exc).__name__}: {exc}"}
    epistemic_seconds = clock() - epistemic_start if record_timing else None

    segmentations = dict(entry.get("segmentations", {}) or {})
    for strategy in segment_strategies:
        seg = SEGMENT_FUNCTIONS[strategy](
            num_tokens=n_reasoning, reasoning_text=reasoning_trace, tokenizer=tokenizer,
            token_ids=replay.ids[:n_reasoning],
        )
        if store_text_mapping:
            seg = add_text_mapping(
                result=seg,
                reasoning_text=reasoning_trace,
                tokenizer=tokenizer,
                include_boundaries=False,
                include_spans=store_segment_spans,
                include_full_tokens=False,
                include_segment_tokens=True,
                token_ids=replay.ids[:n_reasoning],
                token_offsets=replay.offsets[:n_reasoning],
            )
        seg_data = dict(segmentations.get(strategy.value, {}))
        seg_data.update(
            {
                "indices": seg.indices,
                "labels": seg.labels,
                "strategy": seg.strategy,
                "num_segments": seg.num_segments,
            }
        )
        if seg.segment_tokens is not None:
            seg_data["segment_tokens"] = seg.segment_tokens
        for name, values in per_token.items():
            seg_data[TOKEN_METRIC_KEYS[name]] = segment_means(
                values, seg.indices, n_reasoning
            )
        segmentations[strategy.value] = seg_data

    baselines = dict(entry.get("baselines", {}) or {})
    if "self_certainty" in per_token:
        sc = per_token["self_certainty"]
        baselines["self_certainty"] = {
            "full": sc.mean().item() if sc.shape[0] else float("nan"),
            "reasoning": sc[:n_reasoning].mean().item() if n_reasoning else float("nan"),
            "answer": sc[n_reasoning:].mean().item() if n_answer else float("nan"),
        }
    if "deepconf" in per_token:
        baselines["deepconf"] = deepconf_baseline(
            per_token["deepconf"], n_reasoning, top_k, window_sizes, tail_sizes
        )

    out = {
        "reasoning_token_count": n_reasoning,
        "final_answer_tokens": [
            tokenizer.decode([i], skip_special_tokens=False) for i in replay.ids[n_reasoning:]
        ],
        "token_replay": replay.provenance,
        "segmentations": segmentations,
        "baselines": baselines,
    }
    if "entropy_effective" in per_token:
        out["effective_entropy_constraints"] = EFFECTIVE_ENTROPY_CONSTRAINTS
        out["effective_entropy_budget_evidence"] = "verified" if forcing_known else "unavailable_legacy"
    if record_timing:
        out["uncertainty_timing"] = {
            "forward_seconds": forward_seconds,
            "epistemic_seconds": (
                epistemic_seconds if metrics & GRADIENT_METRICS else None
            ),
            "response_tokens": n_reasoning + n_answer,
        }
    if violations is not None:
        out["greedy_invariant_violations"] = violations
        out["scored_token_count"] = int(target_ids.shape[0])
        out["greedy_consistency"] = greedy_audit
    return out


def _column(results_df, name: str) -> list:
    if hasattr(results_df, "columns"):
        if name not in results_df.columns:
            return []
        return list(results_df[name])
    return [row.get(name) for row in results_df]


def already_done(entry, segment_strategies, metrics) -> bool:
    replay = entry.get("token_replay")
    if not isinstance(replay, dict) or replay.get("version") != 1:
        return False
    if "entropy_effective" in metrics and entry.get("effective_entropy_constraints") != EFFECTIVE_ENTROPY_CONSTRAINTS:
        return False
    segmentations = entry.get("segmentations")
    if not isinstance(segmentations, dict):
        return False
    wanted = [TOKEN_METRIC_KEYS[m] for m in metrics]
    for strategy in segment_strategies:
        seg = segmentations.get(strategy.value)
        if not isinstance(seg, dict) or any(k not in seg for k in wanted):
            return False
    return True


def process_file(
    path, model, tokenizer, device, ctx, model_type, segment_strategies, metrics,
    top_k=20, window_sizes=(128, 2048), tail_sizes=(128, 2048),
    store_text_mapping=True, store_segment_spans=False,
    dry_run=False, debug=False, force=False, sample_limit=0,
    start_time=None, max_runtime=None, epistemic_stride=DEFAULT_EPISTEMIC_STRIDE,
    epistemic_skip_bounds=None,
    record_timing=False,
) -> tuple[bool, bool]:
    print(f"\nProcessing: {path}")
    data = load_results(path)
    if data is None:
        return False, False
    if data.get("metadata", {}).get("production_chunk"):
        from utils.production_plan import read_artifact
        import pandas as pd
        committed_metadata, committed_rows = read_artifact(path)
        data = {"metadata": committed_metadata, "results": pd.DataFrame(committed_rows, dtype=object)}

    metadata = data.get("metadata", {}) or {}
    results_df = data.get("results")

    if metadata.get("kind") == "variance_pilot":
        print("Skipping variance pilot (different primary key)")
        return True, False

    if results_df is None or len(results_df) == 0:
        print("No results to process")
        return False, False

    generated_prompt_version = metadata.get("prompt_version")
    if generated_prompt_version not in (None, PROMPT_VERSION):
        print(
            f"  WARNING: file generated under prompt_version "
            f"{generated_prompt_version}, scoring under {PROMPT_VERSION}. "
            "The conditioning context will not match the generation context."
        )

    sampler, sampler_resolution = resolve_sampler(metadata, metrics)
    file_metrics = set(metrics)
    if sampler is None:
        dropped = sorted(sampler_resolution["dropped_metrics"])
        if dropped:
            print(
                f"  WARNING: no sampler provenance in metadata; skipping "
                f"{dropped}. Regenerate with a sampler-aware reasoning.py."
            )
        file_metrics -= SAMPLER_DEPENDENT_METRICS
    else:
        print(
            f"  Sampler: {sampler.name} (temperature={sampler.temperature}, "
            f"top_k={sampler.top_k}, top_p={sampler.top_p}, "
            f"min_p={sampler.min_p}, seed={sampler.seed})"
        )
    if not file_metrics:
        print("  No metrics left to compute for this file")
        return False, False

    num_samples = len(results_df)
    if sample_limit > 0:
        num_samples = min(num_samples, sample_limit)
    print(f"Samples to consider: {num_samples}")

    runtime_exceeded = False
    processed = skipped = errors = 0
    options = {
        "per_trace_timing": record_timing,
        "segment_strategies": [s.value for s in segment_strategies],
        "metrics": sorted(file_metrics),
        "entropy_convention": ENTROPY_CONVENTION,
        "effective_entropy_constraints": EFFECTIVE_ENTROPY_CONSTRAINTS if "entropy_effective" in file_metrics else None,
        "sampler_resolution": sampler_resolution,
        "prompt_version": PROMPT_VERSION,
        "top_k": top_k,
        "window_sizes": list(window_sizes),
        "tail_sizes": list(tail_sizes),
        "store_text_mapping": store_text_mapping,
        "store_segment_spans": store_segment_spans,
        "single_forward_pass": not (file_metrics & GRADIENT_METRICS),
        "epistemic_stride": epistemic_stride if file_metrics & GRADIENT_METRICS else None,
        "epistemic_skip_bounds": list(epistemic_skip_bounds) if epistemic_skip_bounds and file_metrics & GRADIENT_METRICS else None,
        "scoring_dtype": None if model is None else str(model.dtype).replace("torch.", ""),
        "context": ctx,
        "token_replay_version": 1,
        "greedy_check_distribution": "generation_raw_logprobs",
    }
    if file_metrics & GRADIENT_METRICS and epistemic_backward_batch_size() != 1:
        options["epistemic_backward_batch_size"] = epistemic_backward_batch_size()
    settings_digest = scoring_settings_digest(options)
    rows = results_df.to_dict("records") if hasattr(results_df, "to_dict") else results_df
    if force:
        if hasattr(results_df, "columns"):
            results_df["uncertainty_settings_sha256"] = None
        else:
            for row in rows:
                row["uncertainty_settings_sha256"] = None

    def reusable(row):
        return (not force
                and row.get("uncertainty_settings_sha256") == settings_digest
                and already_done(row, segment_strategies, file_metrics))

    ready = {i for i, row in enumerate(rows)
             if reusable(row)}

    def checkpoint():
        metadata.setdefault("uncertainty_processing", {}).update(
            options, resume_settings=options, samples_processed=processed,
            token_metric_workspace_rows=TOKEN_METRIC_WORKSPACE_ROWS,
            samples_skipped=skipped, samples_with_errors=errors,
            samples_ready=len(ready), checkpoint_partial=len(ready) != len(results_df) or bool(errors),
            runtime_exceeded=runtime_exceeded, last_updated=datetime.now().isoformat(),
        )
        if metadata.get("production_chunk"):
            from utils.production_plan import checkpoint_chunk
            return checkpoint_chunk(path, metadata, results_df.to_dict("records"))
        return save_results({"metadata": metadata, "results": results_df}, path)

    for i in tqdm(range(num_samples), desc="Computing uncertainties"):
        if start_time and max_runtime and check_runtime_limit(start_time, max_runtime):
            runtime_exceeded = True
            print(f"\nRuntime limit reached at sample {i}")
            break

        entry = (
            results_df.iloc[i].to_dict()
            if hasattr(results_df, "iloc")
            else results_df[i]
        )
        if reusable(entry):
            skipped += 1
            continue
        if dry_run:
            print(f"[DRY RUN] would process sample {i}")
            continue

        production_cuda_timing = bool(metadata.get("production_chunk") and record_timing and torch.cuda.is_available())
        if production_cuda_timing:
            torch.cuda.reset_peak_memory_stats()
        result = process_entry(
            entry, model, tokenizer, device, ctx, model_type, segment_strategies,
            file_metrics, top_k, window_sizes, tail_sizes, store_text_mapping,
            store_segment_spans, debug, sampler, epistemic_stride,
            epistemic_skip_bounds,
            record_timing=record_timing,
        )
        if result is None:
            skipped += 1
            continue
        if "error" in result:
            errors += 1
            print(f"  Sample {i} error: {result['error']}")
            if not dry_run and not debug:
                checkpoint()
            return False, runtime_exceeded

        processed += 1
        result["uncertainty_settings_sha256"] = settings_digest
        if metadata.get("production_chunk"):
            result["production_scoring_settings"] = options
            result["production_scoring_origin"] = metadata.get("production_runtime")
            if production_cuda_timing:
                result["uncertainty_timing"]["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            phase = metadata["production_chunk"]["phase"]
            history = dict(entry.get("production_stages") or {})
            history[phase] = {"settings": options, "origin": metadata.get("production_runtime"),
                              "timing": result.get("uncertainty_timing")}
            result["production_stages"] = history
        for key, value in result.items():
            if hasattr(results_df, "columns"):
                if key not in results_df.columns:
                    results_df[key] = None
                results_df.at[i, key] = value
            else:
                results_df[i][key] = value
        ready.add(i)
        if not dry_run and not debug and not checkpoint():
            return False, runtime_exceeded

        if debug:
            print(f"\n  Sample {i}:")
            for name, seg in result["segmentations"].items():
                for m in file_metrics:
                    vals = seg.get(TOKEN_METRIC_KEYS[m]) or []
                    if vals:
                        print(
                            f"    {name}.{m}: n={len(vals)} "
                            f"first={vals[0]:.6f} last={vals[-1]:.6f} "
                            f"mean={sum(vals)/len(vals):.6f}"
                        )
            if "self_certainty" in result["baselines"]:
                print(f"    baselines.self_certainty: {result['baselines']['self_certainty']}")
            if "deepconf" in result["baselines"]:
                print(f"    baselines.deepconf.avg: {result['baselines']['deepconf']['avg_confidence']}")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\nResults: {processed} processed, {skipped} skipped, {errors} errors")
    if sampler is not None and sampler.is_greedy:
        total_violations = sum(
            int(v or 0)
            for v in _column(results_df, "greedy_invariant_violations")
        )
        total_scored = sum(
            int(v or 0) for v in _column(results_df, "scored_token_count")
        )
        rate = 100 * total_violations / total_scored if total_scored else 0.0
        print(
            f"Greedy NLL<=H check: {total_violations}/{total_scored} positions "
            f"violate ({rate:.2f}%). This is a raw scoring-backend diagnostic; "
            "generation choices are checked against generation-time logprobs."
        )
    if dry_run or debug:
        print("No saving (dry-run/debug).")
        return errors == 0, runtime_exceeded

    ok = checkpoint()
    print(f"{'✓ Results saved to' if ok else '✗ Failed to save'} {path}")
    return ok and errors == 0, runtime_exceeded


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute all log-prob uncertainty metrics in one forward pass"
    )
    parser.add_argument("job_id", nargs="?", help="Legacy substring used to locate result files")
    parser.add_argument("--input-file", action="append", default=[],
                        help="Exact input artifact; cannot be combined with legacy discovery")
    parser.add_argument("--record-timing", action="store_true",
                        help="Record forward and epistemic stage timings per response")
    parser.add_argument(
        "--metrics", nargs="+", default=ALL_METRICS, choices=ALL_METRICS,
        help="Metrics to compute (default: all, including epistemic)",
    )
    parser.add_argument(
        "--dtype", choices=list(APPROVED_SCORING_DTYPES),
        default=DEFAULT_SCORING_DTYPE,
        help="Precision of the scoring model. Default and only approved value: "
             "bfloat16 (Albert, 2026-10-08). Another precision, float32 included, "
             "is accepted only after he approves it (APPROVED_SCORING_DTYPES in "
             "utils/config.py). Ignored with 4-bit or 8-bit quantisation.",
    )
    parser.add_argument(
        "--epistemic_stride", type=int, choices=list(APPROVED_EPISTEMIC_STRIDES),
        default=DEFAULT_EPISTEMIC_STRIDE,
        help="Score epistemic uncertainty at every k-th response token. Default "
             "and only approved value: 1, every token. Strides 4 and 8 are "
             "options that Albert must approve first (APPROVED_EPISTEMIC_STRIDES "
             "in utils/config.py). A stride leaves NaN at skipped positions, and "
             "segment means and trace features use what was computed.",
    )
    parser.add_argument(
        "--epistemic_skip_rule", action=argparse.BooleanOptionalAction,
        default=DEFAULT_EPISTEMIC_SKIP_RULE,
        help="Skip the epistemic backward pass at tokens whose drawn-token "
             "probability is below 0.01 or above 0.99 (EPISTEMIC_SKIP_BOUNDS in "
             "utils/config.py, approved by Albert) and set their value to 0. "
             "Default: off until the pilot check passes and Albert says to turn "
             "it on. --no-epistemic_skip_rule scores every token.",
    )
    parser.add_argument(
        "--segment_strategies", nargs="+", default=["token"],
        choices=[s.value for s in SegmentStrategy],
        help="Segmentation strategies (default: token)",
    )
    parser.add_argument("--top_k", type=int, default=20,
                        help="Top-k for the DeepConf confidence (default: 20)")
    parser.add_argument("--window_sizes", nargs="+", type=int, default=[128, 2048])
    parser.add_argument("--tail_sizes", nargs="+", type=int, default=[128, 2048])
    parser.add_argument(
        "--dataset", default=None,
        help="Override metadata['dataset'] for prompt reconstruction. Use for "
             "files whose metadata is missing or wrong; recorded in metadata.",
    )
    parser.add_argument(
        "--legacy_question_context", action="store_true",
        help="Condition on the bare `question` field instead of the "
             "reconstructed generation prompt. Only for reproducing older runs.",
    )
    parser.add_argument(
        "--model", default=None,
        help="Override the model in metadata. FOR SMOKE TESTING ONLY: values "
             "are model-specific and not comparable. Implies --debug.",
    )
    parser.add_argument("--key_mode", choices=["env", "keyfile"], default="env")
    parser.add_argument("--sample_limit", type=int, default=0)
    parser.add_argument("--no_text_mapping", action="store_true")
    parser.add_argument("--store_segment_spans", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max_runtime", type=float, default=None)
    return parser


def main():
    args = build_parser().parse_args()

    segment_strategies = [SegmentStrategy(s) for s in args.segment_strategies]
    metrics = set(args.metrics)
    start_time = datetime.now()

    if bool(args.job_id) == bool(args.input_file):
        raise SystemExit("Choose exact --input-file paths or one legacy job_id")
    if args.input_file:
        from pathlib import Path
        files = [str(Path(p).resolve()) for p in args.input_file]
        if len(set(files)) != len(files) or any(not Path(p).is_file() for p in files):
            raise SystemExit("Exact inputs must be distinct existing files")
    else:
        files = find_files(args.job_id)
    print(f"Found {len(files)} file(s) for job '{args.job_id}'")
    for f in files:
        print(f"  - {f}")
    if not files:
        sys.exit(1)

    from huggingface_hub import get_token

    hf_token = (
        (os.getenv("HF_API_TOKEN") or get_token())
        if args.key_mode == "env"
        else (open(os.path.expanduser(".hf_api_key")).read().strip()
              if os.path.exists(os.path.expanduser(".hf_api_key")) else None)
    )

    data = load_results(files[0])
    if data is None:
        sys.exit(1)
    metadata = data.get("metadata", {}) or {}
    model_name = metadata.get("model")
    quant_bits = metadata.get("quantization") or 0

    if args.model:
        print(
            f"WARNING: overriding metadata model '{model_name}' with "
            f"'{args.model}'. Results are NOT scientifically valid - forcing "
            "--debug so nothing is saved."
        )
        model_name = args.model
        quant_bits = 0
        args.debug = True

    if not model_name:
        print("Error: could not determine model from metadata (use --model)")
        sys.exit(1)
    for path in files:
        other = load_results(path)
        if other is None or other.get("metadata", {}).get("model") != model_name:
            raise SystemExit("All scoring inputs must have the same recorded model")
    if model_name not in MODEL_PATHS:
        print(f"Error: unrecognized model '{model_name}'")
        sys.exit(1)

    print(
        f"Model: {model_name} (family: {get_model_family(model_name)}), "
        f"quant={quant_bits}, dtype={args.dtype}"
    )
    print(f"Metrics: {sorted(metrics)}  top_k={args.top_k}")

    if args.dry_run:
        model = tokenizer = device = None
        ctx = {"mode": "dry-run", "reason": "dry-run"}
    else:
        model, tokenizer, device = load_model(
            model_name, quant_bits, hf_token, dtype=args.dtype
        )
        results_df = data.get("results")
        probe = (
            [results_df.iloc[j].to_dict() for j in range(min(5, len(results_df)))]
            if hasattr(results_df, "iloc")
            else list(results_df[:5])
        )
        ctx = resolve_context_mode(
            metadata, probe, tokenizer,
            dataset_override=args.dataset,
            legacy=args.legacy_question_context,
        )
        print(
            f"Context: mode={ctx['mode']} reason={ctx['reason']} "
            f"dataset={ctx.get('dataset')} task_type={ctx.get('task_type')} "
            f"enable_thinking={ctx.get('enable_thinking')}"
        )
        if ctx["mode"] != "full_prompt" and not args.legacy_question_context:
            print(
                "  WARNING: falling back to the bare `question` field. Values are "
                "NOT comparable with full_prompt runs. Pass --dataset to fix a "
                "missing/unknown dataset."
            )

    model_type = get_model_type(model_name)

    for path in files:
        ok, exceeded = process_file(
            path, model, tokenizer, device, ctx, model_type, segment_strategies,
            metrics, args.top_k, tuple(args.window_sizes), tuple(args.tail_sizes),
            not args.no_text_mapping, args.store_segment_spans,
            args.dry_run, args.debug, args.force, args.sample_limit,
            start_time, args.max_runtime, args.epistemic_stride,
            EPISTEMIC_SKIP_BOUNDS if args.epistemic_skip_rule else None,
            record_timing=args.record_timing,
        )
        if exceeded:
            print("Stopped due to runtime limit")
            sys.exit(1)
        if not ok:
            print(f"Scoring failed or is incomplete: {path}")
            sys.exit(1)

    print(f"\nComplete. Elapsed: {datetime.now() - start_time}")
    sys.exit(0)


if __name__ == "__main__":
    main()
