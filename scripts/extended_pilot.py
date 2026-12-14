#!/usr/bin/env python3
"""Pilot generation and scoring utilities."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.reasoning_types import DEFAULT_ANSWER_BUDGET, DEFAULT_MAX_NEW_TOKENS, TRUNCATION_POLICY
from utils.analysis_inputs import reasoning_token_values

BENCHMARKS = ("gsm8k", "math-500")
TIMING_MODELS = (
    "llama-3.2-1b",
    "qwen2.5-0.5b",
    "deepseek-r1-distill-qwen-1.5b",
    "llama-3.1-8b",
)
FEATURE_NAMES = ("mu_early", "mu_mid", "mu_late", "slope", "r2")
BUDGET_POLICY = "per_condition_over_quarter_v1"


def validate_same_generation_inputs(first_meta, first_rows, later_meta, later_rows):
    keys = ("index", "question_index", "sample_index", "question", "ground_truth",
            "reference_answer", "prompt", "prompt_token_ids")
    if (not first_meta.get("prompt_set_sha256")
            or first_meta["prompt_set_sha256"] != later_meta.get("prompt_set_sha256")
            or [[r.get(k) for k in keys] for r in first_rows]
            != [[r.get(k) for k in keys] for r in later_rows]):
        raise RuntimeError("Budget regeneration changed the question or prompt inputs")


def prepare_generation(spec, output_dir, command, record_decision=None):
    repeat = spec["n"] > 1
    filename = f"{spec['model']}_{spec['dataset']}_{'repeats-' if repeat else ''}{spec['sampler']}.pkl"
    first = Path(output_dir) / filename

    def generate(target, settings):
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            args = ["scripts/pilot_variance.py" if repeat else "scripts/reasoning.py",
                    "--model", settings["model"], "--dataset", settings["dataset"],
                    "--sampler", settings["sampler"], "--sample_size", str(settings["questions"]),
                    "--max_new_tokens", str(settings["max_new_tokens"]),
                    "--answer_budget", str(settings["answer_budget"]),
                    "--data_dir", str(target.parent)]
            if repeat:
                args += ["--n", str(settings["n"])]
            command(args)
        validate_generation(target, settings)

    generate(first, spec)
    first_meta, rows = read_artifact(first)
    count = sum(bool(r["truncated"]) for r in rows)
    decision = {"policy": BUDGET_POLICY, "first_pass_file": filename,
                "truncated": count, "rows": len(rows),
                "regenerated": count * 4 > len(rows)}
    if record_decision is not None:
        record_decision(decision)
    effective = dict(spec)
    path = first
    if decision["regenerated"]:
        effective["max_new_tokens"] = 4096
        path = Path(output_dir) / "budget4096" / filename
        generate(path, effective)
        later_meta, later_rows = read_artifact(path)
        validate_same_generation_inputs(first_meta, rows, later_meta, later_rows)
    return path, effective, decision


def plan(phase, model=None):
    if phase not in ("main", "timing", "repeats"):
        raise ValueError(f"Unknown pilot phase: {phase}")
    if phase in ("timing", "repeats"):
        allowed = TIMING_MODELS if phase == "timing" else ("qwen3-0.6b", *TIMING_MODELS)
        if model not in allowed:
            raise ValueError(f"{phase} requires an explicit approved model")
        count = 5 if phase == "timing" else 2
        samplers = ("greedy",) if phase == "timing" else ("topp0.95-t0.6",)
        repeats = 1 if phase == "timing" else 64
    else:
        if model not in (None, "qwen3-0.6b"):
            raise ValueError("The main pilot uses qwen3-0.6b")
        model = "qwen3-0.6b"
        count, samplers, repeats = 20, ("greedy", "topp0.95-t0.6"), 1
    return [
        {
            "phase": phase,
            "model": model,
            "dataset": dataset,
            "sampler": sampler,
            "questions": count,
            "n": repeats,
            "expected_rows": count * repeats,
            "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
            "answer_budget": DEFAULT_ANSWER_BUDGET,
            "scoring_dtype": "bfloat16",
            "epistemic_stride": 1,
            "skip_check": phase == "main" and sampler == "greedy",
        }
        for dataset in BENCHMARKS
        for sampler in samplers
    ]


def read_artifact(path):
    from utils.io_utils import load_results

    data = load_results(str(path))
    if data is None:
        raise RuntimeError(f"Cannot read artifact and metadata: {path}")
    return data["metadata"], data["results"].to_dict("records")


def validate_generation(path, spec):
    from utils.sampling import get_sampler
    from utils.prompts import PROMPT_VERSION

    metadata, rows = read_artifact(path)
    if len(rows) != spec["expected_rows"]:
        raise RuntimeError(
            f"Expected {spec['expected_rows']} rows, found {len(rows)}: {path}"
        )
    wanted = {
        "model": spec["model"],
        "dataset": spec["dataset"],
        "max_new_tokens": spec["max_new_tokens"],
        "answer_budget": spec["answer_budget"],
        "prompt_version": PROMPT_VERSION,
        "thinking_enabled": True,
        "truncation_policy": TRUNCATION_POLICY,
    }
    for key, value in wanted.items():
        if metadata.get(key) != value:
            raise RuntimeError(f"Generation setting mismatch: {key} in {path}")
    if metadata.get("sampling") != get_sampler(spec["sampler"]).provenance():
        raise RuntimeError(f"Sampler provenance mismatch: {path}")
    if metadata.get("n_per_prompt") != spec["n"]:
        raise RuntimeError(f"Completions per prompt mismatch: {path}")
    if "thinking_token_budget" in metadata.get("unsupported_vllm_options", []):
        raise RuntimeError("Engine dropped the required thinking budget")
    if not all(row.get("model_response") for row in rows):
        raise RuntimeError(f"Missing generated response: {path}")
    for row in rows:
        reasons = row.get("truncation_reasons")
        if (row.get("truncation_policy") != TRUNCATION_POLICY
                or not isinstance(reasons, list)
                or set(reasons) - {"thinking_budget", "total_length"}
                or row.get("truncated") != bool(reasons)
                or ("total_length" in reasons) != (row.get("finish_reason") == "length")
                or ("thinking_budget" in reasons) != bool(row.get("thinking_budget_forced_positions"))):
            raise RuntimeError(f"Truncation reasons do not match the approved policy: {path}")
    keys = [
        (r["question_index"], r["sample_index"]) if spec["n"] > 1 else r["index"]
        for r in rows
    ]
    expected = (
        {(q, s) for q in range(spec["questions"]) for s in range(spec["n"])}
        if spec["n"] > 1
        else set(range(spec["questions"]))
    )
    if len(set(keys)) != len(keys) or set(keys) != expected:
        raise RuntimeError(f"Question/sample coverage mismatch: {path}")


def trace_values(row, key):
    return reasoning_token_values(row, key)


def validate_scored(path, skip_check=False):
    from utils.config import EPISTEMIC_SKIP_BOUNDS
    from utils.io_utils import scoring_settings_digest
    from utils.uncertainty import EFFECTIVE_ENTROPY_CONSTRAINTS, TOKEN_METRIC_KEYS

    metadata, rows = read_artifact(path)
    processing = metadata.get("uncertainty_processing", {})
    if (
        processing.get("samples_with_errors") != 0
        or processing.get("samples_ready", processing.get("samples_processed")) != len(rows)
        or processing.get("checkpoint_partial", False)
        or processing.get("runtime_exceeded")
        or processing.get("context", {}).get("mode") != "full_prompt"
    ):
        raise RuntimeError(f"Incomplete scoring or wrong context: {path}")
    expected_bounds = list(EPISTEMIC_SKIP_BOUNDS) if skip_check else None
    if (
        processing.get("scoring_dtype") != "bfloat16"
        or processing.get("epistemic_stride") != 1
        or processing.get("epistemic_skip_bounds") != expected_bounds
    ):
        raise RuntimeError(f"Scoring settings differ from the pilot plan: {path}")
    settings = processing.get("resume_settings")
    if (not isinstance(settings, dict)
            or any(processing.get(k) != v for k, v in settings.items())
            or any(settings.get(k) != processing.get(k) for k in (
                "scoring_dtype", "epistemic_stride", "epistemic_skip_bounds", "context"))):
        raise RuntimeError(f"Missing or inconsistent row scoring settings: {path}")
    expected_digest = scoring_settings_digest(settings)
    for row in rows:
        if row.get("uncertainty_settings_sha256") != expected_digest:
            raise RuntimeError(f"Row scoring settings are unverified: {path}")
        for key in TOKEN_METRIC_KEYS.values():
            trace_values(row, key)
        replay = row.get("token_replay", {})
        if replay.get("mode") != "generation_ids" or replay.get("version") != 1:
            raise RuntimeError(f"Exact generation token replay is unverified: {path}")
        if (processing.get("effective_entropy_constraints") != EFFECTIVE_ENTROPY_CONSTRAINTS
                or row.get("effective_entropy_constraints") != EFFECTIVE_ENTROPY_CONSTRAINTS
                or row.get("effective_entropy_budget_evidence") != "verified"):
            raise RuntimeError(f"Budget-aware effective entropy is unverified: {path}")
        effective = trace_values(row, TOKEN_METRIC_KEYS["entropy_effective"])
        if any(i < 0 or i >= len(effective) or effective[i] != 0.0
               for i in row.get("thinking_budget_forced_positions", [])):
            raise RuntimeError(f"Forced-token effective entropy is not zero: {path}")
        if metadata.get("sampling", {}).get("sampler") == "greedy":
            audit = row.get("greedy_consistency", {})
            if (audit.get("status") != "verified"
                    or audit.get("unexpected_non_argmax_positions") != []):
                raise RuntimeError(f"Unverified generation greedy choices: {path}")
        timing = row.get("uncertainty_timing", {})
        for key in ("forward_seconds", "epistemic_seconds"):
            if not isinstance(timing.get(key), (int, float)) or timing[key] < 0:
                raise RuntimeError(f"Missing per-trace timing: {path}")


def score_file(path, skip_check=False):
    import torch
    from huggingface_hub import get_token
    from scripts import calculate_uncertainties as score
    from scripts import split_responses as split
    from utils.config import EPISTEMIC_SKIP_BOUNDS, SegmentStrategy
    from utils.model_utils import get_model_type, load_model

    metadata, rows = read_artifact(path)
    if skip_check and metadata.get("sampling", {}).get("sampler") != "greedy":
        raise ValueError("The skip comparison is approved on the greedy pilot only")
    ok, exceeded = split.process_file(str(path), metadata["model"])
    if not ok or exceeded:
        raise RuntimeError("Split failed")
    model, tokenizer, device = load_model(
        metadata["model"],
        0,
        os.getenv("HF_API_TOKEN") or get_token(),
        dtype="bfloat16",
    )
    if device.type != "cuda" or model.dtype != torch.bfloat16:
        raise RuntimeError("Pilot requires CUDA with the approved bf16 scoring weights")
    if any(p.device.type != "cuda" for p in model.parameters()):
        raise RuntimeError(
            "Scoring weights were offloaded; do not infer GPU memory fit"
        )
    _, rows = read_artifact(path)
    context = score.resolve_context_mode(metadata, rows[:5], tokenizer)
    if context["mode"] != "full_prompt":
        raise RuntimeError(f"Prompt reconstruction failed: {context['reason']}")
    ok, exceeded = score.process_file(
        str(path),
        model,
        tokenizer,
        device,
        context,
        get_model_type(metadata["model"]),
        [SegmentStrategy.TOKEN],
        set(score.ALL_METRICS),
        force=False,
        epistemic_stride=1,
        epistemic_skip_bounds=EPISTEMIC_SKIP_BOUNDS if skip_check else None,
        record_timing=True,
    )
    if not ok or exceeded:
        raise RuntimeError("Scoring failed or stopped early")
    validate_scored(path, skip_check=skip_check)


def skip_comparison(reference, approximation):
    from scipy.stats import spearmanr
    from utils.stats_utils import paper_profile_features

    _, left = read_artifact(reference)
    _, right = read_artifact(approximation)
    if len(left) != len(right) or not left:
        raise RuntimeError("Skip comparison has unequal or empty row coverage")
    pairs = []
    for a, b in zip(left, right):
        if (a["index"], a["question"]) != (b["index"], b["question"]):
            raise RuntimeError("Skip comparison rows do not align")
        pairs.append(
            (
                paper_profile_features(trace_values(a, "segment_epistemics")),
                paper_profile_features(trace_values(b, "segment_epistemics")),
            )
        )
    values = {}
    for name in FEATURE_NAMES:
        if any(name not in a or name not in b for a, b in pairs):
            values[name] = {"rank_correlation": None, "status": "inconclusive"}
            continue
        a, b = [x[0][name] for x in pairs], [x[1][name] for x in pairs]
        corr = (
            None
            if len(set(a)) < 2 or len(set(b)) < 2
            else float(spearmanr(a, b).statistic)
        )
        if corr is None or not math.isfinite(corr):
            corr, status = None, "inconclusive"
        else:
            status = "pass" if corr >= 0.95 else "fail"
        values[name] = {"rank_correlation": corr, "status": status}
    return {
        "features": values,
        "all_pass": all(v["status"] == "pass" for v in values.values()),
        "enables_production_skip_rule": False,
    }


def report(manifest_path):
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if manifest["state"] == "complete":
        if [item["spec"] for item in manifest["artifacts"]] != manifest["planned"]:
            raise RuntimeError(
                "Completed manifest does not cover the planned conditions"
            )
        if any(
            item["spec"]["skip_check"] and not item.get("skip_file")
            for item in manifest["artifacts"]
        ):
            raise RuntimeError("Completed main phase lacks its skip comparison")
    output = {"phase": manifest["phase"], "state": manifest["state"], "artifacts": []}
    for item in manifest["artifacts"]:
        path = manifest_path.parent / item["file"]
        effective = item.get("effective_spec", item["spec"])
        if manifest.get("budget_policy") == BUDGET_POLICY:
            decision = item["budget_decision"]
            first = manifest_path.parent / decision["first_pass_file"]
            validate_generation(first, item["spec"])
            first_meta, first_rows = read_artifact(first)
            count = sum(bool(r["truncated"]) for r in first_rows)
            wanted = dict(item["spec"])
            if count * 4 > len(first_rows):
                wanted["max_new_tokens"] = 4096
            if (decision != {"policy": BUDGET_POLICY, "first_pass_file": first.name,
                             "truncated": count, "rows": len(first_rows),
                             "regenerated": count * 4 > len(first_rows)} or effective != wanted):
                raise RuntimeError("Budget decision differs from the approved per-condition rule")
            if decision["regenerated"]:
                later_meta, later_rows = read_artifact(path)
                validate_same_generation_inputs(first_meta, first_rows, later_meta, later_rows)
        validate_generation(path, effective)
        validate_scored(path)
        metadata, rows = read_artifact(path)
        ginis = [v for r in rows for v in trace_values(r, "segment_ginis")]
        count = len(rows)
        generation_passes = [metadata]
        if manifest.get("budget_policy") == BUDGET_POLICY and item["budget_decision"]["regenerated"]:
            generation_passes.insert(0, first_meta)
        summary = {
            "file": item["file"],
            "max_new_tokens": effective["max_new_tokens"],
            "answer_budget": effective["answer_budget"],
            "budget_decision": item.get("budget_decision"),
            "rows": count,
            "accuracy_provisional": sum(bool(r["is_correct"]) for r in rows) / count,
            "truncated_fraction": sum(bool(r["truncated"]) for r in rows) / count,
            "thinking_budget_limit_fraction": sum("thinking_budget" in r["truncation_reasons"] for r in rows) / count,
            "total_length_limit_fraction": sum("total_length" in r["truncation_reasons"] for r in rows) / count,
            "reasoning_near_certain_fraction": sum(v < 0.01 * 0.99 for v in ginis)
            / len(ginis),
            "engine_startup_seconds": metadata.get("engine_startup_seconds"),
            "generation_seconds_per_trace_batch_amortised": metadata["generate_seconds"]
            / count,
            "generation_seconds_all_passes": sum(p["generate_seconds"] for p in generation_passes),
            "engine_startup_seconds_all_passes": (
                sum(p["engine_startup_seconds"] for p in generation_passes)
                if all(p.get("engine_startup_seconds") is not None for p in generation_passes) else None
            ),
        }
        for stage in ("forward", "epistemic"):
            summary[f"mean_{stage}_seconds_per_trace"] = (
                sum(r["uncertainty_timing"][f"{stage}_seconds"] for r in rows) / count
            )
        if item.get("skip_file"):
            skip = manifest_path.parent / item["skip_file"]
            validate_scored(skip, skip_check=True)
            summary["skip_comparison"] = skip_comparison(path, skip)
        output["artifacts"].append(summary)
    output["limits"] = [
        "Accuracy uses existing numeric/string labels; the approved judge is not implemented.",
        "Generation time is batch-amortised, not individual request latency.",
        "Near-certain share uses reasoning tokens only: p(1-p) < 0.0099.",
        "Scoring replays saved generation token IDs; raw scoring-backend NLL checks remain diagnostic.",
        "This report never enables the production skip rule.",
    ]
    output["budget_policy"] = manifest.get("budget_policy", "unrecorded_legacy")
    return output


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run(phase, model, output_dir, resume=False):
    specs = plan(phase, model)
    import torch
    from utils.vllm_utils import _accepts, _load_vllm

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU: plan only; no CPU fallback for the pilot")
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    _, sampling_params, _, _ = _load_vllm()
    if any(
        s["model"].startswith(("qwen3", "deepseek")) for s in specs
    ) and not _accepts(sampling_params, "thinking_token_budget"):
        raise RuntimeError(
            "Installed vLLM cannot keep the approved thinking/answer budgets"
        )
    output_dir = Path(output_dir).resolve()
    if not resume:
        output_dir.mkdir(parents=True, exist_ok=False)
    elif not output_dir.is_dir():
        raise RuntimeError("Resume requires an existing pilot output directory")
    source_hashes = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ("utils", "scripts")
        for p in (ROOT / folder).rglob("*")
        if p.suffix in (".py", ".sh")
    }
    attempt = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "ucloud_job_id": os.getenv("UCLOUD_JOB_ID"),
        "source_sha256": source_hashes,
    }
    manifest_path = output_dir / "manifest.json"
    if resume:
        manifest = json.loads(manifest_path.read_text())
        if (manifest.get("phase") != phase or manifest.get("planned") != specs
                or manifest.get("budget_policy") != BUDGET_POLICY):
            raise RuntimeError("Resume plan differs from the saved approved plan")
        manifest.update(state="running")
        manifest.pop("error", None)
        manifest.pop("finished_at", None)
        manifest.setdefault("attempts", []).append(attempt)
    else:
        manifest = {
            "phase": phase,
            "state": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "ucloud_job_id": os.getenv("UCLOUD_JOB_ID"),
            "git_head": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "source_sha256": source_hashes,
            "python": sys.version,
            "packages": {
                d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
            },
            "cuda_build": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(),
            "cuda_visible_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
            "planned": specs,
            "budget_policy": BUDGET_POLICY,
            "commands": [],
            "artifacts": [],
            "attempts": [attempt],
        }
    write_json(manifest_path, manifest)

    def command(args):
        log = output_dir / f"command-{len(manifest['commands']) + 1:02d}.log"
        record = {"args": args, "log": log.name, "attempt": len(manifest["attempts"])}
        manifest["commands"].append(record)
        write_json(manifest_path, manifest)
        start = time.perf_counter()
        with log.open("w") as stream:
            proc = subprocess.Popen(
                [sys.executable, "-u", *args],
                cwd=ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
            record.update(pid=proc.pid, started_at=datetime.now(timezone.utc).isoformat())
            write_json(manifest_path, manifest)
            try:
                returncode = proc.wait()
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
        record.update(returncode=returncode, seconds=time.perf_counter() - start)
        write_json(manifest_path, manifest)
        if returncode:
            raise RuntimeError(f"Command failed ({returncode}); see {log}")

    try:
        for spec in specs:
            def record_budget(decision):
                manifest.setdefault("budget_decisions", {})[decision["first_pass_file"]] = decision
                write_json(manifest_path, manifest)
            path, effective, budget_decision = prepare_generation(spec, output_dir, command, record_budget)
            filename = str(path.relative_to(output_dir))
            try:
                validate_scored(path)
            except RuntimeError:
                command(["scripts/extended_pilot.py", "score", str(path)])
                validate_scored(path)
            item = next((a for a in manifest["artifacts"] if a["spec"] == spec), None)
            if item is None:
                item = {"file": filename, "spec": spec}
                manifest["artifacts"].append(item)
            item.update(effective_spec=effective, budget_decision=budget_decision)
            write_json(manifest_path, manifest)
            if spec["skip_check"]:
                from utils.io_utils import load_results, save_results

                skip = path.with_name(path.stem + "_skip-check.pkl")
                if not skip.exists() and not save_results(load_results(str(path)), str(skip)):
                    raise RuntimeError("Cannot preserve a separate skip-check copy")
                validate_generation(skip, effective)
                try:
                    validate_scored(skip, skip_check=True)
                except RuntimeError:
                    command(
                        ["scripts/extended_pilot.py", "score", str(skip), "--skip-check"]
                    )
                    validate_scored(skip, skip_check=True)
                item["skip_file"] = str(skip.relative_to(output_dir))
                write_json(manifest_path, manifest)
        manifest["state"] = "complete"
        write_json(manifest_path, manifest)
        write_json(output_dir / "report.json", report(manifest_path))
    except BaseException as exc:
        manifest.update(state="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(manifest_path, manifest)
        raise
    finally:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(manifest_path, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run"):
        sub = commands.add_parser(name)
        sub.add_argument(
            "--phase", choices=("main", "timing", "repeats"), required=True
        )
        sub.add_argument("--model", choices=("qwen3-0.6b", *TIMING_MODELS))
        if name == "run":
            sub.add_argument("--output-dir", required=True)
            sub.add_argument("--resume", action="store_true",
                             help="Continue saved conditions and per-row checkpoints without regeneration")
    sub = commands.add_parser("score")
    sub.add_argument("path")
    sub.add_argument("--skip-check", action="store_true")
    sub = commands.add_parser("report")
    sub.add_argument("manifest")
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps(plan(args.phase, args.model), indent=2))
    elif args.command == "run":
        run(args.phase, args.model, args.output_dir, args.resume)
    elif args.command == "score":
        score_file(args.path, args.skip_check)
    else:
        print(json.dumps(report(args.manifest), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
