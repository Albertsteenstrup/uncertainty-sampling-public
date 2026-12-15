from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hashlib
import json
import math
from pathlib import Path
import tempfile
import os
import time
from utils.production_locks import directory_lease
from utils.production_lineage import code_matches

MODELS = ("qwen2.5-0.5b", "qwen3-0.6b", "llama-3.2-1b",
          "deepseek-r1-distill-qwen-1.5b", "granite-4.2-3b")
DATASETS = {"gsm8k": 1319, "math-500": 500}
SAMPLERS = ("greedy", "topp0.95-t0.6", "topp0.95-t1.0", "topp0.95-t1.5",
            "nocut-t0.6", "minp0.1-t1.5")
FULL_SETTINGS = SAMPLERS[:2]
PROTOCOL = "production_exact_inputs_v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=True, default=str).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix="." + path.name)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, allow_nan=False, default=str)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


@contextmanager
def locked(path):
    with directory_lease(path) as lease:
        yield lease


@contextmanager
def wait_locked(path, deadline):
    with directory_lease(path, deadline) as lease:
        yield lease


def metadata_path(path):
    return Path(path).with_name(Path(path).stem + "_metadata.json")


def code_hashes():
    root = Path(__file__).resolve().parents[1]
    return {str(p.relative_to(root)): file_hash(p)
            for p in sorted([*root.joinpath("utils").glob("*.py"),
                             *root.joinpath("scripts").glob("*.py")])}


def committed_path(path):
    pointer = Path(path).with_suffix(".checkpoint.json")
    if not pointer.exists():
        return Path(path)
    commit = json.loads(pointer.read_text())
    physical = Path(commit["artifact"]["file"])
    if (commit.get("protocol") != PROTOCOL or physical.resolve().parent !=
            Path(path).resolve().parent / ("." + Path(path).stem + ".checkpoints")
            or artifact_identity(physical) != commit["artifact"]):
        raise RuntimeError("Committed checkpoint is corrupt or belongs elsewhere")
    return physical


def checkpoint_chunk(path, metadata, rows):
    path = Path(path)
    with locked(path.with_suffix(".checkpoint.lock")):
        directory = path.parent / ("." + path.stem + ".checkpoints")
        directory.mkdir(parents=True, exist_ok=True)
        import uuid
        physical = directory / (uuid.uuid4().hex + ".pkl")
        save_artifact(physical, metadata, rows)
        write_json(path.with_suffix(".checkpoint.json"),
                   {"protocol": PROTOCOL, "artifact": artifact_identity(physical)})
    return True


def artifact_identity(path):
    physical = committed_path(path)
    return {"file": str(Path(path).resolve()), "sha256": file_hash(physical),
            "metadata_sha256": file_hash(metadata_path(physical))}


def require_artifact(identity):
    if artifact_identity(identity["file"]) != identity:
        raise RuntimeError("Source artifact or metadata changed")


def read_artifact(path):
    from utils.io_utils import load_results
    data = load_results(str(committed_path(path)))
    if not data or data.get("results") is None:
        raise RuntimeError(f"Unreadable artifact: {path}")
    frame = data["results"]
    rows = frame.to_dict("records") if hasattr(frame, "to_dict") else frame
    return data["metadata"], rows


def save_artifact(path, metadata, rows):
    import pandas as pd
    from utils.io_utils import save_results
    if not save_results({"metadata": metadata, "results": pd.DataFrame(rows, dtype=object)}, str(path)):
        raise RuntimeError(f"Cannot checkpoint {path}")


def frozen_inputs(dataset, rows):
    from utils.prompts import PROMPT_VERSION, build_prompt
    ids = []
    for row in rows:
        if (type(row.get("index")) is not int or row["index"] < 0
                or row.get("task_type") not in ("math", "math_boxed")
                or row.get("prompt") != build_prompt(row["question"], row["task_type"],
                                                    reference_answer=row["ground_truth"])):
            raise ValueError("Frozen input differs from the approved prompt/identity contract")
        ids.append(row["index"])
    if not rows or len(set(ids)) != len(ids):
        raise ValueError("Empty or duplicate question identities")
    value = {"protocol": PROTOCOL, "dataset": dataset, "prompt_version": PROMPT_VERSION,
             "rows": rows}
    return {**value, "inputs_sha256": digest(value)}


def load_frozen_inputs(path, dataset=None):
    value = json.loads(Path(path).read_text())
    rebuilt = frozen_inputs(value["dataset"], value["rows"])
    if value != rebuilt or (dataset and value["dataset"] != dataset):
        raise RuntimeError("Frozen question/prompt inputs changed")
    return value


def make_manifest(catalogs, root, *, models=MODELS, chunk_size=16, verification=False,
                  condition_ids=None):
    from utils.prompts import PROMPT_VERSION
    from utils.reasoning_types import DEFAULT_MAX_NEW_TOKENS, DEFAULT_ANSWER_BUDGET
    if (type(chunk_size) is not int or chunk_size < 1 or not models
            or len(set(models)) != len(models) or not set(models) <= set(MODELS)):
        raise ValueError("Unsupported model or invalid scheduling chunk size")
    if set(catalogs) != set(DATASETS):
        raise ValueError("This stage requires exactly GSM8K and MATH-500 catalogs")
    checked = {}
    for dataset, catalog in catalogs.items():
        if catalog != frozen_inputs(dataset, catalog["rows"]) or len(catalog["rows"]) != DATASETS[dataset]:
            raise ValueError("Production requires the complete frozen approved benchmark")
        if [r["index"] for r in catalog["rows"]] != list(range(DATASETS[dataset])):
            raise ValueError("Dataset order differs from the fixed approved order")
        checked[dataset] = catalog
    root = str(Path(root).resolve())
    conditions = []
    for model in models:
        for dataset, catalog in checked.items():
            for sampler in (FULL_SETTINGS if verification else SAMPLERS):
                n = 2 if verification else (DATASETS[dataset] if sampler in FULL_SETTINGS else 500)
                rows = catalog["rows"][:n]
                cid = f"{model}_{dataset}_{sampler}"
                conditions.append({"id": cid, "model": model, "dataset": dataset,
                    "sampler": sampler, "question_ids": [r["index"] for r in rows],
                    "epistemic_ids": [r["index"] for r in rows[:500]],
                    "input_sha256": frozen_inputs(dataset, rows)["inputs_sha256"],
                    "directory": str(Path(root) / cid),
                    "epistemic_status": "memory_evidence_required" if model.startswith("deepseek") else "enabled"})
    selection = None
    if condition_ids is not None:
        selection = list(condition_ids)
        if (not selection or len(set(selection)) != len(selection)
                or not set(selection) <= {c["id"] for c in conditions}):
            raise ValueError("Select unique conditions from the approved matrix")
        conditions = [c for c in conditions if c["id"] in selection]
        selection = [c["id"] for c in conditions]
    value = {"protocol": PROTOCOL, "root": root,
             "purpose": "verification" if verification else "production_preparation",
             "models": list(models), "chunk_size": chunk_size, "prompt_version": PROMPT_VERSION,
             "settings": {"max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
                          "answer_budget": DEFAULT_ANSWER_BUDGET,
                          "budget_policy": "per_condition_over_quarter_v1",
                          "scoring_dtype": "bfloat16", "epistemic_stride": 1,
                          "epistemic_skip_rule": False, "seed": 1234},
             "catalogs": {k: v["inputs_sha256"] for k, v in checked.items()},
             "conditions": conditions}
    if selection is not None:
        value["condition_selection"] = selection
    return {**value, "manifest_sha256": digest(value)}


def check_manifest(manifest):
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    if manifest.get("protocol") != PROTOCOL or digest(body) != manifest.get("manifest_sha256"):
        raise RuntimeError("Manifest changed or has an unsupported protocol")
    return manifest


def generation_digest(row):
    return digest({k: v for k, v in row.items() if k not in
        {"segmentations", "reasoning_trace", "final_answer", "split_result",
         "uncertainty_settings_sha256", "token_replay", "effective_entropy_constraints",
         "uncertainty_timing", "production_row_id"}})


def validate_generation(path, condition, inputs, budget):
    from utils.dataset_utils import prompt_set_fingerprint
    from utils.sampling import get_sampler
    meta, rows = read_artifact(path)
    if (inputs["inputs_sha256"] != condition["input_sha256"]
            or [r["index"] for r in inputs["rows"]] != condition["question_ids"]
            or meta.get("model") != condition["model"] or meta.get("dataset") != condition["dataset"]
            or meta.get("sampling") != get_sampler(condition["sampler"]).provenance()
            or meta.get("max_new_tokens") != budget
            or meta.get("answer_budget") != 1024
            or meta.get("prompt_set_sha256") != prompt_set_fingerprint([r["prompt"] for r in inputs["rows"]])
            or len(rows) != len(inputs["rows"])):
        raise RuntimeError("Generation metadata or coverage differs from frozen plan")
    keys = ("index", "question", "ground_truth", "reference_answer", "prompt")
    for planned, row in zip(inputs["rows"], rows):
        if (any(row.get(k) != planned.get(k) for k in keys)
                or not row.get("prompt_token_ids") or not row.get("output_token_ids")
                or type(row.get("truncated")) is not bool):
            raise RuntimeError("Generation identity, exact IDs or truncation evidence is incomplete")
    return meta, rows


def phase_metrics(phase):
    from utils.uncertainty import TOKEN_METRIC_KEYS
    if phase == "forward":
        return set(TOKEN_METRIC_KEYS) - {"epistemic"}
    if phase == "epistemic":
        return {"epistemic"}
    raise ValueError("Unknown scoring phase")


def expected_scoring_settings(metadata, phase):
    from utils.config import DATASET_CONFIGS
    from utils.prompts import PROMPT_VERSION
    from utils.sampling import ENTROPY_CONVENTION, get_sampler
    from utils.uncertainty import EFFECTIVE_ENTROPY_CONSTRAINTS
    metrics = phase_metrics(phase)
    sampler = get_sampler(metadata["sampling"]["sampler"])
    if metadata["sampling"] != sampler.provenance():
        raise RuntimeError("Sampler differs from the approved configuration")
    return {"per_trace_timing": True, "segment_strategies": ["token"],
            "metrics": sorted(metrics), "entropy_convention": ENTROPY_CONVENTION,
            "effective_entropy_constraints": EFFECTIVE_ENTROPY_CONSTRAINTS if phase == "forward" else None,
            "sampler_resolution": {"mode": "from_metadata", "reason": "ok", "dropped_metrics": [], "sampler": sampler.name},
            "prompt_version": PROMPT_VERSION, "top_k": 20, "window_sizes": [128, 2048],
            "tail_sizes": [128, 2048], "store_text_mapping": True, "store_segment_spans": False,
            "single_forward_pass": phase == "forward", "epistemic_stride": 1 if phase == "epistemic" else None,
            "epistemic_skip_bounds": None, "scoring_dtype": "bfloat16",
            "context": {"mode": "full_prompt", "reason": "ok", "task_type": DATASET_CONFIGS[metadata["dataset"]]["task_type"],
                        "enable_thinking": bool(metadata.get("thinking_enabled", True)), "probe_index": 0,
                        "dataset": metadata["dataset"], "dataset_source": "metadata",
                        "thinking_token_budget": metadata.get("thinking_token_budget")},
            "token_replay_version": 1, "greedy_check_distribution": "generation_raw_logprobs"}


def validate_scored_row(row, phase, expected=None, source=None, code=None):
    from utils.analysis_inputs import reasoning_token_values
    from utils.uncertainty import TOKEN_METRIC_KEYS
    from utils.io_utils import scoring_settings_digest
    settings = row.get("production_scoring_settings")
    origin = row.get("production_scoring_origin")
    if (row.get("error") or not isinstance(settings, dict)
            or not isinstance(origin, dict) or not origin.get("allocation_id")
            or not origin.get("source_sha256")
            or (expected is not None and settings != expected)
            or (source is not None and origin.get("parent") != source)
            or (code is not None and not code_matches(code, origin.get("source_sha256")))
            or row.get("uncertainty_settings_sha256") != scoring_settings_digest(settings)
            or set(settings.get("metrics", [])) != phase_metrics(phase)
            or settings.get("scoring_dtype") != "bfloat16"
            or settings.get("context", {}).get("mode") != "full_prompt"
            or (phase == "epistemic" and (settings.get("epistemic_stride") != 1
                                          or settings.get("epistemic_skip_bounds") is not None))):
        raise RuntimeError("Incomplete, failed or mismatched scoring provenance")
    for metric in phase_metrics(phase):
        key = TOKEN_METRIC_KEYS[metric]
        reasoning_token_values(row, key)
        values = row["segmentations"]["token"][key]
        if not math.isfinite(values[-1]):
            raise RuntimeError("Non-finite appended answer aggregate")
    if phase == "forward" and "segment_epistemics" in row["segmentations"]["token"]:
        raise RuntimeError("Unplanned epistemic scores in the forward population")
    replay = row.get("token_replay", {})
    if replay.get("version") != 1 or replay.get("mode") != "generation_ids":
        raise RuntimeError("Exact generated token replay is unverified")
    if phase == "forward" and row.get("effective_entropy_budget_evidence") != "verified":
        raise RuntimeError("Effective entropy budget evidence is unverified")


def prepare_chunks(parent, phase, directory, chunk_size, selected_ids):
    directory = Path(directory)
    with locked(directory / ".prepare.lock"):
        parent_id = artifact_identity(parent)
        meta, rows = read_artifact(parent)
        if phase == "epistemic":
            receipt = json.loads(Path(parent).with_suffix(".receipt.json").read_text()) if Path(parent).with_suffix(".receipt.json").exists() else {}
            if receipt.get("phase") != "forward" or receipt.get("output") != parent_id:
                raise RuntimeError("Epistemic work requires a committed complete forward parent")
            for row in rows:
                validate_scored_row(row, "forward", expected_scoring_settings(meta, "forward"))
        by_id = {r["index"]: r for r in rows}
        if len(by_id) != len(rows) or len(set(selected_ids)) != len(selected_ids) or not set(selected_ids) <= set(by_id):
            raise RuntimeError("Duplicate or unknown question identity")
        records = []
        for offset in range(0, len(selected_ids), chunk_size):
            ids = selected_ids[offset:offset + chunk_size]
            path = directory / f"{phase}-{offset // chunk_size:05d}.pkl"
            spec = {"protocol": PROTOCOL, "phase": phase, "parent": parent_id,
                    "question_ids": ids, "source_rows": {str(i): digest(by_id[i]) for i in ids},
                    "expected_settings": expected_scoring_settings(meta, phase),
                    "code_sha256": digest(code_hashes())}
            spec_path = path.with_suffix(".plan.json")
            if spec_path.exists():
                saved = json.loads(spec_path.read_text())
                if ({**saved, "code_sha256": spec["code_sha256"]} != spec
                        or not code_matches(saved["code_sha256"], spec["code_sha256"])):
                    raise RuntimeError("Chunk plan differs from existing work")
                spec = saved
            else:
                if path.exists():
                    raise RuntimeError("Unclaimed chunk file already exists")
                write_json(spec_path, spec)
            if not path.exists():
                save_artifact(path, {**deepcopy(meta), "production_chunk": spec},
                              [deepcopy(by_id[i]) for i in ids])
            elif not metadata_path(path).exists():
                _, seed = read_artifact(path)
                expected_rows = [deepcopy(by_id[i]) for i in ids]
                if [digest(r) for r in seed] != [digest(r) for r in expected_rows]:
                    raise RuntimeError("Incomplete seed differs from its verified parent")
                write_json(metadata_path(path), {**deepcopy(meta), "production_chunk": spec})
            records.append(str(path))
        return records


def validate_chunk(path, *, require_complete=True):
    spec = json.loads(Path(path).with_suffix(".plan.json").read_text())
    if not code_matches(spec["code_sha256"], digest(code_hashes())):
        raise RuntimeError("Chunk was prepared under different source code")
    require_artifact(spec["parent"])
    meta, rows = read_artifact(path)
    if meta.get("production_chunk") != spec or [r.get("index") for r in rows] != spec["question_ids"]:
        raise RuntimeError("Chunk identity or row coverage changed")
    parent_meta, parent_rows = read_artifact(spec["parent"]["file"])
    original = {r["index"]: r for r in parent_rows}
    if (spec.get("protocol") != PROTOCOL or len(set(spec["question_ids"])) != len(spec["question_ids"])
            or not set(spec["question_ids"]) <= set(original)
            or spec["source_rows"] != {str(i): digest(original[i]) for i in spec["question_ids"]}
            or spec["expected_settings"] != expected_scoring_settings(parent_meta, spec["phase"])):
        raise RuntimeError("Chunk plan differs from its original parent and scoring contract")
    for row in rows:
        source = original[row["index"]]
        allowed = {"segmentations", "token_replay", "effective_entropy_constraints",
                   "uncertainty_settings_sha256", "uncertainty_timing",
                   "production_scoring_settings", "production_scoring_origin", "greedy_invariant_violations",
                   "greedy_consistency", "scored_token_count", "production_stages", "baselines"}
        if any(digest(row.get(k)) != digest(v) for k, v in source.items() if k not in allowed):
            raise RuntimeError("Chunk changed its source response")
        if spec["phase"] == "epistemic":
            if (row.get("production_stages", {}).get("forward") != source.get("production_stages", {}).get("forward")
                    or digest(row.get("baselines")) != digest(source.get("baselines"))):
                raise RuntimeError("Epistemic scoring changed prior forward evidence")
            for key, values in source.get("segmentations", {}).get("token", {}).items():
                if key != "segment_epistemics" and row.get("segmentations", {}).get("token", {}).get(key) != values:
                    raise RuntimeError("Epistemic scoring changed prior forward values")
        settings = row.get("production_scoring_settings")
        if (not require_complete and isinstance(settings, dict)
                and set(settings.get("metrics", [])) == phase_metrics(spec["phase"])):
            if not Path(path).with_suffix(".checkpoint.json").exists():
                raise RuntimeError("Scored row has no committed checkpoint")
            validate_scored_row(row, spec["phase"], spec["expected_settings"], spec["parent"], spec["code_sha256"])
        if require_complete:
            if not Path(path).with_suffix(".checkpoint.json").exists():
                raise RuntimeError("Scored row has no committed checkpoint")
            validate_scored_row(row, spec["phase"], spec["expected_settings"], spec["parent"], spec["code_sha256"])
    return spec, meta, rows


def merge_chunks(parent, paths, phase, selected_ids, destination):
    destination = Path(destination)
    with locked(destination.with_suffix(".lock")):
        parent_id = artifact_identity(parent)
        meta, original = read_artifact(parent)
        received, receipts = {}, []
        for path in paths:
            with locked(Path(path).with_suffix(".checkpoint.lock")):
                spec, _, rows = validate_chunk(path)
                identity = artifact_identity(path)
            if spec["parent"] != parent_id or spec["phase"] != phase:
                raise RuntimeError("Chunk belongs to another source or stage")
            for row in rows:
                if row["index"] in received:
                    raise RuntimeError("Duplicate response across chunks")
                received[row["index"]] = row
            receipts.append(identity)
        if len(set(selected_ids)) != len(selected_ids) or set(received) != set(selected_ids):
            raise RuntimeError("Scoring merge has missing or unexpected responses")
        rows = [deepcopy(received.get(r["index"], r)) for r in original]
        receipt = {"protocol": PROTOCOL, "phase": phase, "parent": parent_id,
                   "chunks": receipts, "question_ids": selected_ids,
                   "row_digests": [digest(r) for r in rows]}
        receipt_path = destination.with_suffix(".receipt.json")
        if destination.exists():
            saved = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
            meta_existing, rows_existing = read_artifact(destination)
            if not metadata_path(destination).exists() and not saved:
                if [digest(r) for r in rows_existing] != receipt["row_digests"]:
                    raise RuntimeError("Incomplete merged artifact differs from verified chunks")
                write_json(metadata_path(destination), {**deepcopy(meta), "production_merge": receipt})
                meta_existing, rows_existing = read_artifact(destination)
            if ((saved and (saved.get("output") != artifact_identity(destination)
                            or {k: v for k, v in saved.items() if k != "output"} != receipt))
                    or meta_existing.get("production_merge") != receipt
                    or [digest(r) for r in rows_existing] != receipt["row_digests"]):
                raise RuntimeError("Refusing to replace an existing different merged artifact")
            if not saved:
                write_json(receipt_path, {**receipt, "output": artifact_identity(destination)})
            return artifact_identity(destination)
        save_artifact(destination, {**deepcopy(meta), "production_merge": receipt}, rows)
        write_json(receipt_path, {**receipt, "output": artifact_identity(destination)})
        return artifact_identity(destination)
