#!/usr/bin/env python3
"""Run generation and uncertainty scoring."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.production_lineage import source_lineage
from utils.production_plan import (
    MODELS, DATASETS, PROTOCOL, artifact_identity, check_manifest, digest,
    file_hash, frozen_inputs, load_frozen_inputs, locked, make_manifest,
    merge_chunks, phase_metrics, prepare_chunks, read_artifact, save_artifact,
    validate_chunk, validate_generation, validate_scored_row, write_json,
    checkpoint_chunk, code_hashes,
    metadata_path,
    wait_locked,
)

REPO = Path(__file__).resolve().parents[1]


def source_hashes():
    return code_hashes()


def load_manifest(path):
    path = Path(path).resolve()
    manifest = check_manifest(json.loads(path.read_text()))
    sources = json.loads(path.with_suffix(".sources.json").read_text())
    if sources != source_hashes():
        lineage = source_lineage()
        if (not lineage or sources != lineage["base_sources"]
                or lineage["manifest_sha256"] != manifest["manifest_sha256"]
                or lineage["condition"] != manifest.get("condition_selection", [None])[0]):
            raise RuntimeError("Executed source differs from prepared source; prepare a new manifest")
    catalogs = {d: load_frozen_inputs(path.parent / f"{d}.catalog.json", d) for d in DATASETS}
    rebuilt = make_manifest(catalogs, manifest["root"], models=manifest["models"],
                            chunk_size=manifest["chunk_size"],
                            verification=manifest["purpose"] == "verification",
                            condition_ids=manifest.get("condition_selection"))
    if manifest != rebuilt:
        raise RuntimeError("Manifest does not implement the approved scientific matrix")
    return manifest, catalogs


def select_condition(manifest, name):
    matches = [c for c in manifest["conditions"] if c["id"] == name]
    if len(matches) != 1:
        raise ValueError("Name exactly one condition from the manifest")
    return matches[0]


def call(command, deadline, lease=None, peer_directory=None):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Task deadline reached")
    print(json.dumps({"command": command, "started_unix": time.time()}), flush=True)
    before_exec = None
    if sys.platform == "linux":
        import ctypes
        import shutil
        timeout = shutil.which("timeout")
        if timeout is None:
            raise RuntimeError("A bounded GNU timeout supervisor is required")
        command = [timeout, "--kill-after=10s", f"{remaining}s", *command]
        libc = ctypes.CDLL(None, use_errno=True)
        parent_pid = os.getpid()
        def before_exec():
            if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
                os._exit(126)
            if os.getppid() != parent_pid:
                os.kill(os.getpid(), signal.SIGTERM)
    process = subprocess.Popen(command, cwd=REPO, start_new_session=True,
                               pass_fds=(() if lease is None else (lease,)), preexec_fn=before_exec)
    try:
        while process.poll() is None:
            if peer_directory is not None:
                for state_path in Path(peer_directory).glob("worker-*.json"):
                    if json.loads(state_path.read_text()).get("state") == "failed":
                        raise RuntimeError(f"Peer worker failed: {state_path.name}")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Task deadline reached")
            try:
                process.wait(timeout=min(1, remaining))
            except subprocess.TimeoutExpired:
                pass
        result = process.wait(timeout=0)
        if result == 124 or (result == 137 and time.monotonic() >= deadline):
            raise TimeoutError("Independent process supervisor reached the fixed deadline")
        if result:
            raise RuntimeError(f"Pipeline command failed with exit {result}")
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def checked_generation(path, condition, inputs, budget):
    from scripts.extended_pilot import validate_generation as validate_pilot_generation
    result = validate_generation(path, condition, inputs, budget)
    validate_pilot_generation(path, {**condition, "expected_rows": len(inputs["rows"]),
                                    "max_new_tokens": budget, "answer_budget": 1024,
                                    "n": 1, "questions": len(inputs["rows"])})
    return result


def generate_condition(manifest, catalogs, condition, deadline):
    folder = Path(condition["directory"])
    folder.mkdir(parents=True, exist_ok=True)
    with locked(folder / ".generation.lock") as lease:
        inputs = frozen_inputs(condition["dataset"],
             [r for r in catalogs[condition["dataset"]]["rows"] if r["index"] in condition["question_ids"]])
        if inputs["inputs_sha256"] != condition["input_sha256"]:
            raise RuntimeError("Generation inputs differ from manifest")
        prepared = folder / "inputs.json"
        if prepared.exists() and json.loads(prepared.read_text()) != inputs:
            raise RuntimeError("Prepared generation inputs changed")
        write_json(prepared, inputs)
        decision_path = folder / "generation.json"
        if decision_path.exists():
            recorded = json.loads(decision_path.read_text())
            if (recorded.get("manifest") != manifest["manifest_sha256"]
                    or recorded.get("condition") != condition["id"]):
                raise RuntimeError("Existing generation belongs to a different plan")
            from utils.production_plan import require_artifact
            for attempt in recorded["attempts"]:
                require_artifact(attempt["artifact"])
        attempts = []
        for budget, subfolder in ((3072, "generation"), (4096, "generation4096")):
            path = folder / subfolder / (condition["id"] + ".pkl")
            if not path.exists():
                state_path = path.with_suffix(".attempt.json")
                if state_path.exists():
                    raise RuntimeError("Prior generation failed or ended without a verified artifact; automatic retry is blocked")
                write_json(state_path, {"state": "running", "budget": budget})
                try:
                    call([sys.executable, "scripts/reasoning.py", "--model", condition["model"],
                          "--dataset", condition["dataset"], "--sampler", condition["sampler"],
                          "--sample_size", str(len(inputs["rows"])), "--prepared-inputs", str(prepared),
                          "--max_new_tokens", str(budget), "--answer_budget", "1024",
                          "--data_dir", str(path.parent)], deadline, lease)
                except BaseException as exc:
                    write_json(state_path, {"state": "blocked", "budget": budget, "error": str(exc)})
                    raise
            meta, rows = checked_generation(path, condition, inputs, budget)
            attempts.append({"artifact": artifact_identity(path), "budget": budget,
                             "truncated": sum(r["truncated"] for r in rows), "rows": len(rows)})
            escalation = attempts[0]["truncated"] * 4 > attempts[0]["rows"]
            decision = {"protocol": PROTOCOL, "manifest": manifest["manifest_sha256"],
                        "condition": condition["id"], "attempts": attempts,
                        "regenerated": escalation, "effective": artifact_identity(path)}
            write_json(folder / "generation.json", decision)
            if budget == 4096 or not escalation:
                return path


def generation_source(manifest, condition):
    folder = Path(condition["directory"])
    decision = json.loads((folder / "generation.json").read_text())
    if (decision.get("manifest") != manifest["manifest_sha256"]
            or decision.get("condition") != condition["id"]):
        raise RuntimeError("Generation belongs to a different manifest")
    inputs = load_frozen_inputs(folder / "inputs.json", condition["dataset"])
    from utils.production_plan import require_artifact
    for attempt in decision["attempts"]:
        require_artifact(attempt["artifact"])
        _, rows = checked_generation(attempt["artifact"]["file"], condition, inputs, attempt["budget"])
        if attempt["rows"] != len(rows) or attempt["truncated"] != sum(r["truncated"] for r in rows):
            raise RuntimeError("Saved truncation decision differs from generated rows")
    attempts = decision["attempts"]
    escalation = attempts[0]["truncated"] * 4 > attempts[0]["rows"]
    if ([a["budget"] for a in attempts] != ([3072, 4096] if escalation else [3072])
            or decision.get("regenerated") != escalation
            or decision.get("effective") != attempts[-1]["artifact"]):
        raise RuntimeError("Generation budget decision is incomplete or differs from policy")
    require_artifact(decision["effective"])
    return Path(decision["effective"]["file"])


def import_generation(manifest, catalogs, condition, sources):
    import shutil
    from utils.production_plan import require_artifact
    inputs = frozen_inputs(condition["dataset"],
        [r for r in catalogs[condition["dataset"]]["rows"] if r["index"] in condition["question_ids"]])
    if inputs["inputs_sha256"] != condition["input_sha256"]:
        raise RuntimeError("Replay inputs differ from manifest")
    checked = []
    for budget, source in zip((3072, 4096), sources):
        source = Path(source).resolve()
        identity = artifact_identity(source)
        _, rows = checked_generation(source, condition, inputs, budget)
        if any("production_scoring_settings" in r or "uncertainty_settings_sha256" in r
               or r.get("segmentations") for r in rows):
            raise RuntimeError("Import only original generation, without scores")
        checked.append((budget, source, identity, rows))
    if not checked or len(sources) > 2:
        raise ValueError("Supply the original generation and any required 4096 pass")
    escalation = sum(r["truncated"] for r in checked[0][3]) * 4 > len(checked[0][3])
    if len(checked) != (2 if escalation else 1):
        raise RuntimeError("Imported passes do not match the approved truncation policy")
    folder = Path(condition["directory"])
    with locked(folder / ".generation.lock"):
        if any(p.exists() for p in (folder / "generation.json", folder / "generation", folder / "generation4096")):
            raise RuntimeError("Replay needs a fresh condition directory")
        write_json(folder / "inputs.json", inputs)
        attempts, imports = [], []
        for budget, source, identity, rows in checked:
            require_artifact(identity)
            destination = folder / ("generation" if budget == 3072 else "generation4096") / (condition["id"] + ".pkl")
            destination.parent.mkdir()
            shutil.copyfile(source, destination)
            shutil.copyfile(metadata_path(source), metadata_path(destination))
            copied = artifact_identity(destination)
            if {k:v for k,v in copied.items() if k != "file"} != {k:v for k,v in identity.items() if k != "file"}:
                raise RuntimeError("Imported bytes differ from immutable generation")
            attempts.append({"artifact": copied, "budget": budget,
                             "truncated": sum(r["truncated"] for r in rows), "rows": len(rows)})
            imports.append({"source": identity, "copy": copied})
        write_json(folder / "generation.json", {"protocol": PROTOCOL,
            "manifest": manifest["manifest_sha256"], "condition": condition["id"],
            "attempts": attempts, "regenerated": escalation, "effective": attempts[-1]["artifact"]})
        write_json(folder / "generation-import.json", {"imports": imports,
            "original_generation_hardware_preserved": True, "scores_or_labels_imported": False})
    return generation_source(manifest, condition)


def prepare_phase(manifest, condition, phase):
    folder = Path(condition["directory"])
    generation = generation_source(manifest, condition)
    if phase == "forward":
        parent = folder / "split.pkl"
        with locked(folder / ".split.lock"):
            from scripts.split_responses import process_entry
            meta, rows = read_artifact(generation)
            split_rows = []
            for row in rows:
                result = process_entry(row, condition["model"])
                if result and result.get("error"):
                    raise RuntimeError(result["error"])
                split_rows.append({**deepcopy(row), **(result or {})})
            if not parent.exists():
                save_artifact(parent, {**meta, "production_generation": artifact_identity(generation)}, split_rows)
            else:
                meta, rows = read_artifact(parent)
                if not metadata_path(parent).exists() and [digest(r) for r in rows] == [digest(r) for r in split_rows]:
                    original_meta = read_artifact(generation)[0]
                    write_json(metadata_path(parent), {**original_meta, "production_generation": artifact_identity(generation)})
                    meta, rows = read_artifact(parent)
                if (meta.get("production_generation") != artifact_identity(generation)
                        or [digest(r) for r in rows] != [digest(r) for r in split_rows]):
                    raise RuntimeError("Split checkpoint differs from generation")
        ids = condition["question_ids"]
    else:
        parent = folder / "forward.pkl"
        if condition["epistemic_status"] != "enabled":
            raise RuntimeError("DeepSeek production epistemic scoring needs memory-fit evidence; no known-failure retry")
        if not parent.with_suffix(".receipt.json").exists():
            raise RuntimeError("Complete forward merge is required before epistemic scoring")
        forward_paths = prepare_phase(manifest, condition, "forward")
        merge_chunks(folder / "split.pkl", forward_paths, "forward", condition["question_ids"], parent)
        ids = condition["epistemic_ids"]
    return prepare_chunks(parent, phase, folder / "chunks" / phase, manifest["chunk_size"], ids)


def run_chunk(path, deadline, manifest, allocation_id, peer_directory=None):
    path = Path(path).resolve()
    spec = json.loads(path.with_suffix(".plan.json").read_text())
    condition = next((c for c in manifest["conditions"]
                      if path.parent == Path(c["directory"]) / "chunks" / spec["phase"]), None)
    if condition is None:
        raise RuntimeError("Chunk is not owned by this manifest")
    if spec["phase"] == "epistemic" and condition["epistemic_status"] != "enabled":
        raise RuntimeError("DeepSeek memory-fit evidence is unresolved")
    with locked(path.with_suffix(".worker.lock")) as lease:
        spec, meta, rows = validate_chunk(path, require_complete=False)
        state = path.with_suffix(".worker.json")
        if state.exists() and json.loads(state.read_text()).get("state") == "failed":
            raise RuntimeError("Previous task error is blocked; investigate before a new attempt")
        if meta.get("uncertainty_processing", {}).get("samples_with_errors", 0):
            raise RuntimeError("A prior scoring error blocks automatic retries")
        try:
            for row in rows:
                validate_scored_row(row, spec["phase"])
        except RuntimeError:
            pass
        else:
            write_json(state, {"state": "complete", "artifact": artifact_identity(path), "reused": True})
            return
        import socket
        if not allocation_id.isdecimal():
            raise ValueError("Supply the actual UCloud allocation ID")
        probe = subprocess.run([sys.executable, "-c", """
import json, torch
from importlib.metadata import version
assert torch.cuda.is_available(), 'Actual CUDA allocation required'
print(json.dumps({'device':torch.cuda.get_device_name(),
 'visible_memory_bytes':torch.cuda.get_device_properties(0).total_memory,
 'packages':{n:version(n) for n in ('torch','transformers','vllm','pandas')},
 'torch_cuda':torch.version.cuda}))
"""], text=True, capture_output=True, check=True, timeout=min(60, max(.1, deadline-time.monotonic())))
        hardware = json.loads(probe.stdout)
        runtime = {"allocation_id": allocation_id, "hostname": socket.gethostname(),
                   **hardware,
                   "source_sha256": digest(source_hashes()),
                   "parent": spec["parent"],
                   "manifest_sha256": manifest["manifest_sha256"]}
        from scripts.calculate_uncertainties import epistemic_backward_batch_size
        if epistemic_backward_batch_size() != 1:
            raise RuntimeError("Production verification requires the original single-token gradient scorer")
        checkpoint_chunk(path, {**meta, "production_runtime": runtime}, rows)
        write_json(state, {"state": "running", "phase": spec["phase"], "pid": os.getpid()})
        try:
            call([sys.executable, "scripts/calculate_uncertainties.py", "--input-file", str(path),
                  "--metrics", *sorted(phase_metrics(spec["phase"])), "--dtype", "bfloat16",
                  "--epistemic_stride", "1", "--no-epistemic_skip_rule", "--record-timing"], deadline, lease,
                 peer_directory=peer_directory)
            validate_chunk(path)
            write_json(state, {"state": "complete", "artifact": artifact_identity(path), "reused": False})
        except (TimeoutError, subprocess.TimeoutExpired, KeyboardInterrupt, SystemExit):
            write_json(state, {"state": "interrupted", "phase": spec["phase"]})
            raise
        except Exception as exc:
            write_json(state, {"state": "failed", "error": str(exc), "phase": spec["phase"]})
            raise


def catalog_command(directory):
    from scripts.reasoning import load_raw_dataset
    from utils.config import DATASET_CONFIGS
    from utils.dataset_utils import apply_dataset_filters, order_for_sampling
    from utils.reasoning_pipeline import prepare_sample
    directory = Path(directory)
    for dataset in DATASETS:
        path = directory / f"{dataset}.catalog.json"
        if path.exists():
            load_frozen_inputs(path, dataset)
            continue
        config = DATASET_CONFIGS[dataset]
        data = load_raw_dataset(config, None)
        data, _ = apply_dataset_filters(data, config)
        data, _ = order_for_sampling(data, config)
        rows = [prepare_sample(i, row, config) for i, row in enumerate(data)]
        if len(rows) != DATASETS[dataset]:
            raise RuntimeError("Benchmark cardinality changed; refuse implicit population drift")
        write_json(path, frozen_inputs(dataset, rows))


def allocation_deadline(manifest, allocation_id, seconds):
    if not allocation_id.isdecimal() or not 0 < seconds <= 16800:
        raise ValueError("Actual allocation ID and at most 280 minutes are required")
    path = Path(manifest["root"]).parent / "allocations.json"
    lineage = source_lineage()
    if lineage is not None:
        path = path.parent.parent / lineage["attempt_id"] / "allocations.json"
    with wait_locked(path.with_suffix(".lock"), time.monotonic() + seconds):
        ledger = json.loads(path.read_text()) if path.exists() else {}
        if allocation_id not in ledger:
            if manifest["purpose"] == "verification" and len(ledger) >= 2:
                raise RuntimeError("The two approved verification reservations are already recorded")
            ledger[allocation_id] = {"started_unix": time.time(), "deadline_unix": time.time() + seconds}
            write_json(path, ledger)
        remaining = min(seconds, ledger[allocation_id]["deadline_unix"] - time.time())
        if remaining <= 0:
            raise TimeoutError("Allocation process deadline reached")
    return time.monotonic() + remaining


def wait_for(predicate, deadline, status_directory):
    while not predicate():
        for path in status_directory.glob("worker-*.json"):
            state = json.loads(path.read_text())
            if state.get("state") == "failed":
                raise RuntimeError(f"Peer worker failed: {path.name}: {state.get('error')}")
        if time.monotonic() >= deadline:
            raise TimeoutError("Stage barrier reached its fixed deadline")
        time.sleep(min(3, max(0, deadline - time.monotonic())))


def run_stages(manifest, catalogs, worker_index, worker_count, deadline, allocation_id):
    if worker_count not in (1, 2) or not 0 <= worker_index < worker_count:
        raise ValueError("Use one or two workers with distinct indices")
    coordination = Path(manifest["root"]).parent / "coordination"
    lineage = source_lineage()
    if lineage is not None:
        attempt = lineage["attempt_id"]
        if not attempt or any(ch not in "abcdefghijklmnopqrstuvwxyz0123456789-" for ch in attempt):
            raise RuntimeError("Invalid continuation attempt identity")
        coordination = coordination.with_name("coordination-" + attempt)
    coordination.mkdir(parents=True, exist_ok=True)
    with wait_locked(coordination / "plan.lock", deadline):
        plan_path = coordination / "plan.json"
        plan = {"manifest": manifest["manifest_sha256"], "worker_count": worker_count}
        if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
            raise RuntimeError("Worker count or manifest changed during a coordinated run")
        write_json(plan_path, plan)
    state_path = coordination / f"worker-{worker_index}.json"
    with locked(coordination / f"worker-{worker_index}.lock"):
        try:
            write_json(state_path, {"state": "running", "stage": "generation", "allocation_id": allocation_id})
            for i, condition in enumerate(manifest["conditions"]):
                if i % worker_count == worker_index:
                    if lineage is None:
                        generate_condition(manifest, catalogs, condition, deadline)
                    else:
                        generation_source(manifest, condition)
            generation_done = coordination / f"generation-{worker_index}.json"
            write_json(generation_done, {"manifest": manifest["manifest_sha256"]})
            wait_for(lambda: all((coordination / f"generation-{i}.json").exists()
                                 for i in range(worker_count)), deadline, coordination)
            for condition in manifest["conditions"]:
                generation_source(manifest, condition)
            for phase in ("forward", "epistemic"):
                task_path = coordination / f"{phase}-tasks.json"
                if worker_index == 0:
                    tasks, blocked = [], []
                    for condition in manifest["conditions"]:
                        if phase == "epistemic" and condition["epistemic_status"] != "enabled":
                            blocked.append({"condition": condition["id"], "reason": "memory_evidence_required"})
                            continue
                        tasks.extend(prepare_phase(manifest, condition, phase))
                    write_json(task_path, {"manifest": manifest["manifest_sha256"], "tasks": tasks, "blocked": blocked})
                wait_for(task_path.exists, deadline, coordination)
                task_plan = json.loads(task_path.read_text())
                if task_plan["manifest"] != manifest["manifest_sha256"]:
                    raise RuntimeError("Stage plan belongs to another manifest")
                write_json(state_path, {"state": "running", "stage": phase, "allocation_id": allocation_id})
                for i, task in enumerate(task_plan["tasks"]):
                    if i % worker_count == worker_index:
                        run_chunk(task, deadline, manifest, allocation_id, peer_directory=coordination)
                write_json(coordination / f"{phase}-{worker_index}.json", {"manifest": manifest["manifest_sha256"]})
                wait_for(lambda: all((coordination / f"{phase}-{i}.json").exists()
                                     for i in range(worker_count)), deadline, coordination)
                for task in task_plan["tasks"]:
                    validate_chunk(task)
                for condition in manifest["conditions"]:
                    paths = [p for p in task_plan["tasks"] if Path(p).parent.parent.parent == Path(condition["directory"])]
                    if not paths:
                        continue
                    folder = Path(condition["directory"])
                    parent = folder / ("split.pkl" if phase == "forward" else "forward.pkl")
                    ids = condition["question_ids"] if phase == "forward" else condition["epistemic_ids"]
                    if worker_index == 0:
                        merge_chunks(parent, paths, phase, ids, folder / f"{phase}.pkl")
                    else:
                        wait_for((folder / f"{phase}.receipt.json").exists, deadline, coordination)
                        receipt = json.loads((folder / f"{phase}.receipt.json").read_text())
                        if receipt["output"] != artifact_identity(folder / f"{phase}.pkl"):
                            raise RuntimeError("Published merge changed")
            write_json(state_path, {"state": "verified_work_finished", "allocation_id": allocation_id,
                                   "blocked": task_plan["blocked"], "allocation_release_verified": False})
        except (TimeoutError, KeyboardInterrupt, SystemExit):
            write_json(state_path, {"state": "interrupted", "allocation_id": allocation_id})
            raise
        except Exception as exc:
            write_json(state_path, {"state": "failed", "allocation_id": allocation_id, "error": str(exc)})
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("catalog"); p.add_argument("directory")
    p = sub.add_parser("plan"); p.add_argument("directory"); p.add_argument("--verification", action="store_true")
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--chunk-size", type=int, default=16)
    p.add_argument("--conditions", nargs="+", help="Exact approved conditions to execute in this tranche")
    for command in ("show", "generate", "prepare", "merge"):
        p = sub.add_parser(command); p.add_argument("manifest")
        if command != "show": p.add_argument("condition")
        if command in ("prepare", "merge"): p.add_argument("phase", choices=("forward", "epistemic"))
        if command == "generate": p.add_argument("--deadline-seconds", type=int, required=True)
    p = sub.add_parser("worker"); p.add_argument("manifest"); p.add_argument("chunk")
    p.add_argument("--allocation-id", required=True)
    p.add_argument("--deadline-seconds", type=int, required=True)
    p = sub.add_parser("import-generation"); p.add_argument("manifest"); p.add_argument("condition")
    p.add_argument("sources", nargs="+")
    p = sub.add_parser("run"); p.add_argument("manifest")
    p.add_argument("--allocation-id", required=True)
    p.add_argument("--worker-index", type=int, required=True)
    p.add_argument("--worker-count", type=int, choices=(1, 2), required=True)
    p.add_argument("--deadline-seconds", type=int, required=True)
    args = parser.parse_args()
    if hasattr(args, "deadline_seconds") and not 0 < args.deadline_seconds <= 16800:
        parser.error("A positive deadline of at most 280 minutes is required")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    if args.command == "catalog":
        catalog_command(args.directory); return
    if args.command == "plan":
        directory = Path(args.directory).resolve()
        catalogs = {d: load_frozen_inputs(directory / f"{d}.catalog.json", d) for d in DATASETS}
        manifest = make_manifest(catalogs, directory / "runs", models=args.models,
                                 chunk_size=args.chunk_size, verification=args.verification,
                                 condition_ids=args.conditions)
        path = directory / "manifest.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise RuntimeError("Existing manifest differs; choose a new run directory")
        source_path = path.with_suffix(".sources.json")
        if source_path.exists() and json.loads(source_path.read_text()) != source_hashes():
            raise RuntimeError("Prepared source changed; choose a new run directory")
        write_json(path, manifest); write_json(source_path, source_hashes())
        print(path); return
    if args.command == "worker":
        manifest, _ = load_manifest(args.manifest)
        deadline = allocation_deadline(manifest, args.allocation_id, args.deadline_seconds)
        run_chunk(args.chunk, deadline, manifest, args.allocation_id); return
    manifest, catalogs = load_manifest(args.manifest)
    if args.command == "run":
        deadline = allocation_deadline(manifest, args.allocation_id, args.deadline_seconds)
        run_stages(manifest, catalogs, args.worker_index, args.worker_count, deadline, args.allocation_id)
        return
    if args.command == "show":
        print("Purpose:", manifest["purpose"], " Manifest:", manifest["manifest_sha256"])
        print("Condition | generation questions | forward questions | epistemic questions | status")
        for c in manifest["conditions"]:
            print(c["id"], len(c["question_ids"]), len(c["question_ids"]), len(c["epistemic_ids"]), c["epistemic_status"], sep=" | ")
        return
    condition = select_condition(manifest, args.condition)
    if args.command == "import-generation":
        print(import_generation(manifest, catalogs, condition, args.sources))
    elif args.command == "generate":
        print(generate_condition(manifest, catalogs, condition, time.monotonic() + args.deadline_seconds))
    elif args.command == "prepare":
        print("\n".join(prepare_phase(manifest, condition, args.phase)))
    else:
        paths = prepare_phase(manifest, condition, args.phase)
        folder = Path(condition["directory"])
        parent = folder / ("split.pkl" if args.phase == "forward" else "forward.pkl")
        ids = condition["question_ids"] if args.phase == "forward" else condition["epistemic_ids"]
        print(json.dumps(merge_chunks(parent, paths, args.phase, ids, folder / f"{args.phase}.pkl")))


if __name__ == "__main__":
    main()
