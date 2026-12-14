#!/usr/bin/env python3

import argparse
import os
import sys
from datetime import datetime

from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import MODEL_PATHS, get_model_family
from utils.io_utils import check_runtime_limit, find_files, load_results, save_results
from utils.text_parsing import split_response


def process_entry(
    entry: dict,
    model_name: str,
    force: bool = False,
    debug: bool = False,
) -> dict | None:
    response = entry.get("model_response", "")

    if not response:
        return {"error": "Missing response", "split_result": {"success": False}}

    existing_split = entry.get("split_result")
    if existing_split is not None and not force:
        return None

    split_result = split_response(response, model_name)

    result = {
        "split_result": {
            "success": split_result.success,
            "model_family": split_result.model_family,
            "metadata": split_result.metadata,
        },
        "reasoning_trace": split_result.reasoning_trace,
        "final_answer": split_result.final_answer,
    }

    if debug:
        model_family = get_model_family(model_name)
        print(f"  Model family: {model_family}")
        print(f"  Split success: {split_result.success}")
        print(f"  Reasoning length: {len(split_result.reasoning_trace)} chars")
        print(f"  Answer length: {len(split_result.final_answer)} chars")
        if split_result.final_answer:
            preview = split_result.final_answer[:100]
            if len(split_result.final_answer) > 100:
                preview += "..."
            print(f"  Answer preview: {preview}")

    return result


def process_file(
    path: str,
    model_name: str,
    dry_run: bool = False,
    debug: bool = False,
    force: bool = False,
    sample_limit: int = 0,
    start_time: datetime = None,
    max_runtime: float = None,
) -> tuple[bool, bool]:
    print(f"\nProcessing: {path}")

    data = load_results(path)
    if data is None:
        return False, False

    metadata = data.get("metadata", {})
    results_df = data.get("results")

    if metadata.get("kind") == "variance_pilot":
        print("Skipping variance pilot (different primary key)")
        return True, False

    if results_df is None or len(results_df) == 0:
        print("No results to process")
        return True, False

    num_samples = len(results_df)
    print(f"Samples in file: {num_samples}")

    if sample_limit > 0:
        num_samples = min(num_samples, sample_limit)
        print(f"Processing limited to {num_samples} samples")

    modified = False
    success_count = 0
    skip_count = 0
    fail_count = 0
    runtime_exceeded = False

    for i in tqdm(range(num_samples), desc="Splitting responses"):
        if start_time and max_runtime:
            runtime_exceeded = check_runtime_limit(start_time, max_runtime)
            if runtime_exceeded:
                print(f"\nRuntime limit reached at sample {i}")
                break

        entry = (
            results_df.iloc[i].to_dict()
            if hasattr(results_df, "iloc")
            else results_df[i]
        )

        if dry_run:
            existing = entry.get("split_result")
            if existing is None or force:
                print(f"\n[DRY RUN] Would split sample {i}")
            continue

        result = process_entry(entry, model_name, force, debug)

        if result is None:
            skip_count += 1
            continue

        modified = True
        for key, value in result.items():
            if hasattr(results_df, "columns"):
                if key not in results_df.columns:
                    results_df[key] = None
                results_df.at[i, key] = value
            else:
                results_df[i][key] = value

        if result.get("split_result", {}).get("success"):
            success_count += 1
        else:
            fail_count += 1

    print(
        f"\nSplit results: {success_count} successful, {fail_count} failed, {skip_count} skipped"
    )

    if dry_run:
        print("Dry run: no saving.")
        return True, runtime_exceeded

    if debug:
        print("DEBUG mode: no saving.")
        return True, runtime_exceeded

    if "split_processing" not in metadata:
        metadata["split_processing"] = {}

    model_family = get_model_family(model_name)
    metadata["split_processing"].update(
        {
            "samples_processed": num_samples,
            "successful_splits": success_count,
            "failed_splits": fail_count,
            "skipped": skip_count,
            "model_family": model_family,
            "runtime_exceeded": runtime_exceeded,
            "processing_time": str(datetime.now() - start_time) if start_time else None,
            "last_updated": datetime.now().isoformat(),
        }
    )

    output_data = {"metadata": metadata, "results": results_df}

    if modified:
        save_success = save_results(output_data, path)
        if save_success:
            print(f"✓ Results saved to {path}")
        return save_success, runtime_exceeded
    else:
        print("No modifications made.")
        return True, runtime_exceeded


def main():
    parser = argparse.ArgumentParser(
        description="Split model responses into reasoning traces and final answers"
    )

    parser.add_argument(
        "job_id",
        help="Job ID to identify result files",
    )
    parser.add_argument(
        "--sample_limit",
        type=int,
        default=0,
        help="Limit number of samples to process (0 for all)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print actions without processing or saving",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Process and print results without saving",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-splitting even if already done",
    )
    parser.add_argument(
        "--max_runtime",
        type=float,
        default=None,
        help="Maximum runtime in hours before stopping",
    )

    args = parser.parse_args()

    start_time = datetime.now()

    if args.max_runtime:
        print(f"Maximum runtime set to {args.max_runtime} hours")

    files = find_files(args.job_id)
    print(f"Found {len(files)} file(s) for job '{args.job_id}'")

    if not files:
        print(f"No files found matching job ID '{args.job_id}'")
        sys.exit(0)

    for f in files:
        print(f"  - {f}")

    data = load_results(files[0])
    if data is None:
        sys.exit(1)

    metadata = data.get("metadata", {})
    model_name = metadata.get("model")

    if not model_name:
        print("Error: Could not determine model from metadata")
        sys.exit(1)

    if model_name not in MODEL_PATHS:
        print(f"Error: Unrecognized model '{model_name}'")
        print(f"Available models: {list(MODEL_PATHS.keys())}")
        sys.exit(1)

    model_family = get_model_family(model_name)
    print(f"Model: {model_name} (family: {model_family})")

    all_success = True
    for path in files:
        success, runtime_exceeded = process_file(
            path,
            model_name,
            args.dry_run,
            args.debug,
            args.force,
            args.sample_limit,
            start_time,
            args.max_runtime,
        )
        if not success:
            all_success = False

        if runtime_exceeded:
            elapsed = (datetime.now() - start_time).total_seconds() / 3600
            print(f"\n{'='*60}")
            print(f"Processing stopped due to runtime limit")
            print(f"Elapsed time: {elapsed:.2f} hours")
            print(f"Files processed: {files.index(path) + 1} of {len(files)}")
            print(f"{'='*60}")
            sys.exit(0)

    elapsed = datetime.now() - start_time
    print(f"\n{'='*60}")
    print(f"Splitting complete")
    print(f"Elapsed time: {elapsed}")
    print(f"Files processed: {len(files)}")
    print(f"{'='*60}")

    sys.exit(0 if all_success else 1)


if __name__ == "__main__":
    main()
