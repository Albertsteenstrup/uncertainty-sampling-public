import glob
import hashlib
import json
import os
import tempfile
from datetime import datetime

import pandas as pd


def scoring_settings_digest(settings: dict) -> str:
    return hashlib.sha256(json.dumps(
        settings, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")).hexdigest()


def _get_metadata_path(pkl_path: str) -> str:
    base = pkl_path.rsplit(".pkl", 1)[0]
    return f"{base}_metadata.json"


def find_files(job_id: str, data_dir: str = "data") -> list[str]:
    patterns = [
        f"{data_dir}/*{job_id}*.pkl",
        f"{data_dir}/*/*{job_id}*.pkl",
    ]
    files = []
    for pattern in patterns:
        files.extend(glob.glob(pattern))
    return sorted(set(files))


def load_metadata(path: str) -> dict | None:
    metadata_path = _get_metadata_path(path)

    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, "r") as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading metadata from {metadata_path}: {e}")
            return None

    try:
        data = pd.read_pickle(path)
        if isinstance(data, dict):
            return data.get("metadata", {})
        return {}
    except Exception as e:
        print(f"Error loading metadata from {path}: {e}")
        return None


def load_results(path: str) -> dict | None:
    metadata_path = _get_metadata_path(path)

    try:
        pkl_data = pd.read_pickle(path)

        if isinstance(pkl_data, pd.DataFrame):
            metadata = {}
            if os.path.exists(metadata_path):
                try:
                    with open(metadata_path, "r") as f:
                        metadata = json.load(f)
                except Exception as e:
                    print(f"Warning: Could not load metadata from {metadata_path}: {e}")
            return {"metadata": metadata, "results": pkl_data}

        elif isinstance(pkl_data, dict):
            if os.path.exists(metadata_path):
                try:
                    with open(metadata_path, "r") as f:
                        metadata = json.load(f)
                    results = pkl_data.get("results")
                    if results is None:
                        results = pkl_data
                    return {"metadata": metadata, "results": results}
                except Exception:
                    pass

            return pkl_data

        else:
            print(f"Error: Unexpected data type in {path}: {type(pkl_data)}")
            return None

    except Exception as e:
        print(f"Error loading {path}: {e}")
        return None


def save_results(data: dict, path: str) -> bool:
    staged = []
    try:
        dir_path = os.path.dirname(path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)

        metadata = data.get("metadata", {})
        results = data.get("results")

        metadata_path = _get_metadata_path(path)
        for destination in (path, metadata_path):
            fd, temporary = tempfile.mkstemp(
                prefix="." + os.path.basename(destination) + ".",
                suffix=".tmp", dir=dir_path or ".",
            )
            os.close(fd)
            if os.path.exists(destination):
                os.chmod(temporary, os.stat(destination).st_mode & 0o777)
            else:
                os.chmod(temporary, 0o644)
            staged.append(temporary)

        if results is not None:
            pd.to_pickle(results, staged[0])
        else:
            pd.to_pickle(pd.DataFrame(), staged[0])

        with open(staged[1], "w") as f:
            json.dump(metadata, f, indent=2, default=str)

        os.replace(staged[0], path)
        os.replace(staged[1], metadata_path)

        return True
    except Exception as e:
        print(f"Error saving {path}: {e}")
        return False
    finally:
        for temporary in staged:
            if os.path.exists(temporary):
                os.unlink(temporary)


def check_runtime_limit(start_time: datetime, max_runtime_hours: float | None) -> bool:
    if max_runtime_hours is None:
        return False
    elapsed = (datetime.now() - start_time).total_seconds() / 3600
    return elapsed >= max_runtime_hours


def format_duration(seconds: float) -> str:
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)

    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


def get_output_path(
    model_name: str,
    dataset_name: str,
    sample_size: int = 0,
    suffix: str = "",
    data_dir: str = "data",
) -> str:
    parts = [model_name, dataset_name]
    if sample_size > 0:
        parts.append(f"n{sample_size}")
    if suffix:
        parts.append(suffix)

    filename = "_".join(parts) + ".pkl"
    return os.path.join(data_dir, filename)
