import hashlib

from utils.text_parsing import normalize_numeric


def prompt_set_fingerprint(prompts: list[str]) -> str:
    digest = hashlib.sha256()
    for prompt in prompts:
        digest.update(prompt.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def _omni_math_2_eligible(item: dict) -> bool:
    if item.get("tags"):
        return False
    answer = item.get("answer")
    if answer is None:
        return False
    return normalize_numeric(str(answer)) is not None


DATASET_FILTERS = {
    "omni_math_2": _omni_math_2_eligible,
}


def apply_dataset_filters(data, dataset_config: dict):
    filter_name = dataset_config.get("dataset_filter")
    if not filter_name:
        return data, None
    if filter_name not in DATASET_FILTERS:
        raise ValueError(
            f"Unknown dataset_filter '{filter_name}'. "
            f"Known: {sorted(DATASET_FILTERS)}"
        )

    predicate = DATASET_FILTERS[filter_name]
    original_rows = len(data)
    eligible_indices = [i for i, item in enumerate(data) if predicate(item)]
    filtered = data.select(eligible_indices)

    stats = {
        "filter": filter_name,
        "original_rows": original_rows,
        "eligible_rows": len(eligible_indices),
    }
    return filtered, stats


def order_for_sampling(data, dataset_config: dict):
    seed = dataset_config.get("shuffle_seed")
    if seed is None:
        return data, None
    key = dataset_config.get("shuffle_key", "id")

    def rank(item) -> str:
        if key not in item:
            raise KeyError(
                f"shuffle_key '{key}' is not a column of this dataset; "
                "set shuffle_key in its DATASET_CONFIGS entry"
            )
        return hashlib.sha256(f"{seed}:{item[key]}".encode("utf-8")).hexdigest()

    ranks = [rank(item) for item in data]
    order = sorted(range(len(ranks)), key=ranks.__getitem__)
    return data.select(order), {"shuffle_seed": seed, "shuffle_key": key}
