from __future__ import annotations

import numpy as np

POPULATION = 500
QUESTIONS = 200
EPISTEMIC_QUESTIONS = 100
SAMPLES = 64
EPISTEMIC_SAMPLES = 16
DRAW_SEEDS = {"gsm8k": 20261118, "math-500": 20261119}
SEED_BASE = {"gsm8k": 1_000_000, "math-500": 3_000_000}
MAX_QUESTION_ID = 1_319
TOKEN_LIMITS = {("qwen3-0.6b", "math-500"): 4096, ("deepseek-r1-distill-qwen-1.5b", "math-500"): 4096,
                ("granite-4.2-3b", "math-500"): 4096}
FIXED_LIMIT_MODELS = ("llama-3.2-1b", "qwen3-0.6b", "deepseek-r1-distill-qwen-1.5b", "granite-4.2-3b")


def draw_questions(dataset, population=POPULATION, n=QUESTIONS, n_epistemic=EPISTEMIC_QUESTIONS):
    rng = np.random.default_rng(DRAW_SEEDS[dataset])
    ids = rng.choice(population, size=n, replace=False)
    epistemic = rng.choice(ids, size=n_epistemic, replace=False)
    return sorted(int(i) for i in ids), sorted(int(i) for i in epistemic)


def question_chunk(question_ids, chunk, chunks):
    if len(question_ids) % chunks or not 0 <= chunk < chunks:
        raise ValueError("The drawn questions must split into equal blocks")
    size = len(question_ids) // chunks
    return list(question_ids[chunk * size:(chunk + 1) * size])


def sample_seed(dataset, question_id, sample_index):
    if not (0 <= question_id < MAX_QUESTION_ID and 0 <= sample_index < 1000):
        raise ValueError("question or sample index outside the seed scheme")
    return SEED_BASE[dataset] + 1000 * int(question_id) + int(sample_index)


def token_limit(model, dataset, qwen25_limit=None):
    if model.startswith("qwen2.5"):
        if qwen25_limit not in (3072, 4096):
            raise ValueError("Qwen-2.5: pass the limit of its new production setting-2 run (3072 or 4096)")
        return qwen25_limit
    if model not in FIXED_LIMIT_MODELS:
        raise ValueError(f"{model} is not a repeat model")
    return TOKEN_LIMITS.get((model, dataset), 3072)


def scoring_subsets(data):
    meta, frame = data["metadata"], data["results"]
    if "rq3_design" not in meta or "epistemic_selected" not in frame.columns:
        raise ValueError("Not an RQ3-design repeats file")
    completed = frame[~frame["truncated"].astype(bool)].reset_index(drop=True)
    epistemic = frame[frame["epistemic_selected"].astype(bool)].reset_index(drop=True)
    if epistemic["truncated"].astype(bool).any():
        raise ValueError("A truncated sample is marked for epistemic scoring")
    return ({"metadata": {**meta, "scoring_subset": "completed samples (entropy, committal)"}, "results": completed},
            {"metadata": {**meta, "scoring_subset": "first 16 completed samples of the epistemic questions"},
             "results": epistemic})


def epistemic_selection(rows, epistemic_ids, k=EPISTEMIC_SAMPLES):
    chosen, epistemic_ids = [], set(epistemic_ids)
    by_question = {}
    for r in rows:
        if int(r["question_index"]) in epistemic_ids and not bool(r.get("truncated")):
            by_question.setdefault(int(r["question_index"]), []).append(int(r["sample_index"]))
    for q in sorted(by_question):
        chosen += [(q, s) for s in sorted(by_question[q])[:k]]
    return chosen
