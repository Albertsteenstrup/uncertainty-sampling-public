PROMPT_VERSION = "2"

PROMPT_TEMPLATES = {
    "math_boxed": (
        "Solve the following math problem. Reason step by step, and put your "
        "final answer within \\boxed{{}}.\n\n{question}"
    ),
    "math": (
        "Solve the following math problem. Reason step by step, and put your "
        "final answer within \\boxed{{}}.\n\n{question}"
    ),
}


def build_prompt(
    question: str,
    task_type: str,
    reference_answer=None,
) -> str:
    if task_type not in PROMPT_TEMPLATES:
        raise ValueError(
            f"No prompt template for task_type '{task_type}'. "
            f"Known: {sorted(PROMPT_TEMPLATES)}"
        )
    return PROMPT_TEMPLATES[task_type].format(question=str(question))
