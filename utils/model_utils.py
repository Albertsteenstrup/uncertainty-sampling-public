import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from utils.config import (
    APPROVED_SCORING_DTYPES,
    DEFAULT_SCORING_DTYPE,
    MODEL_PATHS,
    MULTIMODAL_MODELS,
)


def load_model(
    model_name: str,
    quant_bits: int = 0,
    hf_token: str | None = None,
    dtype: str = DEFAULT_SCORING_DTYPE,
) -> tuple[AutoModelForCausalLM, AutoTokenizer, torch.device]:
    if model_name not in MODEL_PATHS:
        raise ValueError(
            f"Model '{model_name}' not recognized. "
            f"Available models: {list(MODEL_PATHS.keys())}"
        )

    model_path = MODEL_PATHS[model_name]
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    params = {"trust_remote_code": True}
    if hf_token:
        params["token"] = hf_token

    if quant_bits in (4, 8) and torch.cuda.is_available():
        print(f"Loading model in {quant_bits}-bit precision")

        if quant_bits == 4:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
        else:
            quantization_config = BitsAndBytesConfig(load_in_8bit=True)

        params["quantization_config"] = quantization_config
        params["device_map"] = "auto"
    else:
        if dtype not in APPROVED_SCORING_DTYPES:
            raise ValueError(
                f"dtype '{dtype}' is not approved for scoring "
                f"(approved: {', '.join(APPROVED_SCORING_DTYPES)}). "
                "Ask Albert before adding a precision to APPROVED_SCORING_DTYPES "
                "in utils/config.py."
            )
        params["dtype"] = getattr(torch, dtype)
        if torch.cuda.is_available():
            params["device_map"] = "auto"

    if model_name in MULTIMODAL_MODELS:
        try:
            from transformers import AutoModelForMultimodalLM
        except ImportError as e:
            raise ImportError(
                f"'{model_name}' requires a transformers version providing "
                "AutoModelForMultimodalLM. Upgrade with: pip install -U transformers"
            ) from e
        model = AutoModelForMultimodalLM.from_pretrained(model_path, **params)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, **params)

    if not torch.cuda.is_available():
        model.to(device)

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        token=hf_token if hf_token else None,
    )

    grad_enabled = sum(1 for p in model.parameters() if p.requires_grad)
    total_params = sum(1 for _ in model.parameters())
    if grad_enabled == 0:
        print(f"WARNING: No parameters have requires_grad=True ({total_params} total)")
    else:
        print(
            f"Model loaded: {model_name} ({total_params} total parameters, "
            f"{grad_enabled} with requires_grad=True)"
        )

    return model, tokenizer, device


def get_model_type(model_name: str) -> str:
    if model_name.startswith(("qwen3", "granite-4.2")):
        return "qwen3"
    elif model_name.startswith("qwen2.5"):
        return "qwen2.5"
    else:
        return "other"
