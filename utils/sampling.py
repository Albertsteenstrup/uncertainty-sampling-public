from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import torch

ENTROPY_CONVENTION = "full|scaled|effective"

TRUNCATION_REFERENCE = "vllm"
TRUNCATION_ORDER = ("temperature", "min_p", "top_k", "top_p")

DEFAULT_SEED = 1234


@dataclass(frozen=True)
class SamplerConfig:

    name: str
    temperature: float = 0.0
    top_k: int | None = None
    top_p: float | None = None
    min_p: float | None = None
    seed: int | None = DEFAULT_SEED

    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise ValueError(f"temperature must be >= 0, got {self.temperature}")
        if self.top_k is not None and self.top_k < 1:
            raise ValueError(f"top_k must be >= 1 or None, got {self.top_k}")
        if self.top_p is not None and not 0 < self.top_p <= 1:
            raise ValueError(f"top_p must be in (0, 1] or None, got {self.top_p}")
        if self.min_p is not None and not 0 < self.min_p <= 1:
            raise ValueError(f"min_p must be in (0, 1] or None, got {self.min_p}")
        if self.is_greedy and self.truncates:
            raise ValueError(
                f"sampler '{self.name}': truncation is meaningless at "
                "temperature=0, where the argmax is taken regardless."
            )

    @property
    def is_greedy(self) -> bool:
        return self.temperature == 0.0

    @property
    def truncates(self) -> bool:
        return (
            self.top_k is not None
            or self.top_p is not None
            or self.min_p is not None
        )

    @property
    def scales(self) -> bool:
        return self.temperature != 1.0

    def to_vllm_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "temperature": self.temperature,
            "top_k": self.top_k if self.top_k is not None else 0,
            "top_p": self.top_p if self.top_p is not None else 1.0,
            "min_p": self.min_p if self.min_p is not None else 0.0,
            "n": 1,
        }
        if self.seed is not None:
            kwargs["seed"] = self.seed
        return kwargs

    def provenance(self, truncation_reference: str = TRUNCATION_REFERENCE) -> dict[str, Any]:
        return {
            "sampler": self.name,
            "temperature": self.temperature,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "min_p": self.min_p,
            "seed": self.seed,
            "n_per_prompt": 1,
            "is_greedy": self.is_greedy,
            "truncates": self.truncates,
            "truncation_reference": truncation_reference,
            "truncation_order": list(TRUNCATION_ORDER),
            "entropy_convention": ENTROPY_CONVENTION,
        }

    @classmethod
    def from_provenance(cls, block: dict[str, Any]) -> "SamplerConfig":
        if not block or "sampler" not in block:
            raise KeyError(
                "result metadata has no sampler provenance; H_effective cannot "
                "be computed. Regenerate the traces with a sampler-aware "
                "scripts/reasoning.py."
            )
        return cls(
            name=block["sampler"],
            temperature=block["temperature"],
            top_k=block.get("top_k"),
            top_p=block.get("top_p"),
            min_p=block.get("min_p"),
            seed=block.get("seed"),
        )

    def with_seed(self, seed: int | None) -> "SamplerConfig":
        return replace(self, seed=seed)


SAMPLER_SWEEP: dict[str, SamplerConfig] = {
    cfg.name: cfg
    for cfg in (
        SamplerConfig(name="greedy", temperature=0.0),
        SamplerConfig(name="topp0.95-t0.6", temperature=0.6, top_p=0.95),
        SamplerConfig(name="topp0.95-t1.0", temperature=1.0, top_p=0.95),
        SamplerConfig(name="topp0.95-t1.5", temperature=1.5, top_p=0.95),
        SamplerConfig(name="nocut-t0.6", temperature=0.6),
        SamplerConfig(name="minp0.1-t1.5", temperature=1.5, min_p=0.1),
    )
}

REPEATS_SAMPLER = "topp0.95-t0.6"

def get_sampler(name: str) -> SamplerConfig:
    if name not in SAMPLER_SWEEP:
        raise ValueError(
            f"Unknown sampler '{name}'. Available: {sorted(SAMPLER_SWEEP)}"
        )
    return SAMPLER_SWEEP[name]


def sampler_from_args(args) -> SamplerConfig:
    overrides = {
        "temperature": getattr(args, "temperature", None),
        "top_k": getattr(args, "top_k", None),
        "top_p": getattr(args, "top_p", None),
        "min_p": getattr(args, "min_p", None),
    }
    given = {k: v for k, v in overrides.items() if v is not None}
    sampler_name = getattr(args, "sampler", None)
    seed = getattr(args, "seed", DEFAULT_SEED)

    if sampler_name and given:
        raise ValueError(
            f"--sampler {sampler_name} cannot be combined with "
            f"{sorted('--' + k for k in given)}. Either name a sweep condition "
            "or define one from scratch."
        )
    if sampler_name:
        return get_sampler(sampler_name).with_seed(seed)
    if "temperature" not in given:
        raise ValueError(
            "Specify either --sampler <name> or --temperature (plus optional "
            "--top_k/--top_p/--min_p)."
        )

    cfg = SamplerConfig(name="custom", seed=seed, **given)
    for known in SAMPLER_SWEEP.values():
        if replace(known, seed=seed, name="custom") == cfg:
            return known.with_seed(seed)
    return replace(cfg, name=describe(cfg))


def describe(cfg: SamplerConfig) -> str:
    parts = [f"t{cfg.temperature:g}"]
    if cfg.top_k is not None:
        parts.append(f"k{cfg.top_k}")
    if cfg.top_p is not None:
        parts.append(f"p{cfg.top_p:g}")
    if cfg.min_p is not None:
        parts.append(f"m{cfg.min_p:g}")
    return "-".join(parts)


def add_sampler_arguments(parser) -> None:
    group = parser.add_argument_group("sampling")
    group.add_argument(
        "--sampler",
        choices=sorted(SAMPLER_SWEEP),
        default=None,
        help="Named sweep condition. Mutually exclusive with the flags below.",
    )
    group.add_argument("--temperature", type=float, default=None)
    group.add_argument("--top_k", type=int, default=None)
    group.add_argument("--top_p", type=float, default=None)
    group.add_argument("--min_p", type=float, default=None)
    group.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Sampling seed, recorded in metadata (default: {DEFAULT_SEED})",
    )


NEG_INF = float("-inf")


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature == 0.0:
        out = torch.full_like(logits, NEG_INF)
        out.scatter_(-1, logits.argmax(dim=-1, keepdim=True), 0.0)
        return out
    return logits / temperature


def apply_min_p(logits: torch.Tensor, min_p: float | None) -> torch.Tensor:
    if min_p is None:
        return logits
    probs = logits.softmax(dim=-1)
    threshold = probs.max(dim=-1, keepdim=True).values * min_p
    return logits.masked_fill(probs < threshold, NEG_INF)


def apply_top_k(logits: torch.Tensor, top_k: int | None) -> torch.Tensor:
    if top_k is None:
        return logits
    k = min(top_k, logits.shape[-1])
    kth = logits.topk(k, dim=-1).values[..., -1:]
    return logits.masked_fill(logits < kth, NEG_INF)


def apply_top_p(logits: torch.Tensor, top_p: float | None) -> torch.Tensor:
    if top_p is None:
        return logits
    sorted_logits, sorted_idx = logits.sort(dim=-1, descending=True)
    cumulative = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
    drop_sorted = (cumulative - sorted_logits.softmax(dim=-1)) >= top_p
    drop_sorted[..., 0] = False
    drop = torch.zeros_like(drop_sorted).scatter_(-1, sorted_idx, drop_sorted)
    return logits.masked_fill(drop, NEG_INF)


def apply_truncation(logits: torch.Tensor, cfg: SamplerConfig) -> torch.Tensor:
    logits = apply_min_p(logits, cfg.min_p)
    logits = apply_top_k(logits, cfg.top_k)
    logits = apply_top_p(logits, cfg.top_p)
    return logits


def sampling_log_probs(
    logits: torch.Tensor, cfg: SamplerConfig
) -> torch.Tensor:
    scaled = apply_temperature(logits, cfg.temperature)
    truncated = apply_truncation(scaled, cfg)
    return torch.log_softmax(truncated, dim=-1)


def entropy_from_log_probs(log_probs: torch.Tensor) -> torch.Tensor:
    probs = log_probs.exp()
    terms = torch.where(
        torch.isfinite(log_probs), probs * log_probs, torch.zeros_like(probs)
    )
    return torch.nan_to_num(-terms.sum(-1), nan=0.0, posinf=0.0, neginf=0.0)
