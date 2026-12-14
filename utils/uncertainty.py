import math

import torch

from utils.sampling import (
    SamplerConfig,
    apply_temperature,
    apply_truncation,
    entropy_from_log_probs,
)

TOKEN_METRIC_KEYS = {
    "entropy": "segment_entropies",
    "entropy_scaled": "segment_entropies_scaled",
    "entropy_effective": "segment_entropies_effective",
    "gini": "segment_ginis",
    "gini_top": "segment_ginis_top",
    "self_certainty": "segment_self_certainties",
    "deepconf": "segment_confidences",
    "epistemic": "segment_epistemics",
}

SAMPLER_DEPENDENT_METRICS = {"entropy_scaled", "entropy_effective"}

GRADIENT_METRICS = {"epistemic"}

EFFECTIVE_ENTROPY_CONSTRAINTS = "temperature_truncation_budget_v1"

TOKEN_METRIC_WORKSPACE_ROWS = 128


def compute_token_metrics(
    pred_logits: torch.Tensor,
    target_ids: torch.Tensor,
    top_k: int = 20,
    metrics: set[str] | None = None,
    sampler: SamplerConfig | None = None,
) -> dict[str, torch.Tensor]:
    metrics = set(TOKEN_METRIC_KEYS if metrics is None else metrics) - GRADIENT_METRICS
    unknown = metrics - set(TOKEN_METRIC_KEYS)
    if unknown:
        raise ValueError(f"Unknown token metrics: {sorted(unknown)}")
    if not metrics:
        return {}

    needs_sampler = metrics & SAMPLER_DEPENDENT_METRICS
    if needs_sampler and sampler is None:
        raise ValueError(
            f"{sorted(needs_sampler)} describe the sampled distribution and "
            "need the SamplerConfig that produced the trace. Pass one, or drop "
            "these metrics - do not substitute a default, which would record a "
            "plausible-looking number for a sampler that never ran."
        )

    if pred_logits.shape[0] > TOKEN_METRIC_WORKSPACE_ROWS:
        blocks = {}
        for start in range(0, pred_logits.shape[0], TOKEN_METRIC_WORKSPACE_ROWS):
            stop = start + TOKEN_METRIC_WORKSPACE_ROWS
            values = compute_token_metrics(
                pred_logits[start:stop], target_ids[start:stop],
                top_k=top_k, metrics=metrics, sampler=sampler,
            )
            for name, value in values.items():
                blocks.setdefault(name, []).append(value)
        return {name: torch.cat(values) for name, values in blocks.items()}

    logits = pred_logits.float()
    log_probs = torch.log_softmax(logits, dim=-1)
    vocab_size = log_probs.shape[-1]
    out: dict[str, torch.Tensor] = {}

    if "entropy" in metrics:
        out["entropy"] = entropy_from_log_probs(log_probs)

    if needs_sampler:
        scaled = apply_temperature(logits, sampler.temperature)
        if "entropy_scaled" in metrics:
            out["entropy_scaled"] = entropy_from_log_probs(
                torch.log_softmax(scaled, dim=-1)
            )
        if "entropy_effective" in metrics:
            out["entropy_effective"] = entropy_from_log_probs(
                torch.log_softmax(apply_truncation(scaled, sampler), dim=-1)
            )

    if "gini" in metrics:
        target_p = (
            log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1).exp()
        )
        out["gini"] = target_p * (1 - target_p)

    if "gini_top" in metrics:
        top_p = log_probs.max(dim=-1).values.exp()
        out["gini_top"] = top_p * (1 - top_p)

    if "self_certainty" in metrics:
        out["self_certainty"] = -math.log(vocab_size) - log_probs.mean(-1)

    if "deepconf" in metrics:
        k = min(top_k, vocab_size)
        out["deepconf"] = -log_probs.topk(k, dim=-1).values.mean(-1)

    return out


def segment_means(
    per_token: torch.Tensor, indices: list[int], num_reasoning: int
) -> list[float]:
    means = []
    for seg_idx in range(len(indices)):
        start = min(indices[seg_idx], num_reasoning)
        if seg_idx < len(indices) - 1:
            end = min(indices[seg_idx + 1], num_reasoning)
        else:
            end = per_token.shape[0]
        if end > start:
            value = torch.nanmean(per_token[start:end].float()).item()
        else:
            value = 0.0
        means.append(value)
    return means


def drawn_token_probs(
    head: torch.nn.Module,
    hidden: torch.Tensor,
    full_ids: torch.Tensor,
    n_context: int,
    chunk: int = 256,
) -> torch.Tensor:
    n_total = full_ids.shape[1]
    out = torch.empty(max(n_total - n_context, 0), dtype=torch.float32)
    with torch.no_grad():
        for start in range(n_context, n_total, chunk):
            end = min(start + chunk, n_total)
            probs = torch.softmax(head(hidden[start - 1 : end - 1]).float(), dim=-1)
            targets = full_ids[0, start:end]
            out[start - n_context : end - n_context] = (
                probs.gather(1, targets[:, None])[:, 0].cpu()
            )
    return out


def squared_gradient_norm(grads):
    present = [g.float() if g.dtype == torch.float64 else g
               for g in grads if g is not None]
    norms = torch._foreach_norm(present, 2, dtype=torch.float32)
    return torch.stack(norms).square().sum()


def compute_epistemic(
    model: torch.nn.Module,
    full_ids: torch.Tensor,
    n_context: int,
    stride: int = 1,
    skip_bounds: tuple[float, float] | None = None,
    backward_batch_size: int = 1,
) -> torch.Tensor:
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if (isinstance(backward_batch_size, bool)
            or not isinstance(backward_batch_size, int)
            or backward_batch_size < 1):
        raise ValueError("backward_batch_size must be a positive integer")
    if skip_bounds is not None:
        low, high = skip_bounds
        if not 0.0 <= low <= high <= 1.0:
            raise ValueError(
                f"skip_bounds must satisfy 0 <= low <= high <= 1, got {skip_bounds}"
            )
    n_total = full_ids.shape[1]
    n_response = n_total - n_context
    out = torch.full((n_response,), float("nan"), dtype=torch.float32)
    if n_response <= 0:
        return out

    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError(
            "no parameter requires grad; epistemic uncertainty needs the full "
            "parameter gradient"
        )

    was_training = model.training
    model.eval()
    head = model.get_output_embeddings()
    try:
        with torch.enable_grad():
            try:
                outputs = model(
                    input_ids=full_ids, output_hidden_states=True, logits_to_keep=1
                )
            except TypeError:
                outputs = model(input_ids=full_ids, output_hidden_states=True)
            hidden = outputs.hidden_states[-1][0]
            reference = outputs.logits[0, -1].float()
            rebuilt = head(hidden[-1]).float()
            if not torch.allclose(rebuilt, reference, rtol=1e-3, atol=1e-2):
                raise RuntimeError(
                    "output layer applied to the final hidden state does not "
                    "reproduce the model's logits; this architecture "
                    "post-processes logits and needs the full-logits route"
                )
            del outputs, reference, rebuilt

            positions = list(range(0, n_response, stride))
            if skip_bounds is not None:
                probs = drawn_token_probs(head, hidden.detach(), full_ids, n_context)
                low, high = skip_bounds
                scored = []
                for r in positions:
                    if low <= probs[r].item() <= high:
                        scored.append(r)
                    else:
                        out[r] = 0.0
                positions = scored
            if backward_batch_size > 1:
                for start in range(0, len(positions), backward_batch_size):
                    chunk = positions[start:start + backward_batch_size]
                    probabilities = torch.stack([
                        torch.softmax(head(hidden[n_context + r - 1]).float(), dim=-1)[
                            full_ids[0, n_context + r]
                        ] for r in chunk
                    ])
                    grads = torch.autograd.grad(
                        probabilities, params,
                        grad_outputs=torch.eye(len(chunk), device=probabilities.device,
                                               dtype=probabilities.dtype),
                        is_grads_batched=True,
                        retain_graph=start + len(chunk) < len(positions),
                        allow_unused=True,
                    )
                    for b, r in enumerate(chunk):
                        out[r] = squared_gradient_norm([
                            None if g is None else g[b] for g in grads
                        ]).item()
                    del grads, probabilities
                return out
            for k, r in enumerate(positions):
                t = n_context + r
                target = full_ids[0, t]
                logit = head(hidden[t - 1]).float()
                prob = torch.softmax(logit, dim=-1)[target]
                grads = torch.autograd.grad(
                    prob,
                    params,
                    retain_graph=k < len(positions) - 1,
                    allow_unused=True,
                )
                sq = squared_gradient_norm(grads)
                out[r] = sq.item()
                del grads, prob, logit
    finally:
        model.train(was_training)
    return out


def compute_segment_uncertainties(
    question_ids: torch.Tensor,
    reasoning_ids: torch.Tensor,
    answer_ids: torch.Tensor,
    indices: list[int],
    model: torch.nn.Module,
    device: torch.device,
    debug: bool = False,
    metrics: set[str] | None = None,
) -> tuple[
    list[float | None],
    list[list[float] | None],
    list[float | None],
    list[list[float] | None],
]:
    need_gini = metrics is None or "gini" in metrics
    need_entropy = metrics is None or "entropy" in metrics

    segment_ginis: list[float | None] = []
    segment_per_token_ginis: list[list[float] | None] = []
    segment_entropies: list[float | None] = []
    segment_per_token_entropies: list[list[float] | None] = []

    num_reasoning_tokens = reasoning_ids.shape[1]
    q_len = question_ids.shape[1]

    full_input_ids = torch.cat(
        [question_ids, reasoning_ids, answer_ids], dim=1
    ).to(device)
    total_len = full_input_ids.shape[1]

    segment_slices = []
    for seg_idx in range(len(indices)):
        effective_start = min(indices[seg_idx], num_reasoning_tokens)

        if seg_idx < len(indices) - 1:
            effective_end = min(indices[seg_idx + 1], num_reasoning_tokens)
            target_end = q_len + effective_end
            segment_type = "reasoning"
        else:
            target_end = total_len
            segment_type = "final"

        target_start = q_len + effective_start
        segment_slices.append(
            (
                q_len + effective_start - 1,
                target_end - 1,
                target_start,
                target_end,
                target_end - target_start,
                segment_type,
            )
        )

    model.eval()
    with torch.no_grad():
        full_logits = model(input_ids=full_input_ids).logits

    if debug:
        print(
            f"      Single forward pass: {total_len} tokens, "
            f"{len(indices)} segments"
        )

    for seg_idx, (
        logit_start,
        logit_end,
        target_start,
        target_end,
        target_len,
        segment_type,
    ) in enumerate(segment_slices):
        if target_len == 0:
            segment_ginis.append(0.0 if need_gini else None)
            segment_per_token_ginis.append([] if need_gini else None)
            segment_entropies.append(0.0 if need_entropy else None)
            segment_per_token_entropies.append([] if need_entropy else None)
            if debug:
                print(f"      Segment {seg_idx} ({segment_type}): EMPTY, skipped")
            continue

        if debug:
            print(
                f"      Segment {seg_idx} ({segment_type}): "
                f"prompt={q_len + indices[seg_idx]} tokens, "
                f"target={target_len} tokens"
            )

        try:
            seg_logits = full_logits[:, logit_start:logit_end, :].float()
            seg_target_ids = full_input_ids[:, target_start:target_end]

            if need_gini:
                target_probs = (
                    torch.softmax(seg_logits, dim=-1)
                    .gather(dim=-1, index=seg_target_ids.unsqueeze(-1))
                    .squeeze(-1)
                )
                gini = target_probs * (1 - target_probs)
                segment_ginis.append(gini.mean().item())
                segment_per_token_ginis.append(gini[0].tolist())
            else:
                segment_ginis.append(None)
                segment_per_token_ginis.append(None)

            if need_entropy:
                per_token_entropy = entropy_from_log_probs(
                    torch.log_softmax(seg_logits, dim=-1)
                )
                segment_entropies.append(per_token_entropy.mean().item())
                segment_per_token_entropies.append(per_token_entropy[0].tolist())
            else:
                segment_entropies.append(None)
                segment_per_token_entropies.append(None)

        except Exception as e:
            if need_gini:
                segment_ginis.append(float("nan"))
                segment_per_token_ginis.append([])
            else:
                segment_ginis.append(None)
                segment_per_token_ginis.append(None)
            if need_entropy:
                segment_entropies.append(float("nan"))
                segment_per_token_entropies.append([])
            else:
                segment_entropies.append(None)
                segment_per_token_entropies.append(None)
            print(
                f"        Uncertainty error at segment {seg_idx}: "
                f"{type(e).__name__}: {e}"
            )

    return (
        segment_ginis,
        segment_per_token_ginis,
        segment_entropies,
        segment_per_token_entropies,
    )
