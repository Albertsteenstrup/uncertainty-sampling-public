from __future__ import annotations

import torch


def trainable(model) -> tuple[list[str], list[torch.nn.Parameter]]:
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    return [n for n, _ in named], [p for _, p in named]


def per_tensor_squares(tensors) -> torch.Tensor:
    present = [t.float() if t.dtype == torch.float64 else t for t in tensors]
    return torch.stack(torch._foreach_norm(present, 2, dtype=torch.float32)).square()


def mean_square_weights(model) -> torch.Tensor:
    _, params = trainable(model)
    with torch.no_grad():
        squares = per_tensor_squares([p.detach() for p in params]).double().cpu()
    counts = torch.tensor([p.numel() for p in params], dtype=torch.float64)
    return (squares / counts).float()


def _assert_distinct_memory(tensors) -> None:
    pointers = [t.data_ptr() for t in tensors]
    if len(set(pointers)) != len(pointers):
        raise RuntimeError(
            "two gradient tensors share memory; the in-place product "
            "theta * gradient would change one of them twice"
        )


def compute_epistemic_parts(
    model: torch.nn.Module,
    full_ids: torch.Tensor,
    n_context: int,
    targets: torch.Tensor | None = None,
) -> dict:
    names, params = trainable(model)
    if not params:
        raise RuntimeError(
            "no parameter requires grad; epistemic uncertainty needs the full "
            "parameter gradient"
        )
    n_total = full_ids.shape[1]
    n_response = max(n_total - n_context, 0)
    if targets is not None and targets.shape[0] != n_response:
        raise ValueError(f"targets has {targets.shape[0]} entries for {n_response} scored positions")
    device = full_ids.device
    plain = torch.zeros((n_response, len(params)), dtype=torch.float32, device=device)
    relative = torch.zeros_like(plain)
    plain_total = torch.zeros(n_response, dtype=torch.float32, device=device)
    relative_total = torch.zeros_like(plain_total)
    prob_out = torch.zeros_like(plain_total)

    def result():
        return {
            "names": names,
            "plain": plain.cpu(),
            "relative": relative.cpu(),
            "plain_total": plain_total.cpu(),
            "relative_total": relative_total.cpu(),
            "prob": prob_out.cpu(),
        }

    if n_response == 0:
        return result()

    weights = [p.detach() for p in params]
    used = used_index = used_weights = None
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

            for r in range(n_response):
                t = n_context + r
                target = full_ids[0, t] if targets is None else targets[r]
                logit = head(hidden[t - 1]).float()
                prob = torch.softmax(logit, dim=-1)[target]
                grads = torch.autograd.grad(
                    prob, params, retain_graph=r < n_response - 1, allow_unused=True
                )
                if used is None:
                    used = [i for i, g in enumerate(grads) if g is not None]
                    used_index = torch.tensor(used, dtype=torch.long, device=device)
                    used_weights = [weights[i] for i in used]
                    _assert_distinct_memory([grads[i] for i in used])
                elif sum(g is not None for g in grads) != len(used):
                    raise RuntimeError("the set of tensors with a gradient changed between tokens")
                present = [grads[i] for i in used]
                if any(g is None for g in present):
                    raise RuntimeError("the set of tensors with a gradient changed between tokens")
                squares = per_tensor_squares(present)
                plain[r, used_index] = squares
                plain_total[r] = squares.sum()
                torch._foreach_mul_(present, used_weights)
                squares = per_tensor_squares(present)
                relative[r, used_index] = squares
                relative_total[r] = squares.sum()
                prob_out[r] = prob.detach()
                del grads, present, squares, prob, logit
    finally:
        model.train(was_training)
    return result()
