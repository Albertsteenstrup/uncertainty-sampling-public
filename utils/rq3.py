from __future__ import annotations

import numpy as np


def icc1(values, groups):
    v = np.asarray(values, dtype=float)
    g = np.asarray(groups)
    keys, inv = np.unique(g, return_inverse=True)
    n_g = np.bincount(inv)
    if len(keys) < 2 or (n_g < 2).all():
        return float("nan")
    means = np.bincount(inv, weights=v) / n_g
    grand = v.mean()
    N, G = len(v), len(keys)
    msb = float((n_g * (means - grand) ** 2).sum() / (G - 1))
    msw = float(((v - means[inv]) ** 2).sum() / (N - G))
    k0 = (N - (n_g ** 2).sum() / N) / (G - 1)
    den = msb + (k0 - 1) * msw
    return float((msb - msw) / den) if den > 0 else float("nan")


def within_question_auroc(values, groups, wrong, direction):
    v = np.asarray(values, dtype=float) * (1 if direction >= 0 else -1)
    g = np.asarray(groups)
    w = np.asarray(wrong, dtype=bool)
    score, pairs, mixed = 0.0, 0, 0
    for q in np.unique(g):
        sel = g == q
        vw, vc = v[sel & w], v[sel & ~w]
        if not len(vw) or not len(vc):
            continue
        diff = vw[:, None] - vc[None, :]
        score += float((diff > 0).sum() + 0.5 * (diff == 0).sum())
        pairs += diff.size
        mixed += 1
    return (score / pairs if pairs else float("nan")), pairs, mixed


def within_question_parts(values, groups, wrong, direction):
    v = np.asarray(values, dtype=float) * (1 if direction >= 0 else -1)
    g = np.asarray(groups)
    w = np.asarray(wrong, dtype=bool)
    parts = {}
    for q in np.unique(g):
        sel = g == q
        vw, vc = v[sel & w], v[sel & ~w]
        if len(vw) and len(vc):
            diff = vw[:, None] - vc[None, :]
            parts[q] = (float((diff > 0).sum() + 0.5 * (diff == 0).sum()), int(diff.size))
    return parts


def bootstrap_within(parts, n_resamples=2000, seed=42):
    if not parts:
        return float("nan"), float("nan")
    s = np.array([p[0] for p in parts.values()])
    n = np.array([p[1] for p in parts.values()])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(s), size=(n_resamples, len(s)))
    vals = s[draws].sum(axis=1) / n[draws].sum(axis=1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def bootstrap(stat, groups, arrays, n_resamples=2000, seed=42):
    g = np.asarray(groups)
    arrays = [np.asarray(a) for a in arrays]
    keys = np.unique(g)
    index = {k: np.flatnonzero(g == k) for k in keys}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_resamples):
        draw = rng.choice(keys, size=len(keys), replace=True)
        idx = np.concatenate([index[k] for k in draw])
        new_g = np.concatenate([np.full(len(index[k]), i) for i, k in enumerate(draw)])
        val = stat(new_g, *[a[idx] for a in arrays])
        if np.isfinite(val):
            out.append(val)
    if not out:
        return float("nan"), float("nan")
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(lo), float(hi)
