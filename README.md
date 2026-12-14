# Uncertainty Trace Profiles under Stochastic Decoding

Code, aggregated results, and LaTeX source for *Uncertainty Trace Profiles under Stochastic Decoding*.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

GPU generation additionally requires `requirements-vllm.txt` and `HF_TOKEN` / `OPENROUTER_API_KEY` in `.env` (see `.env.example`).

## Reproduce paper figures, tables, and PDF (CPU)

All aggregated CSV inputs live in `paper/figures/`. Regenerate every figure, table, `numbers.json`, and the paper PDF:

```bash
python scripts/analysis/type_correlations.py
python scripts/analysis/paper_figures.py
python scripts/analysis/fig_summary.py
make -C paper
```

## Full pipeline (from raw generation)

1. Generate and score traces: `scripts/production.py` (wraps `scripts/reasoning.py`, `scripts/split_responses.py`, `scripts/calculate_uncertainties.py`).
2. Run analyses:
   - RQ1: `scripts/analysis/rq1_shift.py`, `scripts/analysis/rq1_top_token.py`
   - RQ2: `scripts/analysis/rq2_classifiers.py`, `scripts/analysis/rq2_pr_verdicts.py`, `scripts/analysis/rq2_baseline_bootstrap.py`, `scripts/analysis/rq2_feature_groups.py`, `scripts/analysis/rq2_pooled.py`
   - RQ3: `scripts/analysis/rq3_repeats.py`, `scripts/analysis/rq3_within.py`
   - Appendix H: `scripts/analysis/feature_maps_data.py`, `scripts/analysis/type_correlations.py`, `scripts/analysis/epistemic_committal_gating.py`
3. Build figures and PDF as above.

## Tests

```bash
python -m unittest discover -s tests
```
