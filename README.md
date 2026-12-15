<p align="center">
  <a href="paper/main.pdf">
    <img src="paper/page1.png" alt="First page of Uncertainty Trace Profiles under Stochastic Decoding" width="700">
  </a>
</p>

# Uncertainty Trace Profiles under Stochastic Decoding

Code, aggregated results, and LaTeX source for *Uncertainty Trace Profiles under Stochastic Decoding*.

## What is included

| Step | Included |
|---|---|
| Saved results to figures, tables and PDF | Everything |
| Raw outputs to saved results | Code and correctness labels. The raw outputs (about 8.7 GB) are not included |
| Models to raw outputs | Generation, scoring and judge code. See [Full pipeline](#full-pipeline) for what it needs |

## Setup

You need Python 3.11 or later (the results were checked with 3.12) and [`tectonic`](https://tectonic-typesetting.github.io) for the PDF.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`scikit-learn` is pinned to 1.9.1 because the gradient-boosting results change with its version.

GPU generation additionally requires `requirements-vllm.txt` and `HF_TOKEN` in `.env` (see `.env.example`). The LM judge requires `OPENROUTER_API_KEY`. vLLM 0.31.0 needs one repair before you generate with a thinking budget:

```bash
python scripts/patch_vllm_budget.py --backup-dir vllm-backup
```

## Reproduce paper figures, tables, and PDF (CPU)

All aggregated CSV inputs live in `paper/figures/`. Regenerate every figure, table, `numbers.json`, and the paper PDF:

```bash
python scripts/analysis/type_correlations.py
python scripts/analysis/paper_figures.py
python scripts/analysis/fig_summary.py
make -C paper
```

## Recompute the saved results from raw outputs (CPU)

These steps need the raw outputs in `data/`:

| Folder | Content |
|---|---|
| `data/production-20261110/<run>/<run>_epistemic.pkl.gz` | Scored responses of one run (`<model>_<dataset>_<sampler>`) |
| `data/production-20261110-partial/`, `data/production-20261118-extra/` | Scored responses that were stored as separate chunks |
| `data/production-20261118-qwen25/`, `data/production-20261118-granite/` | The same files as in the first row for ten Qwen2.5 runs and the Granite runs |
| `data/production-20261123-granite-long/` | Long Granite responses, scored separately |
| `data/repeats-20261118/<model>_<dataset>_repeats-topp0.95-t0.6/` | RQ3 samples: `*-completed.pkl.gz` (entropy and committal) and `*-epi*.pkl.gz` (epistemic) |

The correctness labels are in `logs/`. Each label stores a hash of its response, so the labels only fit the original raw outputs. `paper/figures/run-status-20261127/production.json` holds the label counts of the 60 runs, which `rq1_shift.py` writes to `outcomes.csv`.

Run the scripts in this order. `paper_figures.py` reads exactly these output folders, with Granite in separate RQ2 folders:

```bash
F=paper/figures
FOUR=(llama-3.2-1b qwen2.5-0.5b qwen3-0.6b deepseek-r1-distill-qwen-1.5b)

# RQ1
python scripts/analysis/feature_maps_data.py
python scripts/analysis/rq1_shift.py
python scripts/analysis/rq1_top_token.py

# RQ2
python scripts/analysis/rq2_classifiers.py --out $F/rq2-classifiers-20261118b --models "${FOUR[@]}"
python scripts/analysis/rq2_classifiers.py --out $F/rq2-classifiers-20261124-granite --models granite-4.2-3b
python scripts/analysis/rq2_pr_verdicts.py --out $F/rq2-pr-verdicts-20261123 --models "${FOUR[@]}"
python scripts/analysis/rq2_pr_verdicts.py --out $F/rq2-pr-verdicts-20261124-granite --models granite-4.2-3b
python scripts/analysis/rq2_baseline_bootstrap.py --out $F/rq2-baselines-20261119 --models "${FOUR[@]}"
python scripts/analysis/rq2_baseline_bootstrap.py --out $F/rq2-baselines-20261124-granite --models granite-4.2-3b
python scripts/analysis/rq2_feature_groups.py --out $F/rq2-feature-groups-20261120 --models "${FOUR[@]}"
python scripts/analysis/rq2_feature_groups.py --out $F/rq2-feature-groups-20261124-granite --models granite-4.2-3b
python scripts/analysis/rq2_pooled.py

# RQ3
RQ3_SUBSET=epi100 RQ3_EPI=all python scripts/analysis/rq3_repeats.py
RQ3_SUBSET=epi100 RQ3_EPI=all python scripts/analysis/rq3_agreement.py --out $F/rq3-agreement-20261127-q100-allepi
python scripts/analysis/rq3_within.py

# Appendix: epistemic and committal gating
python scripts/analysis/epistemic_committal_gating.py
```

Then build the figures, tables and PDF as above.

## Full pipeline

1. **Six-setting runs (RQ1, RQ2).** `scripts/production.py` wraps `scripts/reasoning.py`, `scripts/split_responses.py` and `scripts/calculate_uncertainties.py`:

   ```bash
   python scripts/production.py catalog PLAN_DIR
   python scripts/production.py plan PLAN_DIR
   python scripts/production.py run PLAN_DIR/manifest.json --allocation-id 1 --worker-index 0 --worker-count 1 --deadline-seconds 16800
   ```

   - Run the last command again to continue after its deadline (at most 280 minutes), with a new allocation ID.
   - `production.py` does not score epistemic uncertainty for DeepSeek, because long responses need more GPU memory. Score `PLAN_DIR/runs/<run>/forward.pkl` with `scripts/calculate_uncertainties.py --input-file FILE --metrics epistemic` instead.
   - Compress `PLAN_DIR/runs/<run>/epistemic.pkl` with gzip and store it as `<run>_epistemic.pkl.gz` in the folder from the table above.

2. **Repeated samples (RQ3).** `scripts/pilot_variance.py` draws 64 samples for each of 200 questions, in 8 chunks:

   ```bash
   python scripts/pilot_variance.py --rq3_design --model llama-3.2-1b --dataset gsm8k --sampler topp0.95-t0.6 \
       --n 64 --sample_size 200 --chunk 0 --chunks 8 --max_new_tokens 3072 --answer_budget 1024
   ```

   - `--max_new_tokens` is 4096 for Qwen3, DeepSeek and Granite on MATH-500, and 3072 otherwise. Qwen2.5 also needs `--qwen25_limit 3072`.
   - Split each chunk with `scripts/split_responses.py`. `scoring_subsets` in `utils/repeats.py` then selects the completed samples and the first 16 completed samples of the 100 epistemic questions.
   - `logs/repeats-fill-20261203/build_plan.py` and `build_plan_granite.py` list the other completed samples of those 100 questions, which were scored later. For Granite on GSM8K, only 53 of the 3,970 listed samples were scored.
   - The repository has no script that writes these subsets to the file names in the table above.

3. **Correctness labels.** Exact matches are labelled during generation (step 1). The LM judge does the rest. Run the scripts in this order, because each one counts the cost of the earlier ones:

   | Script in `logs/` | Labels |
   |---|---|
   | `production-judge-20261112/run_judge.py` | Step 2: parsed answers that differ from the reference |
   | `production-judge-20261113-full-response/run_full_response_judge.py` | Step 3: responses without a parsed answer |
   | `production-judge-20261113-deepseek/run_deepseek_judge.py` | Steps 2 and 3 for DeepSeek |
   | `label-correction-20261118-multibox/run_multibox_judge.py` | Step 4: MATH-500 responses with several boxed answers |
   | `production-judge-20261118-deepseek42/run_judge42.py` | Steps 2 and 3 for DeepSeek on GSM8K at top-p 0.95, T 1.5 |
   | `production-judge-20261118-qwen25/run_judge_q25.py` | Steps 2 to 4 for ten Qwen2.5 runs |
   | `production-judge-20261118-granite/run_judge_granite.py` | Steps 2 to 4 for Granite |
   | `repeats-judge-20261118/run_judge_repeats.py` | Steps 2 to 4 for the RQ3 samples |

   Step 3 was set to run only if the judge agreed with at least 95 of 100 existing labels. It agreed with 99 for Llama and Qwen3, and with 94 for DeepSeek, where step 3 was run as an explicit exception (`agreement-override.json`).

   The judge scripts stop at a total cost of 5 US dollars (`CAP_USD`).

4. Run the analyses and build the PDF as above.

## Tests

```bash
python -m unittest discover -s tests
```
