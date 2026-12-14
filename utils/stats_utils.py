import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from utils.io_utils import load_results
from utils.analysis_inputs import join_final_labels, reasoning_token_values

UNCERTAINTY_TYPES = [
    "segment_entropies",
    "segment_entropies_scaled",
    "segment_entropies_effective",
    "segment_ginis",
    "segment_ginis_top",
    "segment_self_certainties",
    "segment_confidences",
    "segment_epistemics",
]

PROFILE_TRACES = {
    "U_D": "segment_entropies",
    "U_C": "segment_ginis",
    "U_E": "segment_epistemics",
}

SAMPLER_INDEPENDENT_TRACE = "segment_entropies"


def load_run(run_id: str, data_dir: str = "../data") -> tuple[dict, pd.DataFrame]:
    result = load_results(f"{data_dir}/{run_id}.pkl")
    if result is None:
        raise RuntimeError(f"Failed to load results for run '{run_id}'")
    return result["metadata"], result["results"]


def completed_only(df: pd.DataFrame) -> pd.DataFrame:
    if "truncated" not in df.columns:
        raise KeyError(
            "no `truncated` column - these results predate truncation "
            "recording and cannot be filtered."
        )
    return df[~df["truncated"].astype(bool)].copy()


def extract_uncertainty_traces(df: pd.DataFrame, min_length: int = 10) -> pd.DataFrame:
    df = df.copy()

    strategies = set()
    for seg in df["segmentations"].dropna():
        strategies.update(seg.keys())

    trace_cols = []
    for strategy in sorted(strategies):
        for utype in UNCERTAINTY_TYPES:
            col = f"{strategy}.{utype}"
            def read_trace(row, s=strategy, ut=utype):
                segmentation = row["segmentations"]
                if not isinstance(segmentation, dict) or ut not in segmentation.get(s, {}):
                    return np.array([])
                values = (reasoning_token_values(row, ut) if s == "token"
                          else segmentation[s][ut])
                return np.asarray(values, dtype=float)

            df[col] = df.apply(read_trace, axis=1)
            trace_cols.append(col)

    reference_col = None
    preferred = [
        f"{s}.{SAMPLER_INDEPENDENT_TRACE}" for s in sorted(strategies)
    ]
    for candidate in preferred + trace_cols:
        if candidate in df.columns and df[candidate].apply(len).gt(0).any():
            reference_col = candidate
            break

    if reference_col is not None:
        df = df[df[reference_col].apply(len) > min_length].copy()

    return df


def paper_profile_features(trace, prefix: str = "") -> dict:
    trace = np.asarray(trace, dtype=float)
    x = np.arange(len(trace))
    keep = np.isfinite(trace)
    trace, x = trace[keep], x[keep]
    n = len(trace)
    if n < 4:
        return {}
    q1, q3 = n // 4, n - n // 4
    features = {
        f"{prefix}mu_early": float(np.mean(trace[:q1])) if q1 else float(trace[0]),
        f"{prefix}mu_mid": float(np.mean(trace[q1:q3])),
        f"{prefix}mu_late": float(np.mean(trace[q3:])),
    }
    slope, intercept = np.polyfit(x, trace, 1)
    ss_res = float(np.sum((trace - (slope * x + intercept)) ** 2))
    ss_tot = float(np.sum((trace - trace.mean()) ** 2))
    features[f"{prefix}slope"] = float(slope)
    features[f"{prefix}r2"] = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return features


def extract_trace_features(trace, prefix: str = "") -> dict:
    trace = np.asarray(trace, dtype=float)
    trace = trace[np.isfinite(trace)]
    if len(trace) == 0:
        return {}

    features = {}
    n = len(trace)

    trace_mean = np.mean(trace)
    trace_std = np.std(trace)
    features[f"{prefix}mean"] = trace_mean
    features[f"{prefix}std"] = trace_std
    features[f"{prefix}min"] = np.min(trace)
    features[f"{prefix}max"] = np.max(trace)
    features[f"{prefix}median"] = np.median(trace)

    features[f"{prefix}skewness"] = float(stats.skew(trace))
    features[f"{prefix}kurtosis"] = float(stats.kurtosis(trace))
    features[f"{prefix}iqr"] = float(
        np.percentile(trace, 75) - np.percentile(trace, 25)
    )

    features[f"{prefix}initial"] = trace[0]
    features[f"{prefix}final"] = trace[-1]
    features[f"{prefix}diff"] = trace[-1] - trace[0]
    features[f"{prefix}ratio"] = trace[-1] / (trace[0] + 1e-10)

    if n > 1:
        x = np.arange(n)
        slope, intercept = np.polyfit(x, trace, 1)
        features[f"{prefix}slope"] = slope
        y_pred = slope * x + intercept
        ss_res = np.sum((trace - y_pred) ** 2)
        ss_tot = np.sum((trace - trace_mean) ** 2)
        features[f"{prefix}r2"] = 1 - ss_res / (ss_tot + 1e-10)

    if n > 2:
        coeffs = np.polyfit(np.arange(n), trace, 2)
        features[f"{prefix}curvature"] = coeffs[0]

    early_n = max(1, n // 5)
    features[f"{prefix}early_mean"] = np.mean(trace[:early_n])
    features[f"{prefix}mid_mean"] = np.mean(trace[early_n:-early_n])
    features[f"{prefix}late_mean"] = np.mean(trace[-early_n:])
    features[f"{prefix}early_late_ratio"] = features[f"{prefix}late_mean"] / (
        features[f"{prefix}early_mean"] + 1e-10
    )

    if n > 1:
        diffs = np.diff(trace)
        features[f"{prefix}volatility"] = np.std(diffs)
        features[f"{prefix}max_jump"] = np.max(np.abs(diffs)) / (trace_std + 1e-10)

    if n > 1:
        features[f"{prefix}autocorr_lag1"] = float(
            np.corrcoef(trace[:-1], trace[1:])[0, 1]
        )

    crossings = np.sum(np.diff(np.sign(trace - trace_mean)) != 0)
    features[f"{prefix}mean_crossing_rate"] = crossings / n

    features[f"{prefix}frac_above_mean"] = np.sum(trace > trace_mean) / n

    if n > 4:
        fft_vals = np.fft.rfft(trace - trace_mean)
        power = np.abs(fft_vals) ** 2
        power_no_dc = power[1:]
        if len(power_no_dc) > 0 and np.sum(power_no_dc) > 0:
            dominant_idx = np.argmax(power_no_dc) + 1
            freqs = np.fft.rfftfreq(n)
            features[f"{prefix}dominant_freq"] = freqs[dominant_idx]
            features[f"{prefix}dominant_freq_power"] = power[dominant_idx] / np.sum(
                power_no_dc
            )

    return features


def build_feature_matrix(df: pd.DataFrame, *, allow_provisional: bool = False) -> pd.DataFrame:
    if not allow_provisional:
        required = {"analysis_eligible", "final_label_id", "final_label_status"}
        if not required <= set(df.columns):
            raise ValueError("Join verified final labels before building correctness features")
        df = df[df["analysis_eligible"]].copy()
        if (not df["final_label_status"].isin(["exact", "judged"]).all()
                or not df["is_correct"].map(lambda v: isinstance(v, (bool, np.bool_))).all()):
            raise ValueError("An eligible response lacks a final Boolean label")

    trace_cols = [
        col
        for col in df.columns
        if "." in col and col.split(".", 1)[1] in UNCERTAINTY_TYPES
    ]

    feature_rows = []
    for _, row in df.iterrows():
        features = {name: row[name] for name in
                    ("index", "question_index", "sample_index", "source_ordinal", "final_label_id")
                    if name in row}
        features.update(is_correct=row["is_correct"],
                        label_kind="provisional" if allow_provisional else "final")

        for col in trace_cols:
            trace = row[col]
            if len(trace) > 0:
                prefix = col.replace(".", "_") + "_"
                features.update(extract_trace_features(trace, prefix=prefix))

        feature_rows.append(features)

    return pd.DataFrame(feature_rows).dropna()


def compare_distributions(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    correct = df[df["is_correct"] == True]
    incorrect = df[df["is_correct"] == False]

    results = []
    for col in feature_cols:
        c_vals = correct[col].values
        i_vals = incorrect[col].values

        try:
            mw_stat, mw_p = stats.mannwhitneyu(c_vals, i_vals, alternative="two-sided")
        except Exception:
            mw_stat, mw_p = np.nan, np.nan

        try:
            ks_stat, ks_p = stats.ks_2samp(c_vals, i_vals)
        except Exception:
            ks_stat, ks_p = np.nan, np.nan

        pooled_std = np.sqrt((np.std(c_vals) ** 2 + np.std(i_vals) ** 2) / 2)
        cohens_d = (np.mean(c_vals) - np.mean(i_vals)) / (pooled_std + 1e-10)

        results.append(
            {
                "feature": col,
                "correct_mean": np.mean(c_vals),
                "incorrect_mean": np.mean(i_vals),
                "cohens_d": cohens_d,
                "mw_p": mw_p,
                "ks_stat": ks_stat,
                "ks_p": ks_p,
            }
        )

    return pd.DataFrame(results)


def load_and_prepare(
    run_id: str, data_dir: str = "../data", min_length: int = 10, *,
    judge_plan=None, judge_labels=None, allow_provisional: bool = False,
) -> tuple[dict, pd.DataFrame]:
    if bool(judge_plan) != bool(judge_labels):
        raise ValueError("Supply both the judge plan and final labels")
    if judge_plan is None and not allow_provisional:
        raise ValueError("Final labels are required; use allow_provisional=True only for raw-label exploration")
    metadata, df = load_run(run_id, data_dir=data_dir)
    if judge_plan is not None:
        df = join_final_labels(df, f"{data_dir}/{run_id}.pkl", judge_plan, judge_labels)
    df = extract_uncertainty_traces(df, min_length=min_length)
    return metadata, df


def load_sweep(
    run_ids: list[str], data_dir: str = "../data", min_length: int = 10, *,
    final_labels=None, allow_provisional: bool = False,
) -> pd.DataFrame:
    frames = []
    fingerprints: dict[str, list[str]] = {}
    unverifiable: list[str] = []
    for run_id in run_ids:
        label_paths = (final_labels or {}).get(run_id, (None, None))
        metadata, df = load_and_prepare(
            run_id, data_dir=data_dir, min_length=min_length,
            judge_plan=label_paths[0], judge_labels=label_paths[1],
            allow_provisional=allow_provisional,
        )
        sampling = metadata.get("sampling") or {}
        if "sampler" not in sampling:
            raise KeyError(
                f"run '{run_id}' has no sampler provenance in metadata; it "
                "cannot be placed in a between-sampler comparison."
            )
        fingerprint = metadata.get("prompt_set_sha256")
        if fingerprint is None:
            unverifiable.append(run_id)
        else:
            fingerprints.setdefault(fingerprint, []).append(run_id)

        df = df.copy()
        df["run_id"] = run_id
        df["sampler"] = sampling["sampler"]
        df["temperature"] = sampling.get("temperature")
        df["top_k"] = sampling.get("top_k")
        df["top_p"] = sampling.get("top_p")
        frames.append(df)

    if len(fingerprints) > 1:
        groups = "\n".join(
            f"    {digest[:16]}: {', '.join(runs)}"
            for digest, runs in fingerprints.items()
        )
        raise ValueError(
            "these runs did not generate from the same prompt set, so `index` "
            f"does not identify the same question across them:\n{groups}\n"
            "Regenerate the odd ones out, or compare them separately."
        )
    if unverifiable:
        print(
            f"  WARNING: {unverifiable} predate prompt-set fingerprinting; "
            "cannot verify they saw the same prompts as the other conditions."
        )

    return pd.concat(frames, ignore_index=True)
