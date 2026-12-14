#!/usr/bin/env python3
import csv
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("rq2", ROOT / "scripts/analysis/rq2_classifiers.py")
rq2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rq2)
C = rq2.C

REF_MAIN = ROOT / "paper/figures/rq2-feature-groups-20261120/groups.csv"
REF_GRANITE = ROOT / "paper/figures/rq2-feature-groups-20261124-granite/groups.csv"

STRATEGIES = [
    ("exact", "exact", None),
    ("gate>=0.001", "thresh_zero", 0.001),
    ("gate>=0.01", "thresh_zero", 0.01),
    ("gate>=0.02", "thresh_zero", 0.02),
    ("gate>=0.05", "thresh_zero", 0.05),
    ("gate>=0.08", "thresh_zero", 0.08),
    ("gate>=0.10", "thresh_zero", 0.10),
    ("gate>=0.12", "thresh_zero", 0.12),
    ("gate>=0.15", "thresh_zero", 0.15),
    ("gate>=0.18", "thresh_zero", 0.18),
    ("gate>=0.20", "thresh_zero", 0.20),
    ("gate>=0.22", "thresh_zero", 0.22),
    ("cond>=0.05", "thresh_cond", 0.05),
    ("cond>=0.10", "thresh_cond", 0.10),
    ("cond>=0.15", "thresh_cond", 0.15),
    ("cond>=0.20", "thresh_cond", 0.20),
    ("band[0.05,0.15]", "band_zero", (0.05, 0.15)),
    ("band[0.05,0.20]", "band_zero", (0.05, 0.20)),
    ("band[0.05,0.22]", "band_zero", (0.05, 0.22)),
    ("band[0.10,0.20]", "band_zero", (0.10, 0.20)),
    ("band[0.00,0.20]", "band_zero", (0.00, 0.20)),
    ("stride=2", "stride", 2),
    ("stride=3", "stride", 3),
    ("stride=4", "stride", 4),
    ("stride=5", "stride", 5),
    ("stride=6", "stride", 6),
    ("stride=8", "stride", 8),
    ("stride=10", "stride", 10),
]


def fast_5_features(vals, x=None):
    vals = np.asarray(vals, dtype=np.float64)
    if x is None:
        x = np.arange(len(vals), dtype=np.float64)
    else:
        x = np.asarray(x, dtype=np.float64)
    keep = np.isfinite(vals)
    vals, x = vals[keep], x[keep]
    n = len(vals)
    if n == 0:
        return np.zeros(5, dtype=np.float64)
    if n < 4:
        m = float(vals.mean())
        return np.array([m, m, m, 0.0, 0.0], dtype=np.float64)
    q1, q3 = n // 4, n - n // 4
    mu_e = float(vals[:q1].mean()) if q1 else float(vals[0])
    mu_m = float(vals[q1:q3].mean())
    mu_l = float(vals[q3:].mean())
    dx = x - x.mean()
    dy = vals - vals.mean()
    denom = float(np.dot(dx, dx))
    if denom > 0:
        slope = float(np.dot(dx, dy) / denom)
        ss_tot = float(np.dot(dy, dy))
        if ss_tot > 0:
            diff = dy - slope * dx
            r2 = float(1.0 - np.dot(diff, diff) / ss_tot)
        else:
            r2 = 0.0
    else:
        slope, r2 = 0.0, 0.0
    return np.array([mu_e, mu_m, mu_l, slope, r2], dtype=np.float64)


def masked_position_features(vals, mask):
    L = len(vals)
    q1, q3 = L // 4, L - L // 4
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return np.zeros(5, dtype=np.float64)
    v = vals[idx]
    m_e = idx < q1
    m_m = (idx >= q1) & (idx < q3)
    m_l = idx >= q3
    mu_e = float(v[m_e].mean()) if m_e.any() else 0.0
    mu_m = float(v[m_m].mean()) if m_m.any() else 0.0
    mu_l = float(v[m_l].mean()) if m_l.any() else 0.0
    if len(idx) < 2:
        return np.array([mu_e, mu_m, mu_l, 0.0, 0.0], dtype=np.float64)
    x = idx.astype(np.float64)
    dx = x - x.mean()
    dy = v - v.mean()
    denom = float(np.dot(dx, dx))
    if denom > 0:
        slope = float(np.dot(dx, dy) / denom)
        ss_tot = float(np.dot(dy, dy))
        if ss_tot > 0:
            diff = dy - slope * dx
            r2 = float(1.0 - np.dot(diff, diff) / ss_tot)
        else:
            r2 = 0.0
    else:
        slope, r2 = 0.0, 0.0
    return np.array([mu_e, mu_m, mu_l, slope, r2], dtype=np.float64)


def eval_cv(X_train_src, X_test_src, y, fold_splits):
    oof = np.full(len(y), np.nan)
    for tr, te in fold_splits:
        m = C.build_model("lr").fit(X_train_src[tr], y[tr])
        oof[te] = m.predict_proba(X_test_src[te])[:, 1]
    auroc = float(roc_auc_score(y, oof))
    y_wrong = 1 - y
    prg_wrong = float(average_precision_score(y_wrong, -oof) - y_wrong.mean())
    return auroc, prg_wrong


def pearson_safe(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def eval_approx_matrix(X_ue, X_base, X_ue_exact, X_all_exact, y, fold_splits):
    X_all = np.hstack([X_base, X_ue])
    r_e = pearson_safe(X_ue_exact[:, 0], X_ue[:, 0])
    r_m = pearson_safe(X_ue_exact[:, 1], X_ue[:, 1])
    r_l = pearson_safe(X_ue_exact[:, 2], X_ue[:, 2])
    r_s = pearson_safe(X_ue_exact[:, 3], X_ue[:, 3])
    denom = float(np.mean(np.abs(X_ue_exact[:, :3])))
    rel_mae = float(np.mean(np.abs(X_ue_exact[:, :3] - X_ue[:, :3])) / denom) if denom > 0 else 0.0
    auc_ue_re, prg_ue_re = eval_cv(X_ue, X_ue, y, fold_splits)
    auc_ue_di, prg_ue_di = eval_cv(X_ue_exact, X_ue, y, fold_splits)
    auc_all_re, prg_all_re = eval_cv(X_all, X_all, y, fold_splits)
    auc_all_di, prg_all_di = eval_cv(X_all_exact, X_all, y, fold_splits)
    return {
        "r_mean": (r_e + r_m + r_l) / 3.0,
        "r_early": r_e, "r_mid": r_m, "r_late": r_l, "r_slope": r_s,
        "rel_mae_mean": rel_mae,
        "auc_ue_retrain": auc_ue_re, "auc_ue_dropin": auc_ue_di,
        "auc_all_retrain": auc_all_re, "auc_all_dropin": auc_all_di,
        "prg_wrong_all_retrain": prg_all_re, "prg_wrong_all_dropin": prg_all_di,
    }


def load_ref():
    ref = {}
    for p in (REF_MAIN, REF_GRANITE):
        with open(p) as f:
            for r in csv.DictReader(f):
                if r["estimable"] == "True":
                    ref[(r["model"], r["dataset"], r["setting"], str(r["cutoff"]), r["group"])] = float(r["auroc_pooled"])
    return ref


def main():
    t0 = time.time()
    out_dir = ROOT / "paper/figures/epistemic-gating-20261214"
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = load_ref()
    labels, digest, inputs = rq2.load_labels(), rq2.digest_fn(), []
    records = []

    for model in rq2.MODELS:
        for ds in rq2.DATASETS:
            for st in rq2.SETTINGS:
                cid = f"{model}_{ds}_{st}"
                data, _ = rq2.cell_data(cid, labels, digest, inputs)
                for cutoff in (None, 300):
                    cut_s = "full" if cutoff is None else str(cutoff)
                    valid = []
                    for d in data:
                        s = d[2]
                        ud = np.asarray(s["distributional"] if cutoff is None else s["distributional"][:cutoff], dtype=np.float64)
                        uc = np.asarray(s["committal"] if cutoff is None else s["committal"][:cutoff], dtype=np.float64)
                        ue = np.asarray(s["epistemic"] if cutoff is None else s["epistemic"][:cutoff], dtype=np.float64)
                        if len(ud) < 4:
                            continue
                        valid.append((d[1], ud, uc, ue))
                    if not valid:
                        continue
                    y = np.array([v[0] for v in valid], dtype=int)
                    if not C.estimable(y):
                        continue
                    fold_splits = C.folds(y)
                    X_base = np.array([np.concatenate([fast_5_features(v[1]), fast_5_features(v[2])]) for v in valid])
                    tot_tokens = sum(len(v[3]) for v in valid)
                    X_ue_exact = np.array([fast_5_features(v[3]) for v in valid])
                    X_all_exact = np.hstack([X_base, X_ue_exact])

                    auc_no_ue, prg_no_ue = eval_cv(X_base, X_base, y, fold_splits)
                    key_noue = (model, ds, st, cut_s, "without_epistemic")
                    if key_noue in ref and abs(ref[key_noue] - auc_no_ue) > 1e-9:
                        raise RuntimeError(f"without_epistemic mismatch on {key_noue}: {auc_no_ue} vs {ref[key_noue]}")

                    records.append({
                        "model": model, "dataset": ds, "setting": st, "cutoff": cut_s,
                        "strategy": "no_epistemic", "kind": "none", "n": len(y),
                        "compute_pct": 0.0, "r_mean": 0.0, "r_early": 0.0, "r_mid": 0.0,
                        "r_late": 0.0, "r_slope": 0.0, "rel_mae_mean": 1.0,
                        "auc_ue_retrain": 0.5, "auc_ue_dropin": 0.5,
                        "auc_all_retrain": auc_no_ue, "auc_all_dropin": auc_no_ue,
                        "prg_wrong_all_retrain": prg_no_ue, "prg_wrong_all_dropin": prg_no_ue,
                    })

                    for sname, kind, param in STRATEGIES:
                        if kind == "stride":
                            k = param
                            phase_metrics = []
                            comp_pcts = []
                            for off in range(k):
                                feats = []
                                kept = 0
                                for _, _, _, ue in valid:
                                    idx = np.arange(off, len(ue), k)
                                    if len(idx) == 0:
                                        idx = np.array([0])
                                    feats.append(fast_5_features(ue[idx], x=idx.astype(np.float64)))
                                    kept += len(idx)
                                X_ue = np.array(feats)
                                phase_metrics.append(eval_approx_matrix(X_ue, X_base, X_ue_exact, X_all_exact, y, fold_splits))
                                comp_pcts.append(100.0 * kept / tot_tokens)
                            avg_m = {mk: float(np.mean([pm[mk] for pm in phase_metrics])) for mk in phase_metrics[0]}
                            records.append({
                                "model": model, "dataset": ds, "setting": st, "cutoff": cut_s,
                                "strategy": sname, "kind": kind, "n": len(y),
                                "compute_pct": float(np.mean(comp_pcts)),
                                **avg_m,
                            })
                        else:
                            feats = []
                            kept = 0
                            for _, _, uc, ue in valid:
                                if kind == "exact":
                                    f5, k_cnt = fast_5_features(ue), len(ue)
                                elif kind == "thresh_zero":
                                    mask = uc >= param
                                    f5, k_cnt = fast_5_features(np.where(mask, ue, 0.0)), int(mask.sum())
                                elif kind == "thresh_cond":
                                    mask = uc >= param
                                    f5, k_cnt = masked_position_features(ue, mask), int(mask.sum())
                                elif kind == "band_zero":
                                    lo, hi = param
                                    mask = (uc >= lo) & (uc <= hi)
                                    f5, k_cnt = fast_5_features(np.where(mask, ue, 0.0)), int(mask.sum())
                                feats.append(f5)
                                kept += k_cnt
                            X_ue = np.array(feats)
                            m_res = eval_approx_matrix(X_ue, X_base, X_ue_exact, X_all_exact, y, fold_splits)
                            if kind == "exact":
                                k_all = (model, ds, st, cut_s, "all")
                                k_ue = (model, ds, st, cut_s, "epistemic_only")
                                if k_all in ref and abs(ref[k_all] - m_res["auc_all_retrain"]) > 1e-9:
                                    raise RuntimeError(f"all mismatch {k_all}: {m_res['auc_all_retrain']} vs {ref[k_all]}")
                                if k_ue in ref and abs(ref[k_ue] - m_res["auc_ue_retrain"]) > 1e-9:
                                    raise RuntimeError(f"ue mismatch {k_ue}: {m_res['auc_ue_retrain']} vs {ref[k_ue]}")
                            records.append({
                                "model": model, "dataset": ds, "setting": st, "cutoff": cut_s,
                                "strategy": sname, "kind": kind, "n": len(y),
                                "compute_pct": 100.0 * kept / tot_tokens,
                                **m_res,
                            })
                print(f"[{time.time()-t0:5.1f}s] {cid}", flush=True)

    keys = list(records[0].keys())
    with open(out_dir / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(records)

    (out_dir / "summary.json").write_text(json.dumps({
        "written_at": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/analysis/epistemic_committal_gating.py",
        "protocol": "Same 49 estimable RQ2 cells, labels, folds and LogisticRegression(C=1) as rq2_classifiers.py; stride averaged across all k phase offsets",
        "checked_against": [str(REF_MAIN.relative_to(ROOT)), str(REF_GRANITE.relative_to(ROOT))],
        "rows": len(records),
        "seconds": round(time.time() - t0, 1),
    }, indent=2) + "\n")
    print(f"Wrote {len(records)} rows to {out_dir} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
