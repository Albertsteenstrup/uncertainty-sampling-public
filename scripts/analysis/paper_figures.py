#!/usr/bin/env python3
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[2]
F = ROOT / "paper/figures"
OUT = F / "paper-20261127"
MODELS = ["llama-3.2-1b", "qwen2.5-0.5b", "qwen3-0.6b", "deepseek-r1-distill-qwen-1.5b", "granite-4.2-3b"]
MLAB = {"llama-3.2-1b": "Llama-3.2", "qwen2.5-0.5b": "Qwen-2.5", "qwen3-0.6b": "Qwen-3",
        "deepseek-r1-distill-qwen-1.5b": "DeepSeek-R1", "granite-4.2-3b": "Granite-4.2"}
MCOL = {"llama-3.2-1b": "#0072B2", "qwen2.5-0.5b": "#E69F00", "qwen3-0.6b": "#009E73",
        "deepseek-r1-distill-qwen-1.5b": "#D55E00", "granite-4.2-3b": "#CC79A7"}
MMARK = {"llama-3.2-1b": "o", "qwen2.5-0.5b": "s", "qwen3-0.6b": "^", "deepseek-r1-distill-qwen-1.5b": "D",
         "granite-4.2-3b": "v"}
DATASETS = ["gsm8k", "math-500"]
DLAB = {"gsm8k": "GSM8K", "math-500": "MATH-500"}
SETTINGS = ["greedy", "topp0.95-t0.6", "nocut-t0.6", "topp0.95-t1.0", "minp0.1-t1.5", "topp0.95-t1.5"]
SAMPLED = SETTINGS[1:]
SNUM = {"greedy": 1, "topp0.95-t0.6": 2, "nocut-t0.6": 3, "topp0.95-t1.0": 4, "minp0.1-t1.5": 5, "topp0.95-t1.5": 6}
SLAB = {"greedy": "greedy", "topp0.95-t0.6": "T 0.6\ntop-p", "nocut-t0.6": "T 0.6\nno cut", "topp0.95-t1.0": "T 1.0\ntop-p",
        "minp0.1-t1.5": "T 1.5\nmin-p", "topp0.95-t1.5": "T 1.5\ntop-p"}
STEX = {"greedy": "greedy", "topp0.95-t0.6": "0.6 top-$p$", "nocut-t0.6": "0.6 none", "topp0.95-t1.0": "1.0 top-$p$",
        "minp0.1-t1.5": "1.5 min-$p$", "topp0.95-t1.5": "1.5 top-$p$"}
MEASURES = ["distributional", "committal", "epistemic"]
MEASLAB = {"distributional": "Entropy", "committal": "Committal", "epistemic": "Epistemic"}
PROFILE = ["mu_early", "mu_mid", "mu_late", "slope", "r2"]
PLAB = {"mu_early": "early", "mu_mid": "middle", "mu_late": "late", "slope": "slope", "r2": "$r^2$"}
MARGIN = -0.05
BY_NUMBER = sorted(SETTINGS, key=lambda s: SNUM[s])
NUM = {}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
    "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42, "savefig.dpi": 300,
})


def with_granite(base, granite, name):
    a = pd.read_csv(F / base / name)
    b = pd.read_csv(F / granite / name)
    return pd.concat([a[a.model != "granite-4.2-3b"], b], ignore_index=True)


def rng(values, digits=3):
    return [round(float(np.nanmin(values)), digits), round(float(np.nanmax(values)), digits)]


def rq1():
    s = pd.read_csv(F / "rq1-shift-20261127/shift.csv")
    g = s[(s.reference == "greedy") & (s.verdict != "not estimable")]
    table = {}
    stats = {}
    for cls in ["correct", "incorrect"]:
        for j, st in enumerate(SAMPLED):
            n_pairs = g[(g["class"] == cls) & (g.setting == st)].groupby(["model", "dataset"]).ngroups
            table.setdefault(f"{cls}|pairs", {})[st] = n_pairs
            for m in MEASURES:
                for f in PROFILE:
                    c = g[(g["class"] == cls) & (g.setting == st) & (g.measure == m) & (g.feature == f)]
                    if not len(c):
                        continue
                    med = float(c.d.median())
                    up, down = int((c.verdict == "rises").sum()), int((c.verdict == "falls").sum())
                    table[f"{cls}|{st}|{m}|{f}"] = {"median_d": round(med, 3), "rises": up, "falls": down, "pairs": len(c)}
                    agree = up if med > 0 else down
                    stats[(cls, st, m, f)] = (med, float(c.d.quantile(0.25)), float(c.d.quantile(0.75)), agree >= len(c) / 2)
    fcol = {"mu_early": "#08519c", "mu_mid": "#4292c6", "mu_late": "#9ecae1", "slope": "#d95f0e", "r2": "#7f7f7f"}
    fmk = {"mu_early": "o", "mu_mid": "o", "mu_late": "o", "slope": "D", "r2": "s"}
    order = ["distributional", "committal", "epistemic"]
    CX = {"correct": -0.21, "incorrect": 0.21}
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.3), sharey=True, gridspec_kw={"wspace": 0.06})
    x = np.arange(len(SAMPLED))
    for ax, m in zip(axes, order):
        for xi in x:
            ax.axvspan(xi + CX["incorrect"] - 0.19, xi + CX["incorrect"] + 0.19, color="0.9", lw=0, zorder=0)
        ax.axhline(0, color="black", lw=0.5, zorder=1)
        for cls in ("correct", "incorrect"):
            for k, f in enumerate(PROFILE):
                for xi, st in zip(x, SAMPLED):
                    p = stats.get((cls, st, m, f))
                    if not p:
                        continue
                    xp = xi + CX[cls] + (k - 2) * 0.07
                    ax.plot([xp, xp], [p[1], p[2]], color=fcol[f], lw=0.6, alpha=0.45, solid_capstyle="butt", zorder=2)
                    ax.plot(xp, p[0], fmk[f], ms=2.6 if fmk[f] == "o" else 2.2, color=fcol[f], mew=0.7, zorder=3)
        ax.set_xticks(x)
        few = {st for st in SAMPLED if min(table[f"{c}|pairs"][st] for c in ("correct", "incorrect")) < 5}
        ax.set_xticklabels([SLAB[st] + ("*" if st in few else "") for st in SAMPLED])
        ax.set_xlim(-0.5, len(SAMPLED) - 0.5)
        sym = {"distributional": "D", "committal": "C", "epistemic": "E"}[m]
        ax.set_title(f"{MEASLAB[m]} $U_{{\\mathrm{{{sym}}}}}$", pad=3)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("Cohen's $d$ from greedy")
    h = [plt.Line2D([], [], color=fcol[f], ls="none", marker=fmk[f], ms=2.8, label=PLAB[f]) for f in PROFILE]
    h += [plt.Rectangle((0, 0), 1, 1, fc="0.9", lw=0, label="incorrect traces")]
    fig.legend(handles=h, loc="lower center", ncol=6, frameon=False, handlelength=1.2, columnspacing=1.2,
               bbox_to_anchor=(0.5, 0.93))
    fig.savefig(OUT / "fig-rq1-shift.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    def cell(cls, st, m, f):
        return table[f"{cls}|{st}|{m}|{f}"]
    NUM["rq1"] = {
        "rule": "95% interval over questions; rises/falls when it excludes 0; estimable with >= 5 traces per group",
        "cells": table,
        "estimable_cells_greedy": int(len(g)), "all_cells_greedy": int((s.reference == "greedy").sum()),
        "verdict_counts_greedy": {k: int(v) for k, v in s[s.reference == "greedy"].verdict.value_counts().items()},
    }
    c = s[(s.reference != "greedy") & (s.verdict != "not estimable")]
    con = {}
    for (ref, st), b in c.groupby(["reference", "setting"]):
        con[f"{ref}->{st}"] = {
            "cells": int(len(b)), "rises": int((b.verdict == "rises").sum()), "falls": int((b.verdict == "falls").sum()),
            "median_abs_d": round(float(b.d.abs().median()), 3),
            "by_measure_median_d_means": {m: round(float(b[(b.measure == m) & b.feature.str.startswith("mu")].d.median()), 3) for m in MEASURES},
        }
    NUM["rq1"]["contrasts"] = con
    o = pd.read_csv(F / "rq1-shift-20261127/outcomes.csv")
    NUM["outcomes"] = {
        "token_limit_share_by_setting": {st: rng(o[o.setting == st].token_limit_share) for st in SETTINGS},
        "accuracy_by_setting": {st: rng(o[o.setting == st].accuracy_of_labelled) for st in SETTINGS},
        "responses": int(o.questions.sum()), "labelled": int((o.correct + o.wrong).sum()),
        "token_limit": int(o.token_limit.sum()), "no_final": int(o.no_final.sum()),
    }
    t15 = o[o.setting == "topp0.95-t1.5"]
    rm = o[(o.benchmark == "MATH-500") & o.model.isin(["qwen3-0.6b", "deepseek-r1-distill-qwen-1.5b", "granite-4.2-3b"])
           & (o.setting != "topp0.95-t1.5")]
    NUM["outcomes"]["token_limit_topp_t15"] = int(t15.token_limit.sum())
    NUM["outcomes"]["token_limit_share_topp_t15_by_run"] = {f"{MLAB[r.model]}|{r.benchmark}": round(r.token_limit_share, 3) for r in t15.itertuples()}
    NUM["outcomes"]["token_limit_reasoning_math_other_settings"] = int(rm.token_limit.sum())
    NUM["outcomes"]["token_limit_share_reasoning_math_other_settings"] = rng(rm.token_limit_share)
    NUM["outcomes"]["other_responses"] = int(o.questions.sum() - (o.correct + o.wrong).sum())
    NUM["outcomes"]["token_limit_two_cases"] = int(t15.token_limit.sum() + rm.token_limit.sum())
    NUM["outcomes"]["labelled_topp_t15_by_run"] = {f"{MLAB[r.model]}|{r.benchmark}": int(r.usable) for r in t15.itertuples()}
    return o


OUTC = [("correct", "correct", "#2166AC", "white"), ("wrong", "incorrect", "#C0504D", "white"),
        ("token_limit", "token limit", "#C5CCD6", "#1A1A1A"), ("no_final", "no final answer", "#E8B04A", "#1A1A1A")]
UNLABELLED = {("deepseek-r1-distill-qwen-1.5b", "GSM8K", "topp0.95-t1.5"): 1}


def fig_outcomes(o):
    from matplotlib.patches import Rectangle
    fig, axes = plt.subplots(2, len(MODELS), figsize=(6.3, 2.9),
                             gridspec_kw={"wspace": 0.08, "hspace": 0.12})
    for i, d in enumerate(DATASETS):
        for j, m in enumerate(MODELS):
            ax = axes[i, j]
            for k, st in enumerate(SETTINGS):
                r = o[(o.model == m) & (o.benchmark == DLAB[d]) & (o.setting == st)].iloc[0]
                parts = [int(r[c]) for c, _, _, _ in OUTC]
                assert sum(parts) + UNLABELLED.get((m, DLAB[d], st), 0) == int(r.questions) == 500, (m, d, st)
                left = 0
                for (c, _, col, ink), n in zip(OUTC, parts):
                    ax.barh(k, n, left=left, height=0.74, color=col, edgecolor="white", linewidth=0.4, zorder=3)
                    if n >= 70:
                        ax.text(left + n / 2, k, str(n), ha="center", va="center", fontsize=5.3, color=ink, zorder=4)
                    left += n
            ax.set_xlim(0, 500)
            ax.set_ylim(len(SETTINGS) - 0.45, -0.55)
            ax.set_xticks([0, 250, 500])
            ax.grid(axis="x", color="#E6E6E6", lw=0.4, zorder=0)
            ax.tick_params(axis="y", length=0)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            if i == 0:
                ax.set_title(MLAB[m], pad=3)
            ax.set_yticks(range(len(SETTINGS)))
            ax.set_yticklabels([SLAB[st].replace("\n", " ") for st in SETTINGS] if j == 0 else [])
            if j == 0:
                ax.text(-0.66, 0.5, DLAB[d], rotation=90, ha="center", va="center", fontsize=7.5, transform=ax.transAxes)
            ax.set_xticklabels(["0", "250", "500" if j == len(MODELS) - 1 else ""] if i == 1 else [])
    fig.text(0.53, 0.035, "responses of the 500 questions", ha="center", va="top", fontsize=7)
    handles = [Rectangle((0, 0), 1, 1, fc=col, ec="none") for _, _, col, _ in OUTC]
    fig.legend(handles, [lab for _, lab, _, _ in OUTC], loc="lower center", bbox_to_anchor=(0.53, 0.955), ncol=4,
               frameon=False, handlelength=1.2, handleheight=0.8, columnspacing=1.4)
    fig.savefig(OUT / "fig-outcomes.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    reasoning = {"qwen3-0.6b", "deepseek-r1-distill-qwen-1.5b", "granite-4.2-3b"}
    rerun_4096 = {
        (m, d, st)
        for m in MODELS for d in DATASETS for st in BY_NUMBER
        if (m in reasoning and d == "math-500")
        or (st == "topp0.95-t1.5" and not (m == "qwen3-0.6b" and d == "gsm8k"))
    }
    assert len(rerun_4096) == 24
    for p in sorted((ROOT / "data").glob("production-*/*/*_metadata.json")):
        if "partial" in str(p):
            continue
        md = json.loads(p.read_text())
        mt = md.get("vllm_sampling_params", {}).get("max_tokens")
        if mt is None:
            continue
        run = p.parent.name
        for m in MODELS:
            if run.startswith(m + "_"):
                rest = run[len(m) + 1:]
                for d in DATASETS:
                    if rest.startswith(d + "_"):
                        st = rest[len(d) + 1:]
                        if st in SNUM:
                            expected = (4096 if (m, d, st) in rerun_4096 else 3072) + (1024 if m in reasoning else 0)
                            assert mt == expected, (run, mt, expected)

    tbl = [
        "\\begin{tabular}{ll" + "c" * 6 + "}",
        "\\toprule",
        "& & greedy & T 0.6 & T 0.6 & T 1.0 & T 1.5 & T 1.5 \\\\",
        "Model & Benchmark & & top-$p$ & none & top-$p$ & min-$p$ & top-$p$ \\\\",
        "\\midrule",
    ]
    for m in MODELS:
        mlab = f"{MLAB[m]}$^{{\\dagger}}$" if m in reasoning else MLAB[m]
        for d in DATASETS:
            cells = []
            for st in BY_NUMBER:
                r = o[(o.model == m) & (o.benchmark == DLAB[d]) & (o.setting == st)].iloc[0]
                pct = 100.0 * float(r.token_limit_share)
                if (m, d, st) in rerun_4096:
                    cells.append(f"\\textbf{{{pct:.1f}\\%}}$^{{*}}$")
                else:
                    cells.append(f"{pct:.1f}\\%")
            tbl.append(f"{mlab} & {DLAB[d]} & " + " & ".join(cells) + " \\\\")
    tbl += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab-truncation.tex").write_text("\n".join(tbl) + "\n")
    NUM["outcomes"]["rerun_4096_count"] = len(rerun_4096)


def rq2():
    pv = with_granite("rq2-pr-verdicts-20261123", "rq2-pr-verdicts-20261124-granite", "pr_verdicts.csv")
    res = with_granite("rq2-classifiers-20261118b", "rq2-classifiers-20261124-granite", "results.csv")
    bv = with_granite("rq2-baselines-20261119", "rq2-baselines-20261124-granite", "baseline_verdicts.csv")
    pv["cutoff"], res["cutoff"], bv["cutoff"] = pv.cutoff.astype(str), res.cutoff.astype(str), bv.cutoff.astype(str)

    def verdict(r):
        if not np.isfinite(r.q05):
            return "not estimable"
        return "as well or better" if r.q05 > MARGIN else "worse" if r.q95 < MARGIN else "inconclusive"
    au = pv[pv.metric == "auroc"].copy()
    au["v90"] = au.apply(verdict, axis=1)
    full = au[(au.method == "lr") & (au.cutoff == "full")]
    est = full[full.v90 != "not estimable"]
    cut = au[(au.method == "lr") & (au.v90 != "not estimable")]
    lr = res[(res.method == "lr") & (res.cutoff == "full") & (res.traces == "all")]
    lre = lr[lr.estimable == True]  # noqa: E712
    greedy_gsm = res[(res.cutoff == "full") & (res.traces == "all") & (res.setting == "greedy") & (res.dataset == "gsm8k")]
    at300 = res[(res.method == "lr") & (res.cutoff == "300") & (res.traces == "all") & (res.setting == "greedy") & (res.dataset == "gsm8k")]
    bfull = bv[(bv.classifier == "lr") & (bv.cutoff == "full") & bv.difference.notna()]
    NUM["rq2"] = {
        "rule": "paired bootstrap over 500 question ids, 10,000 resamples; as well or better = 5th percentile of "
                "(setting - greedy) above -0.05; worse = 95th percentile below -0.05; else inconclusive",
        "lr_full_comparisons": int(len(full)), "lr_full_estimable": int(len(est)),
        "lr_full_verdicts": {k: int(v) for k, v in full.v90.value_counts().items()},
        "lr_full_verdicts_planned_two_sided_95": {k: int(v) for k, v in full.verdict.value_counts().items()},
        "lr_full_by_setting": {st: {k: int(v) for k, v in est[est.setting == st].v90.value_counts().items()} for st in SAMPLED},
        "lr_full_by_model": {MLAB[m]: {k: int(v) for k, v in est[est.model == m].v90.value_counts().items()} for m in MODELS},
        "lr_full_point_difference_above_margin": int((est.difference > MARGIN).sum()),
        "lr_full_difference_range": rng(est.difference),
        "lr_full_median_interval_width_90": round(float((est.q95 - est.q05).median()), 3),
        "lr_full_lowest": est.sort_values("difference").head(3)[["model", "dataset", "setting", "difference", "q05", "q95"]].round(3).to_dict("records"),
        "lr_all_cutoffs_verdicts": {k: int(v) for k, v in cut.v90.value_counts().items()}, "lr_all_cutoffs_n": int(len(cut)),
        "lr_full_auroc_range": rng(lre.auroc_mean), "lr_full_estimable_cells": int(len(lre)), "cells": int(len(lr)),
        "greedy_gsm8k": {f"{MLAB[r.model]}|{r.method}": [round(r.auroc_mean, 3), round(r.auroc_sd, 3), int(r.n_correct), int(r.n_wrong)]
                         for r in greedy_gsm[greedy_gsm.method.isin(["lr", "gb"])].itertuples()},
        "greedy_gsm8k_at_300_tokens": {MLAB[r.model]: round(r.auroc_mean, 3) for r in at300.itertuples() if r.estimable},
        "baselines_full": {b: {"verdicts": {k: int(v) for k, v in x.verdict.value_counts().items()},
                               "baseline_at_least_as_high": int((x.auroc_baseline >= x.auroc_classifier).sum()), "cells": int(len(x)),
                               "difference_range": rng(x.difference), "median_difference": round(float(x.difference.median()), 3)}
                           for b, x in bfull.groupby("baseline")},
        "best_single_score_at_least_as_high": int((bfull.groupby(["model", "dataset", "setting"]).apply(
            lambda x: (x.auroc_baseline >= x.auroc_classifier).any(), include_groups=False)).sum()),
    }
    try:
        fg = pd.concat([pd.read_csv(F / "rq2-feature-groups-20261120/groups.csv").query("model != 'granite-4.2-3b'"),
                        pd.read_csv(F / "rq2-feature-groups-20261124-granite/groups.csv")])
        NUM["rq2"]["feature_groups_columns"] = list(fg.columns)
    except Exception as err:
        NUM["rq2"]["feature_groups_error"] = str(err)

    pg = pv[(pv.metric == "pr_gain") & (pv.method == "lr") & (pv.cutoff == "full")].copy()
    pg["v90"] = pg.apply(verdict, axis=1)
    NUM["rq2"]["pr_gain_full_verdicts"] = {pos: {k: int(v) for k, v in g.v90.value_counts().items()} for pos, g in pg.groupby("positive")}
    au2 = pv.copy()
    au2["v90"] = au2.apply(verdict, axis=1)
    au2["positive"] = au2.positive.fillna("-")
    for key, meth, c in (("gb_full_verdicts", "gb", "full"), ("lr_300_verdicts", "lr", "300")):
        x = au2[(au2.method == meth) & (au2.cutoff == c) & (au2.setting != "greedy")]
        NUM["rq2"][key] = {f"{mt}|{po}": {k: int(n) for k, n in y.v90.value_counts().items()}
                           for (mt, po), y in x.groupby(["metric", "positive"])}
    def draw(meth, full, pg, fname, curve_key):
        lo = min(-0.3, np.floor(full[full.v90 != "not estimable"].q05.min() * 10) / 10)
        step = 0.1 if lo >= -0.3 else 0.2
        yt = [round(float(t), 1) for t in np.arange(lo, 0.25, step)]
        BAND, Y_COR, Y_INC, TOP = 0.285, 0.315, 0.355, 0.38
        PRMARK = {"as well or better": ("^", 2.6, "#2f7d3c"), "inconclusive": (".", 2.4, "#8a8a8a"), "worse": ("v", 3.2, "#b22222")}
        fig, axes = plt.subplots(1, 3, figsize=(6.3, 1.8), gridspec_kw={"width_ratios": [1, 1, 0.95], "wspace": 0.3})
        for ax, d in zip(axes[:2], DATASETS):
            ax.axhspan(lo - 0.1, MARGIN, color="#f4e3e3", lw=0, zorder=0)
            ax.axhspan(BAND, 1, color="#f3f3f3", lw=0, zorder=0)
            ax.axhline(BAND, color="#bbbbbb", lw=0.5)
            ax.axhline(0, color="black", lw=0.5)
            ax.axhline(MARGIN, color="#a33", lw=0.6, ls="--")
            for k, m in enumerate(MODELS):
                for j, st in enumerate(SAMPLED):
                    r = full[(full.model == m) & (full.dataset == d) & (full.setting == st)]
                    if not len(r) or r.v90.iloc[0] == "not estimable":
                        continue
                    r = r.iloc[0]
                    x = j + (k - 2) * 0.16
                    ok = r.v90 == "as well or better"
                    worse = r.v90 == "worse"
                    mfc = MCOL[m] if ok else ("#b22222" if worse else "white")
                    ax.plot([x, x], [r.q05, min(r.q95, BAND - 0.005)], color=MCOL[m], lw=1.1 if (ok or worse) else 0.8, alpha=1 if (ok or worse) else 0.75)
                    ax.plot(x, r.difference, MMARK[m], ms=3.5 if worse else 3.2, color=MCOL[m], mfc=mfc, mew=0.8 if worse else 0.7)
                    for pos, y in (("correct", Y_COR), ("wrong", Y_INC)):
                        q = pg[(pg.model == m) & (pg.dataset == d) & (pg.setting == st) & (pg.positive == pos)]
                        if len(q) and q.v90.iloc[0] in PRMARK:
                            mk, ms, col = PRMARK[q.v90.iloc[0]]
                            ax.plot(x, y, mk, ms=ms, color=col, mew=0)
            ax.set_xticks(range(len(SAMPLED)))
            ax.set_xticklabels([SLAB[s] for s in SAMPLED])
            ax.set_xlim(-0.55, len(SAMPLED) - 0.45)
            ax.set_ylim(lo, TOP)
            ax.set_yticks(yt + [Y_COR, Y_INC])
            ax.set_title(DLAB[d], pad=3)
            ax.tick_params(axis="x", length=0)
        axes[0].text(0.02, 0.035, "red: below the margin;\nan interval wholly here = worse", transform=axes[0].transAxes,
                     ha="left", va="bottom", fontsize=5.2, color="#a33", linespacing=0.95, zorder=1)
        axes[0].set_ylabel("AUROC, setting $-$ greedy")
        axes[0].set_yticklabels([f"$-${-t:.1f}" if t < 0 else f"{t:.1f}" for t in yt] + ["correct", "incorrect"])
        for lab in axes[0].get_yticklabels()[-2:]:
            lab.set_fontsize(5.2)
        axes[1].set_yticklabels([])
        prh = [plt.Line2D([], [], marker=mk, color=col, lw=0, ms=ms + 0.4, label=v) for v, (mk, ms, col) in PRMARK.items()]
        fig.legend(handles=prh, title="precision-recall gain (grey band):", title_fontsize=5.5, fontsize=5.5, loc="upper center",
                   ncol=3, frameon=False, handlelength=0.8, columnspacing=0.8,
                   bbox_to_anchor=((axes[0].get_position().x0 + axes[1].get_position().x1) / 2, axes[0].get_position().y0 - 0.15))
        handles = [plt.Line2D([], [], marker=MMARK[m], color=MCOL[m], lw=0.8, ms=3.2, label=MLAB[m]) for m in MODELS]
        fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, handlelength=1.2, columnspacing=1.0,
                   bbox_to_anchor=((axes[0].get_position().x0 + axes[1].get_position().x1) / 2, 0.93))
        ax = axes[2]
        cuts = ["10", "25", "50", "100", "150", "200", "300", "500", "750", "1000", "1500", "2000", "3072"]
        early = res[(res.method == meth) & (res.traces == "all") & (res.dataset == "gsm8k") & res.cutoff.isin(cuts) & (res.model != "granite-4.2-3b")]
        styles = {"greedy": ("black", "-", 1.3), "topp0.95-t0.6": ("#56B4E9", "-", 0.9), "topp0.95-t1.0": ("#E69F00", "-", 0.9),
                  "minp0.1-t1.5": ("#D55E00", "-", 0.9)}
        curve = {}
        for st, (col, ls, lw) in styles.items():
            e = early[(early.setting == st) & (early.estimable == True)]  # noqa: E712
            y = [e[e.cutoff == c].auroc_mean.mean() if (e.cutoff == c).sum() == 4 else np.nan for c in cuts]
            curve[st] = [None if not np.isfinite(v) else round(float(v), 3) for v in y]
            ax.plot([int(c) for c in cuts], y, color=col, ls=ls, lw=lw, marker="o", ms=1.8, label=SLAB[st].replace("\n", " "))
        ax.axvline(300, color="#666666", lw=0.7, ls="--", zorder=0)
        ax.set_xscale("log")
        ax.set_xticks([10, 100, 300, 1000, 3072])
        ax.set_xticklabels(["10", "100", "300", "1,000", "3,072"])
        ax.set_xlabel("first $k$ trace tokens")
        ax.set_ylabel("AUROC (mean of 4 models)", labelpad=1)
        ax.set_title("GSM8K, first tokens", pad=3)
        ax.legend(loc="lower right", frameon=False, handlelength=1.4, borderaxespad=0.2)
        ax.set_ylim(0.5, 0.82)
        NUM["rq2"][curve_key] = {"cutoffs": cuts, **curve}
        fig.savefig(OUT / fname, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)

    draw("lr", full, pg, "fig-rq2.pdf", "first_tokens_gsm8k_mean_of_4_models")
    gfull = au[(au.method == "gb") & (au.cutoff == "full")]
    gpg = pv[(pv.metric == "pr_gain") & (pv.method == "gb") & (pv.cutoff == "full")].copy()
    gpg["v90"] = gpg.apply(verdict, axis=1)
    draw("gb", gfull, gpg, "fig-rq2-gb.pdf", "gb_first_tokens_gsm8k_mean_of_4_models")
    NUM["rq2"]["gb_full_worse"] = [f"{MLAB[r.model]}|{r.dataset}|{r.setting}|{r.metric}|{r.positive}" for r in
                                  au2[(au2.method == "gb") & (au2.cutoff == "full") & (au2.v90 == "worse")].itertuples()]

    def draw_pr(meth, pg_full, fname):
        inc = pg_full[pg_full.positive == "wrong"]
        lo = min(-0.4, np.floor(inc[inc.v90 != "not estimable"].q05.min() * 10) / 10)
        hi_pt = float(inc[inc.v90 != "not estimable"].difference.max())
        if hi_pt > 0.31:
            yt = [round(float(t), 1) for t in np.arange(lo, 0.45, 0.2)]
            BAND, Y_COR, Y_INC, TOP = 0.45, 0.495, 0.555, 0.595
        else:
            yt = [round(float(t), 1) for t in np.arange(lo, 0.35, 0.1)]
            BAND, Y_COR, Y_INC, TOP = 0.32, 0.358, 0.408, 0.440
        yt = [0.0 if abs(t) < 1e-9 else t for t in yt]
        PRMARK = {"as well or better": ("^", 2.6, "#2f7d3c"), "inconclusive": (".", 2.4, "#8a8a8a"), "worse": ("v", 3.2, "#b22222")}
        fig, axes = plt.subplots(1, 3, figsize=(6.3, 1.9), gridspec_kw={"width_ratios": [1, 1, 0.95], "wspace": 0.36})
        for ax, d in zip(axes[:2], DATASETS):
            ax.axhspan(lo - 0.1, MARGIN, color="#f4e3e3", lw=0, zorder=0)
            ax.axhspan(BAND, 1, color="#f3f3f3", lw=0, zorder=0)
            ax.axhline(BAND, color="#bbbbbb", lw=0.5)
            ax.axhline(0, color="black", lw=0.5)
            ax.axhline(MARGIN, color="#a33", lw=0.6, ls="--")
            for k, m in enumerate(MODELS):
                for j, st in enumerate(SAMPLED):
                    r = inc[(inc.model == m) & (inc.dataset == d) & (inc.setting == st)]
                    if not len(r) or r.v90.iloc[0] == "not estimable":
                        continue
                    r = r.iloc[0]
                    x = j + (k - 2) * 0.16
                    ok = r.v90 == "as well or better"
                    worse = r.v90 == "worse"
                    mfc = MCOL[m] if ok else ("#b22222" if worse else "white")
                    ax.plot([x, x], [r.q05, min(r.q95, BAND - 0.005)], color=MCOL[m], lw=1.1 if (ok or worse) else 0.8,
                            alpha=1 if (ok or worse) else 0.75)
                    ax.plot(x, r.difference, MMARK[m], ms=3.5 if worse else 3.2, color=MCOL[m], mfc=mfc, mew=0.8 if worse else 0.7)
                    for pos, y in (("correct", Y_COR), ("wrong", Y_INC)):
                        q = pg_full[(pg_full.model == m) & (pg_full.dataset == d) & (pg_full.setting == st) & (pg_full.positive == pos)]
                        if len(q) and q.v90.iloc[0] in PRMARK:
                            mk, ms, col = PRMARK[q.v90.iloc[0]]
                            ax.plot(x, y, mk, ms=ms, color=col, mew=0)
            ax.set_xticks(range(len(SAMPLED)))
            ax.set_xticklabels([SLAB[s] for s in SAMPLED])
            ax.set_xlim(-0.55, len(SAMPLED) - 0.45)
            ax.set_ylim(lo, TOP)
            ax.set_yticks(yt + [Y_COR, Y_INC])
            ax.set_title(DLAB[d], pad=3)
            ax.tick_params(axis="x", length=0)
        axes[0].text(0.02, 0.035, "red: below the margin;\nan interval wholly here = worse", transform=axes[0].transAxes,
                     ha="left", va="bottom", fontsize=5.2, color="#a33", linespacing=0.95, zorder=1)
        axes[0].set_ylabel("precision-recall gain (incorrect),\nsetting $-$ greedy", fontsize=6.2, linespacing=1.05)
        axes[0].set_yticklabels([f"$-${-t:.1f}" if t < 0 else f"{t:.1f}" for t in yt] + ["correct", "incorrect"])
        for lab in axes[0].get_yticklabels()[-2:]:
            lab.set_fontsize(5.2)
        axes[1].set_yticklabels([])
        prh = [plt.Line2D([], [], marker=mk, color=col, lw=0, ms=ms + 0.4, label=v) for v, (mk, ms, col) in PRMARK.items()]
        fig.legend(handles=prh, title="precision-recall gain (grey band):", title_fontsize=5.5, fontsize=5.5, loc="upper center",
                   ncol=3, frameon=False, handlelength=0.8, columnspacing=0.8,
                   bbox_to_anchor=((axes[0].get_position().x0 + axes[1].get_position().x1) / 2, axes[0].get_position().y0 - 0.15))
        handles = [plt.Line2D([], [], marker=MMARK[m], color=MCOL[m], lw=0.8, ms=3.2, label=MLAB[m]) for m in MODELS]
        fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, handlelength=1.2, columnspacing=1.0,
                   bbox_to_anchor=((axes[0].get_position().x0 + axes[1].get_position().x1) / 2, 0.93))
        ax = axes[2]
        cuts = ["10", "25", "50", "100", "150", "200", "300", "500", "750", "1000", "1500", "2000", "3072"]
        early = pv[(pv.metric == "pr_gain") & (pv.positive == "wrong") & (pv.method == meth) &
                   (pv.dataset == "gsm8k") & pv.cutoff.isin(cuts) & (pv.model != "granite-4.2-3b")]
        styles = {"greedy": ("black", "-", 1.3), "topp0.95-t0.6": ("#56B4E9", "-", 0.9), "topp0.95-t1.0": ("#E69F00", "-", 0.9),
                  "minp0.1-t1.5": ("#D55E00", "-", 0.9)}
        for st, (col, ls, lw) in styles.items():
            if st == "greedy":
                e = early[early.gain_greedy.notna()].drop_duplicates(["model", "cutoff"])
                y = [e[e.cutoff == c].gain_greedy.mean() if (e.cutoff == c).sum() == 4 else np.nan for c in cuts]
            else:
                e = early[(early.setting == st) & early.gain_setting.notna()]
                y = [e[e.cutoff == c].gain_setting.mean() if (e.cutoff == c).sum() == 4 else np.nan for c in cuts]
            ax.plot([int(c) for c in cuts], y, color=col, ls=ls, lw=lw, marker="o", ms=1.8, label=SLAB[st].replace("\n", " "))
        ax.axhline(0, color="#aaaaaa", lw=0.5, ls=":", zorder=0)
        ax.axvline(300, color="#666666", lw=0.7, ls="--", zorder=0)
        ax.set_xscale("log")
        ax.set_xticks([10, 100, 300, 1000, 3072])
        ax.set_xticklabels(["10", "100", "300", "1,000", "3,072"])
        ax.set_xlabel("first $k$ trace tokens")
        ax.set_ylabel("precision-recall gain, incorrect\n(mean of 4 models)", labelpad=1, fontsize=6.2, linespacing=1.05)
        ax.set_title("GSM8K, first tokens", pad=3)
        ax.legend(loc="lower right", frameon=False, handlelength=1.4, borderaxespad=0.2)
        ax.set_ylim(-0.02, 0.34)
        fig.savefig(OUT / fname, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)

    draw_pr("lr", pg, "fig-rq2-pr.pdf")
    draw_pr("gb", gpg, "fig-rq2-pr-gb.pdf")

    mark = {"as well or better": "$^{+}$", "inconclusive": "", "worse": "$^{-}$", "not estimable": ""}
    feats = pd.read_csv(F / "feature-maps-20261118/per-response-features.csv").drop_duplicates()
    counts = feats[feats.question_id < 500].groupby(["model", "dataset", "setting", "correct"]).size().to_dict()
    gb_res = res[(res.method == "gb") & (res.cutoff == "full") & (res.traces == "all")]
    gbfull = bv[(bv.classifier == "gb") & (bv.cutoff == "full") & bv.difference.notna()]

    def write_auroc_table(res_df, full_df, base_df, out_name):
        tbl = ["\\begin{tabular}{ll" + "c" * 6 + "}", "\\toprule",
               "& & greedy & T 0.6 & T 0.6 & T 1.0 & T 1.5 & T 1.5 \\\\",
               "Model & Benchmark & & top-$p$ & none & top-$p$ & min-$p$ & top-$p$ \\\\", "\\midrule"]
        for m in MODELS:
            for d in DATASETS:
                cells = []
                for st in BY_NUMBER:
                    r = res_df[(res_df.model == m) & (res_df.dataset == d) & (res_df.setting == st)]
                    if not len(r) or not bool(r.estimable.iloc[0]):
                        c = counts.get((m, d, st, 1), 0), counts.get((m, d, st, 0), 0)
                        cells.append(f"{{\\scriptsize {c[0]}/{c[1]}}}")
                        continue
                    v = full_df[(full_df.model == m) & (full_df.dataset == d) & (full_df.setting == st)]
                    b = base_df[(base_df.model == m) & (base_df.dataset == d) & (base_df.setting == st)]
                    circ = "$^{\\circ}$" if len(b) and bool((b.auroc_baseline >= b.auroc_classifier).any()) else ""
                    cells.append(f"{r.auroc_mean.iloc[0]:.2f}{mark[v.v90.iloc[0]] if len(v) else ''}{circ}".replace("}$$^{", ""))
                tbl.append(f"{MLAB[m]} & {DLAB[d]} & " + " & ".join(cells) + " \\\\")
        tbl += ["\\bottomrule", "\\end{tabular}"]
        (OUT / out_name).write_text("\n".join(tbl) + "\n")

    write_auroc_table(lr, full, bfull, "tab-rq2-auroc.tex")
    write_auroc_table(gb_res, gfull, gbfull, "tab-rq2-gb-auroc.tex")

    lines = ["\\begin{tabular}{ll@{\\hspace{8pt}}cccc@{\\hspace{12pt}}cccc}", "\\toprule",
             " & & \\multicolumn{4}{c}{Greedy} & \\multicolumn{4}{c}{T 0.6, top-$p$} \\\\",
             "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}",
             "Model & Benchmark & LR & GB & SC & DC & LR & GB & SC & DC \\\\", "\\midrule"]
    shown = []
    for m in MODELS:
        for d in DATASETS:
            cells, raw = [], []
            for st in ("greedy", "topp0.95-t0.6"):
                x = bfull[(bfull.model == m) & (bfull.dataset == d) & (bfull.setting == st)]
                xg = gbfull[(gbfull.model == m) & (gbfull.dataset == d) & (gbfull.setting == st)]
                if not len(x) or not len(xg):
                    cells += ["--"] * 4
                    raw += [np.nan] * 4
                    continue
                unrounded = [float(x.auroc_classifier.iloc[0]),
                             float(xg.auroc_classifier.iloc[0]),
                             float(x[x.baseline == "self_certainty"].auroc_baseline.iloc[0]),
                             float(x[x.baseline == "deepconf_lowest_group"].auroc_baseline.iloc[0])]
                raw += unrounded
                vals = [round(v, 3) for v in unrounded]
                best = max(vals)
                cells += [f"\\textbf{{{v:.3f}}}" if v == best else f"{v:.3f}" for v in vals]
            if all(c == "--" for c in cells):
                continue
            lines.append(f"{MLAB[m]} & {DLAB[d]} & " + " & ".join(cells) + " \\\\")
            shown.append(raw)
    shown = np.array(shown)
    if np.isnan(shown).any():
        raise RuntimeError("a shown baselines row misses one setting; the mean row would mix row sets")
    mean = [round(float(v), 3) for v in shown.mean(axis=0)]
    cells = []
    for k in (0, 4):
        best = max(mean[k:k + 4])
        cells += [f"\\textbf{{{v:.3f}}}" if v == best else f"{v:.3f}" for v in mean[k:k + 4]]
    lines += ["\\midrule", f"\\multicolumn{{2}}{{l}}{{Mean of {len(shown)} rows}} & " + " & ".join(cells) + " \\\\"]
    NUM["rq2"]["baselines_mean_auroc"] = {"rows": len(shown),
                                         "greedy": dict(zip(("LR", "GB", "SC", "DC"), mean[:4])),
                                         "topp0.95-t0.6": dict(zip(("LR", "GB", "SC", "DC"), mean[4:]))}
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab-rq2-baselines.tex").write_text("\n".join(lines) + "\n")


def feature_rows(ax, rows, data, value, faded, xlabel, xlim):
    for i in range(len(rows) - 1):
        if i not in (4, 9):
            ax.axhline(i + 0.5, color="#e0e0e0", lw=0.4, zorder=0)
    for i, (m, f) in enumerate(rows):
        for r in data[(data.measure == m) & (data.feature == f)].itertuples():
            v = getattr(r, value)
            if not np.isfinite(v):
                continue
            ax.plot(v, i + (0.14 if r.dataset == "math-500" else -0.14), MMARK[r.model], ms=2.6, color=MCOL[r.model],
                    mfc=MCOL[r.model] if r.dataset == "gsm8k" else "white", mew=0.6, alpha=0.35 if faded(r) else 1, zorder=2)
    for k in (4.5, 9.5):
        ax.axhline(k, color="black", lw=0.5)
    ax.set_ylim(14.6, -0.6)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)


def feature_labels(ax, rows):
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([PLAB[f] for _, f in rows])
    for k, m in enumerate(MEASURES):
        ax.text(-0.52, 2 + 5 * k, MEASLAB[m], rotation=90, ha="center", va="center", fontsize=7.5, transform=ax.get_yaxis_transform())


SHIFT_POS = {("correct", "gsm8k"): -0.33, ("correct", "math-500"): -0.15,
             ("incorrect", "gsm8k"): 0.15, ("incorrect", "math-500"): 0.33}


def shift_rows(ax, rows, G):
    for i in range(len(rows)):
        ax.axhspan(i + 0.02, i + 0.48, color="#ebebeb", lw=0, zorder=0)
        if i < len(rows) - 1 and i not in (4, 9):
            ax.axhline(i + 0.5, color="#d8d8d8", lw=0.4, zorder=0)
    ax.axvline(84, color="#cccccc", lw=0.5, zorder=1)
    for i, (m, f) in enumerate(rows):
        sub = G[(G.measure == m) & (G.feature == f)]
        for r in sub.to_dict("records"):
            v = 100.0 - r["mean_percentile"]
            if not np.isfinite(v):
                continue
            ax.plot(v, i + SHIFT_POS[(r["class"], r["dataset"])], MMARK[r["model"]], ms=2.4, color=MCOL[r["model"]],
                    mfc=MCOL[r["model"]] if r["dataset"] == "gsm8k" else "white", mew=0.55,
                    alpha=1 if r["verdict"] in ("rises", "falls") else 0.35, zorder=2)
        for cls, yoff in (("correct", -0.24), ("incorrect", 0.24)):
            est = sub[(sub["class"] == cls) & (sub.verdict != "not estimable")]
            if len(est):
                same = ((50 - est.mean_percentile.median()) * est.rq1_d.median()) > 0
                ax.text(92, i + yoff, r"$\checkmark$" if same else r"$\times$",
                        fontsize=5.4, color="#2f7d3c" if same else "#b22222", ha="center", va="center", zorder=3)
    for y, lab in ((-0.24, "correct"), (0.24, "incorrect")):
        ax.text(2, y, lab, fontsize=4.6, color="#555555", va="center", ha="left")
    for k in (4.5, 9.5):
        ax.axhline(k, color="black", lw=0.5)
    ax.set_ylim(14.6, -0.6)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 92])
    ax.set_xticklabels(["0", "25", "50", "75", "RQ1"])
    ax.set_xlabel("samples above greedy (%)")


RQ3W = F / "rq3-within-20261212"
FOUR = MODELS[:4]
RQ3_CUTS = [10, 25, 50, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000, 3072]
RQ3_MIN_RUNS = 8
RQ3_LINES = [("lr_across", "RQ2 classifier", "#444444"), ("lr_within", "centred classifier", "#0072B2"),
             ("self_certainty", "Self-Certainty", "#E69F00"), ("deepconf_lowest_group", "DeepConf", "#009E73")]


RQ2_ACROSS = {"lr": "lr_across", "self_certainty": "self_certainty", "deepconf_lowest_group": "deepconf_lowest_group"}


def rq2_across():
    r = pd.concat([pd.read_csv(F / "rq2-classifiers-20261118b/results.csv"),
                   pd.read_csv(F / "rq2-classifiers-20261124-granite/results.csv")])
    r = r[(r.setting == "topp0.95-t0.6") & r.method.isin(list(RQ2_ACROSS)) & r.estimable.astype(bool)]
    return pd.DataFrame({"model": r.model, "dataset": r.dataset, "score": r.method.map(RQ2_ACROSS),
                         "cutoff": r.cutoff.astype(str), "variant": r.traces.map({"all": "all", "still running": "running"}),
                         "across": r.auroc_pooled})


def _across_cell(A, sc, cut, variant):
    return A[A.model.isin(FOUR) & (A.score == sc) & (A.cutoff == str(cut)) & (A.variant == ("all" if str(cut) == "full" else variant))]


def rq3_curves(C, variant):
    four = C[C.model.isin(FOUR) & (C.variant.isin([variant, "running"])) & C.estimable.astype(bool)]
    A = rq2_across()
    out = {}
    for sc, *_ in RQ3_LINES:
        pts = []
        for c in RQ3_CUTS + ["full"]:
            x = four[(four.score == sc) & (four.cutoff.astype(str) == str(c)) & ((four.variant == variant) | (four.cutoff.astype(str) == "full"))]
            y = _across_cell(A, sc, c, variant)
            na, nw = int(y.across.notna().sum()), int(x.within.notna().sum())
            if max(na, nw) >= RQ3_MIN_RUNS:
                pts.append((c, float(y.across.median()) if na >= RQ3_MIN_RUNS else np.nan,
                            float(x.within.median()) if nw >= RQ3_MIN_RUNS else np.nan, len(x)))
        out[sc] = pts
    return out


def draw_curves(ax, curves, show_legend=True):
    xpos = {c: np.log10(c) for c in RQ3_CUTS}
    xpos["full"] = np.log10(3072) + 0.45
    for sc, lab, col in RQ3_LINES:
        pts = curves[sc]
        cut = [p for p in pts if p[0] != "full"]
        full = [p for p in pts if p[0] == "full"]
        for k, ls, mk in ((1, "-", "o"), (2, "--", "s")):
            ax.plot([xpos[p[0]] for p in cut], [p[k] for p in cut], ls=ls, color=col, lw=0.9, marker=mk, ms=1.8,
                    mfc=col if k == 1 else "white", mew=0.5)
            if full:
                ax.plot([xpos["full"]], [full[0][k]], mk, color=col, ms=2.6, mfc=col if k == 1 else "white", mew=0.6)
    ax.axhline(0.5, color="black", lw=0.5, ls=":")
    ax.axvline(xpos[300], color="#666666", lw=0.7, ls="--", zorder=0)
    ax.axvline(np.log10(3072) + 0.22, color="#bbb", lw=0.5)
    ticks = [10, 100, 300, 1000]
    ax.set_xticks([xpos[t] for t in ticks] + [xpos["full"]])
    ax.set_xticklabels(["10", "100", "300", "1,000", "full"])
    ax.set_xlim(np.log10(10) - 0.12, xpos["full"] + 0.15)
    ax.set_ylim(0.4, 0.9)
    ax.set_xlabel("cut-off (trace tokens)")
    ax.set_ylabel("AUROC")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if show_legend:
        h = [plt.Line2D([], [], color=col, lw=0.9, label=lab) for _, lab, col in RQ3_LINES]
        h += [plt.Line2D([], [], color="#777", lw=0.9, ls="-", marker="o", ms=1.8, label="across questions"),
              plt.Line2D([], [], color="#777", lw=0.9, ls="--", marker="s", ms=1.8, mfc="white", label="within a question")]
        ax.legend(handles=h, loc="upper left", frameon=False, handlelength=1.8, borderaxespad=0.1, labelspacing=0.15, ncol=1)


def _rq2_setting2_median(col="auroc_mean"):
    r = pd.read_csv(F / "rq2-classifiers-20261118b/results.csv")
    r = r[(r.method == "lr") & (r.cutoff.astype(str) == "full") & (r.traces == "all") & (r.setting == "topp0.95-t0.6") & r.model.isin(FOUR)]
    return r[col].median()


def shift_incorrect(gi, gc):
    det = ["rises", "falls"]
    both = gi[gi.rq1_verdict.isin(det) & gi.verdict.isin(det)]
    m = gi.merge(gc, on=["model", "dataset", "measure", "feature"], suffixes=("", "_c"))
    bc = m[m.verdict.isin(det) & m.verdict_c.isin(det)]
    return {"runs": int(gi.groupby(["model", "dataset"]).ngroups), "cells": int(len(gi)),
            "questions_range": [int(gi.questions.min()), int(gi.questions.max())],
            "percentile_range": [round(float(gi.mean_percentile.min()), 1), round(float(gi.mean_percentile.max()), 1)],
            "detectable": int(gi.verdict.isin(det).sum()), "rises": int((gi.verdict == "rises").sum()),
            "falls": int((gi.verdict == "falls").sum()),
            "rq1_detectable_same_cells": int(gi.rq1_verdict.isin(det).sum()),
            "both_detectable": int(len(both)), "both_same_direction": int((both.verdict == both.rq1_verdict).sum()),
            "point_same_sign_as_rq1": int(((50 - gi.mean_percentile) * gi.rq1_d > 0).sum()),
            "same_side_of_50_as_correct": int(((m.mean_percentile - 50) * (m.mean_percentile_c - 50) > 0).sum()),
            "detectable_both_classes": int(len(bc)), "detectable_both_classes_same": int((bc.verdict == bc.verdict_c).sum()),
            "detectable_both_classes_opposite": [f"{MLAB[r.model]}|{DLAB[r.dataset]}|{r.measure}|{r.feature}"
                                                 for r in bc[bc.verdict != bc.verdict_c].itertuples()],
            "median_percentile_by_feature": {f"{a}|{b}": round(float(x.mean_percentile.median()), 1)
                                             for (a, b), x in gi.groupby(["measure", "feature"])}}


def rq3():
    icc = pd.read_csv(F / "rq3-repeats-20261118-q100-allepi/icc.csv")
    wi = pd.read_csv(F / "rq3-repeats-20261118-q100-allepi/within.csv")
    cov = pd.read_csv(F / "rq3-repeats-20261118-q100-allepi/coverage.csv")
    ag = pd.read_csv(F / "rq3-agreement-20261127-q100-allepi/agreement.csv")
    G = pd.read_csv(RQ3W / "greedy.csv")
    C = pd.read_csv(RQ3W / "cutoffs.csv")
    rows = [(m, f) for m in MEASURES for f in PROFILE]

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.55), gridspec_kw={"wspace": 0.32, "width_ratios": [1, 1.35]})
    feature_rows(axes[0], rows, icc, "icc", lambda r: False, "ICC (share from the question)", (0, 1))
    feature_labels(axes[0], rows)
    draw_curves(axes[1], rq3_curves(C, "all"))
    axes[0].set_title("(a) question share", fontsize=7.5, pad=3)
    axes[1].set_title("(b) prediction by cut-off", fontsize=7.5, pad=3)
    handles = [plt.Line2D([], [], marker=MMARK[m], color=MCOL[m], lw=0, ms=3, label=MLAB[m]) for m in MODELS]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.33, 0.95), columnspacing=0.8,
               handletextpad=0.2, borderaxespad=0.1)
    fig.savefig(OUT / "fig-rq3.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.15, 3.05))
    shift_rows(ax, rows, G)
    ax.axvline(50, color="black", lw=0.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([PLAB[f] for _, f in rows])
    for k, m in enumerate(MEASURES):
        ax.text(-0.24, 2 + 5 * k, MEASLAB[m], rotation=90, ha="center", va="center", fontsize=7.5, transform=ax.get_yaxis_transform())
    ax.set_title("Shift within a question (T 0.6, top-$p$)", fontsize=7.5, pad=3)
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.52, 0.94),
               columnspacing=0.7, handletextpad=0.2, borderaxespad=0.1, fontsize=5.8)
    fig.savefig(OUT / "fig-rq1-within.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.15, 2.85))
    feature_rows(ax, rows, wi[wi.auroc.notna()], "auroc", lambda r: not r.lo > 0.5, "AUROC within a question", (0.3, 0.85))
    ax.axvline(0.5, color="black", lw=0.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([PLAB[f] for _, f in rows])
    for k, m in enumerate(MEASURES):
        ax.text(-0.24, 2 + 5 * k, MEASLAB[m], rotation=90, ha="center", va="center", fontsize=7.5, transform=ax.get_yaxis_transform())
    ax.set_title("Single features, full trace (T 0.6, top-$p$)", fontsize=7.5, pad=3)
    handles = [plt.Line2D([], [], marker=MMARK[m], color=MCOL[m], lw=0, ms=3, label=MLAB[m]) for m in MODELS]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.52, 0.94),
               columnspacing=0.7, handletextpad=0.2, borderaxespad=0.1, fontsize=5.8)
    fig.savefig(OUT / "fig-rq3-appendix.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    four = ag[ag.model != "granite-4.2-3b"]
    ok = C[C.model.isin(FOUR) & C.estimable.astype(bool)]
    full = ok[ok.cutoff.astype(str) == "full"]
    GI = G[(G["class"] == "incorrect") & (G.verdict != "not estimable")]
    G = G[G["class"] == "correct"]
    g = G[G.verdict != "not estimable"]
    both = g[g.rq1_verdict.isin(["rises", "falls"]) & g.verdict.isin(["rises", "falls"])]

    A = rq2_across()

    def cell(variant, cut, sc):
        x = ok[(ok.variant == variant) & (ok.cutoff.astype(str) == str(cut)) & (ok.score == sc)]
        if not len(x):
            return None
        y = _across_cell(A, sc, cut, variant)
        a = x.drop(columns=[k for k in x.columns if k.startswith(("across", "gap"))]).merge(
            y[["model", "dataset", "across"]], on=["model", "dataset"])
        return {"runs": int(len(x)), "across_runs": int(len(y)),
                "across_median": round(float(y.across.median()), 3) if len(y) else None, "within_median": round(float(x.within.median()), 3),
                "across_range": rng(y.across) if len(y) else None, "within_range": rng(x.within),
                "gap_median": round(float((a.across - a.within).median()), 3) if len(a) else None,
                "within_below_across": int((a.within < a.across).sum()), "within_below_across_of": int(len(a)),
                "within_above_half": int((x.within_lo > 0.5).sum()),
                "running_share_median": round(float(x.share_of_full.median()), 3)}
    NUM["rq3"] = {
        "runs": int(len(cov)), "icc_form": "ICC(1), one-way random effects, questions as groups",
        "icc_median_all": round(float(icc.icc.median()), 3), "icc_range": rng(icc.icc),
        "icc_median_by_run": {f"{MLAB[m]}|{DLAB[d]}": round(float(x.icc.median()), 3) for (m, d), x in icc.groupby(["model", "dataset"])},
        "icc_median_by_feature": {f"{m}|{f}": round(float(icc[(icc.measure == m) & (icc.feature == f)].icc.median()), 3) for m in MEASURES for f in PROFILE},
        "icc_early_above_late_runs": {m: int((icc[(icc.measure == m) & (icc.feature == "mu_early")].set_index(["model", "dataset"]).icc
                                               > icc[(icc.measure == m) & (icc.feature == "mu_late")].set_index(["model", "dataset"]).icc).sum())
                                      for m in MEASURES},
        "shift_cells": int(len(g)), "shift_detectable": int(g.verdict.isin(["rises", "falls"]).sum()),
        "shift_rises": int((g.verdict == "rises").sum()), "shift_falls": int((g.verdict == "falls").sum()),
        "shift_rq1_detectable_same_cells": int(g.rq1_verdict.isin(["rises", "falls"]).sum()),
        "shift_both_detectable": int(len(both)), "shift_both_same_direction": int((both.verdict == both.rq1_verdict).sum()),
        "shift_median_percentile_by_feature": {f"{m}|{f}": round(float(g[(g.measure == m) & (g.feature == f)].mean_percentile.median()), 1)
                                               for m in MEASURES for f in PROFILE},
        "shift_verdicts_by_feature": {f"{m}|{f}": {k: int(v) for k, v in g[(g.measure == m) & (g.feature == f)].verdict.value_counts().items()} for m in MEASURES for f in PROFILE},
        "shift_questions_range": [int(g.questions.min()), int(g.questions.max())],
        "prediction": {f"{v}|{c}|{sc}": cell(v, c, sc) for v in ("running", "all") for c in RQ3_CUTS + ["full"]
                       for sc, *_ in RQ3_LINES + [("deepconf_lowest_group",)] if not (v == "all" and c == "full")},
        "shift_point_same_sign_as_rq1": int(((50 - g.mean_percentile) * g.rq1_d > 0).sum()),
        "shift_incorrect": shift_incorrect(GI, g),
        "shift_detectable_within_only": int((g.verdict.isin(["rises", "falls"]) & ~g.rq1_verdict.isin(["rises", "falls"])).sum()),
        "shift_detectable_rq1_only": int((~g.verdict.isin(["rises", "falls"]) & g.rq1_verdict.isin(["rises", "falls"])).sum()),
        "rq2_setting2_lr_median_4_models": round(float(_rq2_setting2_median()), 3),
        "rq2_setting2_lr_pooled_median_4_models": round(float(_rq2_setting2_median("auroc_pooled")), 3),
        "curve_min_runs": RQ3_MIN_RUNS,
        "curve_max_within_up_to_500": max(((sc, c, v["within_median"]) for sc, *_ in RQ3_LINES + [("deepconf_lowest_group",)]
                                           for c in RQ3_CUTS[:8] if (v := cell("running", c, sc))), key=lambda t: t[2]),
        "within_features_with_auroc": int(wi.auroc.notna().sum()), "within_separating": int((wi.lo > 0.5).sum()),
        "within_separating_max": round(float(wi[wi.lo > 0.5].auroc.max()), 3),
        "within_median_by_feature": {f: round(float(wi[wi.feature == f].auroc.median()), 3) for f in PROFILE},
        "agreement_within_range_4_models": rng(four.agreement_within), "agreement_within_median_4_models": round(float(four.agreement_within.median()), 3),
        "profile_lr_within_same_samples_median": round(float(four.profile_lr_within.median()), 3),
        "agreement_minus_profile_within_all_runs_positive": bool((four.agreement_within > four.profile_lr_within).all()),
        "coverage": {f"{MLAB[r.model]}|{DLAB[r.dataset]}": {"completed": int(r.completed_samples), "correct_share": round(r.correct_share, 3),
                                                             "mixed_questions": int(r.mixed_questions), "epistemic_samples": int(r.epistemic_samples),
                                                             "epistemic_questions": int(r.epistemic_questions)} for r in cov.itertuples()},
    }
    NUM["rq3"]["prediction"] = {k: v for k, v in NUM["rq3"]["prediction"].items() if v is not None}

    lines = ["\\begin{tabular}{llrrrrrr}", "\\toprule",
             " & & & & & \\multicolumn{3}{c}{AUROC, full trace} \\\\", "\\cmidrule(lr){6-8}",
             "Model & Benchmark & Correct & Mixed & ICC & RQ2 across & RQ2 within & Centred within \\\\", "\\midrule"]
    for m in MODELS:
        for d in DATASETS:
            c = cov[(cov.model == m) & (cov.dataset == d)].iloc[0]
            a = icc[(icc.model == m) & (icc.dataset == d)]
            f = full[(full.model == m) & (full.dataset == d)].set_index("score")
            r2 = A[(A.model == m) & (A.dataset == d) & (A.score == "lr_across") & (A.cutoff == "full") & (A.variant == "all")]
            auc = f"{r2.across.iloc[0]:.2f}" if len(r2) else "--"
            if "lr_across" in f.index:
                auc += f" & {f.loc['lr_across', 'within']:.2f} & {f.loc['lr_within', 'within']:.2f}"
            else:
                auc += " & -- & --"
            lines.append(f"{MLAB[m]} & {DLAB[d]} & {100 * c.correct_share:.0f}\\% & {int(c.mixed_questions)} & {a.icc.median():.2f} & {auc} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab-rq3.tex").write_text("\n".join(lines) + "\n")


EXAMPLE = {"model": "qwen2.5-0.5b", "dataset": "gsm8k", "question": 334, "correct_sample": 3, "wrong_sample": 41}


def example():
    cached = F / "example-q334/example_traces.json"
    if cached.exists():
        ex = json.loads(cached.read_text())
        ea, eb = np.array(ex["ea"]), np.array(ex["eb"])
        na, nb, k = len(ea), len(eb), int(ex["shared_tokens"])
        ta, tb = ex["ta"], ex["tb"]
        n_correct, n_wrong = ex["samples_correct"], ex["samples_incorrect"]
        ans_a, ans_b = ex["answers"]
        q_text, ref_ans = ex["question_text"], ex["reference"]
        late_a, late_b = ex["late_mean"]
    else:
        import importlib.util
        import sys
        spec = importlib.util.spec_from_file_location("rq3_repeats", ROOT / "scripts/analysis/rq3_repeats.py")
        R = importlib.util.module_from_spec(spec)
        sys.modules["rq3_repeats"] = R
        spec.loader.exec_module(R)
        run = R.DATA / f"{EXAMPLE['model']}_{EXAMPLE['dataset']}_repeats-topp0.95-t0.6"
        labs = R.labels_for(EXAMPLE["model"])
        rows = [r for r in R.read_frames(sorted(run.glob("*-completed.pkl.gz"))) if int(r["question_index"]) == EXAMPLE["question"]]
        lab = {int(r["sample_index"]): labs.get((run.name, EXAMPLE["question"] * 1000 + int(r["sample_index"]))) for r in rows}
        n_correct = sum(1 for v in lab.values() if v and v["status"] in R.QUALIFIED and v["is_correct"])
        n_wrong = sum(1 for v in lab.values() if v and v["status"] in R.QUALIFIED and not v["is_correct"])
        a = next(r for r in rows if int(r["sample_index"]) == EXAMPLE["correct_sample"])
        b = next(r for r in rows if int(r["sample_index"]) == EXAMPLE["wrong_sample"])
        assert lab[EXAMPLE["correct_sample"]]["is_correct"] and not lab[EXAMPLE["wrong_sample"]]["is_correct"]
        na, nb = int(a["reasoning_token_count"]), int(b["reasoning_token_count"])
        ea = np.array(a["segmentations"]["token"]["segment_entropies"])[:na]
        eb = np.array(b["segmentations"]["token"]["segment_entropies"])[:nb]
        ta = ["".join(x) for x in a["segmentations"]["token"]["segment_tokens"]]
        tb = ["".join(x) for x in b["segmentations"]["token"]["segment_tokens"]]
        k = 0
        while a["output_token_ids"][k] == b["output_token_ids"][k]:
            k += 1
        fa, fb = R.measure_features(a, "distributional"), R.measure_features(b, "distributional")
        ans_a, ans_b = a["predicted_answer"], b["predicted_answer"]
        q_text, ref_ans = a["question"], a["ground_truth"]
        late_a, late_b = round(float(fa["distributional_mu_late"]), 3), round(float(fb["distributional_mu_late"]), 3)

    def smooth(x, w=7):
        pad = np.pad(x, (w // 2, w // 2), mode="edge")
        return np.convolve(pad, np.ones(w) / w, mode="valid")
    fig, ax = plt.subplots(figsize=(3.05, 1.6))
    ax.plot(np.arange(nb), eb, color="#D55E00", lw=0.35, alpha=0.35)
    ax.plot(np.arange(na), ea, color="#0072B2", lw=0.35, alpha=0.35)
    ax.plot(np.arange(k, nb), smooth(eb)[k:], color="#D55E00", lw=1.1, label=f"incorrect sample (answer {ans_b})")
    ax.plot(np.arange(k, na), smooth(ea)[k:], color="#0072B2", lw=1.1, label=f"correct sample (answer {ans_a})")
    ax.plot(np.arange(k + 1), smooth(ea)[:k + 1], color="#555", lw=1.1, label="shared start")
    ax.axvline(k, color="black", lw=0.5, ls="--")
    ax.annotate("split: `` guns'' or\n`` people''".replace("``", "“").replace("''", "”"), xy=(k, ea[k]), xytext=(k - 8, 1.95),
                ha="right", va="center", fontsize=6.5, arrowprops={"arrowstyle": "-", "lw": 0.4})
    peak = int(np.argmax(eb))
    ax.annotate("24/5 = 4.8 is\nnot a whole number", xy=(peak, eb[peak]), xytext=(peak + 32, 3.25), ha="center", va="center", fontsize=6.5,
                arrowprops={"arrowstyle": "-", "lw": 0.4})
    ax.set_xlim(0, nb)
    ax.set_ylim(0, 3.7)
    ax.set_xlabel("trace token")
    ax.set_ylabel("entropy $U_D$ (nats)")
    ax.legend(loc="upper left", frameon=False, handlelength=1.3, borderaxespad=0.1, labelspacing=0.2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.savefig(OUT / "fig-example.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    NUM["example"] = {
        **EXAMPLE, "setting": "topp0.95-t0.6", "question_text": q_text, "reference": ref_ans,
        "samples_correct": n_correct, "samples_incorrect": n_wrong,
        "answers": [ans_a, ans_b], "trace_tokens": [na, nb], "shared_tokens": k,
        "split_tokens": [ta[k], tb[k]], "entropy_at_split": round(float(ea[k]), 3),
        "shared_tokens_with_entropy_at_least_split": int((ea[:k] >= ea[k]).sum()),
        "mean_entropy_shared": round(float(ea[:k].mean()), 3),
        "mean_entropy_after_split": [round(float(ea[k:].mean()), 3), round(float(eb[k:].mean()), 3)],
        "late_mean": [late_a, late_b],
        "max_entropy_incorrect": round(float(eb.max()), 2), "max_entropy_token_context": "".join(tb[max(0, peak - 8):peak + 1]),
    }


def rq1_counts():
    s = pd.read_csv(F / "rq1-shift-20261127/shift.csv")
    g = s[s.reference == "greedy"]
    V = ["rises", "falls", "no detectable change"]
    out, lines = {}, ["\\begin{tabular}{lcccccc}", "\\toprule",
                      " & \\multicolumn{3}{c}{Correct traces} & \\multicolumn{3}{c}{Incorrect traces} \\\\",
                      "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
                      "Setting & Rise & Fall & None & Rise & Fall & None \\\\", "\\midrule"]
    tot = {c: {v: 0 for v in V} for c in ("correct", "incorrect")}
    for st in SAMPLED:
        cells = []
        for c in ("correct", "incorrect"):
            x = g[(g.setting == st) & (g["class"] == c)].verdict.value_counts()
            for v in V:
                n = int(x.get(v, 0))
                tot[c][v] += n
                cells.append(str(n))
            out[f"{c}|{st}"] = {v: int(x.get(v, 0)) for v in V + ["not estimable"]}
        lines.append(f"T {STEX[st].replace(' ', ', ', 1)} & " + " & ".join(cells) + " \\\\")
    lines += ["\\midrule", "All & " + " & ".join(str(tot[c][v]) for c in ("correct", "incorrect") for v in V) + " \\\\",
              "\\bottomrule", "\\end{tabular}"]
    (OUT / "tab-rq1-counts.tex").write_text("\n".join(lines) + "\n")
    est = sum(sum(t.values()) for t in tot.values())
    det = sum(t["rises"] + t["falls"] for t in tot.values())
    NUM["rq1_counts"] = {"by_class_setting": out, "total": tot, "estimable": est, "rise_or_fall": det,
                         "expected_by_chance_5pct": round(0.05 * est)}


def rq2_sensitivity():
    pc = pd.read_csv(F / "rq2-pooled-20261201/per_comparison.csv")
    sm = json.loads((F / "rq2-pooled-20261201/summary.json").read_text())
    pv = with_granite("rq2-pr-verdicts-20261123", "rq2-pr-verdicts-20261124-granite", "pr_verdicts.csv")
    pv["cutoff"] = pv.cutoff.astype(str)
    pv["positive"] = pv.positive.fillna("-")
    MEAS = [("auroc", "auroc", "-", "AUROC"), ("pr_correct", "pr_gain", "correct", "precision-recall gain,\ncorrect"),
            ("pr_wrong", "pr_gain", "wrong", "precision-recall gain,\nincorrect")]
    ROWS = ["LR, 80%", "LR, 90% (rule)", "LR, 95%", "GB, 90%", "LR, 300 tokens, 90%"]
    counts = {}
    for key, metric, pos, _ in MEAS:
        x = pc[pc.metric == key]
        for lab, (lo, hi) in zip(ROWS[:3], (("q10", "q90"), ("q05", "q95"), ("q025", "q975"))):
            ok, bad = int((x[lo] > MARGIN).sum()), int((x[hi] < MARGIN).sum())
            counts[(key, lab)] = (ok, len(x) - ok - bad, bad)
        for lab, meth, cut in (("GB, 90%", "gb", "full"), ("LR, 300 tokens, 90%", "lr", "300")):
            y = pv[(pv.method == meth) & (pv.cutoff == cut) & (pv.metric == metric) & (pv.positive == pos)
                   & (pv.setting != "greedy") & np.isfinite(pv.q05)]
            ok, bad = int((y.q05 > MARGIN).sum()), int((y.q95 < MARGIN).sum())
            counts[(key, lab)] = (ok, len(y) - ok - bad, bad)
    COL = [("as well or better", "#2f7d3c", "white"), ("inconclusive", "#d9d9d9", "#333333"), ("worse", "#b22222", "white")]
    fig = plt.figure(figsize=(6.3, 1.85))
    gs = fig.add_gridspec(1, 2, width_ratios=[3, 1.0], wspace=0.52)
    left = gs[0].subgridspec(1, 3, wspace=0.15)
    ypos = [4.3, 3.3, 2.3, 1.0, 0.0]
    for i, (key, _, _, title) in enumerate(MEAS):
        ax = fig.add_subplot(left[i])
        for lab, y in zip(ROWS, ypos):
            x0 = 0
            for n, (name, col, tcol) in zip(counts[(key, lab)], COL):
                if n:
                    ax.barh(y, n, left=x0, height=0.72, color=col, edgecolor="white", linewidth=0.6)
                    if n >= 3:
                        ax.text(x0 + n / 2, y, str(n), ha="center", va="center", fontsize=5.6, color=tcol)
                    elif name == "worse":
                        ax.text(40.8, y, str(n), ha="left", va="center", fontsize=5.6, color=col)
                x0 += n
        ax.set_xlim(0, 44)
        ax.spines["bottom"].set_bounds(0, 40)
        ax.set_xticks([0, 10, 20, 30, 40])
        ax.set_ylim(-0.6, 4.9)
        ax.set_yticks(ypos)
        ax.set_yticklabels(ROWS if i == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, pad=3, fontsize=6.6)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        if i == 1:
            ax.set_xlabel("comparisons with greedy decoding")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=nm) for nm, c, _ in COL]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, handlelength=1.0, columnspacing=1.2,
               bbox_to_anchor=(0.36, 1.01))
    ax = fig.add_subplot(gs[1])
    ax.axvspan(-0.1, MARGIN, color="#f4e3e3", lw=0, zorder=0)
    ax.axvline(MARGIN, color="#a33", lw=0.6, ls="--")
    ax.axvline(0, color="black", lw=0.5)
    mean = {}
    for j, (key, _, _, title) in enumerate(MEAS):
        a = sm[key]["all"]
        y = 2 - j
        ax.plot([a["q05"], a["q95"]], [y, y], color="black", lw=1.1)
        ax.plot(a["mean_difference"], y, "o", ms=3.4, color="black")
        mean[key] = [round(a["mean_difference"], 3), round(a["q05"], 3), round(a["q95"], 3)]
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels(["AUROC", "precision-recall\n(correct)", "precision-recall\n(incorrect)"])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, 2.6)
    ax.set_xlim(-0.08, 0.06)
    ax.set_xticks([-0.05, 0, 0.05])
    ax.set_xticklabels(["$-$0.05", "0", "0.05"])
    ax.set_xlabel("sampling $-$ greedy")
    ax.set_title("LR, mean of the 40", pad=3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.savefig(OUT / "fig-rq2-sensitivity.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    NUM["rq2_sensitivity"] = {"counts_ok_inconclusive_worse": {f"{k}|{l}": list(v) for (k, l), v in counts.items()},
                              "mean_difference_q05_q95": mean}


def toptoken():
    s = pd.read_csv(F / "rq1-top-token-20261204/shift.csv")
    g = s[(s.reference == "greedy") & (s.verdict != "not estimable")]
    CX = {"correct": -0.21, "incorrect": 0.21}
    TOK = {"committal": ("drawn token ($U_{\\mathrm{C}}$)", "#08519c", "o"), "committaltop": ("most likely token", "#d95f0e", "^")}
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.0), sharey=True, gridspec_kw={"wspace": 0.06})
    x = np.arange(len(SAMPLED))
    pairs = {(c, st): g[(g["class"] == c) & (g.setting == st)].groupby(["model", "dataset"]).ngroups
             for c in CX for st in SAMPLED}
    out = {}
    for ax, f in zip(axes, ["mu_early", "mu_mid", "mu_late"]):
        for xi in x:
            ax.axvspan(xi + CX["incorrect"] - 0.17, xi + CX["incorrect"] + 0.17, color="0.9", lw=0, zorder=0)
        ax.axhline(0, color="black", lw=0.5, zorder=1)
        for cls in CX:
            for xi, st in zip(x, SAMPLED):
                med = {m: float(g[(g["class"] == cls) & (g.setting == st) & (g.measure == m) & (g.feature == f)].d.median())
                       for m in TOK}
                out[f"{cls}|{st}|{f}"] = {m: round(v, 3) for m, v in med.items()}
                xp = xi + CX[cls]
                ax.plot([xp, xp], [med["committal"], med["committaltop"]], color="0.55", lw=0.7, zorder=2)
                for m, (lab, col, mk) in TOK.items():
                    ax.plot(xp, med[m], mk, ms=3.2, color=col, mew=0.6, zorder=3)
        ax.set_xticks(x)
        few = {st for st in SAMPLED if min(pairs[(c, st)] for c in CX) < 5}
        ax.set_xticklabels([SLAB[st] + ("*" if st in few else "") for st in SAMPLED])
        ax.set_xlim(-0.5, len(SAMPLED) - 0.5)
        ax.set_title(f"{PLAB[f]} mean", pad=3)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("Cohen's $d$ from greedy")
    h = [plt.Line2D([], [], color=col, ls="none", marker=mk, ms=3.4, label=lab) for lab, col, mk in TOK.values()]
    h += [plt.Rectangle((0, 0), 1, 1, fc="0.9", lw=0, label="incorrect traces")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, handlelength=1.2, columnspacing=1.6,
               bbox_to_anchor=(0.5, 0.93))
    fig.savefig(OUT / "fig-toptoken.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    NUM["toptoken"] = {"pairs": {f"{c}|{st}": n for (c, st), n in pairs.items()}, "median_d": out}


def epistemic_gating():
    df = pd.read_csv(F / "epistemic-gating-20261214/results.csv")
    df["cutoff"] = df["cutoff"].astype(str)

    def summarize(cut):
        sub = df[df["cutoff"] == cut].copy()
        ex = sub[sub["strategy"] == "exact"].set_index(["model", "dataset", "setting"])
        sub["d_all_di"] = sub.apply(
            lambda r: r["auc_all_dropin"] - ex.loc[(r["model"], r["dataset"], r["setting"]), "auc_all_retrain"], axis=1
        )
        sub["d_ue_di"] = sub.apply(
            lambda r: r["auc_ue_dropin"] - ex.loc[(r["model"], r["dataset"], r["setting"]), "auc_ue_retrain"], axis=1
        )
        sub["d_prg_di"] = sub.apply(
            lambda r: r["prg_wrong_all_dropin"] - ex.loc[(r["model"], r["dataset"], r["setting"]), "prg_wrong_all_retrain"], axis=1
        )
        agg = sub.groupby("strategy", sort=False).agg(
            bwd=("compute_pct", "mean"),
            r=("r_mean", "mean"),
            ue_di=("auc_ue_dropin", "mean"),
            d_ue_di=("d_ue_di", "mean"),
            all_di=("auc_all_dropin", "mean"),
            d_all_di=("d_all_di", "mean"),
            prg_di=("prg_wrong_all_dropin", "mean"),
            d_prg_di=("d_prg_di", "mean"),
        )
        return agg

    s300 = summarize("300")
    sfull = summarize("full")

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.25), gridspec_kw={"wspace": 0.28})
    gate_keys = ["gate>=0.22", "gate>=0.20", "gate>=0.18", "gate>=0.15", "gate>=0.12",
                 "gate>=0.10", "gate>=0.08", "gate>=0.05", "gate>=0.02", "gate>=0.01", "gate>=0.001", "exact"]
    stride_keys = ["stride=10", "stride=8", "stride=6", "stride=5", "stride=4", "stride=3", "stride=2"]
    band_keys = ["band[0.05,0.15]", "band[0.05,0.20]", "band[0.05,0.22]", "band[0.00,0.20]"]

    COL_G, COL_S, COL_B = "#0072B2", "#D55E00", "#CC79A7"

    for ax, col_y, ylabel, title in [
        (axes[0], "r", "Correlation $r$ with exact $U_{\\mathrm{E}}$ means", "(a) Epistemic feature fidelity"),
        (axes[1], "all_di", "Full-profile drop-in AUROC", "(b) Test-time drop-in AUROC (300 tokens)"),
    ]:
        gx = [s300.loc[k, "bwd"] for k in gate_keys]
        gy = [s300.loc[k, col_y] for k in gate_keys]
        ax.plot(gx, gy, "-o", color=COL_G, lw=1.2, ms=3.2, label="committal gate ($U_{\\mathrm{C}} \\geq \\tau$, zero-fill)", zorder=4)

        sx = [s300.loc[k, "bwd"] for k in stride_keys] + [100.0]
        sy = [s300.loc[k, col_y] for k in stride_keys] + [s300.loc["exact", col_y]]
        ax.plot(sx, sy, "--s", color=COL_S, lw=1.0, ms=3.0, label="stride skipping (every $k$-th token)", zorder=3)

        bx = [s300.loc[k, "bwd"] for k in band_keys]
        by = [s300.loc[k, col_y] for k in band_keys]
        ax.plot(bx, by, "^", color=COL_B, mfc="white", mew=0.85, ms=4.0, label="band gate ($\\tau_{\\mathrm{lo}} \\leq U_{\\mathrm{C}} \\leq \\tau_{\\mathrm{hi}}$)", zorder=3)

        ax.set_xlabel("Tokens with a backward pass (%)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=4)
        ax.set_xlim(0, 104)
        ax.grid(True, linestyle=":", linewidth=0.4, color="0.82", zorder=0)

    axes[0].set_ylim(0.35, 1.05)
    for k, txt, dx, dy in [
        ("gate>=0.05", "$\\tau$=0.05", 2, -11),
        ("gate>=0.10", "0.10", -5, -13),
        ("gate>=0.15", "0.15", -14, 5),
        ("gate>=0.20", "0.20", -19, -1),
    ]:
        axes[0].annotate(txt, (s300.loc[k, "bwd"], s300.loc[k, "r"]), xytext=(dx, dy),
                         textcoords="offset points", fontsize=5.8, color=COL_G)
    for k, txt, dx, dy in [
        ("stride=2", "$k$=2", 3, -5),
        ("stride=3", "$k$=3", 3, -6),
        ("stride=4", "$k$=4", 3, -6),
        ("stride=10", "$k$=10", -3, -11),
    ]:
        axes[0].annotate(txt, (s300.loc[k, "bwd"], s300.loc[k, "r"]), xytext=(dx, dy),
                         textcoords="offset points", fontsize=5.8, color=COL_S)
    axes[0].annotate("[0, 0.20]", (s300.loc["band[0.00,0.20]", "bwd"], s300.loc["band[0.00,0.20]", "r"]),
                     xytext=(-22, 6), textcoords="offset points", fontsize=5.8, color=COL_B)
    axes[0].annotate("[0.05, 0.20]", (s300.loc["band[0.05,0.20]", "bwd"], s300.loc["band[0.05,0.20]", "r"]),
                     xytext=(5, -13), textcoords="offset points", fontsize=5.8, color=COL_B)

    ex_auc = s300.loc["exact", "all_di"]
    no_auc = s300.loc["no_epistemic", "all_di"]
    axes[1].axhline(ex_auc, color="0.35", lw=0.7, ls="--", zorder=1)
    axes[1].axhline(no_auc, color="0.45", lw=0.8, ls=":", zorder=1)
    axes[1].text(99, ex_auc + 0.0018, f"exact 100% ({ex_auc:.3f})", ha="right", va="bottom", fontsize=5.8, color="0.30")
    axes[1].text(99, no_auc + 0.0016, f"no $U_{{\\mathrm{{E}}}}$ ({no_auc:.3f})", ha="right", va="bottom", fontsize=5.8, color="0.40")
    axes[1].set_ylim(0.642, 0.731)
    for k, txt, dx, dy in [
        ("gate>=0.05", "$\\tau$=0.05", 2, -11),
        ("gate>=0.10", "0.10", -6, -13),
        ("gate>=0.15", "0.15", -14, 5),
        ("gate>=0.20", "0.20", -19, 3),
    ]:
        axes[1].annotate(txt, (s300.loc[k, "bwd"], s300.loc[k, "all_di"]), xytext=(dx, dy),
                         textcoords="offset points", fontsize=5.8, color=COL_G)
    for k, txt, dx, dy in [
        ("stride=2", "$k$=2", 3, -6),
        ("stride=3", "$k$=3", 3, -6),
        ("stride=4", "$k$=4", 3, -7),
        ("stride=10", "$k$=10", 4, -3),
    ]:
        axes[1].annotate(txt, (s300.loc[k, "bwd"], s300.loc[k, "all_di"]), xytext=(dx, dy),
                         textcoords="offset points", fontsize=5.8, color=COL_S)
    axes[1].annotate("[0, 0.20]", (s300.loc["band[0.00,0.20]", "bwd"], s300.loc["band[0.00,0.20]", "all_di"]),
                     xytext=(-22, 6), textcoords="offset points", fontsize=5.8, color=COL_B)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               handlelength=1.6, columnspacing=1.3, bbox_to_anchor=(0.5, 0.96))
    fig.savefig(OUT / "fig-gating.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    rows_spec = [
        ("exact", "Exact (all tokens)"),
        ("gate>=0.05", "$\\UC \\ge 0.05$ (zero-fill)"),
        ("gate>=0.10", "$\\UC \\ge 0.10$ (zero-fill)"),
        ("gate>=0.15", "$\\UC \\ge 0.15$ (zero-fill)"),
        ("gate>=0.20", "$\\UC \\ge 0.20$ (zero-fill)"),
        ("stride=2", "Stride $k=2$"),
        ("stride=3", "Stride $k=3$"),
        ("stride=4", "Stride $k=4$"),
        ("stride=5", "Stride $k=5$"),
        ("band[0.05,0.20]", "Band $[0.05, 0.20]$"),
        ("band[0.00,0.20]", "Band $[0.00, 0.20]$"),
        ("cond>=0.05", "$\\UC \\ge 0.05$ (no zero-fill)"),
        ("no_epistemic", "No $\\UE$ ($\\UD+\\UC$)"),
    ]

    def fmt_delta(v):
        if abs(v) < 0.0005:
            return "$0.000$"
        return f"${v:+.3f}$"

    def fmt_row(s, k, is_none=False):
        r = s.loc[k]
        bwd = f"{r['bwd']:.1f}"
        rm = "---" if is_none else f"{r['r']:.3f}"
        ue = "---" if is_none else f"{r['ue_di']:.3f}"
        al = f"{r['all_di']:.3f} ({fmt_delta(r['d_all_di'])})" if k != "exact" else f"{r['all_di']:.3f}"
        pg = f"{r['prg_di']:.3f}"
        return f"{bwd} & {rm} & {ue} & {al} & {pg}"

    hdr_cols = (
        "\\begin{tabular}[c]{@{}c@{}}Bwd.\\\\(\\%)\\end{tabular} & "
        "$r$ & "
        "$\\UE$ & "
        "\\begin{tabular}[c]{@{}c@{}}Full\\\\($\\Delta$)\\end{tabular} & "
        "\\begin{tabular}[c]{@{}c@{}}Precision-\\\\recall\\end{tabular}"
    )
    lines = [
        "\\begin{tabular}{lccccc|ccccc}",
        "\\toprule",
        " & \\multicolumn{5}{c|}{First 300 tokens} & \\multicolumn{5}{c}{Full trace} \\\\",
        f"Strategy & {hdr_cols} & {hdr_cols} \\\\",
        "\\midrule",
    ]
    for i, (k, lab) in enumerate(rows_spec):
        if k in ("stride=2", "band[0.05,0.20]", "no_epistemic"):
            lines.append("\\midrule")
        is_none = (k == "no_epistemic")
        lines.append(f"{lab} & {fmt_row(s300, k, is_none)} & {fmt_row(sfull, k, is_none)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab-gating.tex").write_text("\n".join(lines) + "\n")
    NUM["gating_300"] = {k: {c: round(float(s300.loc[k, c]), 4) for c in s300.columns} for k, _ in rows_spec}
    NUM["gating_full"] = {k: {c: round(float(sfull.loc[k, c]), 4) for c in sfull.columns} for k, _ in rows_spec}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    o = rq1()
    fig_outcomes(o)
    rq2()
    rq3()
    example()
    toptoken()
    rq1_counts()
    rq2_sensitivity()
    epistemic_gating()
    (OUT / "numbers.json").write_text(json.dumps(NUM, indent=1) + "\n")
    print("written", OUT)


if __name__ == "__main__":
    main()
