#!/usr/bin/env python3
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_figures as P  # noqa: E402  (style, labels and loaders; importing runs nothing)

plt = P.plt
OUT = P.F / "summary-20261203"
RQ1_SETTINGS = ["greedy", "topp0.95-t0.6", "topp0.95-t1.0", "minp0.1-t1.5"]
RQ1_X = {"greedy": "0", "topp0.95-t0.6": "0.6", "topp0.95-t1.0": "1.0", "minp0.1-t1.5": "1.5\nmin-$p$"}
RQ1_LINES = [("distributional", "mu_late", "late entropy", "#B2182B", "o"),
             ("committal", "mu_early", "early committal", "#7F7F7F", "s"),
             ("epistemic", "mu_early", "early epistemic", "#2166AC", "D")]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    num = {}
    fig, axes = plt.subplots(1, 3, figsize=(3.05, 1.6), gridspec_kw={"wspace": 0.8, "width_ratios": [1.0, 0.95, 1.15]})

    s = pd.read_csv(P.F / "rq1-shift-20261127/shift.csv")
    g = s[(s.reference == "greedy") & (s.verdict != "not estimable") & (s["class"] == "correct")]
    ax = axes[0]
    ax.axhline(0, color="black", lw=0.5)
    x = np.arange(len(RQ1_SETTINGS))
    for m, f, lab, col, mk in RQ1_LINES:
        y = [0.0] + [float(g[(g.setting == st) & (g.measure == m) & (g.feature == f)].d.median()) for st in RQ1_SETTINGS[1:]]
        num[f"rq1|{m}|{f}"] = dict(zip(RQ1_SETTINGS, [round(v, 3) for v in y]))
        ax.plot(x, y, marker=mk, ms=2.6, lw=0.9, color=col, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([RQ1_X[st] for st in RQ1_SETTINGS], fontsize=5.5)
    fig.canvas.draw()
    lab = ax.get_xticklabels()[-1].get_window_extent()
    lx, ly = ax.transAxes.inverted().transform((lab.x0, lab.y0))
    ax.text(lx - 0.13, ly, "temperature", transform=ax.transAxes, fontsize=6, ha="right", va="bottom")
    ax.set_ylabel("shift from greedy\n(median Cohen's $d$)", fontsize=6, labelpad=1)
    ax.set_ylim(-0.6, 1.0)
    ax.set_title("RQ1: sampling\nshifts the profile", fontsize=6, pad=5)
    ax.legend(loc="upper left", fontsize=4.8, frameon=False, handlelength=1.2, borderaxespad=0.1, labelspacing=0.15)

    res = P.with_granite("rq2-classifiers-20261118b", "rq2-classifiers-20261124-granite", "results.csv")
    res["cutoff"] = res.cutoff.astype(str)
    lr = res[(res.method == "lr") & (res.cutoff == "full") & (res.traces == "all") & (res.estimable == True)]  # noqa: E712
    gr = lr[lr.setting == "greedy"].set_index(["model", "dataset"]).auroc_pooled
    pts = []
    for r in lr[lr.setting != "greedy"].itertuples():
        if (r.model, r.dataset) in gr.index:
            pts.append((r.model, r.dataset, r.setting, float(gr[(r.model, r.dataset)]), float(r.auroc_pooled)))
    ax = axes[1]
    ax.plot([0.55, 0.9], [0.55, 0.9], color="black", lw=0.5)
    ax.fill_between([0.55, 0.9], [0.50, 0.85], [0.55, 0.9], color="#e6f2e6", lw=0, zorder=0)
    for m, d, st, xg, ys in pts:
        ax.plot(xg, ys, P.MMARK[m], ms=2.2, color=P.MCOL[m], mfc=P.MCOL[m] if d == "gsm8k" else "white", mew=0.5)
    ax.set_xlim(0.55, 0.9)
    ax.set_ylim(0.55, 0.9)
    ax.set_xticks([0.6, 0.7, 0.8, 0.9])
    ax.set_yticks([0.6, 0.7, 0.8, 0.9])
    ax.tick_params(labelsize=5.5)
    ax.set_xlabel("AUROC, greedy", fontsize=6, labelpad=1)
    ax.set_ylabel("AUROC, sampling", fontsize=6, labelpad=1)
    ax.set_title("RQ2: it still\npredicts correctness", fontsize=6, pad=5)
    num["rq2_points"] = len(pts)
    num["rq2_above_diagonal"] = int(sum(ys >= xg for *_, xg, ys in pts))

    C = pd.read_csv(P.RQ3W / "cutoffs.csv")
    curves = P.rq3_curves(C, "all")["lr_across"]
    ax = axes[2]
    xpos = {c: np.log10(c) for c in P.RQ3_CUTS}
    xpos["full"] = np.log10(3072) + 0.5
    cut = [p for p in curves if p[0] != "full"]
    full = [p for p in curves if p[0] == "full"][0]
    for k, lab, ls, mk, mfc in ((1, "across\nquestions", "-", "o", "#444444"), (2, "within a\nquestion", "--", "s", "white")):
        ax.plot([xpos[p[0]] for p in cut], [p[k] for p in cut], ls=ls, color="#444444", lw=0.9, marker=mk, ms=1.6, mfc=mfc, mew=0.5)
        ax.plot([xpos["full"]], [full[k]], mk, color="#444444", ms=2.4, mfc=mfc, mew=0.6)
        ax.text(xpos["full"] + 0.2, full[k], lab, fontsize=4.6, va="center", ha="left", color="#444444")
        num[f"rq3|{'across' if k == 1 else 'within'}"] = {str(p[0]): round(p[k], 3) for p in curves if np.isfinite(p[k])}
    ax.axhline(0.5, color="black", lw=0.5, ls=":")
    ax.set_xticks([xpos[10], xpos[100], xpos[1000], xpos["full"]])
    ax.set_xticklabels(["10", "100", "1k", "full"], fontsize=5.2)
    ax.set_xlim(np.log10(10) - 0.15, xpos["full"] + 1.0)
    ax.set_ylim(0.45, 0.9)
    ax.set_yticks([0.5, 0.7, 0.9])
    ax.tick_params(labelsize=5.5)
    ax.set_xlabel("trace tokens", fontsize=6, labelpad=1)
    ax.set_ylabel("AUROC", fontsize=6, labelpad=1)
    ax.set_title("RQ3: within a question,\nthe profile is weak", fontsize=6, pad=5)

    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "fig-summary.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / "fig-summary.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
    (OUT / "numbers.json").write_text(json.dumps(num, indent=1) + "\n")
    print(json.dumps(num, indent=1))


if __name__ == "__main__":
    main()
