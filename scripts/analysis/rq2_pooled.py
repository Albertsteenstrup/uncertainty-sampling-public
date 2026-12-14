#!/usr/bin/env python3
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("rq2", ROOT / "scripts/analysis/rq2_classifiers.py")
rq2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(rq2); C = rq2.C
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "paper/figures/rq2-pooled-20261201"; OUT.mkdir(parents=True, exist_ok=True); N = 10_000; M = -0.05
labels, digest, inputs = rq2.load_labels(), rq2.digest_fn(), []
t0 = time.time(); rows = []; D = {}; P = {}
for di, ds in enumerate(rq2.DATASETS):
    rng = np.random.default_rng(42 + di)
    draws = rng.integers(0, 500, size=(N, 500))
    counts = np.zeros((N, 500)); np.add.at(counts, (np.repeat(np.arange(N), 500), draws.ravel()), 1)
    for model in rq2.MODELS:
        fits = {st: rq2.fit_cell(rq2.cell_data(f"{model}_{ds}_{st}", labels, digest, inputs)[0], None, still_running=False)[1] for st in rq2.SETTINGS}
        g = fits["greedy"]
        for st in rq2.SETTINGS[1:]:
            s = fits[st]
            if "lr" not in g or "lr" not in s: continue
            ia, ib = np.asarray(g["lr"]["qid"]), np.asarray(s["lr"]["qid"])
            ya, yb = np.asarray(g["lr"]["y"], float), np.asarray(s["lr"]["y"], float)
            sa, sb = np.asarray(g["lr"]["oof"], float), np.asarray(s["lr"]["oof"], float)
            one_a, one_b = np.ones((1, len(ya))), np.ones((1, len(yb)))
            for metric in ("auroc", "pr_correct", "pr_wrong"):
                if metric == "auroc":
                    f = lambda sc, y, w: C._weighted_auc(sc, y, w)
                else:
                    pos = metric[3:]
                    f = lambda sc, y, w, pos=pos: C.pr_gain(sc, y, w, pos)
                point = float(f(sb, yb, one_b)[0] - f(sa, ya, one_a)[0])
                d = np.concatenate([f(sb, yb, counts[k:k+1000][:, ib]) - f(sa, ya, counts[k:k+1000][:, ia]) for k in range(0, N, 1000)])
                D[model, ds, st, metric] = d
                P[model, ds, st, metric] = point
                ok = np.isfinite(d); q = np.percentile(d[ok], [2.5, 5, 10, 90, 95, 97.5])
                rows.append(dict(model=model, dataset=ds, setting=st, metric=metric, difference=point, share_above=float((d[ok] > M).mean()),
                                 q025=q[0], q05=q[1], q10=q[2], q90=q[3], q95=q[4], q975=q[5], valid=int(ok.sum())))
        print(f"[{time.time()-t0:5.0f}s] {model} {ds}", flush=True)
df = pd.DataFrame(rows); df.to_csv(OUT / "per_comparison.csv", index=False)
res = {}
for metric in ("auroc", "pr_correct", "pr_wrong"):
    def pooled(keys):
        per_ds = {}
        for k in keys: per_ds.setdefault(k[1], []).append(D[k])
        tot = sum(np.nansum(np.stack(v), axis=0) for v in per_ds.values()); n = sum(len(v) for v in per_ds.values())
        d = tot / n; pt = float(np.mean([P[k] for k in keys]))
        q = np.percentile(d, [2.5, 5, 95, 97.5])
        return dict(n=n, mean_difference=pt, q025=float(q[0]), q05=float(q[1]), q95=float(q[2]), q975=float(q[3]), share_above=float((d > M).mean()))
    keys = [k for k in D if k[3] == metric]
    res[metric] = {"all": pooled(keys)}
    for st in rq2.SETTINGS[1:]: res[metric][st] = pooled([k for k in keys if k[2] == st])
    for lab, sts in (("T<=1.0", ("topp0.95-t0.6", "topp0.95-t1.0", "nocut-t0.6")), ("T=1.5", ("topp0.95-t1.5", "minp0.1-t1.5"))):
        res[metric][lab] = pooled([k for k in keys if k[2] in sts])
    c = df[df.metric == metric]
    res[metric]["counts"] = {f"{lvl}%": dict(ok=int((c[lo] > M).sum()), worse=int((c[hi] < M).sum())) for lvl, lo, hi in ((80, "q10", "q90"), (90, "q05", "q95"), (95, "q025", "q975"))}
    res[metric]["share_above_bins"] = {">=0.95": int((c.share_above >= .95).sum()), "0.80-0.95": int(((c.share_above >= .8) & (c.share_above < .95)).sum()),
                                       "0.50-0.80": int(((c.share_above >= .5) & (c.share_above < .8)).sum()), "0.05-0.50": int(((c.share_above > .05) & (c.share_above < .5)).sum()), "<=0.05": int((c.share_above <= .05).sum())}
(OUT / "summary.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1)); print("seconds", round(time.time() - t0))
