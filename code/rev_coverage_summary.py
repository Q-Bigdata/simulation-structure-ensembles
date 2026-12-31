"""Summaries of the revised coverage studies (outputs/coverage_v2/*.csv).

Writes outputs/coverage_v2_summary.csv and outputs/coverage_v2_support.csv.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

CODE = os.path.dirname(os.path.abspath(__file__))
REP = os.path.dirname(CODE)
sys.path.insert(0, CODE)
import revision as RV  # noqa: E402

frames = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(REP, "outputs", "coverage_v2", "*.csv")))]
df = pd.concat(frames, ignore_index=True)
d = df[df.target.isin(["current", "whatif"])].copy()

rows = []
for (study, n, target, method), g in d.groupby(["study", "n", "target", "method"]):
    k = g.covered.sum()
    N = len(g)
    lo, hi = (np.nan, np.nan) if method.startswith("random program") else RV.wilson(k, N)
    rows.append(dict(study=study, n=n, target=target, method=method, R=N, coverage=k / N, cov_lo=lo, cov_hi=hi,
                     width=g.width.mean(), rmse=np.sqrt(g.sqerr.mean()),
                     ess=g.ess.mean() if "ess" in g and g.ess.notna().any() else np.nan,
                     flag_rate=g.flag.mean() if "flag" in g and g.flag.notna().any() else np.nan,
                     w_true=g.w_true.mean() if "w_true" in g and g.w_true.notna().any() else np.nan))
S = pd.DataFrame(rows)
S.to_csv(os.path.join(REP, "outputs", "coverage_v2_summary.csv"), index=False)

# support check: flag rate, and coverage of SMA among unflagged repetitions
sma = d[d.method == "SMA"]
sup = []
for (study, n, target), g in sma.groupby(["study", "n", "target"]):
    if n == 0:
        continue
    ok = g[g.flag == 0]
    k = ok.covered.sum()
    lo, hi = RV.wilson(k, len(ok)) if len(ok) else (np.nan, np.nan)
    sup.append(dict(study=study, n=n, target=target, flag_rate=g.flag.mean(), n_unflagged=len(ok),
                    cov_unflagged=k / len(ok) if len(ok) else np.nan, cov_lo=lo, cov_hi=hi,
                    cov_all=g.covered.mean(), pmax_median=g.pmax.median(),
                    frac_box_mean=g.frac_box.mean(), frac_box_max=g.frac_box.max(),
                    frac_joint_mean=g.frac_joint.mean(), frac_joint_max=g.frac_joint.max(),
                    ess_median=g.ess.median(), ess_min=g.ess.min(), w_true=g.w_true.mean()))
U = pd.DataFrame(sup)
U.to_csv(os.path.join(REP, "outputs", "coverage_v2_support.csv"), index=False)

pd.set_option("display.width", 250)
piv = S.pivot_table(index=["study", "target", "method"], columns="n", values="coverage").round(3)
print(piv.to_string())
print(U.round(3).to_string())
