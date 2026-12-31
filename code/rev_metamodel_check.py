"""Revision: two checks on the polynomial metamodels.

1. Held-out replications.  For the eight reference implementations that serve
   as true or alternative-true logic, the metamodel fitted to the estimation
   pass (40 or 100 replications per design point) is compared with
   independent high-precision means (1,000 replications per point):
       z_i = (mu_hat(theta_i) - ybar_i) / sqrt(Var mu_hat(theta_i) + s_i^2 / 1000).
   Under an adequate metamodel, sum z_i^2 is approximately chi-square with as
   many degrees of freedom as design points.
2. Near matches.  For every behaviour class of the original descriptions, the
   smallest discrepancy D_k(theta) of Proposition 2 over a fine grid of the
   design region, with the true current means as the target.  A wrong class
   with small min D can mimic the observed outputs by a parameter shift.

Outputs  outputs/metamodel_heldout.csv, outputs/near_match.csv
"""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

CODE = os.path.dirname(os.path.abspath(__file__))
REP = os.path.dirname(CODE)
sys.path.insert(0, CODE)
import analysis as A  # noqa: E402
import harness  # noqa: E402
import refsim  # noqa: E402

OUT = os.path.join(REP, "outputs")
recs = A.load_records()

rows = []
for s in "ABCD":
    alt = str(np.load(os.path.join(OUT, "truth_alt", f"alt_{s}.npz"))["reading"])
    for kind, name in (("true", refsim.reading_name(s, refsim.TRUTH[s])), ("alternative", alt)):
        mm = A.Metamodel(s, recs[(f"ref_{name}", s)]["runs"]["grid"])
        hp = np.load(os.path.join(OUT, "truth_alt", f"oracle_grid_{'truth' if kind == 'true' else 'alt'}_{s}.npy"))
        th = A.design_theta(s)
        F = mm.feat(th)
        for j in range(2):
            ybar, s2 = hp[:, :, j].mean(1), hp[:, :, j].var(1, ddof=1) / hp.shape[1]
            vm = np.einsum("ij,jk,ik->i", F, mm.cov[j], F)
            z = (F @ mm.beta[j] - ybar) / np.sqrt(vm + s2)
            chi = float((z ** 2).sum())
            rows.append(dict(system=s, kind=kind, reading=name, output=j + 1, points=len(z), chi2=chi,
                             p=float(stats.chi2.sf(chi, len(z))), max_abs_z=float(np.abs(z).max()),
                             lof_estimation=mm.lof[j]))
ho = pd.DataFrame(rows)
ho.to_csv(os.path.join(OUT, "metamodel_heldout.csv"), index=False)
print(ho.round(3).to_string())

# ------------------------------------------------------------- near matches
plan = A.PLAN[A.PLAN.arm == "base"]
fc = pd.read_csv(os.path.join(OUT, "fingerprint_classes.csv"))
aud = pd.read_csv(os.path.join(OUT, "audit", "code_audit_primary.csv"))
aud["reading"] = aud.code_reading + aud.extra.fillna("").map(lambda e: f" [{e}]" if e else "")
nm = []
for s in "ABCD":
    tv = A.truth_values(s)["cur"]
    d = harness.DESIGN[s]
    th0 = refsim.THETA_TRUE[s]
    axes = [np.linspace(th0[k] * lo, th0[k] * hi, 61) for k, lo, hi in zip(d["keys"], d["lo"], d["hi"])]
    grid = np.array(list(itertools.product(*axes)))
    x = plan[["run", "llm"]].merge(fc[(fc.exp == "orig") & (fc.arm == "base") & (fc.system == s)][["run", "cls_full", "ref_match_full"]],
                                   on="run").merge(aud[(aud.exp == "orig") & (aud.system == s)][["run", "reading"]], on="run")
    tname = refsim.reading_name(s, refsim.TRUTH[s])
    for c, g in x.groupby("cls_full"):
        mm = A.Metamodel(s, np.concatenate([np.asarray(recs[(r, s)]["runs"]["grid"]) for r in g.run], axis=1))
        mu = np.column_stack([mm.mean(grid, 0), mm.mean(grid, 1)])
        v = np.column_stack([mm.var(grid, 0), mm.var(grid, 1)])
        c12 = mm.rho * np.sqrt(v[:, 0] * v[:, 1])
        det = v[:, 0] * v[:, 1] - c12 ** 2
        e = tv[None, :] - mu
        D = (v[:, 1] * e[:, 0] ** 2 + v[:, 0] * e[:, 1] ** 2 - 2 * c12 * e[:, 0] * e[:, 1]) / det
        i = int(np.argmin(D))
        nm.append(dict(system=s, cls=int(c), programs=len(g), reading="|".join(sorted(g.reading.unique())),
                       behaves_as_true=tname in str(g.ref_match_full.iloc[0]).split(","),
                       min_D=float(D[i]), **{f"theta_{k}": float(grid[i, n]) / th0[k] for n, k in enumerate(d["keys"])}))
nm = pd.DataFrame(nm)
nm.to_csv(os.path.join(OUT, "near_match.csv"), index=False)
print(nm.groupby(["system", "reading", "behaves_as_true"]).agg(classes=("cls", "size"), min_D=("min_D", "min"),
                                                                max_D=("min_D", "max")).round(4).to_string())
