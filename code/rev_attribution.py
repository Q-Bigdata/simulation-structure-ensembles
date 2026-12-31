"""Revision: clarification-based attribution, output by output.

For each description version (arm) and each output j, the structural
variance at the true parameters is the stratified, noise-corrected variance
of the programs' means (400 replications per program in the four-system
experiment, 1,000 in the one-system experiment):
    S2_j(arm) = revision.stratified_vs(m_j, se_j^2, generator)["VS"].
The index of an arm is idx_j = 1 - S2_j(arm) / S2_j(original), and the
combined index uses the written scale: sum_j S2_j / sigma2_j, where sigma2_j
is the mean replication variance of output j under the original
description.  Intervals: 4,000 Rao-Wu bootstrap resamples, drawn
independently in each arm and jointly (one draw of the original arm per
resample) so that differences such as the additivity gap
A_both - A_1 - A_2 have joint intervals.

Outputs  outputs/attribution_v2_bundled.csv, attribution_v2_isolated.csv
         outputs/attribution_additivity.csv
         outputs/fig4_data.csv  standardized structural SDs per arm and output
"""
import collections
import os
import sys

import numpy as np
import pandas as pd

CODE = os.path.dirname(os.path.abspath(__file__))
REP = os.path.dirname(CODE)
sys.path.insert(0, CODE)
import revision as RV  # noqa: E402

OUT = os.path.join(REP, "outputs")
NB = 4000
TRUE = {"A": "jsq+renege", "B": "rejoin_repeat+nonpreempt", "C": "greedy+single", "D": "position+lost"}

aud = pd.read_csv(os.path.join(OUT, "audit", "code_audit_primary.csv"))
aud["reading"] = aud.code_reading + aud.extra.fillna("").map(lambda e: f" [{e}]" if e else "")
aud.loc[aud.defect, "reading"] += " [defect]"
nomB = pd.read_csv(os.path.join(OUT, "nominal_all_arms.csv")).merge(
    aud[aud.exp == "orig"][["run", "system", "reading", "code_true"]], on=["run", "system"])
nomI = pd.read_csv(os.path.join(OUT, "nominal_isolated.csv")).drop(columns=["code_reading", "extra", "code_true"]).merge(
    aud[aud.exp == "iso"][["run", "system", "reading", "code_true"]], on=["run", "system"])

EXPS = [("bundled", nomB, {s: ("base", ["c1", "c2", "cboth", "placebo"]) for s in "ABCD"}),
        ("isolated", nomI, {"C": ("iC0", ["iC1a", "iC1b", "iC2", "iCP"]), "D": ("iD0", ["iDL"])})]


def s2(d, w=None):
    return np.array([RV.stratified_vs(d[f"m{j}"].values, d[f"se{j}"].values ** 2, d.llm.values, w=w)["VS"]
                     for j in (1, 2)])


def q(x):
    return np.nanquantile(x, 0.025), np.nanquantile(x, 0.975)


res, add, f4 = {}, [], []
for e, (exp, nom, arms) in enumerate(EXPS):
    rows = []
    for k, (S, (ref, others)) in enumerate(arms.items()):
        rng = np.random.default_rng(20261227 + 10 * e + k)
        R = nom[(nom.system == S) & (nom.arm == ref)]
        sig = np.array([(R.sd1 ** 2).mean(), (R.sd2 ** 2).mean()])
        D = {a: nom[(nom.system == S) & (nom.arm == a)] for a in [ref] + others}
        pt = {a: s2(d) for a, d in D.items()}
        bs = {a: np.empty((NB, 2)) for a in D}
        for b in range(NB):
            for a, d in D.items():
                bs[a][b] = s2(d, RV.raowu_weights(d.llm.values, rng))
        for a in [ref] + others:
            d = D[a]
            kt = int(d.code_true.sum())
            lo, hi = RV.wilson(kt, len(d))
            r = dict(system=S, arm=a, ref=ref, K=len(d), true_share=kt / len(d), true_lo=lo, true_hi=hi,
                     readings=dict(collections.Counter(d.reading)))
            for tag, num, den, bnum, bden in [(1, pt[a][0], pt[ref][0], bs[a][:, 0], bs[ref][:, 0]),
                                              (2, pt[a][1], pt[ref][1], bs[a][:, 1], bs[ref][:, 1]),
                                              ("comb", (pt[a] / sig).sum(), (pt[ref] / sig).sum(),
                                               (bs[a] / sig).sum(1), (bs[ref] / sig).sum(1))]:
                r[f"S2_{tag}"], r[f"S2_{tag}_lo"], r[f"S2_{tag}_hi"] = num, *q(bnum)
                if a != ref:
                    r[f"S2_ref_{tag}"] = den
                    r[f"delta_{tag}"], (r[f"delta_{tag}_lo"], r[f"delta_{tag}_hi"]) = den - num, q(bden - bnum)
                    r[f"idx_{tag}"], (r[f"idx_{tag}_lo"], r[f"idx_{tag}_hi"]) = 1 - num / den, q(1 - bnum / bden)
            rows.append(r)
            for j in (1, 2):
                z = lambda x: np.sign(x) * np.sqrt(np.abs(x) / sig[j - 1])  # noqa: E731
                f4.append(dict(system=S, exp=exp, arm=a, K=len(d), output=j, sd=z(pt[a][j - 1]),
                               sd_lo=z(np.quantile(bs[a][:, j - 1], 0.025)), sd_hi=z(np.quantile(bs[a][:, j - 1], 0.975)),
                               readings=dict(collections.Counter(d.reading))))
        if exp == "bundled":
            for tag in (0, 1, "comb"):
                f = (lambda x: x[..., tag]) if tag != "comb" else (lambda x: (x / sig).sum(-1))
                idx = lambda a, P: 1 - f(P[a]) / f(P[ref])  # noqa: E731
                g_pt = idx("cboth", pt) - idx("c1", pt) - idx("c2", pt)
                g_bs = idx("cboth", bs) - idx("c1", bs) - idx("c2", bs)
                s_pt = idx("c1", pt) + idx("c2", pt)
                s_bs = idx("c1", bs) + idx("c2", bs)
                add.append(dict(system=S, output={0: 1, 1: 2}.get(tag, tag), gap=g_pt, gap_lo=q(g_bs)[0], gap_hi=q(g_bs)[1],
                                sum_single=s_pt, sum_lo=q(s_bs)[0], sum_hi=q(s_bs)[1]))
    res[exp] = pd.DataFrame(rows)
    res[exp].to_csv(os.path.join(OUT, f"attribution_v2_{exp}.csv"), index=False)
pd.DataFrame(add).to_csv(os.path.join(OUT, "attribution_additivity.csv"), index=False)
pd.DataFrame(f4).to_csv(os.path.join(OUT, "fig4_data.csv"), index=False)

pd.set_option("display.width", 250)
for exp, df in res.items():
    print(exp)
    print(df[["system", "arm", "K", "true_share", "idx_1", "idx_1_lo", "idx_1_hi", "idx_2", "idx_2_lo", "idx_2_hi",
              "idx_comb", "idx_comb_lo", "idx_comb_hi"]].round(3).to_string())
print(pd.DataFrame(add).round(3).to_string())
print(pd.DataFrame(f4)[["system", "exp", "arm", "output", "sd", "sd_lo", "sd_hi"]].round(3).to_string())
