"""Revision: three-way decomposition under fixed generator quotas, the noise
check within behaviour classes, the decomposition over 200 input data sets,
and the budget rule.

Estimand.  V_S = Var_G[g(M)] with G = sum_l q_l G_l the fixed mixture of the
three generators (q_l = 1/3) and g(M) = E_pi[mu_M(theta)], pi the input
posterior from one simulated input data set (seed 20261224).  The stratified
estimator of revision.stratified_vs is unbiased under fixed quotas.  The
total structural variance V_Stot = E_pi[Var_G mu_M(theta)] adds the
structure-by-input interaction V_SxI = V_Stot - V_S.

Outputs  outputs/decomposition_v2.csv
         outputs/noise_calibration_classes.csv, noise_calibration_summary.csv
         outputs/decomposition_200datasets.csv  (DATASETS input data sets)
         outputs/budget_rule_v2.csv
"""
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
import revision as RV  # noqa: E402

OUT = os.path.join(REP, "outputs")
B_DRAWS = 4000
B_BOOT = 4000
DATASETS = int(os.environ.get("DATASETS", 200))


def total_structural_vec(mu, nv, strata):
    """Vectorised revision.total_structural: stratified, noise-corrected
    between-program variance of mu_k(theta_b), averaged over the draws b."""
    strata = np.asarray(strata)
    labs = list(dict.fromkeys(strata.tolist()))
    q = 1.0 / len(labs)
    gb, s2, vb, K = [], [], [], []
    for lab in labs:
        ix = strata == lab
        gb.append(mu[ix].mean(0))
        s2.append(mu[ix].var(0, ddof=1))
        vb.append(nv[ix].mean(0))
        K.append(ix.sum())
    gb, s2, vb, K = np.array(gb), np.array(s2), np.array(vb), np.array(K)[:, None]
    gq = q * gb.sum(0)
    W = (q * (s2 - vb)).sum(0)
    Bt = (q * (gb - gq) ** 2).sum(0) - (q * (1 - q) * s2 / K).sum(0)
    return float(np.mean(W + Bt))


def strat_mean(x, strata, w=None):
    strata = np.asarray(strata)
    w = np.ones(len(x)) if w is None else w
    labs = list(dict.fromkeys(strata.tolist()))
    return float(np.mean([(w[strata == l] * x[strata == l]).sum() / w[strata == l].sum() for l in labs]))


plan = A.PLAN[A.PLAN.arm == "base"].reset_index(drop=True)
recs = A.load_records()
MMS = {s: [A.Metamodel(s, recs[(r, s)]["runs"]["grid"]) for r in plan.run] for s in "ABCD"}
LLM = plan.llm.values


def decompose(s, th, boot=False, seed=None):
    rows = []
    for tname, T in (("current", th), ("whatif", A.whatif_theta(s, th))):
        g, h, ss, v = A.decomposition_for_population(MMS[s], T, 0)
        st = RV.stratified_vs(g, v, LLM)
        VI, VE = strat_mean(h, LLM), strat_mean(ss, LLM)
        mu, nv = zip(*(RV.program_draws(mm, T, 0) for mm in MMS[s]))
        Vtot = total_structural_vec(np.array(mu), np.array(nv), LLM)
        Vp = RV.pooled_vs(g, v)
        r = dict(system=s, target=tname, V_E=VE, V_I=VI, V_S=st["VS"], W=st["W"], B=st["B"], V_S_pooled=Vp,
                 V_Stot=Vtot, V_SxI=Vtot - st["VS"], share_S=st["VS"] / (st["VS"] + VI),
                 share_Stot=Vtot / (st["VS"] + VI), between_share=st["B"] / st["VS"],
                 share_S_old=Vp / (Vp + VI), g=g, v=v)
        if boot:
            rb = np.random.default_rng(seed)
            bs = []
            for _ in range(B_BOOT):
                w = RV.raowu_weights(LLM, rb)
                sb = RV.stratified_vs(g, v, LLM, w=w)
                VIb = strat_mean(h, LLM, w)
                bs.append((sb["VS"] / (sb["VS"] + VIb), sb["VS"], sb["B"] / sb["VS"]))
            bs = np.array(bs)
            r.update(share_S_lo=np.quantile(bs[:, 0], 0.025), share_S_hi=np.quantile(bs[:, 0], 0.975),
                     VS_lo=np.quantile(bs[:, 1], 0.025), VS_hi=np.quantile(bs[:, 1], 0.975),
                     between_lo=np.quantile(bs[:, 2], 0.025), between_hi=np.quantile(bs[:, 2], 0.975))
        rows.append(r)
    return rows


# --------------------------------------------------------------- main table
rng = np.random.default_rng(20261224)
TH, FRAC = {}, {}
for s in "ABCD":
    TH[s], FRAC[s] = A.draw_input_posterior(s, rng, B_DRAWS)
rows = []
for k, s in enumerate("ABCD"):
    for r in decompose(s, TH[s], boot=True, seed=4000 + k):
        r["frac_out_box"] = FRAC[s]
        rows.append(r)
dec = pd.DataFrame(rows)
for c in ("E", "I", "S", "Stot"):
    dec[f"sd_{c}"] = np.sqrt(np.clip(dec[f"V_{c}"], 0, None))
dec.drop(columns=["g", "v"]).to_csv(os.path.join(OUT, "decomposition_v2.csv"), index=False)
print(dec[["system", "target", "sd_E", "sd_I", "sd_S", "share_S", "share_S_lo", "share_S_hi", "share_Stot",
           "between_share", "between_lo", "between_hi", "V_SxI", "frac_out_box"]].round(4).to_string())

# ---------------------------------------------- noise check within classes
fc = pd.read_csv(os.path.join(OUT, "fingerprint_classes.csv"))
nc = []
for s in "ABCD":
    r = dec[(dec.system == s) & (dec.target == "current")].iloc[0]
    x = plan[["run", "llm"]].assign(g=r.g, v=r.v).merge(
        fc[(fc.exp == "orig") & (fc.arm == "base") & (fc.system == s)][["run", "cls_full", "ref_match_full"]], on="run")
    for c, grp in x.groupby("cls_full"):
        if len(grp) >= 2:
            nc.append(dict(system=s, cls=int(c), n=len(grp), llms="".join(sorted(set(l[0] for l in grp.llm))),
                           ref=grp.ref_match_full.iloc[0], emp_var=grp.g.var(ddof=1), mean_v=grp.v.mean()))
nc = pd.DataFrame(nc)
nc["ratio"] = nc.emp_var / nc.mean_v
nc.to_csv(os.path.join(OUT, "noise_calibration_classes.csv"), index=False)
summ = []
for s, grp in list(nc.groupby("system")) + [("all", nc)]:
    stat, df = float(((grp.n - 1) * grp.ratio).sum()), int((grp.n - 1).sum())
    summ.append(dict(system=s, classes=len(grp), stat=stat, df=df,
                     p_two_sided=2 * min(stats.chi2.cdf(stat, df), stats.chi2.sf(stat, df))))
summ = pd.DataFrame(summ)
summ.to_csv(os.path.join(OUT, "noise_calibration_summary.csv"), index=False)
print(summ.round(3).to_string())

# --------------------------------------------------- 200 input data sets
if DATASETS:
    d2 = []
    for d in range(DATASETS):
        rr = np.random.default_rng(910000 + d)
        for s in "ABCD":
            th, fo = A.draw_input_posterior(s, rr, B_DRAWS)
            for r in decompose(s, th):
                d2.append(dict(dataset=d, system=s, target=r["target"], frac_out=fo, share_S=r["share_S"],
                               share_Stot=r["share_Stot"], sd_S=np.sqrt(max(r["V_S"], 0)), sd_I=np.sqrt(r["V_I"]),
                               V_SxI=r["V_SxI"]))
    d2 = pd.DataFrame(d2)
    d2.to_csv(os.path.join(OUT, "decomposition_200datasets.csv"), index=False)
    print(d2.groupby(["system", "target"]).share_S.describe(percentiles=[0.05, 0.5, 0.95]).round(4).to_string())
    print(d2.groupby("system").frac_out.mean().round(4).to_string())

# ------------------------------------------------------------- budget rule
nom = pd.read_csv(os.path.join(OUT, "nominal_all_arms.csv"))
glog = pd.read_csv(os.path.join(OUT, "generation_log.csv"))
gi = pd.read_csv(os.path.join(REP, "specs", "generation_log_isolated.csv")).merge(
    pd.read_csv(os.path.join(REP, "specs", "run_plan_isolated.csv")), on="run")
cg_bundled = glog.seconds.mean() / 4          # one call wrote four modules
cg_iso = {"all": gi.duration_ms.mean() / 1000, **(gi.groupby("system").duration_ms.mean() / 1000).to_dict()}
brows = []
for s in "ABCD":
    x = nom[(nom.system == s) & (nom.arm == "base")]
    a = RV.stratified_vs(x.m1, x.se1 ** 2, x.llm)["VS"]
    b = float((x.sd1 ** 2).mean())
    kap = RV.excess_kurtosis_corrected(x.m1, x.se1 ** 2)
    cs = float(np.mean([recs[(r, s)]["runs"]["seconds"] / recs[(r, s)]["runs"]["n_runs"] for r in plan.run]))
    for src, cg in (("bundled/4", cg_bundled), ("isolated", cg_iso.get(s, cg_iso["all"]))):
        rg, rk = RV.r_star_gaussian(a, b, cg, cs), RV.r_star(a, b, cg, cs, kap)
        F = lambda R: (cg + R * cs) * (2 * (a + b / R) ** 2 + kap * a ** 2)  # noqa: E731
        brows.append(dict(system=s, c_g_source=src, sigma_S=np.sqrt(a), sigma_eps=np.sqrt(b), kurtosis=kap, c_g=cg,
                          c_s=cs, R_star_gauss=rg, R_star_kurt=rk,
                          R_large_cost=np.sqrt(2 / (2 + kap)) * np.sqrt(2 * b * cg / (a * cs)),
                          efficiency_gauss_rule=F(rk) / F(rg), sim_share=rg * cs / (cg + rg * cs)))
bud = pd.DataFrame(brows)
bud.to_csv(os.path.join(OUT, "budget_rule_v2.csv"), index=False)
print(bud.round(4).to_string())
print("generation seconds per bundled call by model:", glog.groupby("llm").seconds.mean().round(1).to_dict(),
      "| one-system call:", {k: round(v, 1) for k, v in cg_iso.items()},
      "| by model:", (gi.groupby("llm").duration_ms.mean() / 1000).round(1).to_dict())
