"""Analysis of the generated-model populations.

Sections
  1. loading run records
  2. metamodels (weighted polynomial regression over the input-parameter design)
  3. input-parameter posteriors (conjugate, Jeffreys priors)
  4. classification of each generated model against the reference readings
  5. variance decomposition (stochastic / input / structural), with bootstrap
  6. structural model averaging: coverage study
  7. clarification-based attribution
"""
from __future__ import annotations

import glob
import itertools
import json
import os

import numpy as np
import pandas as pd

import harness
import refsim

REP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(REP, "outputs", "runs")
PLAN = pd.read_csv(os.path.join(REP, "specs", "run_plan.csv"))
SYSTEMS = "ABCD"

# ---------------------------------------------------------------------------
# 1. Loading
# ---------------------------------------------------------------------------

def load_records():
    recs = {}
    for f in glob.glob(os.path.join(RUNS, "*.json")):
        d = json.load(open(f))
        tag = os.path.basename(f)[:-5].rsplit("_", 1)[0]
        recs[(tag, d["system"])] = d
    return recs


def status_table(recs):
    rows = []
    for _, r in PLAN.iterrows():
        for S in SYSTEMS:
            d = recs[(r.run, S)]
            rows.append(dict(run=r.run, arm=r.arm, llm=r.llm, system=S, status=d["status"],
                             reason=d.get("reason", ""),
                             model_id=d.get("static", {}).get("model_id"),
                             n_lines=d.get("static", {}).get("n_lines"),
                             sim_seconds=d.get("runs", {}).get("seconds", np.nan),
                             n_runs=d.get("runs", {}).get("n_runs", np.nan)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Metamodels
# ---------------------------------------------------------------------------

def scaled(system, theta):
    """theta: array (n, d) of parameter values in natural units -> [-1, 1]^d."""
    d = harness.DESIGN[system]
    th = refsim.THETA_TRUE[system]
    lo = np.array([th[k] * l for k, l in zip(d["keys"], d["lo"])])
    hi = np.array([th[k] * h for k, h in zip(d["keys"], d["hi"])])
    return (2 * (np.asarray(theta, float) - lo) / (hi - lo)) - 1.0


def features(x, degree):
    x = np.atleast_2d(x)
    n, dim = x.shape
    cols = [np.ones(n)]
    for deg in range(1, degree + 1):
        for combo in itertools.combinations_with_replacement(range(dim), deg):
            cols.append(np.prod(x[:, combo], axis=1))
    return np.column_stack(cols)


def design_theta(system):
    keys = harness.DESIGN[system]["keys"]
    return np.array([[p[k] for k in keys] for p in harness.design_points(system)])


# Polynomial degree of the mean metamodel: the lowest degree whose weighted
# lack-of-fit statistic on the 22 reference models is close to 1 (Section EC.2)
DEGREE = {"A": 4, "B": 3, "C": 3, "D": 6}


class Metamodel:
    """Per-KPI weighted polynomial for the mean, quadratic for log-variance,
    constant Fisher-z correlation between the two KPIs."""

    def __init__(self, system, grid, degree=None):
        self.system = system
        Y = np.asarray(grid, float)                  # (points, reps, 2)
        X = scaled(system, design_theta(system))
        n = Y.shape[1]
        m = Y.mean(axis=1)
        v = Y.var(axis=1, ddof=1)
        self.degree = degree or DEGREE[system]
        F = features(X, self.degree)
        # smoothed (log-quadratic) variance function, used both as the
        # replication-variance metamodel and for the regression weights
        Fv = features(X, 2)
        self.vbeta = []
        vsm = []
        for j in range(2):
            lv = np.log(np.maximum(v[:, j], 1e-12 + 1e-6 * np.mean(v[:, j])))
            bvj = np.linalg.lstsq(Fv, lv, rcond=None)[0]
            self.vbeta.append(bvj)
            vsm.append(np.exp(Fv @ bvj))
        # feasible weighted least squares for the mean, with a
        # heteroscedasticity-robust (sandwich) covariance of the coefficients
        self.beta, self.cov = [], []
        for j in range(2):
            w = n / vsm[j]
            A = F.T @ (F * w[:, None])
            Ainv = np.linalg.pinv(A)
            b = Ainv @ (F.T @ (w * m[:, j]))
            omega = v[:, j] / n                       # variance of each point mean
            meat = F.T @ (F * (w ** 2 * omega)[:, None])
            self.beta.append(b)
            self.cov.append(Ainv @ meat @ Ainv)
        r = np.array([np.corrcoef(Y[i, :, 0], Y[i, :, 1])[0, 1] if np.std(Y[i, :, 0]) > 0 and np.std(Y[i, :, 1]) > 0 else 0.0
                      for i in range(Y.shape[0])])
        r = np.clip(np.nan_to_num(r), -0.99, 0.99)
        self.rho = float(np.tanh(np.mean(np.arctanh(r))))
        # lack-of-fit diagnostic: weighted residual chi-square per point
        self.lof = []
        for j in range(2):
            res = m[:, j] - F @ self.beta[j]
            vj = np.maximum(v[:, j], 1e-12 + 1e-6 * np.mean(v[:, j]))
            self.lof.append(float(np.sum(res ** 2 * n / vj) / max(1, len(res) - F.shape[1])))

    def mean(self, theta, j=0):
        F = features(scaled(self.system, theta), self.degree)
        return F @ self.beta[j]

    def feat(self, theta):
        return features(scaled(self.system, theta), self.degree)

    def var(self, theta, j=0):
        F = features(scaled(self.system, theta), 2)
        return np.exp(F @ self.vbeta[j])


# ---------------------------------------------------------------------------
# 3. Input-parameter posteriors
# ---------------------------------------------------------------------------
INPUT_DATA = {          # numbers of input observations used to estimate theta
    "A": dict(arrival=400, service=400),
    "B": dict(arrival=300, service=300),
    "C": dict(arrival=300),
    "D": dict(days=90),
}


def draw_input_posterior(system, rng, B):
    """Simulate one input data set at the true theta and return B posterior
    draws (natural units, columns in DESIGN key order) plus the fraction of
    draws that fell outside the design box and were redrawn."""
    th = refsim.THETA_TRUE[system]
    keys = harness.DESIGN[system]["keys"]
    cols = []
    if system in "ABC":
        lam_h = th["arrival_rate"]
        m = INPUT_DATA[system]["arrival"]
        s = rng.exponential(1 / lam_h, size=m).sum()          # hours
        cols.append(("arrival_rate", m, s, "rate"))
        if system in "AB":
            ms = th["mean_service"]
            m2 = INPUT_DATA[system]["service"]
            s2 = rng.exponential(ms, size=m2).sum()            # minutes
            cols.append(("mean_service", m2, s2, "mean"))
    else:
        nd = INPUT_DATA["D"]["days"]
        tot = rng.poisson(th["mean_demand"], size=nd).sum()
        cols.append(("mean_demand", tot + 0.5, nd, "poisson"))

    d = harness.DESIGN[system]
    lo = np.array([th[k] * l for k, l in zip(keys, d["lo"])])
    hi = np.array([th[k] * h for k, h in zip(keys, d["hi"])])

    def draw(nn):
        out = np.empty((nn, len(keys)))
        for c, (k, a, b, kind) in enumerate(cols):
            g = rng.gamma(a, 1.0 / b, size=nn)
            out[:, keys.index(k)] = 1.0 / g if kind == "mean" else g
        return out

    th_draws = draw(B)
    inside = np.all((th_draws >= lo) & (th_draws <= hi), axis=1)
    frac_out = 1 - inside.mean()
    while not inside.all():
        k = (~inside).sum()
        th_draws[~inside] = draw(k)
        inside = np.all((th_draws >= lo) & (th_draws <= hi), axis=1)
    return th_draws, frac_out


def whatif_theta(system, theta):
    t = np.array(theta, float).copy()
    t[:, 0] *= harness.WHATIF_FACTOR
    return t


# ---------------------------------------------------------------------------
# 4. Classification
# ---------------------------------------------------------------------------

def classify_grid(model_grid, ref_grids, system, tau=0.25):
    """Nearest reference reading by RMS deviation of point means over the
    design, each KPI scaled by the spread of the reference readings at that
    point.  Returns (best_name, distance, matched)."""
    M = np.asarray(model_grid).mean(axis=1)                     # (points, 2)
    R = {k: np.asarray(v).mean(axis=1) for k, v in ref_grids.items()}
    stack = np.stack(list(R.values()))                          # (refs, points, 2)
    spread = stack.std(axis=0)
    spread = np.maximum(spread, 1e-9 + 0.01 * np.abs(stack).mean(axis=0))
    dists = {k: float(np.sqrt(np.mean(((M - r) / spread) ** 2))) for k, r in R.items()}
    best = min(dists, key=dists.get)
    return best, dists[best], dists[best] <= tau


def classify_nominal(model_nom, ref_noms, tau=0.25):
    M = np.asarray(model_nom).mean(axis=0)
    R = {k: np.asarray(v).mean(axis=0) for k, v in ref_noms.items()}
    stack = np.stack(list(R.values()))
    spread = np.maximum(stack.std(axis=0), 1e-9 + 0.01 * np.abs(stack).mean(axis=0))
    dists = {k: float(np.sqrt(np.mean(((M - r) / spread) ** 2))) for k, r in R.items()}
    best = min(dists, key=dists.get)
    return best, dists[best], dists[best] <= tau


# ---------------------------------------------------------------------------
# 5. Variance decomposition
# ---------------------------------------------------------------------------

def model_moments(mm, theta, j=0):
    """For one metamodel and posterior draws theta: g (posterior mean of mu),
    h (posterior variance of mu, corrected for metamodel noise), s (posterior
    mean of the replication variance), v (variance of g due to simulation)."""
    F = mm.feat(theta)
    mu = F @ mm.beta[j]
    C = mm.cov[j]
    fbar = F.mean(axis=0)
    v = float(fbar @ C @ fbar)
    noise = float(np.mean(np.einsum("ij,jk,ik->i", F, C, F)) - v)   # E var_b of the noise
    g = float(mu.mean())
    h = float(mu.var(ddof=1) - max(noise, 0.0))
    s = float(mm.var(theta, j).mean())
    return g, max(h, 0.0), s, v


def decompose(gs, hs, ss, vs):
    gs, hs, ss, vs = map(np.asarray, (gs, hs, ss, vs))
    V_S = gs.var(ddof=1) - vs.mean()
    V_I = hs.mean()
    V_E = ss.mean()
    return dict(V_S=V_S, V_I=V_I, V_E=V_E,
                share_S_of_mu=V_S / (V_S + V_I), share_I_of_mu=V_I / (V_S + V_I),
                share_S_of_Y=V_S / (V_S + V_I + V_E), share_I_of_Y=V_I / (V_S + V_I + V_E),
                share_E_of_Y=V_E / (V_S + V_I + V_E))


def nested_split(gs, vs, groups):
    """Split the structural variance into between-group and within-group
    parts (method of moments, equal weight per model)."""
    df = pd.DataFrame(dict(g=gs, v=vs, grp=groups))
    total = df.g.var(ddof=1) - df.v.mean()
    within = 0.0
    wsum = 0
    for _, d in df.groupby("grp"):
        if len(d) > 1:
            within += (len(d) - 1) * (d.g.var(ddof=1) - d.v.mean())
            wsum += len(d) - 1
    within = within / wsum if wsum else 0.0
    return dict(total=total, within=within, between=total - within)


# ---------------------------------------------------------------------------
# 6. Structural model averaging
# ---------------------------------------------------------------------------

def bivariate_loglik(mu1, mu2, v1, v2, rho, n, ybar, S):
    """Gaussian log-likelihood of n iid bivariate observations with sample
    mean ybar and scatter matrix S, vectorised over arrays of mu, v."""
    if n == 0:
        return np.zeros_like(mu1)
    c12 = rho * np.sqrt(v1 * v2)
    det = v1 * v2 - c12 ** 2
    i11, i22, i12 = v2 / det, v1 / det, -c12 / det
    d1, d2 = ybar[0] - mu1, ybar[1] - mu2
    quad = (i11 * (S[0, 0] + n * d1 * d1) + i22 * (S[1, 1] + n * d2 * d2)
            + 2 * i12 * (S[0, 1] + n * d1 * d2))
    return -0.5 * n * np.log(det) - 0.5 * quad - n * np.log(2 * np.pi)


def wquantile(x, w, qs):
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = np.cumsum(w)
    c = c / c[-1]
    return np.interp(qs, c, x)


# ---------------------------------------------------------------------------
# 8. Drivers used for the paper's tables and figures
# ---------------------------------------------------------------------------
TRUTH_DIR = os.path.join(REP, "outputs", "truth")


def truth_values(system):
    z = np.load(os.path.join(TRUTH_DIR, f"truth_{system}.npz"))
    return dict(pool=z["pool"], cur=z["cur"].mean(axis=0), whatif=z["whatif"].mean(axis=0),
                cur_se=z["cur"].std(axis=0, ddof=1) / np.sqrt(len(z["cur"])),
                whatif_se=z["whatif"].std(axis=0, ddof=1) / np.sqrt(len(z["whatif"])))


def classify_smoothed(model_mm, ref_mms, system, tau=0.25):
    """Nearest reference reading by metamodel-smoothed predictions over the
    design points (smoothing removes most simulation noise)."""
    th = design_theta(system)
    M = np.column_stack([model_mm.mean(th, 0), model_mm.mean(th, 1)])
    R = {k: np.column_stack([m.mean(th, 0), m.mean(th, 1)]) for k, m in ref_mms.items()}
    stack = np.stack(list(R.values()))
    spread = np.maximum(stack.std(axis=0), 1e-9 + 0.01 * np.abs(stack).mean(axis=0))
    d = {k: float(np.sqrt(np.mean(((M - r) / spread) ** 2))) for k, r in R.items()}
    best = min(d, key=d.get)
    return best, d[best], d[best] <= tau


def decomposition_for_population(mms, theta, j=0):
    """Moments for each model in a population (list of Metamodels)."""
    out = [model_moments(mm, theta, j) for mm in mms]
    g, h, s, v = (np.array(x) for x in zip(*out))
    return g, h, s, v


def bootstrap_decomp(g, h, s, v, strata, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx_by = {k: np.where(np.asarray(strata) == k)[0] for k in np.unique(strata)}
    res = []
    for _ in range(B):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx_by.values()])
        res.append(decompose(g[idx], h[idx], s[idx], v[idx]))
    return pd.DataFrame(res)


def structural_variance_nominal(means, ses):
    """Bias-corrected variance of model means at one design point."""
    means, ses = np.asarray(means), np.asarray(ses)
    return means.var(ddof=1) - np.mean(ses ** 2)


def coverage_study(system, mms, labels, truth_mm, R=1000, B=400, ns=(0, 5, 10, 20, 40), seed=12345,
                   likelihood="mean"):
    """Macro-replications of (input data, observed KPI data).

    Returns a long DataFrame with one row per (rep, n, target, method)."""
    tv = truth_values(system)
    pool = tv["pool"]
    targets = {"current": tv["cur"][0], "whatif": tv["whatif"][0]}
    rng = np.random.default_rng(seed)
    K = len(mms)
    rows = []
    rho = np.array([mm.rho for mm in mms])
    for r in range(R):
        th, frac_out = draw_input_posterior(system, rng, B)
        thw = whatif_theta(system, th)
        mu1 = np.stack([mm.mean(th, 0) for mm in mms])          # K x B
        mu2 = np.stack([mm.mean(th, 1) for mm in mms])
        v1 = np.maximum(np.stack([mm.var(th, 0) for mm in mms]), 1e-12)
        v2 = np.maximum(np.stack([mm.var(th, 1) for mm in mms]), 1e-12)
        pred = {"current": mu1, "whatif": np.stack([mm.mean(thw, 0) for mm in mms])}
        t_cur = truth_mm.mean(th, 0)
        t_wif = truth_mm.mean(thw, 0)
        tpred = {"current": t_cur, "whatif": t_wif}
        tl = None
        ydays = pool[40 * r: 40 * r + 40]
        for n in ns:
            y = ydays[:n]
            if n > 0:
                ybar = y.mean(axis=0)
                S = (y - ybar).T @ (y - ybar)
            else:
                ybar, S = np.zeros(2), np.zeros((2, 2))
            if likelihood == "days":
                ll = bivariate_loglik(mu1, mu2, v1, v2, rho[:, None], n, ybar, S)   # K x B
                tll = bivariate_loglik(truth_mm.mean(th, 0), truth_mm.mean(th, 1),
                                       np.maximum(truth_mm.var(th, 0), 1e-12), np.maximum(truth_mm.var(th, 1), 1e-12),
                                       truth_mm.rho, n, ybar, S)
            else:
                # synthetic likelihood of the n-day sample mean (CLT summary):
                # ybar ~ N(mu(theta), Sigma(theta)/n)
                z = np.zeros((2, 2))
                ll = bivariate_loglik(mu1, mu2, v1 / max(n, 1), v2 / max(n, 1), rho[:, None],
                                      1 if n > 0 else 0, ybar, z)
                tll = bivariate_loglik(truth_mm.mean(th, 0), truth_mm.mean(th, 1),
                                       np.maximum(truth_mm.var(th, 0), 1e-12) / max(n, 1),
                                       np.maximum(truth_mm.var(th, 1), 1e-12) / max(n, 1),
                                       truth_mm.rho, 1 if n > 0 else 0, ybar, z)
            # model evidence (log mean likelihood over theta draws)
            mx = ll.max(axis=1, keepdims=True)
            logev = (mx[:, 0] + np.log(np.mean(np.exp(ll - mx), axis=1)))
            wmod = np.exp(logev - logev.max()); wmod /= wmod.sum()
            W = np.exp(ll - ll.max()); W /= W.sum()                            # joint (m, b) weights
            best = int(np.argmax(logev))
            for tname, P in pred.items():
                truth_val = targets[tname]
                meths = {}
                # single generated models (input uncertainty only): pooled over models
                lo = np.quantile(P, 0.025, axis=1); hi = np.quantile(P, 0.975, axis=1)
                cov_single = np.mean((lo <= truth_val) & (truth_val <= hi))
                width_single = np.mean(hi - lo)
                rmse_single = np.sqrt(np.mean((P.mean(axis=1) - truth_val) ** 2))
                rows.append(dict(rep=r, n=n, target=tname, method="single model", covered=cov_single,
                                 width=width_single, sqerr=rmse_single ** 2))
                flat = P.ravel()
                # equal-weight ensemble (no KPI data)
                meths["equal-weight ensemble"] = (flat, np.ones_like(flat))
                if n > 0:
                    meths["structural model averaging"] = (flat, W.ravel())
                    wb = np.exp(ll[best] - ll[best].max())
                    meths["best-fitting model"] = (P[best], wb)
                tp = tpred[tname]
                meths["true structure"] = (tp, np.ones_like(tp))
                if n > 0:
                    wt = np.exp(tll - tll.max())
                    meths["true structure + data"] = (tp, wt)
                for mname, (x, w) in meths.items():
                    q = wquantile(x, w, [0.025, 0.975])
                    m = np.sum(x * w) / np.sum(w)
                    rows.append(dict(rep=r, n=n, target=tname, method=mname,
                                     covered=float(q[0] <= truth_val <= q[1]), width=q[1] - q[0],
                                     sqerr=(m - truth_val) ** 2))
            if n > 0:
                lab = np.asarray(labels)
                rows.append(dict(rep=r, n=n, target="weights", method="weight on true reading",
                                 covered=float(wmod[lab == "truth"].sum()), width=np.nan, sqerr=np.nan))
    return pd.DataFrame(rows)


def run_coverage_all(R=1000, B=400, out_csv=None, likelihood="mean"):
    """Rebuild metamodels from the run records and run the coverage study
    for all four systems; the base-model reading labels come from
    outputs/base_models_census.csv."""
    recs = load_records()
    census = pd.read_csv(os.path.join(REP, "outputs", "base_models_census.csv"))
    frames = []
    for S in SYSTEMS:
        c = census[census.system == S].reset_index(drop=True)
        mms = [Metamodel(S, recs[(r, S)]["runs"]["grid"]) for r in c.run]
        labels = np.where(c.is_truth, "truth", "other")
        tname = refsim.reading_name(S, refsim.TRUTH[S])
        truth_mm = Metamodel(S, recs[("ref_" + tname, S)]["runs"]["grid"])
        df = coverage_study(S, mms, labels, truth_mm, R=R, B=B, seed=1000 + SYSTEMS.index(S),
                            likelihood=likelihood)
        df["system"] = S
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    if out_csv:
        out.to_csv(out_csv, index=False)
    return out
