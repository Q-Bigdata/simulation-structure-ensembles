"""Revision: structural model averaging with metamodel uncertainty, class
pooling, fair comparators, a support check and missing-support stress tests.

The procedure (fixed before any stress test was run):
  * programs with identical behaviour (fingerprint classes, Section 4) share
    one metamodel fitted to all their grid replications ("class pooling");
  * metamodel coefficients are uncertain: each posterior draw b pairs an
    input draw theta_b with a coefficient draw beta_b ~ N(beta_hat, C_hat)
    (pure-error sandwich covariance), so the likelihood and the predictions
    both carry the metamodel error;
  * prior mass 1/K per program (sensitivity: 1/C per class);
  * synthetic likelihood of the n-observation sample mean,
        ybar ~ N(mu(theta_b; beta_b), Sigma(theta_b)/n);
  * B = 2,000 joint draws; effective sample size reported;
  * support check: for each class, the prior-predictive distribution of ybar
    (input posterior and coefficient draws, no KPI data) is approximated by
    a normal; the check flags the data when every class has
    P(chi2_2 >= D_k) < 0.01, D_k the Mahalanobis distance of ybar.

Usage:  python -I code/rev_coverage.py STUDY  (STUDY in STUDIES below)
Writes  outputs/coverage_v2/<STUDY>.csv  (one row per rep, n, target, method).
"""
from __future__ import annotations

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
import harness        # noqa: E402
import refsim         # noqa: E402

OUT = os.path.join(REP, "outputs", "coverage_v2")
NS = (0, 5, 10, 20, 40)
B = 2000
B_ORIG = 400
ALPHA_SUPPORT = 0.01

# study name -> (system, ensemble filter, truth source)
STUDIES = {
    "A": ("A", "all", "true"), "B": ("B", "all", "true"),
    "C": ("C", "all", "true"), "D": ("D", "all", "true"),
    "C_noOpus": ("C", "no_opus", "true"),
    "C_noSingle": ("C", "no_true_reading", "true"),
    "A_alt": ("A", "all", "alt"), "B_alt": ("B", "all", "alt"),
    "C_alt": ("C", "all", "alt"), "D_alt": ("D", "all", "alt"),
}


# ---------------------------------------------------------------------------
def draw_inputs(system, rng, nb):
    """Input-posterior draws restricted to the region in which both the
    current and the what-if parameters lie inside the design box.
    Returns draws and the posterior mass removed by the restriction."""
    A.draw_input_posterior(system, rng, 1)        # simulates one input data set, fixes the posterior
    d = harness.DESIGN[system]
    hi0 = refsim.THETA_TRUE[system][d["keys"][0]] * d["hi"][0] / harness.WHATIF_FACTOR
    lo = np.array([refsim.THETA_TRUE[system][k] * l for k, l in zip(d["keys"], d["lo"])])
    hi = np.array([refsim.THETA_TRUE[system][k] * h for k, h in zip(d["keys"], d["hi"])])
    raw = _raw_draws(system, rng, 4 * nb)
    inbox = np.all((raw >= lo) & (raw <= hi), axis=1)
    joint = inbox & (raw[:, 0] <= hi0)
    frac_box, frac_joint = 1 - inbox.mean(), 1 - joint.mean()
    keep = raw[joint]
    tries = 0
    while len(keep) < nb and tries < 200:
        more = _raw_draws(system, rng, 4 * nb)
        ok = np.all((more >= lo) & (more <= hi), axis=1) & (more[:, 0] <= hi0)
        keep = np.vstack([keep, more[ok]])
        tries += 1
    return keep[:nb], frac_box, frac_joint


_CACHE = {}


def _raw_draws(system, rng, nb):
    """Same posterior as A.draw_input_posterior, without the box restriction.
    The posterior parameters are those of the most recent call, which uses
    the same rng state pattern; to keep the two consistent we recompute the
    sufficient statistics here from the last draws' input data."""
    return _CACHE["raw"](nb, rng)


def _wrap_posterior():
    """Patch A.draw_input_posterior to remember an unrestricted sampler."""
    orig = A.draw_input_posterior

    def patched(system, rng, nb):
        th = refsim.THETA_TRUE[system]
        keys = harness.DESIGN[system]["keys"]
        cols = []
        if system in "ABC":
            m = A.INPUT_DATA[system]["arrival"]
            s = rng.exponential(1 / th["arrival_rate"], size=m).sum()
            cols.append(("arrival_rate", m, s, "rate"))
            if system in "AB":
                m2 = A.INPUT_DATA[system]["service"]
                s2 = rng.exponential(th["mean_service"], size=m2).sum()
                cols.append(("mean_service", m2, s2, "mean"))
        else:
            nd = A.INPUT_DATA["D"]["days"]
            tot = rng.poisson(th["mean_demand"], size=nd).sum()
            cols.append(("mean_demand", tot + 0.5, nd, "poisson"))

        def raw(nn, r=rng):
            out = np.empty((nn, len(keys)))
            for c, (k, a, b, kind) in enumerate(cols):
                g = r.gamma(a, 1.0 / b, size=nn)
                out[:, keys.index(k)] = 1.0 / g if kind == "mean" else g
            return out
        _CACHE["raw"] = raw
        d = harness.DESIGN[system]
        lo = np.array([th[k] * l for k, l in zip(keys, d["lo"])])
        hi = np.array([th[k] * h for k, h in zip(keys, d["hi"])])
        out = raw(nb)
        inside = np.all((out >= lo) & (out <= hi), axis=1)
        frac = 1 - inside.mean()
        while not inside.all():
            k = (~inside).sum()
            out[~inside] = raw(k)
            inside = np.all((out >= lo) & (out <= hi), axis=1)
        return out, frac
    A.draw_input_posterior = patched
    return orig


# ---------------------------------------------------------------------------
class Unit:
    """One behaviour class (or one program) with its metamodel."""

    def __init__(self, system, grid, members, reading, llms):
        self.mm = A.Metamodel(system, grid)
        self.members = members
        self.reading = reading
        self.llms = llms
        self.chol = []
        for j in range(2):
            C = self.mm.cov[j]
            w, V = np.linalg.eigh((C + C.T) / 2)
            self.chol.append(V * np.sqrt(np.clip(w, 0, None)))

    def draws(self, th, thw, rng, noise=True):
        F, Fw = self.mm.feat(th), self.mm.feat(thw)
        mu, muw, v = [], [], []
        for j in range(2):
            if noise:
                beta = self.mm.beta[j][None, :] + rng.standard_normal((len(th), F.shape[1])) @ self.chol[j].T
                mu.append(np.einsum("ij,ij->i", F, beta))
                muw.append(np.einsum("ij,ij->i", Fw, beta))
            else:
                mu.append(F @ self.mm.beta[j])
                muw.append(Fw @ self.mm.beta[j])
            v.append(np.maximum(self.mm.var(th, j), 1e-12))
        return np.array(mu), np.array(muw), np.array(v)      # (2, B)


def loglik(mu, v, rho, n, ybar):
    """Synthetic log-likelihood of ybar ~ N(mu, Sigma/n), arrays (2, B)."""
    v1, v2 = v[0] / n, v[1] / n
    c = rho * np.sqrt(v1 * v2)
    det = v1 * v2 - c * c
    d1, d2 = ybar[0] - mu[0], ybar[1] - mu[1]
    q = (v2 * d1 * d1 + v1 * d2 * d2 - 2 * c * d1 * d2) / det
    return -0.5 * np.log(det) - 0.5 * q


def wq(x, w, qs=(0.025, 0.975)):
    return A.wquantile(np.asarray(x, float).ravel(), np.asarray(w, float).ravel(), list(qs))


def ess(w):
    w = np.asarray(w, float).ravel()
    return w.sum() ** 2 / (w * w).sum()


# ---------------------------------------------------------------------------
def build(system, ens_filter):
    recs = A.load_records()
    plan = A.PLAN[A.PLAN.arm == "base"].reset_index(drop=True)
    fpc = pd.read_csv(os.path.join(REP, "outputs", "fingerprint_classes.csv"))
    fpc = fpc[(fpc.exp == "orig") & (fpc.arm == "base") & (fpc.system == system)][["run", "cls_full", "ref_match_full"]]
    aud = pd.read_csv(os.path.join(REP, "outputs", "audit", "code_audit_primary.csv"))
    aud = aud[(aud.exp == "orig") & (aud.system == system)][["run", "code_reading", "extra"]]
    df = plan.merge(fpc, on="run").merge(aud, on="run")
    df["reading"] = df.code_reading + df.extra.fillna("").map(lambda x: f" [{x}]" if x else "")
    truthname = refsim.reading_name(system, refsim.TRUTH[system])
    tcode = {"A": "jsq+renege", "B": "rejoin_repeat+nonpreempt", "C": "greedy+single", "D": "position+lost"}[system]
    if ens_filter == "no_opus":
        df = df[df.llm != "opus"]
    elif ens_filter == "no_true_reading":
        df = df[df.reading != tcode]
    df = df.reset_index(drop=True)
    pooled, single = [], []
    # classes in a fixed order (by their first member) so that results do not depend on class labels
    for c, g in sorted(df.groupby("cls_full"), key=lambda kv: sorted(kv[1].run)[0]):
        grid = np.concatenate([np.asarray(recs[(r, system)]["runs"]["grid"]) for r in g.run], axis=1)
        rd = g.reading.unique()
        u = Unit(system, grid, list(g.run), rd[0] if len(rd) == 1 else "|".join(rd), list(g.llm))
        # behaves exactly like the true reading's reference implementation
        u.ref_true = truthname in str(g.ref_match_full.fillna("").iloc[0]).split(",")
        pooled.append(u)
    for r in df.itertuples():
        single.append(Unit(system, recs[(r.run, system)]["runs"]["grid"], [r.run], r.reading, [r.llm]))
    return df, pooled, single, tcode, truthname


def truth_source(system, kind):
    if kind == "true":
        tv = A.truth_values(system)
        orc = np.load(os.path.join(REP, "outputs", "truth_alt", f"oracle_grid_truth_{system}.npy"))
        return tv["pool"], tv["cur"][0], tv["whatif"][0], orc, refsim.reading_name(system, refsim.TRUTH[system])
    z = np.load(os.path.join(REP, "outputs", "truth_alt", f"alt_{system}.npz"))
    orc = np.load(os.path.join(REP, "outputs", "truth_alt", f"oracle_grid_alt_{system}.npy"))
    return z["pool"], z["cur"].mean(0)[0], z["whatif"].mean(0)[0], orc, str(z["reading"])


def study(name, R=1000, seed=None):
    system, ens_filter, kind = STUDIES[name]
    _wrap_posterior()
    df, pooled, single, tcode, _ = build(system, ens_filter)
    pool, t_cur, t_wif, orc_grid, truth_label = truth_source(system, kind)
    oracle = Unit(system, orc_grid, ["oracle"], truth_label, ["-"])
    K = len(df)
    sizes = np.array([len(u.members) for u in pooled], float)
    prior_prog = sizes / sizes.sum()
    prior_cls = np.full(len(pooled), 1.0 / len(pooled))
    is_true = (np.array([(u.reading == tcode) or u.ref_true for u in pooled]) if kind == "true"
               else np.zeros(len(pooled), bool))
    rng = np.random.default_rng(seed if seed is not None else 777 + sum(map(ord, name)))
    targets = {"current": t_cur, "whatif": t_wif}
    rows = []
    tcrit = {n: stats.t.ppf(0.975, n - 1) for n in NS if n >= 2}
    for r in range(R):
        th, frac_box, frac_joint = draw_inputs(system, rng, B)
        thw = A.whatif_theta(system, th)
        U = [u.draws(th, thw, rng, noise=True) for u in pooled]           # class-pooled, with metamodel error
        S0 = [u.draws(th[:B_ORIG], thw[:B_ORIG], rng, noise=False) for u in single]   # first-version procedure
        O = oracle.draws(th, thw, rng, noise=True)
        y_all = pool[40 * r: 40 * r + 40]
        for n in NS:
            y = y_all[:n]
            ybar = y.mean(axis=0) if n > 0 else None
            # ---------------- weights
            if n > 0:
                LL = np.array([loglik(mu, v, u.mm.rho, n, ybar) for (mu, _, v), u in zip(U, pooled)])   # C x B
                LLs = np.array([loglik(mu, v, u.mm.rho, n, ybar) for (mu, _, v), u in zip(S0, single)])
                LLo = loglik(O[0], O[2], oracle.mm.rho, n, ybar)
                mx = LL.max()
                Wc = np.exp(LL - mx)                                       # C x B, unnormalised
                ev = np.log(np.maximum(Wc.mean(axis=1), 1e-300)) + mx                         # log evidence per class
                W_prog = Wc * prior_prog[:, None]
                W_cls = Wc * prior_cls[:, None]
                mxs = LLs.max()
                Ws = np.exp(LLs - mxs)
                evs = np.log(np.maximum(Ws.mean(axis=1), 1e-300)) + mxs
                Wo = np.exp(LLo - LLo.max())
                # support check (prior predictive, no KPI data)
                pk = []
                for unit, (mu, _, v) in zip(pooled, U):
                    m = mu.mean(axis=1)
                    V = np.cov(mu) + np.diag(v.mean(axis=1) / n)
                    # The archived diagnostic uses only the diagonal of the
                    # observation-noise term. The likelihood always uses rho.
                    if os.environ.get("SMA_CHECK", "diagonal") == "full":
                        cross = unit.mm.rho * np.sqrt(v[0] * v[1]).mean() / n
                        V[0, 1] += cross
                        V[1, 0] += cross
                    d = ybar - m
                    D = float(d @ np.linalg.solve(V, d))
                    pk.append(stats.chi2.sf(D, 2))
                pmax = max(pk)
                flag = pmax < ALPHA_SUPPORT
            for tname, t in targets.items():
                k = 0 if tname == "current" else 1
                X = np.array([u_[k][0] for u_ in U])                       # C x B predictions of KPI 1
                Xs = np.array([u_[k][0] for u_ in S0])
                Xo = O[k][0]
                meths = {}
                # no-data comparators
                meths["equal-weight ensemble"] = (X, np.broadcast_to(prior_prog[:, None], X.shape))
                # random program without data: expected coverage over a random choice
                cov_rp, wid_rp, se_rp = 0.0, 0.0, 0.0
                for c in range(len(pooled)):
                    q = np.quantile(X[c], [0.025, 0.975])
                    cov_rp += prior_prog[c] * float(q[0] <= t <= q[1])
                    wid_rp += prior_prog[c] * (q[1] - q[0])
                    se_rp += prior_prog[c] * (X[c].mean() - t) ** 2
                rows.append(dict(rep=r, n=n, target=tname, method="random program", covered=cov_rp,
                                 width=wid_rp, sqerr=se_rp))
                meths["oracle"] = (Xo, np.ones_like(Xo))
                if n > 0:
                    meths["SMA"] = (X, W_prog)
                    meths["SMA, prior per class"] = (X, W_cls)
                    meths["SMA, first version"] = (Xs, Ws / len(single))
                    b = int(np.argmax(ev))
                    meths["best fit, pooled"] = (X[b], np.exp(LL[b] - LL[b].max()))
                    bs = int(np.argmax(evs))
                    meths["best fit, first version"] = (Xs[bs], np.exp(LLs[bs] - LLs[bs].max()))
                    meths["oracle + data"] = (Xo, Wo)
                    # random program updated with the data: expected over a random choice
                    cov_rd, wid_rd, se_rd = 0.0, 0.0, 0.0
                    for c in range(len(pooled)):
                        wc = np.exp(LL[c] - LL[c].max())          # this program's own posterior
                        q = wq(X[c], wc)
                        cov_rd += prior_prog[c] * float(q[0] <= t <= q[1])
                        wid_rd += prior_prog[c] * (q[1] - q[0])
                        se_rd += prior_prog[c] * (np.sum(X[c] * wc) / wc.sum() - t) ** 2
                    rows.append(dict(rep=r, n=n, target=tname, method="random program + data",
                                     covered=cov_rd, width=wid_rd, sqerr=se_rd))
                    if tname == "current" and n >= 2:
                        s = y[:, 0].std(ddof=1)
                        h = tcrit[n] * s / np.sqrt(n)
                        rows.append(dict(rep=r, n=n, target=tname, method="Student t", covered=float(ybar[0] - h <= t <= ybar[0] + h),
                                         width=2 * h, sqerr=(ybar[0] - t) ** 2))
                for mname, (x, w) in meths.items():
                    q = wq(x, w)
                    mval = float(np.sum(x * w) / np.sum(w))
                    rec = dict(rep=r, n=n, target=tname, method=mname, covered=float(q[0] <= t <= q[1]),
                               width=q[1] - q[0], sqerr=(mval - t) ** 2)
                    if mname == "SMA":
                        rec.update(ess=ess(w), flag=float(flag), pmax=pmax,
                                   w_true=float((W_prog[is_true].sum() / W_prog.sum())) if is_true.any() else 0.0,
                                   frac_box=frac_box, frac_joint=frac_joint)
                    if mname == "SMA, first version":
                        rec.update(ess=ess(w))
                    rows.append(rec)
            if n == 0:
                rows.append(dict(rep=r, n=0, target="prior", method="SMA", w_true=float(prior_prog[is_true].sum()),
                                 frac_box=frac_box, frac_joint=frac_joint))
    out = pd.DataFrame(rows)
    out["study"] = name
    out["system"] = system
    out["K"] = K
    out["n_classes"] = len(pooled)
    os.makedirs(OUT, exist_ok=True)
    out.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
    return out


if __name__ == "__main__":
    R = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    study(sys.argv[1], R=R)
    print("done", sys.argv[1])
