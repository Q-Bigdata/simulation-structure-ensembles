"""Estimators added or corrected in the revision.

All functions take per-program estimates from a stratified ensemble: programs
are drawn K_l at a time from each generator l (fixed quotas), and the target
population is the fixed mixture sum_l q_l G_l.

Notation (per program k in stratum l):
  g_k  estimated posterior-mean output  E_pi[mu_k(theta)]
  v_k  sampling variance of g_k (metamodel noise)
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Structural variance under fixed generator quotas
# ---------------------------------------------------------------------------
def _strata(strata):
    strata = np.asarray(strata)
    labs = list(dict.fromkeys(strata.tolist()))
    return strata, labs


def stratified_vs(g, v, strata, q=None, w=None):
    """Unbiased estimator of V_S = Var_G(g) for G = sum_l q_l G_l.

    W_hat = sum_l q_l (s_l^2 - vbar_l)
    B_hat = sum_l q_l (gbar_l - gbar_q)^2 - sum_l q_l (1 - q_l) s_l^2 / K_l
    with gbar_q = sum_l q_l gbar_l.  Optional per-program weights w (used by
    the Rao-Wu bootstrap) replace the plain stratum means and variances.
    Returns dict(W, B, VS, gbar, K).
    """
    g, v = np.asarray(g, float), np.asarray(v, float)
    strata, labs = _strata(strata)
    L = len(labs)
    q = np.array([(strata == lab).mean() for lab in labs]) if q is None else np.asarray(q, float)
    w = np.ones_like(g) if w is None else np.asarray(w, float)
    gb, s2, vb, K = [], [], [], []
    for lab in labs:
        ix = strata == lab
        ww, gg, vv = w[ix], g[ix], v[ix]
        n = ix.sum()
        sw = ww.sum()
        m = (ww * gg).sum() / sw
        s2_ = (ww * (gg - m) ** 2).sum() / (sw - sw / n) if n > 1 else 0.0
        gb.append(m)
        s2.append(s2_)
        vb.append((ww * vv).sum() / sw)
        K.append(n)
    gb, s2, vb, K = map(np.asarray, (gb, s2, vb, K))
    gq = float((q * gb).sum())
    W = float((q * (s2 - vb)).sum())
    B = float((q * (gb - gq) ** 2).sum() - (q * (1 - q) * s2 / K).sum())
    return dict(W=W, B=B, VS=W + B, gbar=gq, K=K, s2=s2, vbar=vb, gbar_l=gb)


def pooled_vs(g, v):
    """Estimator used in the first version: S^2 - mean(v).  Under fixed equal
    quotas E = W + K H / (K - 1) (H = between-generator variance)."""
    g, v = np.asarray(g, float), np.asarray(v, float)
    return float(g.var(ddof=1) - v.mean())


def balanced_vs(g, v, strata):
    """Equivalent closed form for equal quotas q_l = 1/L, K_l = K/L:
    W_hat + (K - 1)(V_pooled - W_hat)/K."""
    r = stratified_vs(g, v, strata)
    K = len(g)
    return r["W"] + (K - 1) * (pooled_vs(g, v) - r["W"]) / K


def raowu_weights(strata, rng):
    """Rao-Wu (1988) rescaled bootstrap weights with m_l = K_l - 1 draws per
    stratum: w_k = K_l / (K_l - 1) * r_k, r_k = times unit k is drawn.  These
    make the bootstrap variance of a stratum mean equal s_l^2 / K_l."""
    strata, labs = _strata(strata)
    w = np.zeros(len(strata))
    for lab in labs:
        ix = np.where(strata == lab)[0]
        n = len(ix)
        if n < 2:
            w[ix] = 1.0
            continue
        r = np.bincount(rng.integers(0, n, size=n - 1), minlength=n)
        w[ix] = n / (n - 1) * r
    return w


# ---------------------------------------------------------------------------
# Total structural variance and the structure-by-input interaction
# ---------------------------------------------------------------------------
def total_structural(mu, noise, strata, q=None):
    """mu, noise: arrays (programs, draws) of mu_k(theta_b) and the sampling
    variance of each mu_k(theta_b).  Returns
       V_Stot = E_pi[ Var_G mu_M(theta) ]   (stratified, noise-corrected)
    averaged over the posterior draws."""
    mu, noise = np.asarray(mu), np.asarray(noise)
    vals = []
    for b in range(mu.shape[1]):
        vals.append(stratified_vs(mu[:, b], noise[:, b], strata, q)["VS"])
    return float(np.mean(vals))


def program_draws(mm, theta, j=0):
    """mu_k(theta_b) and its metamodel sampling variance for one program."""
    F = mm.feat(theta)
    mu = F @ mm.beta[j]
    nv = np.einsum("ij,jk,ik->i", F, mm.cov[j], F)
    return mu, nv


# ---------------------------------------------------------------------------
# Budget rule with a kurtosis term
# ---------------------------------------------------------------------------
def var_vs_hat(a, b, K, R, kappa):
    """Variance of S^2 - b/R for K programs with R replications each, when g
    has variance a and excess kurtosis kappa and replication noise has
    variance b per replication (normal noise):
        2 (a + b/R)^2 / (K - 1) + kappa a^2 / K."""
    return 2 * (a + b / R) ** 2 / (K - 1) + kappa * a ** 2 / K


def r_star(a, b, c_g, c_s, kappa=0.0):
    """Replications per program minimising Var(V_S hat) for a fixed budget
    K (c_g + R c_s), with K - 1 ~ K.  Positive root of
        c_s (2 + kappa) a^2 R^3 - (2 b^2 c_s + 4 a b c_g) R - 4 b^2 c_g = 0.
    kappa = 0 gives R* = (b / 2a)(1 + sqrt(1 + 8 a c_g / (b c_s)))."""
    coef = [c_s * (2 + kappa) * a ** 2, 0.0, -(2 * b ** 2 * c_s + 4 * a * b * c_g), -4 * b ** 2 * c_g]
    roots = np.roots(coef)
    roots = roots[np.isreal(roots)].real
    roots = roots[roots > 0]
    return float(roots.max()) if len(roots) else float("nan")


def r_star_gaussian(a, b, c_g, c_s):
    return (b / (2 * a)) * (1 + np.sqrt(1 + 8 * a * c_g / (b * c_s)))


def excess_kurtosis_corrected(g, v):
    """Moment estimate of the excess kurtosis of the true g's from noisy g-hat
    (normal noise of known variance v_k): mu4_true = m4 - 6 vbar m2_true - 3 vbar^2."""
    g, v = np.asarray(g, float), np.asarray(v, float)
    d = g - g.mean()
    m2 = (d ** 2).mean() - v.mean()
    m4 = (d ** 4).mean() - 6 * v.mean() * m2 - 3 * (v ** 2).mean()
    if m2 <= 0:
        return float("nan")
    return float(m4 / m2 ** 2 - 3)


# ---------------------------------------------------------------------------
# Interval helpers
# ---------------------------------------------------------------------------
def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)
