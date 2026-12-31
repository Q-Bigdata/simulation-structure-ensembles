"""Ground truth for each system: a pool of observed replications from the true
system at the true parameters, and precise true values of the expected
KPIs at current conditions and under the what-if (+15% demand)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness  # noqa: E402
import refsim   # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "truth")


def _run(f, system, p, seeds):
    k1, k2 = refsim.KPIS[system]
    out = np.empty((len(seeds), 2))
    for i, s in enumerate(seeds):
        o = f(dict(p), int(s))
        out[i] = (o[k1], o[k2])
    return out


def truth_job(system):
    os.makedirs(OUT, exist_ok=True)
    f = refsim.truth_simulator(system)
    pool = _run(f, system, harness.nominal_params(system), np.arange(200_000_000, 200_040_000))
    cur = _run(f, system, harness.nominal_params(system), np.arange(300_000_000, 300_100_000))
    wif = _run(f, system, harness.whatif_params(system), np.arange(400_000_000, 400_100_000))
    np.savez(os.path.join(OUT, f"truth_{system}.npz"), pool=pool, cur=cur, whatif=wif)
    n = len(cur)
    return (system, cur.mean(0), cur.std(0, ddof=1) / np.sqrt(n),
            wif.mean(0), wif.std(0, ddof=1) / np.sqrt(n))
