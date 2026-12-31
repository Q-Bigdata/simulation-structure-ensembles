"""Revision: data for the missing-support stress tests and the high-precision
oracle.

1. Alternative "real" systems whose reading no generated program implements
   (one per system).  For each: a pool of 40,000 observations at the true
   input parameters and precise current and what-if values (20,000
   observations each).
2. High-precision design-grid runs (1,000 replications per design point) of
   the true reading and of each alternative reading, used to fit near-exact
   "oracle" metamodels.

Usage: python -I code/truth_alt.py SYSTEM
"""
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import harness  # noqa: E402
import refsim   # noqa: E402

OUT = os.path.join(os.path.dirname(CODE), "outputs", "truth_alt")

ALT = {
    "A": dict(line="pooled", patience="renege"),
    "B": dict(prio="preempt", followup="rejoin_repeat"),
    "C": dict(batch="full", inspect="single"),
    "D": dict(review="position", shortage="backorder"),
}


def _run(f, system, p, seeds):
    k1, k2 = refsim.KPIS[system]
    out = np.empty((len(seeds), 2))
    for i, s in enumerate(seeds):
        o = f(dict(p), int(s))
        out[i] = (o[k1], o[k2])
    return out


def main(system):
    os.makedirs(OUT, exist_ok=True)
    alt = refsim.make_reference(system, ALT[system])
    pool = _run(alt, system, harness.nominal_params(system), np.arange(600_000_000, 600_040_000))
    cur = _run(alt, system, harness.nominal_params(system), np.arange(700_000_000, 700_020_000))
    wif = _run(alt, system, harness.whatif_params(system), np.arange(800_000_000, 800_020_000))
    np.savez(os.path.join(OUT, f"alt_{system}.npz"), pool=pool, cur=cur, whatif=wif,
             reading=refsim.reading_name(system, ALT[system]))
    pts = harness.design_points(system)
    for tag, rd in (("truth", refsim.TRUTH[system]), ("alt", ALT[system])):
        f = refsim.make_reference(system, rd)
        Y = harness.run_points(f, system, pts, 1000, 900_000_000 + (0 if tag == "truth" else 50_000_000))
        np.save(os.path.join(OUT, f"oracle_grid_{tag}_{system}.npy"), Y)
    print(system, "alt", refsim.reading_name(system, ALT[system]), "cur", cur.mean(0), "whatif", wif.mean(0))


if __name__ == "__main__":
    main(sys.argv[1])
