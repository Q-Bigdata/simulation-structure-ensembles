"""Contract tests and simulation runs for generated (and reference) models.

Each generated module is executed in its own subprocess (see run_model.py),
so a hanging or crashing program cannot affect the others.
"""
from __future__ import annotations

import ast
import importlib.util
import itertools
import math
import sys
import time

import numpy as np

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import refsim  # noqa: E402

ALLOWED_TOP = set(sys.stdlib_module_names) | {"numpy"}

# Experimental design over input parameters (multiples of the true values).
# The arrival/demand range extends to 1.4 so that the what-if target
# (a 15% demand increase) is inside the design.
DESIGN = {
    "A": dict(keys=("arrival_rate", "mean_service"), lo=(0.8, 0.85), hi=(1.4, 1.15), n=(9, 5), reps=40, fixed={}),
    "B": dict(keys=("arrival_rate", "mean_service"), lo=(0.8, 0.85), hi=(1.4, 1.15), n=(9, 5), reps=40, fixed={}),
    "C": dict(keys=("arrival_rate",), lo=(0.8,), hi=(1.4,), n=(13,), reps=100, fixed={"cycle_time": 40.0}),
    "D": dict(keys=("mean_demand",), lo=(0.8,), hi=(1.4,), n=(13,), reps=100, fixed={}),
}
WHATIF_FACTOR = 1.15          # applied to the first design key (arrival/demand rate)
NOMINAL_REPS = 400
ISO_REPS = 1000
SEED_GRID = 10_000_000
SEED_NOMINAL = 90_000_000
SEED_WHATIF = 95_000_000


def design_points(system):
    d = DESIGN[system]
    th = refsim.THETA_TRUE[system]
    axes = [np.linspace(lo, hi, n) for lo, hi, n in zip(d["lo"], d["hi"], d["n"])]
    pts = []
    for combo in itertools.product(*axes):
        p = dict(d["fixed"])
        for k, f in zip(d["keys"], combo):
            p[k] = th[k] * float(f)
        pts.append(p)
    return pts


def nominal_params(system):
    return dict(refsim.THETA_TRUE[system])


def whatif_params(system):
    p = dict(refsim.THETA_TRUE[system])
    k = DESIGN[system]["keys"][0]
    p[k] *= WHATIF_FACTOR
    return p


# ---------------------------------------------------------------------------
# Static check and loading
# ---------------------------------------------------------------------------
def static_check(path):
    src = open(path, encoding="utf-8-sig").read()
    tree = ast.parse(src)
    bad = set()
    model_id = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                top = a.name.split(".")[0]
                if top not in ALLOWED_TOP:
                    bad.add(top)
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if node.level == 0 and top not in ALLOWED_TOP:
                bad.add(top)
            if node.level > 0:
                bad.add("<relative>")
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "MODEL_ID" and isinstance(node.value, ast.Constant):
                    model_id = node.value.value
    has_sim = any(isinstance(n, ast.FunctionDef) and n.name == "simulate" for n in tree.body)
    doc = ast.get_docstring(tree) or ""
    return dict(bad_imports=sorted(bad), model_id=model_id, has_simulate=has_sim,
                n_lines=src.count("\n") + 1, docstring=doc)


def load_module(path, name="genmodel"):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Contract tests
# ---------------------------------------------------------------------------
def _valid(system, out):
    k1, k2 = refsim.KPIS[system]
    if not isinstance(out, dict) or k1 not in out or k2 not in out:
        return False, "missing keys"
    try:
        a, b = float(out[k1]), float(out[k2])
    except Exception:
        return False, "non-numeric"
    if not (math.isfinite(a) and math.isfinite(b)):
        return False, "non-finite"
    if system == "A" and not (a >= 0 and 0 <= b <= 1):
        return False, "range"
    if system == "B" and not (a >= 0 and b >= 0):
        return False, "range"
    if system == "C" and not (a >= 0 and 0 <= b <= 4 + 1e-9):
        return False, "range"
    if system == "D" and not (0 <= a <= 1 + 1e-9 and b >= 0):
        return False, "range"
    return True, ""


def contract_tests(sim, system):
    p = nominal_params(system)
    outs = []
    for s in range(1, 6):
        o = sim(dict(p), s)
        ok, why = _valid(system, o)
        if not ok:
            return False, f"T2/T3 seed {s}: {why}"
        outs.append(tuple(float(o[k]) for k in refsim.KPIS[system]))
    again = sim(dict(p), 3)
    if tuple(float(again[k]) for k in refsim.KPIS[system]) != outs[2]:
        return False, "T4 not reproducible"
    if len(set(outs)) == 1:
        return False, "T5 output does not depend on seed"
    return True, ""


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------
def run_points(sim, system, points, reps, seed_base):
    k1, k2 = refsim.KPIS[system]
    Y = np.empty((len(points), reps, 2))
    for i, p in enumerate(points):
        for r in range(reps):
            o = sim(dict(p), seed_base + 1000 * i + r)
            Y[i, r, 0] = float(o[k1])
            Y[i, r, 1] = float(o[k2])
    return Y


def run_all(sim, system, mode, seed_offset=0):
    """seed_offset = 0 gives common seeds across models (used for exact
    behavioural fingerprints); a model-specific offset gives independent
    streams (used for estimation)."""
    t0 = time.time()
    res = {"seed_offset": seed_offset}
    # mode "iso" (isolated regeneration experiment, added in revision):
    # base runs plus 1,000 rather than 400 replications at the nominal and
    # what-if points
    nrep = ISO_REPS if mode == "iso" else NOMINAL_REPS
    nom = run_points(sim, system, [nominal_params(system)], nrep, SEED_NOMINAL + seed_offset)
    res["nominal"] = nom[0].tolist()
    if mode in ("base", "iso"):
        pts = design_points(system)
        Y = run_points(sim, system, pts, DESIGN[system]["reps"], SEED_GRID + seed_offset)
        res["grid"] = Y.tolist()
        wi = run_points(sim, system, [whatif_params(system)], nrep, SEED_WHATIF + seed_offset)
        res["whatif"] = wi[0].tolist()
    res["seconds"] = time.time() - t0
    res["n_runs"] = nrep + (len(design_points(system)) * DESIGN[system]["reps"] + nrep
                            if mode in ("base", "iso") else 0)
    return res
