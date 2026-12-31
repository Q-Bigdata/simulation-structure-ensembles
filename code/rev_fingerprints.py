"""Revision: behaviour classes from common-seed runs, and the noise check.

Two programs are put in the same behaviour class when every output they
returned on common seeds agrees to a relative tolerance of 1e-9 (single
linkage; in our data no pair of programs differs by between 1e-9 and 1e-6, so
the classes do not depend on the tolerance in that range).  The probe is
finite: a class is a set of programs that agree at the probed seeds and
parameter values, not a proof that their mean functions are equal.

  full classes     nominal + design grid + what-if point (programs from the
                   original descriptions and the one-system experiment)
  nominal classes  nominal point only (all 312 bundled programs)

Outputs  outputs/fingerprint_classes.csv
         outputs/fingerprint_gaps.csv   largest within-class and smallest
                                        between-class relative differences
The check of the noise correction within classes is in rev_decomposition.py.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

CODE = os.path.dirname(os.path.abspath(__file__))
REP = os.path.dirname(CODE)
OUT = os.path.join(REP, "outputs")
TOL = 1e-9
NREF = 400          # common-seed replications shared by every run at the nominal and what-if points


def load(folder, kind):
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, folder, "*.json"))):
        d = json.load(open(f))
        tag, system = os.path.basename(f)[:-5].rsplit("_", 1)
        r = d["runs"]
        nom = np.asarray(r["nominal"], float)[:NREF].ravel()
        full = None
        if "grid" in r and "whatif" in r:
            full = np.concatenate([nom, np.asarray(r["grid"], float).ravel(), np.asarray(r["whatif"], float)[:NREF].ravel()])
        rows.append(dict(tag=tag, system=system, kind=kind, nom=nom, full=full))
    return rows


def same(x, y):
    if x is None or y is None or x.shape != y.shape:
        return False
    return bool(np.all(np.abs(x - y) <= TOL * np.maximum(np.maximum(np.abs(x), np.abs(y)), 1e-12)))


def classes(vectors):
    """Single-linkage classes; returns a label per vector."""
    n = len(vectors)
    lab = list(range(n))

    def find(i):
        while lab[i] != i:
            lab[i] = lab[lab[i]]
            i = lab[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if find(i) != find(j) and same(vectors[i], vectors[j]):
                lab[find(j)] = find(i)
    roots = [find(i) for i in range(n)]
    ids = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return [ids[r] for r in roots]


def max_gap(vectors):
    """Largest relative difference within classes and smallest between them."""
    within, between = 0.0, np.inf
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            x, y = vectors[i], vectors[j]
            d = float(np.max(np.abs(x - y) / np.maximum(np.maximum(np.abs(x), np.abs(y)), 1e-12)))
            if d <= TOL:
                within = max(within, d)
            else:
                between = min(between, d)
    return within, between


plan = pd.read_csv(os.path.join(REP, "specs", "run_plan.csv"))
iso = pd.read_csv(os.path.join(REP, "specs", "run_plan_isolated.csv"))
progs = load("runs_common", "orig") + load("runs_isolated_common", "iso")
refs = [p for p in progs if p["tag"].startswith("ref_")]
progs = [p for p in progs if not p["tag"].startswith("ref_")]
meta = pd.concat([plan.assign(exp="orig")[["run", "arm", "llm", "exp"]],
                  iso.assign(exp="iso")[["run", "arm", "llm", "exp"]]]).set_index("run")

rows, gaps = [], []
for S in "ABCD":
    R = [r for r in refs if r["system"] == S]
    P = [p for p in progs if p["system"] == S]
    groups = {"orig_full": [p for p in P if p["tag"].startswith("r") and p["full"] is not None and meta.loc[p["tag"], "arm"] == "base"],
              "orig_nom": [p for p in P if p["tag"].startswith("r")],
              "iso_full": [p for p in P if p["tag"].startswith("s")]}
    lab = {}
    for g, members in groups.items():
        key = "full" if g.endswith("full") else "nom"
        if not members:
            continue
        cl = classes([m[key] for m in members])
        w, b = max_gap([m[key] for m in members])
        gaps.append(dict(system=S, group=g, programs=len(members), classes=len(set(cl)), max_within=w, min_between=b))
        for m, c in zip(members, cl):
            ref = [r["tag"][4:] for r in R if same(m[key], r[key])]
            lab.setdefault(m["tag"], {})[g] = (c, ",".join(ref) or np.nan)
    for p in P:
        t = p["tag"]
        info = lab[t]
        full = info.get("orig_full") or info.get("iso_full")
        nom = info.get("orig_nom", (np.nan, np.nan))
        rows.append(dict(exp=meta.loc[t, "exp"], run=t, arm=meta.loc[t, "arm"], llm=meta.loc[t, "llm"], system=S,
                         cls_full=full[0] if full else np.nan, ref_match_full=full[1] if full else np.nan,
                         cls_nom=nom[0], ref_match_nom=nom[1]))
fc = pd.DataFrame(rows)
fc.to_csv(os.path.join(OUT, "fingerprint_classes.csv"), index=False)
gp = pd.DataFrame(gaps)
gp.to_csv(os.path.join(OUT, "fingerprint_gaps.csv"), index=False)
print(gp.to_string())
base = fc[(fc.exp == "orig") & (fc.arm == "base")]
print("base programs equal to a reference (full):", int(base.ref_match_full.notna().sum()),
      "| all 312 equal to a reference (nominal):", int(fc[fc.exp == "orig"].ref_match_nom.notna().sum()),
      "| one-system programs equal to a reference:", fc[fc.exp == "iso"].groupby("system").ref_match_full.apply(lambda s: int(s.notna().sum())).to_dict())

