"""Revision: merge the blinded code audit into reading labels.

Every generated program (312 bundled, 168 one-system) was copied under a
random name (audit/progs, key in audit/key.csv) and coded from its source
by a primary coder; a second coder recoded 114 of 480 programs in a stratified sample.  The
codebook is audit/CODEBOOK.md; each coded field carries the line numbers that
support it.  This script turns the coders' records (audit/out/*.jsonl) into

  outputs/audit/code_audit_primary.csv    one row per program, primary coder
  outputs/audit/code_audit_second.csv     second coder's rows
  outputs/audit/coder_agreement.csv       agreement and Cohen's kappa per field
  outputs/audit/confusion_code_vs_classifiers.csv
                                          audited reading vs the first version's
                                          statistical classifiers
"""
import glob
import json
import os

import numpy as np
import pandas as pd

CODE = os.path.dirname(os.path.abspath(__file__))
REP = os.path.dirname(CODE)
AUD = os.path.join(REP, "audit")
OUT = os.path.join(REP, "outputs", "audit")
os.makedirs(OUT, exist_ok=True)

TRUE = {"A": "jsq+renege", "B": "rejoin_repeat+nonpreempt", "C": "greedy+single", "D": "position+lost"}
FIELDS = {"A": ["A_line", "A_tie", "A_jockey", "A_patience"],
          "B": ["B_prio", "B_fu_count", "B_fu_route", "B_fu_position"],
          "C": ["C_batch", "C_inspect", "C_oven_blocked", "C_rework"],
          "D": ["D_review", "D_qty", "D_shortage", "D_lead"]}
REVIEW = {"position": "position", "onhand": "onhand", "onhand_one_outstanding": "onhand1"}


def reading(r):
    s = r["system"]
    if s == "A":
        return f"{r['A_line']}+{r['A_patience']}", ("jockey" if r["A_jockey"] != "none" else "")
    if s == "B":
        return f"{r['B_fu_route']}_{r['B_fu_count']}+{r['B_prio']}", ""
    if s == "C":
        return f"{r['C_batch']}+{r['C_inspect']}", ""
    return f"{REVIEW[r['D_review']]}+{r['D_shortage']}", ("lead4" if float(r["D_lead"]) == 4 else "")


def load(prefix):
    rows = []
    for f in sorted(glob.glob(os.path.join(AUD, "out", f"{prefix}_*.jsonl"))):
        for line in open(f, encoding="utf8"):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    df["blind"] = df.path.map(os.path.basename)
    return df


key = pd.read_csv(os.path.join(AUD, "key.csv"))[["blind", "system", "run", "arm", "llm", "exp"]]


def finish(df):
    df = df.drop(columns=["path", "system"]).merge(key, on="blind", how="left", validate="one_to_one")
    lab = df.apply(reading, axis=1, result_type="expand")
    df["code_reading"], df["extra"] = lab[0], lab[1].replace("", np.nan)
    df["defect"] = df.notes.fillna("").str.startswith("Bug")
    df["code_true"] = (df.code_reading == df.system.map(TRUE)) & df.extra.isna() & ~df.defect
    first = ["blind", "system", "exp", "run", "arm", "llm", "code_reading", "extra", "defect", "code_true"]
    return df[first + sorted(c for c in df.columns if c not in first and c != "notes") + ["notes"]]


prim = finish(load("P"))
sec = finish(load("S"))
assert len(prim) == len(key) == prim.blind.nunique(), "every program coded exactly once"
prim.to_csv(os.path.join(OUT, "code_audit_primary.csv"), index=False)
sec.to_csv(os.path.join(OUT, "code_audit_second.csv"), index=False)


def kappa(a, b):
    cats = sorted(set(a) | set(b))
    if len(cats) < 2:
        return np.nan
    po = np.mean(a == b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in cats)
    return np.nan if pe == 1 else (po - pe) / (1 - pe)


rows = []
m = sec.merge(prim, on="blind", suffixes=("_s", "_p"))
for S, fs in FIELDS.items():
    x = m[m.system_p == S]
    for f in fs:
        a, b = x[f + "_p"].astype(str).values, x[f + "_s"].astype(str).values
        dis = [bl for bl, u, v in zip(x.blind, a, b) if u != v]
        rows.append(dict(system=S, field=f, n=len(x), agree=float(np.mean(a == b)) if len(x) else np.nan,
                         kappa=kappa(a, b), n_disagree=len(dis), disagreements=";".join(dis) or np.nan))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "coder_agreement.csv"), index=False)

# audited reading vs the first version's classifiers
prim["reading"] = prim.code_reading + prim.extra.fillna("").map(lambda e: f" [{e}]" if e else "")
nom = pd.read_csv(os.path.join(REP, "outputs", "nominal_all_arms.csv"))[["run", "system", "label"]]
grid = pd.read_csv(os.path.join(REP, "outputs", "base_models_census.csv"))[["run", "system", "label"]]
conf = []
for name, lab, sub in (("nominal_diag_chi2", nom, "all 78"), ("grid_diag_chi2", grid, "base 30")):
    j = prim[prim.exp == "orig"].merge(lab, on=["run", "system"])
    for (S, c, k), n in j.groupby(["system", "reading", "label"]).size().items():
        conf.append(dict(system=S, classifier=name, programs=sub, code=c, classifier_label=k, n=int(n)))
conf = pd.DataFrame(conf).sort_values(["system", "classifier"], ascending=[True, False])
conf.to_csv(os.path.join(OUT, "confusion_code_vs_classifiers.csv"), index=False)

print("programs coded:", len(prim), "| second-coded:", len(sec), "| defects:", prim[prim.defect][["run", "system", "arm"]].values.tolist())
print("min agreement over fields:", pd.DataFrame(rows).agree.min())
print(prim[prim.exp == "orig"].groupby(["system", "arm", "reading"]).size().to_string())
wrong = conf[conf.code.str.split(" ").str[0] != conf.classifier_label]
print("classifier disagreements:\n", wrong.to_string())
