"""Revision: compare the isolated (one system per call) experiment with the
bundled (four systems per call) original experiment.

Outputs  outputs/isolated_vs_bundled.csv     reading counts and Fisher tests
         outputs/decomposition_isolated.csv  decomposition for iC0 and iD0
"""
import collections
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

aud = pd.read_csv(os.path.join(REP, "outputs", "audit", "code_audit_primary.csv"))
aud["reading"] = aud.code_reading + aud.extra.fillna("").map(lambda x: f" [{x}]" if x else "")
TRUE = {"C": "greedy+single", "D": "position+lost"}

rows = []
for s, iso_arm in (("C", "iC0"), ("D", "iD0")):
    b = aud[(aud.exp == "orig") & (aud.system == s) & (aud.arm == "base")]
    i = aud[(aud.exp == "iso") & (aud.system == s) & (aud.arm == iso_arm)]
    for llm in ("haiku", "opus", "sonnet", "all"):
        bb = b if llm == "all" else b[b.llm == llm]
        ii = i if llm == "all" else i[i.llm == llm]
        kb, ki = int((bb.reading == TRUE[s]).sum()), int((ii.reading == TRUE[s]).sum())
        p = stats.fisher_exact([[kb, len(bb) - kb], [ki, len(ii) - ki]])[1]
        rows.append(dict(system=s, llm=llm, bundled_true=kb, bundled_n=len(bb), isolated_true=ki, isolated_n=len(ii),
                         fisher_p=p, bundled=dict(sorted(collections.Counter(bb.reading).items())), isolated=dict(sorted(collections.Counter(ii.reading).items()))))
cmp_ = pd.DataFrame(rows)
cmp_.to_csv(os.path.join(REP, "outputs", "isolated_vs_bundled.csv"), index=False)
print(cmp_.drop(columns=["bundled", "isolated"]).to_string())
print(cmp_[["system", "llm", "bundled", "isolated"]].to_string())

# decomposition for the isolated original descriptions (same input posterior
# seed as the main decomposition)
iso = pd.read_csv(os.path.join(REP, "specs", "run_plan_isolated.csv"))
drows = []
rng = np.random.default_rng(20261224)
th_by = {}
for s in "ABCD":                       # keep the rng sequence of the main run
    th, _ = A.draw_input_posterior(s, rng, 4000)
    th_by[s] = th
for s, arm in (("C", "iC0"), ("D", "iD0")):
    sel = iso[(iso.system == s) & (iso.arm == arm)]
    mms = [A.Metamodel(s, json.load(open(os.path.join(REP, "outputs", "runs_isolated", f"{r}_{s}.json")))["runs"]["grid"])
           for r in sel.run]
    for tname, T in (("current", th_by[s]), ("whatif", A.whatif_theta(s, th_by[s]))):
        g, h, ss, v = A.decomposition_for_population(mms, T, 0)
        st = RV.stratified_vs(g, v, sel.llm.values)
        labs = list(dict.fromkeys(sel.llm))
        VI = np.mean([h[sel.llm.values == l].mean() for l in labs])
        rb = np.random.default_rng(7)
        bs = []
        for _ in range(2000):
            w = RV.raowu_weights(sel.llm.values, rb)
            sb = RV.stratified_vs(g, v, sel.llm.values, w=w)["VS"]
            VIb = np.mean([(w[sel.llm.values == l] * h[sel.llm.values == l]).sum() / w[sel.llm.values == l].sum() for l in labs])
            bs.append(sb / (sb + VIb))
        drows.append(dict(system=s, arm=arm, target=tname, K=len(sel), sd_I=np.sqrt(VI), sd_S=np.sqrt(max(st["VS"], 0)),
                          share_S=st["VS"] / (st["VS"] + VI), share_lo=np.quantile(bs, 0.025), share_hi=np.quantile(bs, 0.975),
                          between_share=st["B"] / st["VS"]))
dec = pd.DataFrame(drows)
dec.to_csv(os.path.join(REP, "outputs", "decomposition_isolated.csv"), index=False)
print(dec.round(4).to_string())
