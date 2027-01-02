"""Write the 18 LaTeX table fragments from the archived result files in outputs/.
Run after the analysis scripts (see reproduce.py).

Output folder: outputs/tables (or $TABLES_DIR).
"""
import ast
import os
import sys

import numpy as np
import pandas as pd

CODE = os.path.dirname(os.path.abspath(__file__))
REP = os.path.dirname(CODE)
sys.path.insert(0, CODE)
OUT = os.path.join(REP, "outputs")
TAB = os.environ.get("TABLES_DIR", os.path.join(OUT, "tables"))
os.makedirs(TAB, exist_ok=True)

SYS = {"A": "Bank", "B": "Clinic", "C": "Oven", "D": "Inventory"}
LLMS = [("haiku", "Haiku 5.5"), ("opus", "Opus 5.5"), ("sonnet", "Sonnet 5.6")]
TRUE = {"A": "jsq+renege", "B": "rejoin_repeat+nonpreempt", "C": "greedy+single", "D": "position+lost"}
NICE = {"jsq+renege": "shortest line, leave after 10 min$^{\\rm t}$",
        "jsq+renege [jockey]": "as above, but customers switch lines",
        "rejoin_repeat+nonpreempt": "follow-ups can repeat$^{\\rm t}$",
        "rejoin_once+nonpreempt": "at most one follow-up",
        "greedy+single": "one inspector$^{\\rm t}$", "greedy+parallel": "unlimited inspection capacity",
        "position+lost": "reorder on inventory position$^{\\rm t}$", "onhand+lost": "reorder on shelf stock",
        "onhand1+lost": "shelf stock, one order at a time$^{\\rm e}$",
        "position+lost [lead4]": "inventory position, order arrives on day 4",
        "onhand+lost [lead4]": "shelf stock, order arrives on day 4"}
ARM = {"base": "original", "c1": {"A": "clarify line choice", "B": "clarify priority", "C": "clarify batch rule",
                                  "D": "clarify reorder rule"},
       "c2": {"A": "clarify patience", "B": "clarify follow-up", "C": "clarify inspection", "D": "clarify shortage"},
       "cboth": "clarify both", "placebo": "arrival or demand reworded",
       "iC0": "original", "iC1a": "batch rule, first wording", "iC1b": "batch rule, minimal wording",
       "iC2": "clarify inspection", "iCP": "paraphrase control", "iD0": "original", "iDL": "clarify lead time"}


def arm_name(a, s):
    v = ARM[a]
    return v[s] if isinstance(v, dict) else v


def f(x, d=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{x:.{d}f}".replace("-", "$-$") if x < 0 else f"{x:.{d}f}"


def sig(x, n=2):
    """n significant figures, at least as many decimals as needed."""
    if x == 0 or np.isnan(x):
        return "0"
    d = max(0, n - 1 - int(np.floor(np.log10(abs(x)))))
    return f(x, d)


def ci(lo, hi, d=2):
    return f"[{f(lo, d)}, {f(hi, d)}]"


def write(name, body):
    open(os.path.join(TAB, name), "w", encoding="utf-8").write(body)
    print("wrote", name)


aud = pd.read_csv(os.path.join(OUT, "audit", "code_audit_primary.csv"))
aud["reading"] = aud.code_reading + aud.extra.fillna("").map(lambda e: f" [{e}]" if e else "")
glog = pd.read_csv(os.path.join(OUT, "generation_log.csv"))
gsum = pd.read_csv(os.path.join(OUT, "generation_summary.csv")).set_index("llm")
iso_plan = pd.read_csv(os.path.join(REP, "specs", "run_plan_isolated.csv"))
giso = pd.read_csv(os.path.join(REP, "specs", "generation_log_isolated.csv")).merge(iso_plan, on="run")

# ------------------------------------------------------------- Table 2: generation and audited readings
L = ["\\begin{tabular}{@{}llrrrr@{}}", "\\toprule",
     " & & Haiku 5.5 & Opus 5.5 & Sonnet 5.6 & All\\\\", "\\midrule",
     "\\multicolumn{6}{@{}l}{\\emph{Generation}}\\\\"]
calls = glog.groupby("llm").size()
L.append(" & Calls, four systems per call & " + " & ".join(str(calls[l]) for l, _ in LLMS) + f" & {calls.sum()}\\\\")
sec = glog.groupby("llm").seconds.mean()
L.append(" & \\quad mean seconds per call & " + " & ".join(f"{sec[l]:.0f}" for l, _ in LLMS) + f" & {glog.seconds.mean():.0f}\\\\")
L.append(" & \\quad mean lines per program & " + " & ".join(f"{gsum.loc[l, 'lines_mean']:.0f}" for l, _ in LLMS) + " & --\\\\")
ci_ = giso.groupby("llm").size()
L.append(" & Calls, one system per call & " + " & ".join(str(ci_[l]) for l, _ in LLMS) + f" & {ci_.sum()}\\\\")
si = giso.groupby("llm").duration_ms.mean() / 1000
L.append(" & \\quad mean seconds per call & " + " & ".join(f"{si[l]:.0f}" for l, _ in LLMS) + f" & {giso.duration_ms.mean() / 1000:.0f}\\\\")
L.append("\\addlinespace")
L.append("\\multicolumn{6}{@{}l}{\\emph{Audited readings, original descriptions (four systems per call)}}\\\\")
base = aud[(aud.exp == "orig") & (aud.arm == "base")]
for s in "ABCD":
    x = base[base.system == s]
    order = [TRUE[s]] + sorted([r for r in x.reading.unique() if r != TRUE[s]], key=lambda r: -(x.reading == r).sum())
    for i, r in enumerate(order):
        cnt = x[x.reading == r].groupby("llm").size()
        L.append(f"{SYS[s] if i == 0 else ''} & {NICE[r]} & " + " & ".join(str(cnt.get(l, 0)) for l, _ in LLMS) +
                 f" & {int((x.reading == r).sum())}\\\\")
    if s != "D":
        L.append("\\addlinespace[2pt]")
L.append("\\addlinespace")
L.append("\\multicolumn{6}{@{}l}{\\emph{Audited readings, oven and inventory, one system per call}}\\\\")
iso = aud[(aud.exp == "iso") & (aud.arm.isin(["iC0", "iD0"]))]
for s in "CD":
    x = iso[iso.system == s]
    order = [TRUE[s]] + sorted([r for r in x.reading.unique() if r != TRUE[s]], key=lambda r: -(x.reading == r).sum())
    for i, r in enumerate(order):
        cnt = x[x.reading == r].groupby("llm").size()
        L.append(f"{SYS[s] if i == 0 else ''} & {NICE[r]} & " + " & ".join(str(cnt.get(l, 0)) for l, _ in LLMS) +
                 f" & {int((x.reading == r).sum())}\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
write("tab_generation.tex", "\n".join(L) + "\n")

# ------------------------------------------------------------- Table 3: decomposition
dec = pd.read_csv(os.path.join(OUT, "decomposition_v2.csv"))
d2 = pd.read_csv(os.path.join(OUT, "decomposition_200datasets.csv"))
L = ["\\begin{tabular}{@{}llrrrrrrr@{}}", "\\toprule",
     " & & \\multicolumn{3}{c}{Standard deviation} & \\multicolumn{2}{c}{Structural share} & & 200 input\\\\",
     "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}",
     "System & Target & stochastic & input & structural & $\\hVS$ [95\\% CI] & $V_{\\rm S}^{\\rm tot}$ & Between generators [95\\% CI] & data sets\\\\",
     "\\midrule"]
for s in "ABCD":
    for i, t in enumerate(("current", "whatif")):
        r = dec[(dec.system == s) & (dec.target == t)].iloc[0]
        q = d2[(d2.system == s) & (d2.target == t)].share_S.quantile([0.05, 0.5, 0.95]).values
        L.append(f"{SYS[s] if i == 0 else ''} & {'current' if t == 'current' else 'what-if'} & {sig(r.sd_E, 3)} & {sig(r.sd_I, 3)} & "
                 f"{sig(r.sd_S, 3)} & {f(r.share_S, 3)} {ci(r.share_S_lo, r.share_S_hi, 3)} & {f(r.share_Stot, 3)} & "
                 f"{f(r.between_share, 2)} {ci(r.between_lo, r.between_hi, 2)} & {f(q[1], 3)} ({f(q[0], 3)}--{f(q[2], 3)})\\\\")
    if s != "D":
        L.append("\\addlinespace[2pt]")
L += ["\\bottomrule", "\\end{tabular}"]
write("tab_decomposition.tex", "\n".join(L) + "\n")

# ------------------------------------------------------------- Table 4: coverage
cov = pd.read_csv(os.path.join(OUT, "coverage_v2_summary.csv"))


def cv(st, tg, m, n, col="coverage"):
    x = cov[(cov.study == st) & (cov.target == tg) & (cov.method == m) & (cov.n == n)]
    return float(x[col].iloc[0]) if len(x) else np.nan


METH = [("SMA", "equal-weight ensemble", "SMA"), ("One random program", "random program", "random program + data"),
        ("Best fit, unpooled (plug-in)", None, "best fit, first version"), ("Best fit, pooled classes", None, "best fit, pooled"),
        ("Student $t$", None, "Student t"), ("True structure (oracle)", "oracle", "oracle + data")]
L = ["\\begin{tabular}{@{}llrrrrrr@{}}", "\\toprule",
     " & & \\multicolumn{4}{c}{Current performance} & \\multicolumn{2}{c}{Demand $+15\\%$}\\\\",
     "\\cmidrule(lr){3-6}\\cmidrule(lr){7-8}",
     "System & Method & $n=0$ & $n=10$ & $n=40$ & width, $n=10$ & $n=10$ & $n=40$\\\\", "\\midrule"]
for s in "ABCD":
    for i, (lab, m0, m) in enumerate(METH):
        w = cv(s, "current", m, 10, "width")
        L.append(f"{SYS[s] if i == 0 else ''} & {lab} & {f(cv(s, 'current', m0, 0), 2) if m0 else '--'} & "
                 f"{f(cv(s, 'current', m, 10), 2)} & {f(cv(s, 'current', m, 40), 2)} & {sig(w, 2)} & "
                 f"{f(cv(s, 'whatif', m, 10), 2) if m != 'Student t' else '--'} & {f(cv(s, 'whatif', m, 40), 2) if m != 'Student t' else '--'}\\\\")
    if s != "D":
        L.append("\\addlinespace[2pt]")
L += ["\\bottomrule", "\\end{tabular}"]
write("tab_coverage.tex", "\n".join(L) + "\n")

# ------------------------------------------------------------- Table 5: missing support
sup = pd.read_csv(os.path.join(OUT, "coverage_v2_support.csv"))
STRESS = [("C_noOpus", "Oven, Opus programs removed"), ("C_noSingle", "Oven, one-inspector programs removed"),
          ("A_alt", "Bank, single pooled line is true"), ("B_alt", "Clinic, preemptive priority is true"),
          ("C_alt", "Oven, oven waits for a full batch"), ("D_alt", "Inventory, unmet demand is backordered")]
L = ["\\begin{tabular}{@{}lrrrrrrrrr@{}}", "\\toprule",
     " & \\multicolumn{5}{c}{SMA coverage} & \\multicolumn{2}{c}{Flagged} & \\multicolumn{2}{c}{Coverage, $n=40$}\\\\",
     "\\cmidrule(lr){2-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}",
     " & \\multicolumn{4}{c}{current} & what-if & & & Student & True\\\\",
     "Scenario & $n=5$ & $10$ & $20$ & $40$ & $40$ & $n=10$ & $40$ & $t$ & structure\\\\", "\\midrule"]
for st, lab in STRESS:
    fl = sup[(sup.study == st) & (sup.target == "current")].set_index("n").flag_rate
    L.append(f"{lab} & " + " & ".join(f(cv(st, "current", "SMA", n), 2) for n in (5, 10, 20, 40)) +
             f" & {f(cv(st, 'whatif', 'SMA', 40), 2)} & {f(fl[10], 2)} & {f(fl[40], 2)} & {f(cv(st, 'current', 'Student t', 40), 2)} & "
             f"{f(cv(st, 'current', 'oracle + data', 40), 2)}\\\\")
L.append("\\addlinespace")
fa = sup[(sup.study.isin(list("ABCD"))) & (sup.target == "current")]
L.append("\\emph{False alarms, true reading present} & & & & & & " + f"{f(fa[fa.n == 10].flag_rate.min(), 3)}--{f(fa[fa.n == 10].flag_rate.max(), 3)}"
         + f" & {f(fa[fa.n == 40].flag_rate.min(), 3)}--{f(fa[fa.n == 40].flag_rate.max(), 3)} & & \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
write("tab_stress.tex", "\n".join(L) + "\n")

# ------------------------------------------------------------- Table 6: attribution
att = {e: pd.read_csv(os.path.join(OUT, f"attribution_v2_{e}.csv")) for e in ("bundled", "isolated")}
f4 = pd.read_csv(os.path.join(OUT, "fig4_data.csv"))


def sdcell(s, e, a, j):
    r = f4[(f4.system == s) & (f4.exp == e) & (f4.arm == a) & (f4.output == j)].iloc[0]
    d = 2 if abs(r.sd) >= 1 else 3
    return f"{f(r.sd, d)} {ci(r.sd_lo, r.sd_hi, d)}"


def idxcell(r, j, ref_lo):
    if pd.isna(r.get(f"idx_{j}")):
        return "--"
    if ref_lo <= 0:
        return "n/a"
    return f"{f(r[f'idx_{j}'], 2)} {ci(r[f'idx_{j}_lo'], r[f'idx_{j}_hi'], 2)}"


def att_rows(e, systems):
    out = []
    for s in systems:
        x = att[e][att[e].system == s]
        ref = x.ref.iloc[0]
        order = [ref] + [a for a in x.arm if a != ref]
        rr = x[x.arm == ref].iloc[0]
        for i, a in enumerate(order):
            r = x[x.arm == a].iloc[0]
            out.append(f"{SYS[s] if i == 0 else ''} & {arm_name(a, s)} & {r.K} & {f(r.true_share, 2)} & {sdcell(s, e, a, 1)} & "
                       f"{idxcell(r, 1, rr.S2_1_lo)} & {sdcell(s, e, a, 2)} & {idxcell(r, 2, rr.S2_2_lo)}\\\\")
        out.append("\\addlinespace[2pt]")
    return out[:-1]


HEAD = ["\\toprule",
        " & & & True & \\multicolumn{2}{c}{Main output} & \\multicolumn{2}{c}{Second output}\\\\",
        "\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
        "System & Version & $K$ & reading & Structural SD & Index & Structural SD & Index\\\\", "\\midrule"]
L = ["\\begin{tabular}{@{}llrrllll@{}}"] + HEAD + ["\\multicolumn{8}{@{}l}{\\emph{Four systems per call}}\\\\"] + \
    att_rows("bundled", "BCD") + ["\\addlinespace", "\\multicolumn{8}{@{}l}{\\emph{One system per call}}\\\\"] + \
    att_rows("isolated", "CD") + ["\\bottomrule", "\\end{tabular}"]
write("tab_attribution.tex", "\n".join(L) + "\n")
L = ["\\begin{tabular}{@{}llrrllll@{}}"] + HEAD + att_rows("bundled", "A") + ["\\bottomrule", "\\end{tabular}"]
write("tab_ec_attribution_bank.tex", "\n".join(L) + "\n")

# additivity check
ad = pd.read_csv(os.path.join(OUT, "attribution_additivity.csv"))
L = ["\\begin{tabular}{@{}llll@{}}", "\\toprule",
     "System & Output & $A_1+A_2$ [95\\% CI] & $A_{12}-A_1-A_2$ [95\\% CI]\\\\", "\\midrule"]
for s in "BCD":
    for i, o in enumerate(("1", "2", "comb")):
        r = ad[(ad.system == s) & (ad.output.astype(str) == o)].iloc[0]
        L.append(f"{SYS[s] if i == 0 else ''} & {dict(zip(('1', '2', 'comb'), ('main', 'second', 'combined')))[o]} & "
                 f"{f(r.sum_single, 2)} {ci(r.sum_lo, r.sum_hi, 2)} & {f(r.gap, 2)} {ci(r.gap_lo, r.gap_hi, 2)}\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
write("tab_ec_additivity.tex", "\n".join(L) + "\n")

# ------------------------------------------------------------- Table 7: budget
bud = pd.read_csv(os.path.join(OUT, "budget_rule_v2.csv"))
L = ["\\begin{tabular}{@{}lrrrrrrrr@{}}", "\\toprule",
     " & & & & & \\multicolumn{2}{c}{$R^*$, $c_g=32$ s} & $R^*$, one-system & Efficiency of\\\\",
     "\\cmidrule(lr){6-7}",
     "System & $\\hat\\sigma_S$ & $\\hat\\sigma_\\varepsilon$ & $\\hat\\kappa$ & $c_s$ (ms) & $\\kappa=0$ & $\\hat\\kappa$ & calls, $\\hat\\kappa$ & $\\kappa=0$ rule\\\\",
     "\\midrule"]
for s in "ABCD":
    b = bud[(bud.system == s) & (bud.c_g_source == "bundled/4")].iloc[0]
    bi = bud[(bud.system == s) & (bud.c_g_source == "isolated")].iloc[0]
    L.append(f"{SYS[s]} & {sig(b['sigma_S'], 2)} & {sig(b['sigma_eps'], 3)} & {f(b['kurtosis'], 2)} & {f(1000 * b['c_s'], 2)} & "
             f"{b['R_star_gauss']:,.0f} & {b['R_star_kurt']:,.0f} & {bi['R_star_kurt']:,.0f} & {f(b['efficiency_gauss_rule'], 3)}\\\\".replace(",", "{,}"))
L += ["\\bottomrule", "\\end{tabular}"]
write("tab_budget.tex", "\n".join(L) + "\n")

# ------------------------------------------------------------- EC tables
nc = pd.read_csv(os.path.join(OUT, "noise_calibration_classes.csv"))
ns = pd.read_csv(os.path.join(OUT, "noise_calibration_summary.csv")).set_index("system")
L = ["\\begin{tabular}{@{}lrrrrr@{}}", "\\toprule",
     "System & Classes with $\\ge2$ programs & Programs & Ratios (min--max) & $\\sum(n_c-1)\\,\\text{ratio}$ (df) & Two-sided $p$\\\\", "\\midrule"]
for s in list("ABCD") + ["all"]:
    x = nc if s == "all" else nc[nc.system == s]
    r = ns.loc[s]
    L.append(f"{SYS.get(s, 'All')} & {len(x)} & {int(x.n.sum())} & {f(x.ratio.min(), 2)}--{f(x.ratio.max(), 2)} & "
             f"{f(r.stat, 1)} ({int(r.df)}) & {f(r.p_two_sided, 3)}\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
write("tab_ec_noise.tex", "\n".join(L) + "\n")

ag = pd.read_csv(os.path.join(OUT, "audit", "coder_agreement.csv"))
cf = pd.read_csv(os.path.join(OUT, "audit", "confusion_code_vs_classifiers.csv"))
fc = pd.read_csv(os.path.join(OUT, "fingerprint_classes.csv"))
L = ["\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule",
     " & \\multicolumn{3}{c}{Code audit} & \\multicolumn{2}{c}{Behaviour classes} & \\multicolumn{2}{c}{Output-based classifier, wrong}\\\\",
     "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
     "System & Programs & Second-coded & Agreement & original (30) & all bundled (78) & design (30) & nominal (78)\\\\", "\\midrule"]
for s in "ABCD":
    a_ = aud[aud.system == s]
    g = ag[ag.system == s]
    fb = fc[(fc.system == s) & (fc.exp == "orig")]
    wrong = {}
    for c in ("grid_diag_chi2", "nominal_diag_chi2"):
        x = cf[(cf.system == s) & (cf.classifier == c)]
        base_code = x.code.str.split(" ").str[0]
        unant = x.code.str.contains(r"\[")
        wrong[c] = int(x[(~unant) & (base_code != x.classifier_label)].n.sum())
    L.append(f"{SYS[s]} & {len(a_)} & {int(g.n.iloc[0])} & {f(g.agree.min(), 2)} & "
             f"{fb[fb.arm == 'base'].cls_full.nunique()} & {fb.cls_nom.nunique()} & {wrong['grid_diag_chi2']} & {wrong['nominal_diag_chi2']}\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
write("tab_ec_audit.tex", "\n".join(L) + "\n")

L = ["\\begin{tabular}{@{}llrrrrrrrr@{}}", "\\toprule",
     "System & Target & $\\VE$ & $\\VI$ & $\\hVS$ & $\\widehat W$ & $\\widehat H$ & $\\hVS^{\\rm pool}$ & $V_{\\rm S}^{\\rm tot}$ & $V_{{\\rm S}\\times{\\rm I}}$\\\\",
     "\\midrule"]
for s in "ABCD":
    for i, t in enumerate(("current", "whatif")):
        r = dec[(dec.system == s) & (dec.target == t)].iloc[0]
        L.append(f"{SYS[s] if i == 0 else ''} & {'current' if t == 'current' else 'what-if'} & " +
                 " & ".join(f"{v:.3g}".replace("e-0", "e$-$").replace("-", "$-$") if abs(v) < 1e-3 and v != 0 else sig(v, 3)
                            for v in (r.V_E, r.V_I, r.V_S, r.W, r.B, r.V_S_pooled, r.V_Stot, r.V_SxI)) + "\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
write("tab_ec_decomp_raw.tex", "\n".join(L).replace("$$", "") + "\n")

ivb = pd.read_csv(os.path.join(OUT, "isolated_vs_bundled.csv"))
L = ["\\begin{tabular}{@{}llrrr@{}}", "\\toprule",
     "System & Generator & True reading, four systems per call & True reading, one system per call & Fisher $p$\\\\", "\\midrule"]
for s in "CD":
    for i, r in enumerate(ivb[ivb.system == s].itertuples()):
        nm = dict(LLMS).get(r.llm, "All")
        L.append(f"{SYS[s] if i == 0 else ''} & {nm} & {r.bundled_true}/{r.bundled_n} & {r.isolated_true}/{r.isolated_n} & {f(r.fisher_p, 2)}\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
write("tab_ec_isolated.tex", "\n".join(L) + "\n")

VAR = [("SMA", "SMA (class-pooled)"), ("SMA, prior per class", "SMA, prior per class"),
       ("SMA, first version", "SMA, unpooled (plug-in)"), ("best fit, pooled", "Best fit, pooled classes")]
L = ["\\begin{tabular}{@{}llrrrrrrrrrr@{}}", "\\toprule",
     " & & \\multicolumn{4}{c}{Coverage, current} & \\multicolumn{4}{c}{Coverage, what-if} & ESS & Weight on\\\\",
     "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}",
     "System & Method / variant & $n=5$ & $10$ & $20$ & $40$ & $n=5$ & $10$ & $20$ & $40$ & mean, $40$ & true, $40$\\\\", "\\midrule"]
for s in "ABCD":
    for i, (m, lab) in enumerate(VAR):
        e = cv(s, "current", m, 40, "ess")
        wt = sup[(sup.study == s) & (sup.target == "current") & (sup.n == 40)].w_true.iloc[0] if m == "SMA" else np.nan
        L.append(f"{SYS[s] if i == 0 else ''} & {lab} & " +
                 " & ".join(f(cv(s, "current", m, n), 3) for n in (5, 10, 20, 40)) + " & " +
                 " & ".join(f(cv(s, "whatif", m, n), 3) for n in (5, 10, 20, 40)) +
                 f" & {'--' if np.isnan(e) else f'{e:,.0f}'.replace(',', '{,}')} & {f(wt, 2)}\\\\")
    if s != "D":
        L.append("\\addlinespace[2pt]")
L += ["\\bottomrule", "\\end{tabular}"]
write("tab_ec_sma_variants.tex", "\n".join(L) + "\n")

trunc = sup[(sup.study.isin(list("ABCD"))) & (sup.target == "current") & (sup.n == 10)]
L = ["\\begin{tabular}{@{}lrrrrrr@{}}", "\\toprule",
     " & \\multicolumn{2}{c}{Draws outside design region} & \\multicolumn{2}{c}{Draws with what-if outside} & \\multicolumn{2}{c}{ESS, $n=40$}\\\\",
     "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
     "System & mean & max & mean & max & median & min\\\\", "\\midrule"]
for s in "ABCD":
    r = trunc[trunc.study == s].iloc[0]
    e = sup[(sup.study == s) & (sup.target == "current") & (sup.n == 40)].iloc[0]
    L.append(f"{SYS[s]} & {f(r.frac_box_mean, 3)} & {f(r.frac_box_max, 3)} & {f(r.frac_joint_mean, 3)} & {f(r.frac_joint_max, 3)} & "
             f"{e.ess_median:,.0f} & {e.ess_min:,.1f}\\\\".replace(",", "{,}"))
L += ["\\bottomrule", "\\end{tabular}"]
write("tab_ec_truncation.tex", "\n".join(L) + "\n")

ho = pd.read_csv(os.path.join(OUT, "metamodel_heldout.csv"))
L = ["\\begin{tabular}{@{}llrrrrr@{}}", "\\toprule",
     "System & Reading & Output & Points & $\\sum z_i^2$ & $p$ & $\\max|z_i|$\\\\", "\\midrule"]
for s in "ABCD":
    x = ho[ho.system == s]
    for i, r in enumerate(x.itertuples()):
        L.append(f"{SYS[s] if i == 0 else ''} & {r.reading.replace('_', ' ').replace('+', ' + ')}{' (true)' if r.kind == 'true' else ''} & "
                 f"{'main' if r.output == 1 else 'second'} & {r.points} & {f(r.chi2, 1)} & {f(r.p, 3)} & {f(r.max_abs_z, 2)}\\\\")
    if s != "D":
        L.append("\\addlinespace[2pt]")
L += ["\\bottomrule", "\\end{tabular}"]
write("tab_ec_heldout.tex", "\n".join(L) + "\n")

nm = pd.read_csv(os.path.join(OUT, "near_match.csv"))
L = ["\\begin{tabular}{@{}llrrr@{}}", "\\toprule",
     "System & Audited reading of the class & Classes & Programs & $\\min_\\theta D_k(\\theta)$, range over classes\\\\", "\\midrule"]
for s in "ABCD":
    x = nm[nm.system == s].copy()
    true_like = x.behaves_as_true | (x.reading == TRUE[s])
    x["lab"] = np.where(true_like, "true reading (or exactly equivalent)",
                        x.reading.map(lambda r: NICE.get(r, r).replace("$^{\\rm t}$", "").replace("$^{\\rm e}$", "")))
    for i, (lab, g) in enumerate(x.groupby("lab", sort=False)):
        rng_ = f"{sig(g.min_D.min(), 2)}" if len(g) == 1 else f"{sig(g.min_D.min(), 2)}--{sig(g.min_D.max(), 2)}"
        L.append(f"{SYS[s] if i == 0 else ''} & {lab} & {len(g)} & {int(g.programs.sum())} & {rng_}\\\\")
    if s != "D":
        L.append("\\addlinespace[2pt]")
L += ["\\bottomrule", "\\end{tabular}"]
write("tab_ec_nearmatch.tex", "\n".join(L) + "\n")

# ------------------------------------------------------------- tables carried over from the first version
ref = pd.read_csv(os.path.join(OUT, "reference_readings_nominal.csv"))
L = ["\\begin{tabular}{llrrr}", "\\toprule",
     "System & Reading & Main output (SE) & Second output (SE) & Main output, what-if\\\\", "\\midrule"]
DIG = {"A": (3, 3, 3), "B": (2, 3, 2), "C": (2, 3, 2), "D": (3, 3, 3)}
for s in "ABCD":
    x = ref[ref.system == s]
    for i, r in enumerate(x.itertuples()):
        d1, d2, dw = DIG[s]
        nm = r.reading.replace("_", " ").replace("+", " + ") + (" (true)" if r.truth else "")
        L.append(f"{SYS[s] if i == 0 else ''} & {nm} & {r.kpi1:.{d1}f} ({r.kpi1_se:.{d1}f}) & {r.kpi2:.{d2}f} ({r.kpi2_se:.{d2}f}) & {r.whatif1:.{dw}f}\\\\")
    if s != "D":
        L.append("\\addlinespace")
L += ["\\bottomrule", "\\end{tabular}"]
write("tab_ec_references.tex", "\n".join(L) + "\n")

cm = pd.read_csv(os.path.join(OUT, "coverage_summary.csv"))
cd_ = pd.read_csv(os.path.join(OUT, "coverage_summary_dayslik.csv"))


def c40(df, s, t, m):
    return float(df[(df.system == s) & (df.target == t) & (df.method == m) & (df.n == 40)].coverage.iloc[0])


L = ["\\begin{tabular}{llrrrr}", "\\toprule",
     " & & \\multicolumn{2}{c}{SMA} & \\multicolumn{2}{c}{True structure + data}\\\\",
     "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
     "System & Target & per-replication & sample-mean & per-replication & sample-mean\\\\", "\\midrule"]
for s in "ABCD":
    for i, t in enumerate(("current", "whatif")):
        L.append(f"{SYS[s] if i == 0 else ''} & {'current' if t == 'current' else 'what-if'} & {c40(cd_, s, t, 'structural model averaging'):.3f} & {c40(cm, s, t, 'structural model averaging'):.3f} & "
                 f"{c40(cd_, s, t, 'true structure + data'):.3f} & {c40(cm, s, t, 'true structure + data'):.3f}\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
write("tab_ec_likelihood.tex", "\n".join(L) + "\n")

# ------------------------------------------------------------- decision illustration (Section 7)
nomD = pd.read_csv(os.path.join(OUT, "nominal_all_arms.csv"))
nomD = nomD[(nomD.system == "D") & (nomD.arm == "base")].merge(aud[aud.exp == "orig"][["run", "system", "reading"]], on=["run", "system"])
lo, hi = nomD.m1 - 1.96 * nomD.se1, nomD.m1 + 1.96 * nomD.se1
nomD["verdict"] = np.where(lo > 0.95, "meets 0.95", np.where(hi < 0.95, "below 0.95", "cannot tell"))
dec_ill = nomD.groupby(["reading", "llm", "verdict"]).size().rename("programs").reset_index()
dec_ill.to_csv(os.path.join(OUT, "decision_illustration.csv"), index=False)
print("decision illustration:", nomD.verdict.value_counts().to_dict())
