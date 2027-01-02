"""Generate Figures 1-5 from the archived result files in outputs/.

Writes figures/fig1_framework.png ... fig5_attribution.png (or $FIG_DIR).
Plain matplotlib; no other dependency.
"""
import ast
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

CODE = os.path.dirname(os.path.abspath(__file__))
REP = os.path.dirname(CODE)
OUT = os.path.join(REP, "outputs")
FIG = os.environ.get("FIG_DIR", os.path.join(REP, "figures"))
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out",
    "ytick.direction": "out", "legend.frameon": False, "axes.titlelocation": "left", "axes.titleweight": "normal",
    "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})


def letter(ax, s, dx=-0.18, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


TRUE = {"A": "jsq+renege", "B": "rejoin_repeat+nonpreempt", "C": "greedy+single", "D": "position+lost"}
aud = pd.read_csv(os.path.join(OUT, "audit", "code_audit_primary.csv"))
aud["reading"] = aud.code_reading + aud.extra.fillna("").map(lambda e: f" [{e}]" if e else "")

# =========================================================== Figure 1: framework
fig = plt.figure(figsize=(6.4, 3.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 53); ax.axis("off")


def box(x0, x1, y0, y1, title, body):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.5", fc="#F2F5FA", ec="#1F5FA8", lw=0.9))
    xm = (x0 + x1) / 2
    ax.text(xm, y1 - 2.0, title, ha="center", va="top", fontsize=8, fontweight="bold")
    ax.text(xm, y1 - 6.6, body, ha="center", va="top", fontsize=7, linespacing=1.3)


def arr(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333333", shrinkA=0, shrinkB=0, mutation_scale=8))


top, xs = (30.5, 51.5), [(1, 23), (26, 48), (51, 73), (76, 99)]
box(*xs[0], *top, "Description", "natural-language\nspecification with\nsentences $s_1,\\dots,s_J$")
box(*xs[1], *top, "Generate", "fixed quotas $K_\\ell$ of\ncalls to each language\nmodel $\\ell$ give programs\n$M_1,\\dots,M_K$")
box(*xs[2], *top, "Test, fingerprint", "contract tests; programs\nwhose outputs on common\nseeds agree within $10^{-9}$\nform behaviour classes")
box(*xs[3], *top, "Simulate", "independent seeds over\na design; one metamodel\nper class, with its error")
for (a0, a1), (b0, b1) in zip(xs[:-1], xs[1:]):
    arr(a1 + 0.2, 41, b0 - 0.2, 41)
bot, bx = (1.0, 22.0), [(1, 32), (34.5, 65.5), (68, 99)]
box(*bx[0], *bot, "(1) Decompose", "stochastic + input + structural\nvariance, stratified by\nlanguage model\n(uses input posterior $\\pi(\\theta)$)")
box(*bx[1], *bot, "(2) Average and check", "weight (program, $\\theta$) pairs by\nthe likelihood of observations;\nflag data that no behaviour\nclass can explain")
box(*bx[2], *bot, "(3) Attribute", "regenerate with one sentence\nclarified, or a placebo rewording;\nchange in structural variance\nof each output")
xm = (xs[3][0] + xs[3][1]) / 2
ax.plot([xm, xm], [top[0], 27.0], color="#333333", lw=0.9)
cen = [(a + b) / 2 for a, b in bx]
ax.plot([cen[0], xm], [27.0, 27.0], color="#333333", lw=0.9)
for c in cen:
    arr(c, 27.0, c, bot[1] + 0.2)
fig.savefig(os.path.join(FIG, "fig1_framework.png"), bbox_inches=None)
plt.close(fig)

# =========================================================== Figure 2: population
nom = pd.read_csv(os.path.join(OUT, "nominal_all_arms.csv")).merge(aud[aud.exp == "orig"][["run", "system", "reading"]], on=["run", "system"])
b = nom[nom.arm == "base"]
tv = {s: float(np.load(os.path.join(OUT, "truth", f"truth_{s}.npz"))["cur"].mean(0)[0]) for s in "ABCD"}
NICE2 = {"jsq+renege": "shortest line, leave after 10 min", "jsq+renege [jockey]": "as true, but customers switch lines",
         "rejoin_repeat+nonpreempt": "follow-ups can repeat", "rejoin_once+nonpreempt": "at most one follow-up",
         "greedy+single": "one inspector", "greedy+parallel": "unlimited inspection capacity",
         "position+lost": "reorder on inventory position", "position+lost [lead4]": "inventory position, order arrives on day 4",
         "onhand+lost": "reorder on shelf stock", "onhand1+lost": "shelf stock, one order at a time"}
TITLES = {"A": ("Bank", "Mean wait (min)"), "B": ("Clinic", "Time in clinic, non-urgent (min)"),
          "C": ("Oven", "Mean flow time (min)"), "D": ("Inventory", "Fill rate")}
LL = [("haiku", "Haiku 5.5"), ("opus", "Opus 5.5"), ("sonnet", "Sonnet 5.6")]
fig, axes = plt.subplots(2, 2, figsize=(6.4, 6.3), layout="constrained")
for ax, s, let in zip(axes.ravel(), "ABCD", "abcd"):
    c = b[b.system == s]
    labs = [TRUE[s]] + sorted([r for r in c.reading.unique() if r != TRUE[s]])
    mk = dict(zip(labs, ["o", "s", "^", "D"]))
    for i, (llm, _) in enumerate(LL):
        d = c[c.llm == llm].sort_values("m1")
        for x, r in zip(i + np.linspace(-0.3, 0.3, len(d)), d.itertuples()):
            t = r.reading == TRUE[s]
            ax.errorbar(x, r.m1, yerr=1.96 * r.se1, fmt=mk[r.reading], ms=4.2, lw=0.8, capsize=0, mfc="#1f1f1f" if t else "white",
                        mec="#1f1f1f" if t else "#6B6B6B", ecolor="#9a9a9a", zorder=3)
    ax.axhline(tv[s], color="#C0392B", lw=0.9, ls="--", zorder=1)
    ax.set_xticks(range(3)); ax.set_xticklabels([n for _, n in LL])
    ax.set_title(TITLES[s][0]); ax.set_ylabel(TITLES[s][1]); ax.margins(x=0.06, y=0.10)
    letter(ax, let)
    h = [plt.Line2D([], [], ls="none", marker=mk[l], ms=4.5, mfc="#1f1f1f" if l == TRUE[s] else "white",
                    mec="#1f1f1f" if l == TRUE[s] else "#6B6B6B",
                    label=NICE2[l] + (" (true reading)" if l == TRUE[s] else "") + f" ({int((c.reading == l).sum())})") for l in labs]
    if s == "A":
        h.append(plt.Line2D([], [], color="#C0392B", ls="--", lw=0.9, label="true expected value"))
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(0.0, -0.12), fontsize=7, handletextpad=0.3, borderaxespad=0)
fig.savefig(os.path.join(FIG, "fig2_population_disagreement.png"))
plt.close(fig)

# =========================================================== Figure 3: coverage
S = pd.read_csv(os.path.join(OUT, "coverage_v2_summary.csv"))
FAM = {"SMA": ("SMA", "equal-weight ensemble"), "oracle + data": ("oracle + data", "oracle"),
       "random program + data": ("random program + data", "random program"),
       "best fit, pooled": ("best fit, pooled", None),
       "best fit, first version": ("best fit, first version", None), "Student t": ("Student t", None)}
STY = {"SMA": dict(color="#1f4e9a", marker="o", ls="-", lw=1.6, label="SMA"),
       "oracle + data": dict(color="#6B6B6B", marker="D", ls="--", lw=1.0, label="true structure (oracle)"),
       "random program + data": dict(color="#C77C1E", marker="v", ls="-", lw=1.0, label="one random program"),
       "best fit, pooled": dict(color="#C0392B", marker="P", mfc="white", mew=0.9, ls=(0, (4, 1.5)), lw=1.1, label="best fit, pooled classes"),
       "best fit, first version": dict(color="#7a4a9e", marker="s", ls=":", lw=1.0, label="best fit, unpooled (plug-in)"),
       "Student t": dict(color="#2e8b57", marker="^", ls="-.", lw=1.0, label="Student t from the observations")}
POS = {0: 0, 5: 1, 10: 2, 20: 3, 40: 4}


def series(study, target, key):
    wd, nd = FAM[key]
    out = []
    if nd:
        r = S[(S.study == study) & (S.target == target) & (S.method == nd) & (S.n == 0)]
        out += [(0, *r[["coverage", "cov_lo", "cov_hi"]].iloc[0])] if len(r) else []
    r = S[(S.study == study) & (S.target == target) & (S.method == wd) & (S.n > 0)].sort_values("n")
    out += [(n, c, lo, hi) for n, c, lo, hi in r[["n", "coverage", "cov_lo", "cov_hi"]].itertuples(index=False)]
    return np.array(out).reshape(-1, 4)


SN = {"A": "Bank", "B": "Clinic", "C": "Oven", "D": "Inventory"}
fig, axes = plt.subplots(2, 4, figsize=(7.1, 4.6), layout="constrained", sharex=True, sharey=True)
for j, st in enumerate("ABCD"):
    for i, tg in enumerate(("current", "whatif")):
        ax = axes[i, j]
        ax.axhspan(0.95 - 1.96 * 0.0069, 0.95 + 1.96 * 0.0069, color="#dddddd", zorder=0, lw=0)
        ax.axhline(0.95, color="#9a9a9a", lw=0.6, zorder=0)
        for k, sty in STY.items():
            a = series(st, tg, k)
            if not len(a):
                continue
            xp = [POS[int(v)] for v in a[:, 0]]
            z = 4 if k == "SMA" else (3 if k == "best fit, pooled" else 2)
            ax.plot(xp, a[:, 1], ms=3.4 if k == "best fit, pooled" else 3.2, zorder=z, **sty)
            if k == "SMA":
                ax.vlines(xp, a[:, 2], a[:, 3], color=sty["color"], lw=0.8, zorder=4)
        ax.set_xticks(range(5)); ax.set_xticklabels(["0", "5", "10", "20", "40"]); ax.set_ylim(0.25, 1.02); ax.set_xlim(-0.3, 4.3)
        if i == 0:
            ax.set_title(SN[st])
        if j == 0:
            ax.set_ylabel("Coverage, current" if tg == "current" else "Coverage, demand +15%")
        if i == 1:
            ax.set_xlabel("Observations $n$")
for ax, l in zip(axes.ravel(), "abcdefgh"):
    letter(ax, l)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="outside lower center", ncols=3, fontsize=7)
fig.savefig(os.path.join(FIG, "fig3_coverage.png"))
plt.close(fig)

# =========================================================== Figure 5: attribution
F4 = pd.read_csv(os.path.join(OUT, "fig4_data.csv"))
L4 = {"C": {"base": "original", "c1": "batch rule", "c2": "inspection", "cboth": "both", "placebo": "arrivals reworded",
            "iC0": "original", "iC1a": "batch rule, first wording", "iC1b": "batch rule, minimal wording", "iC2": "inspection",
            "iCP": "paraphrase control"},
      "D": {"base": "original", "c1": "reorder rule", "c2": "shortage rule", "cboth": "both", "placebo": "demand reworded",
            "iD0": "original", "iDL": "lead time"}}
RC = {"greedy+single": ("#1f1f1f", ""), "greedy+parallel": ("#d0d0d0", ""), "position+lost": ("#1f1f1f", ""),
      "onhand1+lost": ("#6B6B6B", ""), "position+lost [lead4]": ("#ffffff", "////"), "onhand+lost": ("#ececec", "...."),
      "onhand+lost [lead4]": ("#ffffff", "xxxx")}
RN = {"greedy+single": "one inspector (true)", "greedy+parallel": "unlimited inspection", "position+lost": "inventory position (true)",
      "onhand1+lost": "shelf stock, one order at a time", "position+lost [lead4]": "inventory position, arrives day 4",
      "onhand+lost": "shelf stock", "onhand+lost [lead4]": "shelf stock, arrives day 4"}
ORDER = {"C": ["greedy+single", "greedy+parallel"],
         "D": ["position+lost", "onhand1+lost", "position+lost [lead4]", "onhand+lost", "onhand+lost [lead4]"]}
PAN = [("C", "bundled", "Oven: four systems per call"), ("C", "isolated", "Oven: one system per call"),
       ("D", "bundled", "Inventory: four systems per call"), ("D", "isolated", "Inventory: one system per call")]
fig, axes = plt.subplots(4, 2, figsize=(7.1, 7.4), layout="constrained", gridspec_kw=dict(height_ratios=[5, 5, 5, 2.4], width_ratios=[1.15, 1]))
for i, (s, e, ttl) in enumerate(PAN):
    d1 = F4[(F4.system == s) & (F4.exp == e) & (F4.output == 1)].reset_index(drop=True)
    d2 = F4[(F4.system == s) & (F4.exp == e) & (F4.output == 2)].reset_index(drop=True)
    y = np.arange(len(d1))[::-1]
    ax = axes[i, 0]
    ax.errorbar(d1.sd, y + 0.13, xerr=[d1.sd - d1.sd_lo, d1.sd_hi - d1.sd], fmt="o", ms=4, color="#1f4e9a", lw=0.9, capsize=0, label="main output")
    ax.errorbar(d2.sd, y - 0.13, xerr=[d2.sd - d2.sd_lo, d2.sd_hi - d2.sd], fmt="s", ms=3.6, mfc="white", color="#C77C1E", lw=0.9, capsize=0, label="second output")
    ax.axvline(0, color="#9a9a9a", lw=0.6, zorder=0)
    ax.set_yticks(y); ax.set_yticklabels([L4[s][a] for a in d1.arm]); ax.set_ylim(-0.6, len(d1) - 0.4)
    ax.set_title(ttl); ax.margins(x=0.05)
    if i == 3:
        ax.set_xlabel("Signed structural SD (in replication SDs)")
    ax2 = axes[i, 1]
    left = np.zeros(len(d1))
    for rd in ORDER[s]:
        cnt = np.array([ast.literal_eval(r).get(rd, 0) for r in d1.readings])
        if cnt.sum() == 0:
            continue
        sh = cnt / d1.K.values
        ax2.barh(y, sh, left=left, color=RC[rd][0], hatch=RC[rd][1], edgecolor="#4d4d4d", lw=0.5, height=0.66, label=RN[rd])
        left += sh
    for yi, k in zip(y, d1.K):
        ax2.text(1.02, yi, f"{k}", ha="left", va="center", fontsize=7, color="#6B6B6B")
    ax2.set_xlim(0, 1.09); ax2.set_ylim(-0.6, len(d1) - 0.4); ax2.set_yticks(y); ax2.set_yticklabels([])
    ax2.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    if i == 3:
        ax2.set_xlabel("Share of programs by audited reading")
for a, l in zip(axes.ravel(), "abcdefgh"):
    letter(a, l, dx=-0.06 if a in axes[:, 1] else -0.42)
seen, H, LB = set(), [], []
for a in (axes[0, 0], axes[0, 1], axes[2, 1], axes[3, 1]):
    for hh, ll in zip(*a.get_legend_handles_labels()):
        if ll not in seen:
            seen.add(ll); H.append(hh); LB.append(ll)
fig.legend(H, LB, loc="outside lower center", ncols=3, fontsize=7)
fig.savefig(os.path.join(FIG, "fig5_attribution.png"))
plt.close(fig)

# =========================================================== Figure 4: missing support
U = pd.read_csv(os.path.join(OUT, "coverage_v2_support.csv"))
STRESS = ["C_noOpus", "C_noSingle", "A_alt", "B_alt", "C_alt", "D_alt"]
SL = {"C_noOpus": "oven, Opus programs removed", "C_noSingle": "oven, one-inspector programs removed",
      "A_alt": "bank, pooled line is true", "B_alt": "clinic, preemptive priority is true",
      "C_alt": "oven, full-batch rule is true", "D_alt": "inventory, backorders are true"}
cols, mks, lss = ["#C77C1E", "#8a5a14", "#1f4e9a", "#2e8b57", "#7a4a9e", "#b03a2e"], ["v", "^", "o", "s", "D", "P"], ["-", "--", "-", "-.", ":", "-"]
fig, axes = plt.subplots(1, 3, figsize=(7.1, 3.1), layout="constrained")
xp = np.arange(4)
for k, st in enumerate(STRESS):
    for a, tg in zip(axes[:2], ("current", "whatif")):
        y = series(st, tg, "SMA")[1:, 1]
        a.plot(xp, y, color=cols[k], marker=mks[k], ls=lss[k], lw=1.1, ms=3.4, label=SL[st])
    fr = U[(U.study == st) & (U.target == "current")].sort_values("n").flag_rate.values
    axes[2].plot(xp, fr, color=cols[k], marker=mks[k], ls=lss[k], lw=1.1, ms=3.4)
fa = np.array([U[(U.study == s) & (U.target == "current")].sort_values("n").flag_rate.values for s in "ABCD"])
axes[2].fill_between(xp, fa.min(0), fa.max(0), color="#bbbbbb", lw=0, zorder=0, label="true reading present (4 systems)")
axes[2].plot(xp, fa.max(0), color="#6B6B6B", lw=0.8, zorder=1)
for a in axes[:2]:
    a.axhline(0.95, color="#9a9a9a", lw=0.6, zorder=0); a.set_ylim(-0.03, 1.03)
axes[0].set_ylabel("SMA coverage"); axes[0].set_title("Current performance"); axes[1].set_title("Demand +15%")
axes[2].set_ylabel("Flagged share"); axes[2].set_title("Support check"); axes[2].set_ylim(-0.03, 1.03)
for a in axes:
    a.set_xticks(xp); a.set_xticklabels(["5", "10", "20", "40"]); a.set_xlabel("Observations $n$"); a.set_xlim(-0.3, 3.3)
for a, l in zip(axes, "abc"):
    letter(a, l, dx=-0.20, dy=1.03)
h, l = axes[0].get_legend_handles_labels(); h2, l2 = axes[2].get_legend_handles_labels()
fig.legend(h + h2, l + l2, loc="outside lower center", ncols=3, fontsize=7)
fig.savefig(os.path.join(FIG, "fig4_missing_support.png"))
plt.close(fig)
print("figures written to", FIG)
