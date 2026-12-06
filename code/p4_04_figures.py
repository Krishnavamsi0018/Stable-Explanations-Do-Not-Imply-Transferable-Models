"""Step 4 - figures."""
import json, os, warnings, numpy as np
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.metrics import roc_curve, auc

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.titleweight": "bold", "axes.titlelocation": "left"})
BLUE, ORANGE, GREEN, RED = "#2C6E9B", "#E1812C", "#3A923A", "#C03D3E"
PURPLE, TEAL, GREY, GOLD = "#7B6FB0", "#17A2A2", "#8C8C8C", "#B8A32C"
C5 = ["#3C8D5A", "#8FBF52", "#E8C547", "#E07A3F", "#B23A48"]
W, F = "work4", "figs4"
os.makedirs(F, exist_ok=True)

R = json.load(open(f"{W}/results.json"))
INFO = json.load(open(f"{W}/cohorts.json"))
coh = INFO["cohorts"]
sz = np.load(f"{W}/scores.npz", allow_pickle=True)
mz = np.load(f"{W}/meth5.npz", allow_pickle=True)
XA = json.load(open(f"{W}/xai.json")) if os.path.exists(f"{W}/xai.json") else None
BM = json.load(open(f"{W}/benchmark.json")) if os.path.exists(f"{W}/benchmark.json") else None
xz = np.load(f"{W}/xai.npz", allow_pickle=True) if os.path.exists(f"{W}/xai.npz") else None
DISC = "GSE103186"
COH = list(coh)
VAL = R["validations"]
K = R["kstar"]
PG = np.array([str(x) for x in sz["genes_panel"]])
PP = np.array([str(x) for x in sz["probes_panel"]])
SH = [g if g else p for g, p in zip(PG, PP)]


def lab(ax, s):
    ax.text(-0.17, 1.06, s, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")


def save(fig, n):
    fig.savefig(f"{F}/{n}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig); print("  wrote", n, flush=True)


# ------------------------------------------------------------------ Fig 1
def fig1():
    fig, ax = plt.subplots(figsize=(7.3, 5.2)); ax.set_xlim(0, 100); ax.set_ylim(0, 78); ax.axis("off")
    def box(x, y, w, h, t, fc, ec, fs=6.8, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.42,rounding_size=1.5",
                                    fc=fc, ec=ec, lw=1.0))
        ax.text(x+w/2, y+h/2, t, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", linespacing=1.4)
    def arr(x1, y1, x2, y2, c="#555"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9,
                                     lw=0.9, color=c))
    ax.text(50, 75, "Discovery on one cohort, validation on four that differ by design",
            ha="center", fontsize=9, fontweight="bold")
    d = coh[DISC]
    box(26, 63, 48, 8.5, f"DISCOVERY   {DISC}   450K, fresh biopsy\nn = {d['n']}   "
        + " / ".join(f"{c} {n}" for c, n in zip(d["names"], d["counts"])),
        "#DCE9F2", BLUE, fs=7.0, bold=False)
    box(10, 52, 80, 6.6, f"{INFO['probes']:,} CpGs shared by all five cohorts  ·  monotone "
        f"screen  ·  {K} hyper + {K} hypo markers  ·  within-sample contrast",
        "#F4F4F4", GREY, fs=6.9)
    arr(50, 63, 50, 58.9)
    spots = [("GSE127857", 1, "#FAE6D2", ORANGE, "CASCADE\n450K, biopsy\nnormal→NAG→AG→IM→cancer"),
             ("GSE99553", 25.5, "#F6E0E0", RED, "RISK\n450K, biopsy\nNORMAL mucosa:\ncancer cases vs controls"),
             ("GSE210995", 50, "#DEEEDE", GREEN, "ORGANOID\nEPIC, organoid\nepithelium only"),
             ("GSE199898", 74.5, "#EDE9F5", PURPLE, "FFPE\nEPIC v2, archival\nnormal vs cancer")]
    for g, x, fc, ec, t in spots:
        n = coh[g]["n"] if g in coh else 0
        box(x, 34, 23, 12, f"{g}  (n = {n})\n{t}", fc, ec, fs=6.2)
        arr(50, 52, x+11.5, 46.4)
    box(2, 20, 44, 8.5, "WHAT EACH VALIDATION STRESSES\nordering · risk in normal tissue ·\n"
        "array generation · tissue preparation", "#FFF6DD", GOLD, fs=6.6)
    box(54, 20, 44, 8.5, "EXPLAINABILITY\nexact additive attribution · per transition\n"
        "concordance · stability · necessity", "#E2F0F0", TEAL, fs=6.6)
    arr(30, 34, 24, 28.9); arr(70, 34, 76, 28.9)
    box(26, 7, 48, 7.5, "A score computable from one specimen, explained exactly,\n"
        "and validated where the conventional representation fails",
        "#FFFFFF", "#333", fs=7.0, bold=True)
    arr(24, 20, 50, 14.9); arr(76, 20, 50, 14.9)
    save(fig, "p4_fig01_design")


# ------------------------------------------------------------------ Fig 2
def fig2():
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.3))
    ax = axes[0]; lab(ax, "a")
    names = [g.replace("GSE", "") for g in COH]
    ns = [coh[g]["n"] for g in COH]
    cols = [BLUE, ORANGE, RED, GREEN, PURPLE][:len(COH)]
    ax.barh(np.arange(len(COH)), ns, color=cols, height=0.62)
    for i, n in enumerate(ns):
        ax.text(n+4, i, str(n), va="center", fontsize=6)
    ax.set_yticks(range(len(COH)))
    ax.set_yticklabels([f"{n}\n{coh[g]['platform']}" for n, g in zip(names, COH)], fontsize=5.2)
    ax.invert_yaxis(); ax.set_xlabel("Samples"); ax.set_xlim(0, max(ns)*1.22)
    ax.set_title(f"{['','One','Two','Three','Four','Five','Six'][len(COH)]} cohorts, n = {sum(ns)}", fontsize=7.6)

    ax = axes[1]; lab(ax, "b")
    rng = np.random.default_rng(0)
    for g, c in zip(COH, cols):
        bp = sz[f"bp_{g}"]
        ax.hist(bp.ravel(), bins=50, density=True, histtype="step", lw=1.0, color=c,
                label=g.replace("GSE", ""))
    ax.set_xlabel("β (panel CpGs)"); ax.set_ylabel("Density")
    ax.set_title("Panel β by cohort", fontsize=7.6)
    ax.legend(frameon=False, fontsize=4.6, ncol=2, handlelength=1.0, columnspacing=0.7)

    ax = axes[2]; lab(ax, "c")
    bb = np.vstack([sz[f"bp_{g}"] for g in COH])
    lb = np.concatenate([[i]*sz[f"bp_{g}"].shape[0] for i, g in enumerate(COH)])
    P = PCA(2, random_state=0).fit(bb)
    Z = P.transform(bb)
    for i, (g, c) in enumerate(zip(COH, cols)):
        m = lb == i
        ax.scatter(Z[m, 0], Z[m, 1], s=5, c=c, alpha=0.6, lw=0)
    ax.set_xlabel(f"PC1 ({P.explained_variance_ratio_[0]*100:.0f}%)")
    ax.set_ylabel(f"PC2 ({P.explained_variance_ratio_[1]*100:.0f}%)")
    ax.set_title("Cohorts separate", fontsize=7.6)

    ax = axes[3]; lab(ax, "d")
    bt = R["batch"]; gs = [g for g in bt if not g.startswith("_")]
    ax.bar(np.arange(len(gs)), [bt[g]["ratio"] for g in gs], color=RED, width=0.6)
    ax.axhline(1.0, ls="--", lw=1.0, c="k")
    ax.text(len(gs)-0.5, 1.06, "batch = biology", fontsize=5.0, ha="right")
    ax.set_xticks(range(len(gs)))
    ax.set_xticklabels([g.replace("GSE", "") for g in gs], fontsize=5.2, rotation=35, ha="right")
    ax.set_ylabel("Batch shift / disease effect")
    ax.set_title("Batch exceeds biology", fontsize=7.6)
    save(fig, "p4_fig02_cohorts")


# ------------------------------------------------------------------ Fig 3 forest
def fig3():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9),
                             gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.42})
    rows = []
    g = "GSE127857"
    if g in VAL:
        for nm, d in VAL[g]["contrasts"].items():
            rows.append((f"{g[3:]}  normal vs {nm}", d["auc"], d["ci"], d["auc_R1"]))
    for g, lbl in [("GSE99553", "99553  cancer case vs control*"),
                   ("GSE210995", "210995  IM vs normal organoid"),
                   ("GSE199898", "199898  cancer vs normal (FFPE)")]:
        if g in VAL and "auc" in VAL[g]:
            rows.append((lbl, VAL[g]["auc"], VAL[g]["ci"], VAL[g]["auc_R1"]))
    ax = axes[0]; lab(ax, "a")
    y = np.arange(len(rows))
    for i, (nm, a, ci, a1) in enumerate(rows):
        ax.plot(ci, [i, i], color=BLUE, lw=1.6, solid_capstyle="round")
        ax.plot(a, i, "o", color=BLUE, ms=6, zorder=5)
        ax.plot(a1, i, "x", color=RED, ms=6, mew=1.6, zorder=5)
    ax.axvline(0.5, ls=":", lw=1.0, c="k")
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=5.4)
    ax.invert_yaxis(); ax.set_xlim(0.15, 1.04); ax.set_xlabel("AUROC (95% CI)")
    ax.set_title("Every external test, both representations", fontsize=7.6)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, ms=5,
                              label="R2 within-sample contrast"),
                       Line2D([], [], marker="x", ls="", color=RED, ms=5, mew=1.6,
                              label="R1 absolute methylation")],
              frameon=False, fontsize=5.2, loc="lower left")
    ax = axes[1]; lab(ax, "b")
    a2 = [r[1] for r in rows]; a1 = [r[3] for r in rows]
    ax.scatter(a1, a2, s=34, c=PURPLE, alpha=0.85, lw=0, zorder=4)
    ax.plot([0.2, 1], [0.2, 1], ls="--", lw=0.9, c=GREY)
    ax.axvline(0.5, ls=":", lw=0.8, c="k"); ax.axhline(0.5, ls=":", lw=0.8, c="k")
    ax.set_xlabel("R1 absolute AUROC"); ax.set_ylabel("R2 contrast AUROC")
    ax.set_xlim(0.15, 1.02); ax.set_ylim(0.15, 1.02)
    ax.set_title("Contrast wins on every test", fontsize=7.6)
    save(fig, "p4_fig03_forest")


# ------------------------------------------------------------------ Fig 4 risk
def fig4():
    g = "GSE99553"
    if g not in VAL:
        return
    y = sz[f"y_{g}"].astype(int); s = sz[f"S_{g}"]
    fig = plt.figure(figsize=(7.4, 2.7))
    gs = fig.add_gridspec(1, 3, wspace=0.46, width_ratios=[1, 1.15, 1])
    ax = fig.add_subplot(gs[0, 0]); lab(ax, "a")
    rng = np.random.default_rng(2)
    for c, col, nm in [(0, "#4C9F70", "Control"), (1, "#B23A48", "Cancer case")]:
        v = s[y == c]
        ax.scatter(rng.normal(c, 0.09, len(v)), v, s=16, c=col, alpha=0.82, lw=0)
        ax.hlines(np.median(v), c-0.28, c+0.28, color="k", lw=1.6, zorder=5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Control", "Cancer case"], fontsize=6.4)
    ax.set_ylabel("Methylation risk score")
    d = VAL[g]
    ax.set_title(f"Histologically normal mucosa\nAUROC {d['auc']:.3f}, p = {d['p']:.3f}",
                 fontsize=7.0)
    ax = fig.add_subplot(gs[0, 1]); lab(ax, "b")
    fpr, tpr, _ = roc_curve(y, s)
    ax.plot(fpr, tpr, lw=1.6, c=RED, label=f"R2 contrast ({auc(fpr,tpr):.3f})")
    f1, t1, _ = roc_curve(y, sz[f"S1_{g}"])
    ax.plot(f1, t1, lw=1.2, c=GREY, ls="--", label=f"R1 absolute ({auc(f1,t1):.3f})")
    ax.plot([0, 1], [0, 1], ls=":", lw=0.8, c="k")
    ax.set_xlabel("1 − specificity"); ax.set_ylabel("Sensitivity")
    ax.set_title("Cancer risk in normal tissue", fontsize=7.2)
    ax.legend(frameon=False, fontsize=5.4, loc="lower right", handlelength=1.2)
    ax = fig.add_subplot(gs[0, 2]); lab(ax, "c")
    if "hp" in d and f"hp_{g}" in mz:
        hp = np.array([str(x) for x in mz[f"hp_{g}"]])
        order = [l for l in ["Negative", "Past infection", "Positive"] if (hp == l).sum()]
        cols = ["#8FBF52", "#E8C547", "#B23A48"]
        for i, lev in enumerate(order):
            v = s[hp == lev]
            ax.scatter(rng.normal(i, 0.085, len(v)), v, s=14, c=cols[i], alpha=0.8, lw=0)
            ax.hlines(np.median(v), i-0.27, i+0.27, color="k", lw=1.5, zorder=5)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([l.replace(" infection", "\ninfection") for l in order], fontsize=5.6)
        ax.set_ylabel("Risk score")
        tp = d.get("hp_trend_p")
        ax.set_title("By $\\it{H.\\ pylori}$ status" + (f"\ntrend p = {tp:.1e}" if tp else ""),
                     fontsize=7.0)
    save(fig, "p4_fig04_risk")


# ------------------------------------------------------------------ Fig 5 cascade
def fig5():
    g = "GSE127857"
    if g not in VAL:
        return
    y = sz[f"y_{g}"].astype(int); s = sz[f"S_{g}"]
    EN = ["Normal", "NAG", "AG", "IM", "Cancer"]
    fig = plt.figure(figsize=(7.4, 2.7))
    gs = fig.add_gridspec(1, 3, wspace=0.44, width_ratios=[1.4, 1, 1])
    ax = fig.add_subplot(gs[0, 0]); lab(ax, "a")
    rng = np.random.default_rng(3)
    for c in range(5):
        v = s[y == c]
        ax.scatter(rng.normal(c, 0.085, len(v)), v, s=14, c=C5[c], alpha=0.82, lw=0)
        ax.hlines(np.median(v), c-0.28, c+0.28, color="k", lw=1.5, zorder=5)
    for c in [1, 2, 4]:
        ax.annotate("unseen", (c, ax.get_ylim()[0]), fontsize=4.8, ha="center",
                    style="italic", color=RED, xytext=(0, 3), textcoords="offset points")
    ax.set_xticks(range(5)); ax.set_xticklabels(EN, fontsize=5.8, rotation=20, ha="right")
    ax.set_ylabel("Severity score")
    ax.set_title(f"Cascade ordering ($\\rho$={VAL[g]['rho']:.2f}, "
                 f"JT p={VAL[g]['jt_p']:.1e})", fontsize=7.0)
    ax = fig.add_subplot(gs[0, 1]); lab(ax, "b")
    ms = [np.mean(s[y == c]) for c in range(5)]
    es = [np.std(s[y == c])/np.sqrt(max((y == c).sum(), 1)) for c in range(5)]
    ax.errorbar(range(5), ms, yerr=es, fmt="-o", ms=5, lw=1.5, c=PURPLE, capsize=3)
    ax.set_xticks(range(5)); ax.set_xticklabels(EN, fontsize=5.4, rotation=25, ha="right")
    ax.set_ylabel("Mean ± SE"); ax.set_title("Trend", fontsize=7.0)
    ax = fig.add_subplot(gs[0, 2]); lab(ax, "c")
    yd = sz[f"y_{DISC}"].astype(int); od = sz["oof"]
    C3 = ["#3C8D5A", "#E8C547", "#B23A48"]
    for c in range(3):
        v = od[yd == c]
        ax.scatter(rng.normal(c, 0.085, len(v)), v, s=12, c=C3[c], alpha=0.8, lw=0)
        ax.hlines(np.median(v), c-0.27, c+0.27, color="k", lw=1.4, zorder=5)
    ax.set_xticks(range(3)); ax.set_xticklabels(coh[DISC]["names"], fontsize=5.6,
                                                rotation=25, ha="right")
    ax.set_ylabel("Out-of-fold score")
    ax.set_title(f"Discovery ($\\rho$={R['disc_rho']:.2f})", fontsize=7.0)
    save(fig, "p4_fig05_cascade")


# ------------------------------------------------------------------ Fig 6 platforms
def fig6():
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.4))
    panels = [("GSE210995", "Organoid (EPIC)"), ("GSE199898", "FFPE (EPIC v2)")]
    rng = np.random.default_rng(5)
    for j, (g, tag) in enumerate(panels):
        ax = axes[j]; lab(ax, "ab"[j])
        if g not in VAL:
            continue
        y = sz[f"y_{g}"].astype(int); s = sz[f"S_{g}"]
        nm = coh[g]["names"]
        for c, col in [(0, "#4C9F70"), (1, "#B23A48")]:
            v = s[y == c]
            ax.scatter(rng.normal(c, 0.09, len(v)), v, s=14, c=col, alpha=0.8, lw=0)
            ax.hlines(np.median(v), c-0.28, c+0.28, color="k", lw=1.5, zorder=5)
        ax.set_xticks([0, 1]); ax.set_xticklabels(nm, fontsize=5.4, rotation=15, ha="center")
        ax.set_ylabel("Score")
        ax.set_title(f"{tag}\nAUROC {VAL[g]['auc']:.3f}", fontsize=7.0)
    ax = axes[2]; lab(ax, "c")
    labs, vals, cols = [], [], []
    for g, nm, c in [("GSE127857", "450K biopsy", ORANGE), ("GSE99553", "450K normal", RED),
                     ("GSE210995", "EPIC organoid", GREEN), ("GSE199898", "EPICv2 FFPE", PURPLE)]:
        if g in VAL:
            a = VAL[g].get("auc") or VAL[g]["contrasts"]["IM"]["auc"]
            labs.append(nm); vals.append(a); cols.append(c)
    ax.bar(np.arange(len(vals)), vals, color=cols, width=0.6)
    ax.axhline(0.5, ls=":", lw=0.9, c="k")
    for i, v in enumerate(vals):
        ax.text(i, v+0.02, f"{v:.2f}", ha="center", fontsize=5.8, fontweight="bold")
    ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, fontsize=5.0, rotation=30, ha="right")
    ax.set_ylim(0, 1.12); ax.set_ylabel("AUROC")
    ax.set_title("Across platforms and materials", fontsize=7.2)
    save(fig, "p4_fig06_platforms")


# ------------------------------------------------------------------ Fig 7 panel
def fig7():
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.3))
    ax = axes[0]; lab(ax, "a")
    sp = sz["sp_all"]
    ax.hist(sp, bins=90, color=GREY, alpha=0.8)
    ax.axvline(np.sort(sp)[-K], ls="--", lw=1.0, c=RED)
    ax.axvline(np.sort(sp)[K], ls="--", lw=1.0, c=BLUE)
    ax.set_yscale("log"); ax.set_xlabel("Spearman $\\rho$ with severity"); ax.set_ylabel("CpGs")
    ax.set_title("Monotone screen", fontsize=7.6)
    ax = axes[1]; lab(ax, "b")
    ks = sorted(int(x) for x in R["sweep_mean"])
    mu = [R["sweep_mean"][str(x)] for x in ks]; se = [R["sweep_se"][str(x)] for x in ks]
    ax.errorbar(ks, mu, yerr=se, fmt="-o", ms=3.5, lw=1.2, c=BLUE, capsize=2.5)
    kb = R["kbest"]
    ax.axhline(R["sweep_mean"][str(kb)]-R["sweep_se"][str(kb)], ls="--", lw=0.9, c=RED)
    ax.axvline(K, ls=":", lw=0.9, c="k")
    ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels(ks, fontsize=5.8)
    ax.set_xlabel("Markers per direction"); ax.set_ylabel("Nested-CV $\\rho$")
    ax.set_title("Marker-set size", fontsize=7.6)
    ax = axes[2]; lab(ax, "c")
    if XA and "context" in XA:
        ctx = XA["context"]["island"]
        order = [k for k in ["Island", "N_Shore", "S_Shore", "N_Shelf", "S_Shelf", "OpenSea"]
                 if k in ctx]
        x = np.arange(len(order))
        ax.bar(x-0.2, [ctx[k]["panel"]*100 for k in order], width=0.38, color=PURPLE, label="Panel")
        ax.bar(x+0.2, [ctx[k]["background"]*100 for k in order], width=0.38, color=GREY, label="Array")
        ax.set_xticks(x); ax.set_xticklabels(order, fontsize=5.0, rotation=35, ha="right")
        ax.set_ylabel("% of CpGs"); ax.set_title("CpG-island context", fontsize=7.6)
        ax.legend(frameon=False, fontsize=5.2, handlelength=1.0)
    save(fig, "p4_fig07_panel")


# ------------------------------------------------------------------ Fig 8 attribution
def fig8():
    if XA is None:
        return
    fig = plt.figure(figsize=(7.4, 3.5))
    gs = fig.add_gridspec(1, 3, wspace=0.6, width_ratios=[1.25, 1, 1])
    imp = np.array(XA["imp_d"]); sign = np.array(XA["sign"])
    o = np.argsort(-imp)[:18][::-1]
    ax = fig.add_subplot(gs[0, 0]); lab(ax, "a")
    cd = xz["contrib_d"]; bd = sz[f"bp_{DISC}"]
    rng = np.random.default_rng(1)
    for r, i in enumerate(o):
        v = cd[:, i]; x = bd[:, i]
        col = (x-x.min())/max(np.ptp(x), 1e-9)
        ax.scatter(v, rng.normal(r, 0.085, len(v)), c=col, cmap="coolwarm", s=4, alpha=0.8, lw=0)
    ax.set_yticks(range(len(o))); ax.set_yticklabels([SH[i] for i in o], fontsize=4.4)
    ax.axvline(0, lw=0.7, c="k"); ax.set_xlabel("Exact contribution")
    ax.set_title("Per-patient attribution", fontsize=7.4)
    sm = plt.cm.ScalarMappable(cmap="coolwarm"); sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.03)
    cb.set_ticks([0, 1]); cb.set_ticklabels(["low β", "high β"]); cb.ax.tick_params(labelsize=5.0)
    ax = fig.add_subplot(gs[0, 1]); lab(ax, "b")
    ax.barh(np.arange(len(o)), imp[o], color=[RED if sign[i] > 0 else BLUE for i in o], height=0.76)
    ax.set_yticks(range(len(o))); ax.set_yticklabels([SH[i] for i in o], fontsize=4.4)
    ax.set_xlabel("Mean |contribution|"); ax.set_title("Marker importance", fontsize=7.4)
    ax.legend(handles=[Line2D([], [], color=RED, lw=4, label="hyper"),
                       Line2D([], [], color=BLUE, lw=4, label="hypo")],
              frameon=False, fontsize=5.0, loc="lower right", handlelength=0.8)
    ax = fig.add_subplot(gs[0, 2]); lab(ax, "c")
    st = XA["stability"]
    gs_ = [g for g in st]
    ax.bar(np.arange(len(gs_)), [st[g] for g in gs_], color=TEAL, width=0.6)
    ax.set_xticks(range(len(gs_)))
    ax.set_xticklabels([g.replace("GSE", "") for g in gs_], fontsize=5.2, rotation=35, ha="right")
    ax.set_ylabel("Attribution transfer $\\rho$")
    ax.set_title("Transfer to each cohort", fontsize=7.4)
    save(fig, "p4_fig08_attribution")


# ------------------------------------------------------------------ Fig 9 transitions
def fig9():
    if XA is None or not XA.get("transitions"):
        return
    tr = XA["transitions"]; ks = list(tr); n = len(ks)
    fig = plt.figure(figsize=(7.4, 3.4))
    gs = fig.add_gridspec(1, n+1, wspace=0.8)
    for j, k in enumerate(ks):
        ax = fig.add_subplot(gs[0, j]); lab(ax, "abcde"[j])
        dc = np.array(tr[k]["dcontrib"]); db = np.array(tr[k]["dbeta"])
        o = np.argsort(-np.abs(dc))[:9][::-1]
        ax.barh(np.arange(len(o)), dc[o], color=[RED if db[i] > 0 else BLUE for i in o], height=0.74)
        ax.set_yticks(range(len(o))); ax.set_yticklabels([SH[i] for i in o], fontsize=4.2)
        ax.axvline(0, lw=0.8, c="k"); ax.set_xlabel("Δ contribution", fontsize=5.4)
        t = (k.replace(" -> ", "→").replace("Intestinal metaplasia", "IM")
             .replace("Non-atrophic gastritis", "NAG").replace("Atrophic gastritis", "AG"))
        ax.set_title(t, fontsize=5.8)
    ax = fig.add_subplot(gs[0, n]); lab(ax, "abcde"[n])
    Tn = xz["Tn"]
    C = np.eye(Tn.shape[0])
    for a in range(Tn.shape[0]):
        for b in range(Tn.shape[0]):
            C[a, b] = stats.spearmanr(Tn[a], Tn[b])[0]
    im = ax.imshow(C, cmap="RdYlBu_r", vmin=-0.3, vmax=1)
    for a in range(C.shape[0]):
        for b in range(C.shape[0]):
            ax.text(b, a, f"{C[a,b]:.2f}", ha="center", va="center", fontsize=5.0)
    sl = [k.replace(" -> ", "→").replace("Intestinal metaplasia", "IM")
          .replace("Non-atrophic gastritis", "NAG").replace("Atrophic gastritis", "AG")
          .replace("Normal", "Nml").replace("Carcinoma", "Ca") for k in ks]
    ax.set_xticks(range(len(sl))); ax.set_xticklabels(sl, fontsize=4.0, rotation=45, ha="right")
    ax.set_yticks(range(len(sl))); ax.set_yticklabels(sl, fontsize=4.0)
    ax.set_title("Steps differ", fontsize=6.4)
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.05)
    save(fig, "p4_fig09_transitions")


# ------------------------------------------------------------------ Fig 10 trust
def fig10():
    if XA is None:
        return
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.4))
    C = np.array(XA["concordance"]); nm = XA["method_names"]
    ax = axes[0]; lab(ax, "a")
    im = ax.imshow(C, cmap="RdYlBu_r", vmin=-0.3, vmax=1)
    for a in range(len(nm)):
        for b in range(len(nm)):
            ax.text(b, a, f"{C[a,b]:.2f}", ha="center", va="center", fontsize=4.8)
    ax.set_xticks(range(len(nm))); ax.set_xticklabels(nm, fontsize=4.4, rotation=45, ha="right")
    ax.set_yticks(range(len(nm))); ax.set_yticklabels(nm, fontsize=4.4)
    ax.set_title("Methods disagree", fontsize=7.4)
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    ax = axes[1]; lab(ax, "b")
    ax.bar([0, 1], [XA["exact_transfer_mean"], XA["shap_transfer_mean"]],
           color=[GREEN, RED], width=0.55)
    for i, v in enumerate([XA["exact_transfer_mean"], XA["shap_transfer_mean"]]):
        ax.text(i, v+0.02 if v > 0 else v-0.05, f"{v:.2f}", ha="center", fontsize=6.4,
                fontweight="bold")
    ax.axhline(0, lw=0.8, c="k")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Exact\n(working model)", "TreeSHAP\n(failing model)"], fontsize=5.4)
    ax.set_ylabel("Mean attribution transfer $\\rho$")
    ax.set_title("Stability is not validity", fontsize=7.0)
    ax = axes[2]; lab(ax, "c")
    abl = XA["ablation"]
    items = sorted(abl.items(), key=lambda kv: kv[1])[:12]
    ax.barh(np.arange(len(items)), [v for _, v in items], color=RED, height=0.74)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([k for k, _ in items], fontsize=4.6)
    ax.invert_yaxis(); ax.axvline(0, lw=0.8, c="k")
    ax.set_xlabel("$\\Delta$ mean external AUROC")
    ax.set_title("Necessity", fontsize=7.4)
    save(fig, "p4_fig10_trust")


# ------------------------------------------------------------------ Fig 11 heatmap
def fig11():
    if XA is None:
        return
    gs_ = [DISC, "GSE127857", "GSE99553"]
    gs_ = [g for g in gs_ if g in COH]
    fig, axes = plt.subplots(1, len(gs_), figsize=(7.4, 3.3),
                             gridspec_kw={"wspace": 0.45})
    imp = np.array(XA["imp_d"]); gi = np.argsort(-imp)[:18]
    for j, g in enumerate(gs_):
        ax = axes[j]; lab(ax, "abc"[j])
        B = sz[f"bp_{g}"]; y = sz[f"y_{g}"].astype(int)
        nms = coh[g]["names"]
        o = np.argsort(y); Mx = B[np.ix_(o, gi)].T
        im = ax.imshow(Mx, cmap="RdYlBu_r", aspect="auto", vmin=0, vmax=1)
        ax.set_yticks(range(len(gi)))
        ax.set_yticklabels([SH[i] for i in gi], fontsize=4.2 if j == 0 else 0.1)
        if j: ax.set_yticklabels([])
        b = np.cumsum([(y == c).sum() for c in range(len(nms))])
        for x in b[:-1]:
            ax.axvline(x-0.5, color="k", lw=0.8)
        cent = np.concatenate([[0], b[:-1]]) + np.diff(np.concatenate([[0], b]))/2
        ax.set_xticks(cent)
        ax.set_xticklabels([n[:9] for n in nms], fontsize=4.6, rotation=35, ha="right")
        ax.set_title(g, fontsize=7.0)
    save(fig, "p4_fig11_heatmap")



# ------------------------------------------------------------------ Fig 12 benchmark / DCA / mechanism
def fig12():
    if BM is None:
        return
    fig = plt.figure(figsize=(7.4, 2.8))
    gs = fig.add_gridspec(1, 3, wspace=0.46, width_ratios=[1.3, 1, 1])

    ax = fig.add_subplot(gs[0, 0]); lab(ax, "a")
    ks = list(BM["benchmark"]); x = np.arange(len(ks))
    o = [BM["benchmark"][k]["ours"] for k in ks]
    l = [BM["benchmark"][k]["lit"] for k in ks]
    rm = [BM["benchmark"][k]["rand_mean"] for k in ks]
    r95 = [BM["benchmark"][k]["rand_p95"] for k in ks]
    ax.bar(x - 0.22, o, width=0.4, color=BLUE, label="Derived panel")
    ax.bar(x + 0.22, l, width=0.4, color=ORANGE, label="Published markers")
    for i in range(len(ks)):
        ax.plot([i - 0.45, i + 0.45], [rm[i]] * 2, color=GREY, lw=1.0, ls="-")
        ax.plot([i - 0.45, i + 0.45], [r95[i]] * 2, color=RED, lw=1.0, ls="--")
    ax.axhline(0.5, ls=":", lw=0.8, c="k")
    ax.set_xticks(x)
    ax.set_xticklabels([k.replace(" vs ", "\nvs ").replace(" (FFPE)", "\n(FFPE)")
                        for k in ks], fontsize=4.8)
    ax.set_ylim(0.4, 1.0); ax.set_ylabel("AUROC")
    ax.set_title("Against published markers", fontsize=7.4)
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=4, label="Derived panel"),
                       Line2D([], [], color=ORANGE, lw=4, label="Published markers"),
                       Line2D([], [], color=GREY, lw=1.2, label="random mean"),
                       Line2D([], [], color=RED, lw=1.2, ls="--", label="random 95th pct")],
              frameon=False, fontsize=4.6, loc="upper right", handlelength=1.2)

    ax = fig.add_subplot(gs[0, 1]); lab(ax, "b")
    for (nm, d), c in zip(BM["dca"].items(), [RED, PURPLE]):
        t = np.array(d["thresholds"])
        ax.plot(t, d["model"], lw=1.5, c=c,
                label=("risk cohort" if "case" in nm else "FFPE cohort"))
        ax.plot(t, d["treat_all"], lw=0.9, ls="--", c=c, alpha=0.5)
    ax.axhline(0, lw=0.9, c="k")
    ax.set_ylim(-0.08, 0.32); ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.set_title("Decision curves", fontsize=7.4)
    ax.legend(frameon=False, fontsize=5.0, handlelength=1.2)

    ax = fig.add_subplot(gs[0, 2]); lab(ax, "c")
    M = BM["mechanism"]
    px = np.array([p[2] for p in M["points"]]); py = np.array([p[3] for p in M["points"]])
    ax.scatter(px, py, s=44, c=PURPLE, zorder=4, lw=0)
    xs = np.linspace(0, max(px) * 1.1, 50)
    ax.plot(xs, M["slope"] * xs + M["intercept"], ls="--", lw=1.1, c=GREY)
    SHORTN = {"normal vs carcinoma": "carcinoma", "normal vs IM": "metaplasia",
              "cancer case vs control": "risk", "normal vs cancer (FFPE)": "FFPE cancer"}
    for (g, nm, a, b) in M["points"]:
        ax.annotate(SHORTN.get(nm, nm[:12]), (a, b), fontsize=4.8,
                    xytext=(4, -5), textcoords="offset points")
    ax.axhline(0, lw=0.8, c="k")
    ax.set_xlabel("Batch offset (× disease effect)")
    ax.set_ylabel("AUROC gain from contrast")
    ax.set_title(f"Mechanism (r = {M['pearson'][0]:.3f}, p = {M['pearson'][1]:.3f})",
                 fontsize=7.0)
    save(fig, "p4_fig12_benchmark")



for fn in [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10, fig11, fig12]:
    try:
        fn()
    except Exception as e:
        print("  FAILED", fn.__name__, type(e).__name__, e)
print("figures done", flush=True)
