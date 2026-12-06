"""Step 2 - derive the score on discovery, test it on four cohorts.

Markers come from the discovery cohort alone. Every validation cohort is scored once,
with the marker sets and the reference statistics frozen. The four validations differ
deliberately in what they stress:

  GSE127857  ordering across the full Correa cascade, including two unseen stages
  GSE99553   RISK: histologically normal mucosa, cancer cases against matched controls
  GSE210995  cross-platform (EPIC) and epithelium-only (organoid)
  GSE199898  cross-platform (EPIC v2) and archival FFPE material
"""
import json, warnings, numpy as np
warnings.filterwarnings("ignore")
from scipy import stats
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

W, SEED = "work4", 42
z = np.load(f"{W}/meth5.npz", allow_pickle=True)
info = json.load(open(f"{W}/cohorts.json"))["cohorts"]
probes = np.array([str(p) for p in z["probes"]])
genes = np.array([str(g) for g in z["genes"]])
COH = [g for g in info]
B = {g: z[f"beta_{g}"].astype(np.float32) for g in COH}
Y = {g: z[f"y_{g}"].astype(int) for g in COH}
DISC = "GSE103186"
print(f"{len(probes):,} CpGs | " + " ".join(f"{g}:{B[g].shape[0]}" for g in COH), flush=True)

clip = lambda X: np.clip(X, 0.01, 0.99)
M = {g: np.log2(clip(B[g]) / (1 - clip(B[g]))).astype(np.float32) for g in COH}


def frank(X):
    o = np.argsort(X, axis=0)
    r = np.empty_like(o, dtype=np.float32)
    n, G = X.shape
    r[o, np.arange(G)] = np.arange(n, dtype=np.float32)[:, None]
    return r


def spearman_all(X, y):
    R, ry = frank(X), stats.rankdata(y).astype(np.float32)
    Rc, rc = R - R.mean(0), ry - ry.mean()
    return np.nan_to_num(Rc.T @ rc / np.maximum(
        np.sqrt((Rc ** 2).sum(0) * (rc ** 2).sum()), 1e-9))


contrast = lambda Bm, hy, ho: Bm[:, hy].mean(1) - Bm[:, ho].mean(1)

# ---------------------------------------------------------------- marker-set size
v = M[DISC].var(0)
PRE = np.argsort(-v)[:60000]
KS = [15, 25, 50, 100, 200]
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=SEED)
sweep = {k: [] for k in KS}
yd = Y[DISC]
for tr, te in cv.split(M[DISC], yd):
    sp = spearman_all(M[DISC][np.ix_(tr, PRE)], yd[tr])
    for k in KS:
        hy, ho = PRE[np.argsort(-sp)[:k]], PRE[np.argsort(sp)[:k]]
        sweep[k].append(float(stats.spearmanr(contrast(B[DISC][te], hy, ho), yd[te])[0]))
mu_k = {k: float(np.nanmean(x)) for k, x in sweep.items()}
se_k = {k: float(np.nanstd(x) / np.sqrt(len(x))) for k, x in sweep.items()}
kb = max(mu_k, key=mu_k.get)
K = min([k for k in KS if mu_k[k] >= mu_k[kb] - se_k[kb]])
print("\nnested CV for marker-set size:")
for k in KS:
    print(f"   k={k:4d}  rho {mu_k[k]:.3f} +- {se_k[k]:.3f}")
print(f"   one-SE rule -> k* = {K}", flush=True)

sp_all = spearman_all(M[DISC][:, PRE], yd)
HY, HO = PRE[np.argsort(-sp_all)[:K]], PRE[np.argsort(sp_all)[:K]]
PANEL = np.concatenate([HY, HO])
S = {g: contrast(B[g], HY, HO) for g in COH}
print(f"\npanel: {K} hyper + {K} hypo", flush=True)

# out-of-fold discovery score
oof = np.zeros(len(yd))
for tr, te in cv.split(M[DISC], yd):
    sp = spearman_all(M[DISC][np.ix_(tr, PRE)], yd[tr])
    oof[te] += contrast(B[DISC][te], PRE[np.argsort(-sp)[:K]], PRE[np.argsort(sp)[:K]])
oof /= 4.0
disc_rho = float(stats.spearmanr(oof, yd)[0])
print(f"discovery out-of-fold rho = {disc_rho:.3f}", flush=True)

# ---------------------------------------------------------------- R1 baseline
mu, sd = M[DISC][:, PANEL].mean(0), M[DISC][:, PANEL].std(0)
sd[sd < 1e-9] = 1e-9
gb = GradientBoostingClassifier(random_state=SEED, n_estimators=200, learning_rate=0.1,
                                max_depth=2).fit((M[DISC][:, PANEL] - mu) / sd, yd)
S1 = {g: gb.predict_proba((M[g][:, PANEL] - mu) / sd) @ np.arange(3) for g in COH}


def boot(y, s, n=4000, seed=1):
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        out.append(roc_auc_score(y[i], s[i]))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def jt(groups, n_perm=5000, seed=0):
    def J(gs):
        t = 0
        for i in range(len(gs)):
            for j in range(i + 1, len(gs)):
                a, b = gs[i][:, None], gs[j][None, :]
                t += (a < b).sum() + 0.5 * (a == b).sum()
        return t
    obs = J(groups); allv = np.concatenate(groups); sz = [len(g) for g in groups]
    rng = np.random.default_rng(seed); c = 0
    for _ in range(n_perm):
        p = rng.permutation(allv); o, s0 = [], 0
        for n in sz:
            o.append(p[s0:s0 + n]); s0 += n
        if J(o) >= obs:
            c += 1
    return float(obs), float((c + 1) / (n_perm + 1))


# ---------------------------------------------------------------- validations
VAL = {}
print("\n" + "=" * 78)

# (1) cascade
g = "GSE127857"
if g in COH:
    y, s, s1 = Y[g], S[g], S1[g]
    rows = {}
    for nm, pos in [("IM", 3), ("carcinoma", 4), ("gastritis", 1)]:
        m = np.isin(y, [0, pos])
        rows[nm] = dict(auc=float(roc_auc_score((y[m] == pos).astype(int), s[m])),
                        ci=boot((y[m] == pos).astype(int), s[m]),
                        auc_R1=float(roc_auc_score((y[m] == pos).astype(int), s1[m])))
    Jv, Jp = jt([s[y == c] for c in range(5)])
    rr = stats.spearmanr(s, y)
    VAL[g] = dict(kind="cascade", rho=float(rr[0]), p=float(rr[1]), jt_p=Jp,
                  rho_R1=float(stats.spearmanr(s1, y)[0]), contrasts=rows,
                  stage_means=[float(s[y == c].mean()) for c in range(5)],
                  stage_n=[int((y == c).sum()) for c in range(5)])
    print(f"{g} CASCADE  rho {rr[0]:+.3f} (R1 {VAL[g]['rho_R1']:+.3f})  JT p {Jp:.1e}")
    for nm, d in rows.items():
        print(f"   normal vs {nm:10s} AUROC {d['auc']:.3f} "
              f"({d['ci'][0]:.3f}-{d['ci'][1]:.3f})   R1 {d['auc_R1']:.3f}")

# (2) RISK: cases vs controls in histologically normal mucosa
g = "GSE99553"
if g in COH:
    y, s, s1 = Y[g], S[g], S1[g]
    auc = float(roc_auc_score(y, s)); ci = boot(y, s)
    u = stats.mannwhitneyu(s[y == 1], s[y == 0], alternative="greater")
    d = ((s[y == 1].mean() - s[y == 0].mean())
         / np.sqrt(((len(s[y == 1]) - 1) * s[y == 1].var(ddof=1)
                    + (len(s[y == 0]) - 1) * s[y == 0].var(ddof=1))
                   / (len(s) - 2)))
    VAL[g] = dict(kind="risk", auc=auc, ci=ci, auc_R1=float(roc_auc_score(y, s1)),
                  p=float(u[1]), cohens_d=float(d),
                  mean_case=float(s[y == 1].mean()), mean_ctrl=float(s[y == 0].mean()))
    print(f"\n{g} RISK  cases vs controls (normal mucosa)  AUROC {auc:.3f} "
          f"({ci[0]:.3f}-{ci[1]:.3f})  R1 {VAL[g]['auc_R1']:.3f}")
    print(f"   Mann-Whitney p = {u[1]:.4f}   Cohen's d = {d:+.3f}")
    if f"hp_{g}" in z:
        hp = np.array([str(x) for x in z[f"hp_{g}"]])
        VAL[g]["hp"] = {}
        print("   by H. pylori status:")
        for lev in sorted(set(hp)):
            m = hp == lev
            if len(np.unique(y[m])) > 1:
                a = float(roc_auc_score(y[m], s[m]))
                VAL[g]["hp"][lev] = dict(n=int(m.sum()), auc=a,
                                         mean=float(s[m].mean()))
                print(f"      {lev:16s} n={m.sum():3d}  AUROC {a:.3f}  mean score {s[m].mean():+.3f}")
        groups = [s[hp == lev] for lev in ["Negative", "Past infection", "Positive"]
                  if (hp == lev).sum()]
        if len(groups) == 3:
            Jv2, Jp2 = jt(groups)
            VAL[g]["hp_trend_p"] = Jp2
            print(f"      trend across H. pylori strata: JT p = {Jp2:.4f}")

# (3,4) binary cross-platform cohorts
for g, pos, kind in [("GSE210995", 1, "organoid"), ("GSE199898", 1, "ffpe")]:
    if g not in COH:
        continue
    y, s, s1 = Y[g], S[g], S1[g]
    auc = float(roc_auc_score(y, s)); ci = boot(y, s)
    VAL[g] = dict(kind=kind, auc=auc, ci=ci, auc_R1=float(roc_auc_score(y, s1)),
                  p=float(stats.mannwhitneyu(s[y == 1], s[y == 0],
                                             alternative="greater")[1]),
                  n=[int((y == 0).sum()), int((y == 1).sum())])
    print(f"\n{g} {kind.upper():9s} {info[g]['names'][0]} vs {info[g]['names'][1]}  "
          f"AUROC {auc:.3f} ({ci[0]:.3f}-{ci[1]:.3f})   R1 {VAL[g]['auc_R1']:.3f}")

# ---------------------------------------------------------------- batch quantification
print("\n" + "=" * 78)
print("batch shift at the SAME biological stage, relative to the disease effect")
ref_norm = B[DISC][Y[DISC] == 0][:, PANEL].mean(0)
eff = np.abs(B[DISC][Y[DISC] == 2][:, PANEL].mean(0) - ref_norm).mean()
batch = {}
for g in COH:
    if g == DISC:
        continue
    nm = B[g][Y[g] == 0][:, PANEL].mean(0)
    sh = float(np.abs(nm - ref_norm).mean())
    batch[g] = dict(shift=sh, ratio=float(sh / eff))
    print(f"   {g:10s} shift {sh:.3f}   ratio to disease effect {sh/eff:.2f}")
batch["_effect"] = float(eff)

json.dump({"kstar": int(K), "kbest": int(kb), "sweep_mean": mu_k, "sweep_se": se_k,
           "disc_rho": disc_rho,
           "hyper_probes": [str(probes[i]) for i in HY],
           "hypo_probes": [str(probes[i]) for i in HO],
           "hyper_genes": [str(genes[i]) for i in HY],
           "hypo_genes": [str(genes[i]) for i in HO],
           "validations": VAL, "batch": batch},
          open(f"{W}/results.json", "w"), indent=2)
np.savez_compressed(f"{W}/scores.npz", HY=HY, HO=HO, PANEL=PANEL, PRE=PRE,
                    sp_all=sp_all, oof=oof,
                    **{f"S_{g}": S[g] for g in COH},
                    **{f"S1_{g}": S1[g] for g in COH},
                    **{f"y_{g}": Y[g] for g in COH},
                    **{f"bp_{g}": B[g][:, PANEL] for g in COH},
                    probes_panel=probes[PANEL], genes_panel=genes[PANEL],
                    island_panel=np.array([str(x) for x in z["island"]])[PANEL],
                    region_panel=np.array([str(x) for x in z["region"]])[PANEL],
                    island_all=z["island"], region_all=z["region"])
print("\nsaved work4/results.json", flush=True)
