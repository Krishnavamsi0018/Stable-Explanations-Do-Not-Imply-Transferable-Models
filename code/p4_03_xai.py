"""Step 3 - explainability across five cohorts.

The contrast score is additive, so a CpG's contribution to a patient's score is exact.
That makes four questions answerable without approximation:

  1. Which CpGs carry the score, and in what genomic context?
  2. Does that attribution transfer to each of the four validation cohorts?
  3. Which CpGs distinguish cancer cases from controls in histologically NORMAL mucosa,
     i.e. which markers carry risk rather than lesion?
  4. Which CpGs drive each adjacent transition of the cascade?

A fifth question is asked of the method rather than the data: does attribution computed
on a model that fails to transfer look any less stable than attribution computed on one
that works?
"""
import collections, json, sys, warnings, numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
import shap

W, SEED = "work4", 42
R = json.load(open(f"{W}/results.json"))
INFO = json.load(open(f"{W}/cohorts.json"))
coh = INFO["cohorts"]
sz = np.load(f"{W}/scores.npz", allow_pickle=True)
mz = np.load(f"{W}/meth5.npz", allow_pickle=True)
DISC = "GSE103186"
COH = list(coh)
K = R["kstar"]
PP = np.array([str(x) for x in sz["probes_panel"]])
PG = np.array([str(x) for x in sz["genes_panel"]])
LBL = [f"{g}" if g else p for p, g in zip(PP, PG)]
sign = np.array([1.0] * K + [-1.0] * K)
Bp = {g: sz[f"bp_{g}"].astype(np.float64) for g in COH}
Y = {g: sz[f"y_{g}"].astype(int) for g in COH}
print(f"panel {len(PP)} CpGs ({K} hyper + {K} hypo) across {len(COH)} cohorts", flush=True)

# ---------------------------------------------------------- exact attribution
ref = Bp[DISC].mean(0)
contrib = {g: (Bp[g] - ref) * sign / K for g in COH}
s_chk = contrib[DISC].sum(1)
assert np.allclose(s_chk, sz[f"S_{DISC}"] - (ref * sign / K).sum(), atol=1e-6)
print("exact additivity verified", flush=True)

imp_d = np.abs(contrib[DISC]).mean(0)
order = np.argsort(-imp_d)
print("\ntop markers by mean |contribution|:")
for i in order[:12]:
    print(f"   {LBL[i]:14s} {PP[i]:12s} {imp_d[i]:.5f}  "
          f"{'hyper' if sign[i] > 0 else 'hypo'}")

stability = {}
for g in COH:
    if g == DISC:
        continue
    stability[g] = float(stats.spearmanr(imp_d, np.abs(contrib[g]).mean(0))[0])
print("\nattribution transfer (exact contributions):")
for g, v in stability.items():
    print(f"   {g:10s} rho = {v:+.3f}")

# direction replication per cohort, where a severity axis exists
dirrep = {}
rd = np.array([stats.spearmanr(Bp[DISC][:, j], Y[DISC])[0] for j in range(len(PP))])
for g in COH:
    if g == DISC or len(np.unique(Y[g])) < 2:
        continue
    re_ = np.array([stats.spearmanr(Bp[g][:, j], Y[g])[0] for j in range(len(PP))])
    dirrep[g] = float(np.mean(np.sign(rd) == np.sign(re_)))
    print(f"   {g:10s} direction replicates for {dirrep[g]*100:.0f}% of markers")

# ---------------------------------------------------------- SHAP on the failing model
clip = lambda X: np.clip(X, 0.01, 0.99)
Md = np.log2(clip(Bp[DISC]) / (1 - clip(Bp[DISC])))
mu, sd = Md.mean(0), Md.std(0); sd[sd < 1e-9] = 1e-9
Zd = (Md - mu) / sd
gb = XGBClassifier(random_state=SEED, n_estimators=200, learning_rate=0.1, max_depth=2,
                   eval_metric="mlogloss", tree_method="hist", verbosity=0,
                   n_jobs=1).fit(Zd, Y[DISC])


def shap3(m, X):
    v = shap.TreeExplainer(m).shap_values(X)
    if isinstance(v, list):
        v = np.stack(v, axis=-1)
    return v if v.ndim == 3 else v[:, :, None]


sh_d = np.abs(shap3(gb, Zd)).mean(0).mean(1)
shap_stab = {}
for g in COH:
    if g == DISC:
        continue
    Mg = np.log2(clip(Bp[g]) / (1 - clip(Bp[g])))
    sh_g = np.abs(shap3(gb, (Mg - mu) / sd)).mean(0).mean(1)
    shap_stab[g] = float(stats.spearmanr(sh_d, sh_g)[0])
ex_mean = float(np.mean(list(stability.values())))
sh_mean = float(np.mean(list(shap_stab.values())))
print(f"\nmean attribution transfer: exact {ex_mean:+.3f} | TreeSHAP on failing model "
      f"{sh_mean:+.3f}", flush=True)

# ---------------------------------------------------------- risk-specific markers
risk = {}
g = "GSE99553"
if g in COH and len(np.unique(Y[g])) == 2:
    a, b = Bp[g][Y[g] == 0], Bp[g][Y[g] == 1]
    db = b.mean(0) - a.mean(0)
    dc = db * sign / K
    pv = np.array([stats.mannwhitneyu(a[:, j], b[:, j], alternative="two-sided")[1]
                   for j in range(len(PP))])
    o = np.argsort(pv)
    risk = dict(dbeta=db.tolist(), dcontrib=dc.tolist(), p=pv.tolist(),
                delta_score=float(dc.sum()),
                top=[{"marker": LBL[i], "probe": PP[i], "dbeta": float(db[i]),
                      "p": float(pv[i])} for i in o[:12]])
    print(f"\nRISK markers (cancer case vs control, histologically normal mucosa):")
    for d in risk["top"][:8]:
        print(f"   {d['marker']:14s} Δβ {d['dbeta']:+.4f}  p = {d['p']:.4f}")
    print(f"   summed Δ score = {risk['delta_score']:+.4f}")

# ---------------------------------------------------------- transition attribution
trans = {}
g = "GSE127857"
if g in COH:
    EN = coh[g]["names"]
    y = Y[g]
    for t in range(len(EN) - 1):
        m = np.isin(y, [t, t + 1])
        if m.sum() < 12 or len(np.unique(y[m])) < 2:
            continue
        a, b = Bp[g][y == t], Bp[g][y == t + 1]
        db = b.mean(0) - a.mean(0)
        trans[f"{EN[t]} -> {EN[t+1]}"] = dict(
            dbeta=db.tolist(), dcontrib=(db * sign / K).tolist(), n=int(m.sum()),
            delta_score=float((db * sign / K).sum()))
    ks = list(trans)
    T = np.array([np.abs(trans[k]["dcontrib"]) for k in ks]) if ks else np.zeros((0, len(PP)))
    Tn = T / np.maximum(T.sum(1, keepdims=True), 1e-12) if len(T) else T
    print("\ntransition profiles:")
    for k in ks:
        print(f"   {k:46s} n={trans[k]['n']:3d} Δscore {trans[k]['delta_score']:+.4f}")
    if len(ks) >= 2:
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                print(f"      rho({ks[i][:18]:18s}, {ks[j][:18]:18s}) = "
                      f"{stats.spearmanr(Tn[i], Tn[j])[0]:+.3f}")
else:
    T = Tn = np.zeros((0, len(PP)))

# ---------------------------------------------------------- concordance
rf = RandomForestClassifier(n_estimators=600, random_state=SEED, n_jobs=-1).fit(Zd, Y[DISC])
perm = permutation_importance(gb, Zd, Y[DISC], n_repeats=30, random_state=SEED,
                              scoring="accuracy").importances_mean
methods = {"Exact contribution": imp_d, "TreeSHAP": sh_d, "Permutation": perm,
           "Impurity gain (RF)": rf.feature_importances_,
           "|Spearman| severity": np.abs(rd)}
names = list(methods)
C = np.eye(len(names))
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        C[i, j] = C[j, i] = stats.spearmanr(methods[names[i]], methods[names[j]])[0]
print("\nattribution-method concordance:")
for i in range(len(names)):
    print(f"   {names[i]:22s} " + " ".join(f"{C[i,j]:5.2f}" for j in range(len(names))))

# ---------------------------------------------------------- ablation
def ext_auc(keep):
    out = []
    for g, pos in [("GSE127857", 4), ("GSE99553", 1), ("GSE210995", 1), ("GSE199898", 1)]:
        if g not in COH:
            continue
        y = Y[g]
        m = np.isin(y, [0, pos]) if g == "GSE127857" else np.ones(len(y), bool)
        if len(np.unique(y[m])) < 2:
            continue
        s = (Bp[g][:, keep] * sign[keep]).sum(1) / K
        out.append(roc_auc_score((y[m] == pos).astype(int), s[m]))
    return float(np.mean(out))


base = ext_auc(list(range(len(PP))))
abl = {}
for i in range(len(PP)):
    abl[LBL[i]] = float(ext_auc([j for j in range(len(PP)) if j != i]) - base)
worst = sorted(abl.items(), key=lambda kv: kv[1])[:8]
print(f"\nleave-one-out (mean external AUROC, base {base:.3f}):")
for k, v in worst:
    print(f"   {k:14s} {v:+.4f}")

# ---------------------------------------------------------- genomic context
ctx = {}
for nm, key in [("island", "island"), ("region", "region")]:
    blank = "OpenSea" if nm == "island" else "Intergenic"
    pc = collections.Counter([str(x) if str(x) else blank for x in sz[f"{key}_panel"]])
    bg = collections.Counter([str(x) if str(x) else blank for x in sz[f"{key}_all"]])
    tp, tb = sum(pc.values()), sum(bg.values())
    ctx[nm] = {k: {"panel": pc.get(k, 0) / tp, "background": bg.get(k, 0) / tb}
               for k in set(list(pc) + list(bg))}
print("\nCpG-island context:")
for k, v in sorted(ctx["island"].items(), key=lambda kv: -kv[1]["panel"]):
    print(f"   {k:10s} panel {v['panel']*100:5.1f}%  array {v['background']*100:5.1f}%")

json.dump({"labels": LBL, "probes": PP.tolist(), "genes": PG.tolist(),
           "sign": sign.tolist(), "imp_d": imp_d.tolist(),
           "stability": stability, "shap_stability": shap_stab,
           "exact_transfer_mean": ex_mean, "shap_transfer_mean": sh_mean,
           "direction_replication": dirrep, "risk": risk, "transitions": trans,
           "method_names": names, "concordance": C.tolist(),
           "ablation": abl, "base_auc": base, "context": ctx},
          open(f"{W}/xai.json", "w"), indent=2)
np.savez_compressed(f"{W}/xai.npz", imp_d=imp_d, sh_d=sh_d, perm=perm, C=C, T=T, Tn=Tn,
                    rd=rd, sign=sign, **{f"contrib_{g}": contrib[g] for g in COH},
                    contrib_d=contrib[DISC])
print("\nsaved work4/xai.json", flush=True)
