"""Step 6 - benchmarking, clinical utility and the mechanism test.

Three analyses a reviewer will reasonably demand and the study so far lacks:

  1. BENCHMARK. Does the derived panel beat methylation markers already published for
     gastric cancer, scored identically, and a size-matched random panel?
  2. CLINICAL UTILITY. Decision-curve analysis: is there a range of risk thresholds over
     which acting on the score beats treating everyone or no one?
  3. MECHANISM. The contrast is claimed to work by cancelling a shared offset. If so its
     advantage over the absolute representation must scale with the size of that offset.
"""
import json, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

W, SEED = "work4", 42
R = json.load(open(f"{W}/results.json"))
INFO = json.load(open(f"{W}/cohorts.json"))
coh = INFO["cohorts"]
z = np.load(f"{W}/meth5.npz", allow_pickle=True)
sz = np.load(f"{W}/scores.npz", allow_pickle=True)
probes = np.array([str(p) for p in z["probes"]])
genes = np.array([str(g) for g in z["genes"]])
island = np.array([str(x) for x in z["island"]])
DISC, CAS, RSK, FFP = "GSE103186", "GSE127857", "GSE99553", "GSE199898"
B = {g: z[f"beta_{g}"].astype(np.float32) for g in coh}
Y = {g: z[f"y_{g}"].astype(int) for g in coh}
K = R["kstar"]

# ------------------------------------------------------------ 1. benchmark
# Loci repeatedly reported as methylated in gastric carcinogenesis and in
# methylation-based gastric cancer risk markers.
LIT = ["CDH1", "RUNX3", "MLH1", "CDKN2A", "APC", "DAPK1", "TIMP3", "MGMT", "RASSF1A",
       "GSTP1", "EMX1", "NKX6-1", "SFRP1", "SFRP2", "WIF1", "CHFR", "PCDH10", "ZNF382",
       "TFPI2", "MINT25", "LOX", "THBD", "P2RX7", "FLNC", "HAND1", "THBS1"]
lit_idx = np.where(np.isin(genes, LIT) & (island == "Island"))[0]
print(f"literature panel: {len(lit_idx):,} island CpGs across "
      f"{len(set(genes[lit_idx]))} of {len(LIT)} named genes", flush=True)

HY, HO = sz["HY"], sz["HO"]
PANEL = sz["PANEL"]
ours = {g: B[g][:, HY].mean(1) - B[g][:, HO].mean(1) for g in coh}
lit = {g: B[g][:, lit_idx].mean(1) for g in coh}          # mean hypermethylation
rng = np.random.default_rng(SEED)
rand_sets = [rng.choice(len(probes), 2 * K, replace=False) for _ in range(200)]

TESTS = [(CAS, 4, "normal vs carcinoma"), (CAS, 3, "normal vs IM"),
         (RSK, 1, "cancer case vs control"), (FFP, 1, "normal vs cancer (FFPE)")]


def auc_for(score, g, pos):
    y = Y[g]
    m = np.isin(y, [0, pos])
    return float(roc_auc_score((y[m] == pos).astype(int), score[m]))


bench = {}
print("\nBENCHMARK  (AUROC)")
print(f"  {'test':28s} {'ours':>7s} {'literature':>11s} {'random mean':>12s} {'rand p95':>9s}")
for g, pos, nm in TESTS:
    a_o = auc_for(ours[g], g, pos)
    a_l = auc_for(lit[g], g, pos)
    # a random panel is scored the same way: half as hyper, half as hypo
    ra = []
    for s in rand_sets:
        sc = B[g][:, s[:K]].mean(1) - B[g][:, s[K:]].mean(1)
        a = auc_for(sc, g, pos)
        ra.append(max(a, 1 - a))          # direction-agnostic, the fair null
    bench[nm] = dict(ours=a_o, lit=a_l, rand_mean=float(np.mean(ra)),
                     rand_p95=float(np.percentile(ra, 95)),
                     p_vs_random=float((np.sum(np.array(ra) >= a_o) + 1) / (len(ra) + 1)))
    print(f"  {nm:28s} {a_o:7.3f} {a_l:11.3f} {np.mean(ra):12.3f} "
          f"{np.percentile(ra,95):9.3f}")

# ------------------------------------------------------------ 2. decision curves
def net_benefit(y, p, t):
    pred = p >= t
    tp = float(np.sum(pred & (y == 1))); fp = float(np.sum(pred & (y == 0)))
    n = len(y)
    return tp / n - (fp / n) * (t / (1 - t))


dca = {}
for g, pos, nm in [(RSK, 1, "cancer case vs control"), (FFP, 1, "normal vs cancer (FFPE)")]:
    y = Y[g]
    m = np.isin(y, [0, pos])
    yy = (y[m] == pos).astype(int)
    s = ours[g][m].reshape(-1, 1)
    # the score is fixed from discovery; only its mapping to probability is fitted here,
    # out of fold, which is what a deployment calibration step would do
    p = np.zeros(len(yy))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(s, yy):
        p[te] = LogisticRegression().fit(s[tr], yy[tr]).predict_proba(s[te])[:, 1]
    ths = np.linspace(0.05, 0.75, 71)
    nb = [net_benefit(yy, p, t) for t in ths]
    allp = [net_benefit(yy, np.ones(len(yy)), t) for t in ths]
    gain = [a - max(b, 0) for a, b in zip(nb, allp)]
    pos_range = [float(ths[i]) for i, v in enumerate(gain) if v > 0]
    dca[nm] = dict(thresholds=ths.tolist(), model=nb, treat_all=allp,
                   prevalence=float(yy.mean()),
                   useful_from=min(pos_range) if pos_range else None,
                   useful_to=max(pos_range) if pos_range else None,
                   auc_calibrated=float(roc_auc_score(yy, p)))
    print(f"\nDECISION CURVE  {nm}: prevalence {yy.mean():.2f}, "
          f"net benefit exceeds both defaults for thresholds "
          f"{dca[nm]['useful_from']}–{dca[nm]['useful_to']}")

# ------------------------------------------------------------ 3. mechanism test
pts = []
for g, pos, nm in TESTS:
    if g == DISC:
        continue
    key = {CAS: "contrasts", RSK: None, FFP: None}[g]
    a_o = auc_for(ours[g], g, pos)
    s1 = sz[f"S1_{g}"]
    a_1 = auc_for(s1, g, pos)
    pts.append((g, nm, R["batch"][g]["ratio"], a_o - a_1))
print("\nMECHANISM: does the contrast's advantage scale with the batch offset?")
print(f"  {'test':28s} {'offset':>7s} {'gain':>7s}")
for g, nm, r_, d in pts:
    print(f"  {nm:28s} {r_:7.2f} {d:+7.3f}")
x = np.array([p[2] for p in pts]); yv = np.array([p[3] for p in pts])
rho = stats.spearmanr(x, yv); pear = stats.pearsonr(x, yv)
sl, ic = np.polyfit(x, yv, 1)
print(f"  Spearman rho = {rho[0]:+.3f} (p = {rho[1]:.3f});  "
      f"Pearson r = {pear[0]:+.3f} (p = {pear[1]:.3f});  slope = {sl:+.3f}")

json.dump({"benchmark": bench, "lit_genes": sorted(set(genes[lit_idx].tolist())),
           "lit_n": int(len(lit_idx)), "dca": dca,
           "mechanism": {"points": [[g, nm, float(r_), float(d)] for g, nm, r_, d in pts],
                         "spearman": [float(rho[0]), float(rho[1])],
                         "pearson": [float(pear[0]), float(pear[1])],
                         "slope": float(sl), "intercept": float(ic)}},
          open(f"{W}/benchmark.json", "w"), indent=2)
print("\nsaved work4/benchmark.json", flush=True)
