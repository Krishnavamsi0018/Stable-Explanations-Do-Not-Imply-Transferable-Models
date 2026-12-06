"""Verify that the supplementary matrix columns of GSE199898 correspond, in order, to the
GSM accessions of its series matrix.

The supplementary file labels columns only "SAMPLE 1..164". Assuming they follow GSM order
would be a guess. Methylation-predicted sex provides an independent check: Y-chromosome
probes carry real signal in males and background in females, so if the assumed mapping is
correct, predicted sex must agree with the recorded gender at close to 100%.
"""
import gzip, json, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ann = json.load(gzip.open("data3/probe_annot.json.gz", "rt", encoding="utf-8"))
Y = {p for p, v in ann.items() if v[1] == "Y"}
X = {p for p, v in ann.items() if v[1] == "X"}
print(f"annotation: {len(Y):,} Y probes, {len(X):,} X probes", flush=True)

meta = json.load(open("work4/gse199898_meta.json"))
gender = meta["gender"]
n = len(gender)

f = gzip.open("data4/GSE199898_proc.txt.gz", "rt", encoding="utf-8", errors="replace")
hdr = None
for line in f:
    p = line.rstrip("\n").split("\t")
    if p and p[0] == "ID_REF":
        hdr = p
        break
beta_cols = [i for i, h in enumerate(hdr) if h.upper().startswith("SAMPLE")]
print(f"matrix: {len(beta_cols)} sample columns, {len(hdr)} fields", flush=True)
assert len(beta_cols) == n, "column count does not match sample count"

ysum = np.zeros(n); ycnt = 0
xsum = np.zeros(n); xcnt = 0
rows = 0
for line in f:
    p = line.rstrip("\n").split("\t")
    pid = p[0].strip('"')
    if not pid.startswith("cg"):
        continue
    rows += 1
    inY, inX = pid in Y, pid in X
    if not (inY or inX):
        continue
    try:
        v = np.array([float(p[i]) if p[i] not in ("", "NA", "null") else np.nan
                      for i in beta_cols])
    except Exception:
        continue
    if np.isnan(v).all():
        continue
    if inY:
        ysum += np.nan_to_num(v); ycnt += 1
    else:
        xsum += np.nan_to_num(v); xcnt += 1
    if (ycnt + xcnt) % 2000 == 0:
        print(f"   {ycnt+xcnt:,} sex probes read ({rows:,} rows scanned)", flush=True)
    if ycnt > 300 and xcnt > 3000:
        break
print(f"used {ycnt} Y probes and {xcnt} X probes", flush=True)

ymean = ysum / max(ycnt, 1)
xmean = xsum / max(xcnt, 1)
# males carry real Y signal; split on the midpoint of the two clusters
thr = (np.percentile(ymean, 15) + np.percentile(ymean, 85)) / 2
pred = np.where(ymean > thr, "Male", "Female")
agree = float(np.mean(pred == np.array(gender)))
print(f"\nY-probe mean: females ~{ymean[np.array(gender)=='Female'].mean():.3f}, "
      f"males ~{ymean[np.array(gender)=='Male'].mean():.3f}")
print(f"X-probe mean: females ~{xmean[np.array(gender)=='Female'].mean():.3f}, "
      f"males ~{xmean[np.array(gender)=='Male'].mean():.3f}")
print(f"\nPREDICTED SEX AGREES WITH RECORDED GENDER FOR {agree*100:.1f}% OF SAMPLES "
      f"({int(agree*n)}/{n})")
# how likely is that under a wrong mapping? shuffle
rng = np.random.default_rng(0)
null = [float(np.mean(pred == rng.permutation(gender))) for _ in range(2000)]
print(f"under a random mapping: {np.mean(null)*100:.1f}% +- {np.std(null)*100:.1f}%  "
      f"(max over 2000 shuffles {max(null)*100:.1f}%)")
json.dump({"agreement": agree, "null_mean": float(np.mean(null)),
           "null_max": float(max(null)), "n": n,
           "ymean": ymean.tolist(), "verified": bool(agree > 0.95)},
          open("work4/gse199898_mapcheck.json", "w"))
print("\nMAPPING VERIFIED" if agree > 0.95 else "\nMAPPING NOT VERIFIED - do not use")
