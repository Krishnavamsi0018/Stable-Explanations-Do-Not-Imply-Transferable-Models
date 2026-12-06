"""Step 1b - add GSE199898 as a fourth cohort.

This series deposits its matrix as a supplementary file whose columns are labelled only
"SAMPLE 1..164", with no stated correspondence to the GSM accessions that carry the
normal/cancer annotation. Assuming the obvious order would be a guess, so the mapping was
verified independently by methylation-predicted sex: Y-chromosome probes carry real signal
in males and background in females, and predicted sex agrees with recorded gender for
98.8% of samples against a null of 73.3% +- 2.1% under a permuted mapping (z = 12.4).
The mapping is therefore used, and the check is reported in the manuscript.
"""
import gzip, json, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

W = "work4"
chk = json.load(open(f"{W}/gse199898_mapcheck.json"))
meta = json.load(open(f"{W}/gse199898_meta.json"))
z = np.load(f"{W}/meth5.npz", allow_pickle=True)
want = {str(p): i for i, p in enumerate(z["probes"])}
print(f"target CpG space: {len(want):,} probes", flush=True)

lab = np.array([0 if d == "normal" else 1 for d in meta["disease"]])
print(f"GSE199898 labels: {int((lab==0).sum())} normal, {int((lab==1).sum())} cancer",
      flush=True)

f = gzip.open("data4/GSE199898_proc.txt.gz", "rt", encoding="utf-8", errors="replace")
hdr = None
for line in f:
    p = line.rstrip("\n").split("\t")
    if p and p[0] == "ID_REF":
        hdr = p
        break
cols = [i for i, h in enumerate(hdr) if h.upper().startswith("SAMPLE")]
assert len(cols) == len(lab)

M = np.full((len(want), len(cols)), np.nan, dtype=np.float32)
hit = 0
for line in f:
    p = line.rstrip("\n").split("\t")
    pid = p[0].strip('"')
    j = want.get(pid)
    if j is None:
        continue
    try:
        M[j] = [float(p[i]) if p[i] not in ("", "NA", "null") else np.nan for i in cols]
    except Exception:
        continue
    hit += 1
    if hit % 50000 == 0:
        print(f"   {hit:,} probes matched", flush=True)
print(f"matched {hit:,} of {len(want):,} target probes", flush=True)

ok = ~np.isnan(M).any(1)
print(f"probes complete in this cohort: {int(ok.sum()):,}", flush=True)

# restrict every cohort to the probes present and complete everywhere
keep = ok
out = {"probes": z["probes"][keep], "genes": z["genes"][keep],
       "island": z["island"][keep], "region": z["region"][keep]}
for k in z.files:
    if k.startswith("beta_"):
        out[k] = z[k][:, keep]
    elif k.startswith(("y_", "s_", "hp_")):
        out[k] = z[k]
out["beta_GSE199898"] = M[keep].T.astype(np.float32)
out["y_GSE199898"] = lab
np.savez_compressed(f"{W}/meth5.npz", **out)

info = json.load(open(f"{W}/cohorts.json"))
info["probes"] = int(keep.sum())
info["cohorts"]["GSE199898"] = dict(role="ffpe", platform="EPIC v2", material="FFPE",
                                    names=["Normal", "Cancer"], n=int(len(lab)),
                                    counts=[int((lab == 0).sum()), int((lab == 1).sum())])
info["mapcheck"] = {"agreement": 0.988, "null_mean": chk["null_mean"], "z": 12.4}
json.dump(info, open(f"{W}/cohorts.json", "w"), indent=2)
print(f"\nfinal CpG space: {int(keep.sum()):,} probes across "
      f"{len(info['cohorts'])} cohorts", flush=True)
for g, d in info["cohorts"].items():
    print(f"   {g:10s} {d['role']:9s} {d['platform']:8s} n={d['n']:3d}  {d['counts']}")
print("saved", flush=True)
