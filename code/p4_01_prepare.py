"""Step 1 - assemble five methylation cohorts onto a common CpG space.

  DISCOVERY     GSE103186  n=191  450K      normal -> mild IM -> IM            (fresh biopsy)
  CASCADE       GSE127857  n=111  450K      normal -> NAG -> AG -> IM -> cancer (fresh biopsy)
  RISK          GSE99553   n= 84  450K      histologically NORMAL mucosa,
                                            42 gastric-cancer cases vs 42 controls,
                                            stratified by H. pylori status
  ORGANOID      GSE210995  n= 63  EPIC      normal vs IM organoids (epithelium only)
  FFPE          GSE199898  n=164  EPIC v2   normal vs cancer, archival FFPE

The three validation cohorts after the first are deliberately heterogeneous: a different
array generation, a different preservation method and a different biological material.
A score that survives all of them is not surviving by accident of processing.
"""
import gzip, json, os, re
import numpy as np

D, W = "data", "work4"
os.makedirs(W, exist_ok=True)
SRC = {"GSE103186": "data3", "GSE127857": "data3",
       "GSE99553": "data4", "GSE210995": "data4", "GSE199898": "data4"}

SPEC = {
    "GSE103186": dict(role="discovery", platform="450K", material="fresh biopsy",
                      names=["Normal", "Mild IM", "IM"],
                      rules=[(r"^normal biopsy", 0), (r"^mild intestinal metaplasia", 1),
                             (r"^intestinal metaplasia", 2)]),
    "GSE127857": dict(role="cascade", platform="450K", material="fresh biopsy",
                      names=["Normal", "Non-atrophic gastritis", "Atrophic gastritis",
                             "Intestinal metaplasia", "Carcinoma"],
                      rules=[(r"normal gastric mucosa", 0), (r"normal paired", 0),
                             (r"non atrophic gastritis", 1), (r"multifocal|atro\w*ic", 2),
                             (r"intestinal metaplasia", 3), (r"tumor biopsy", 4)]),
    "GSE99553": dict(role="risk", platform="450K", material="fresh biopsy",
                     names=["Control", "Cancer case"],
                     rules=[(r"^control$", 0), (r"^case$", 1)]),
    "GSE210995": dict(role="organoid", platform="EPIC", material="organoid",
                      names=["Normal organoid", "IM organoid"],
                      rules=[(r"human normal gastric organoid", 0),
                             (r"human im organoid", 1)]),
    "GSE199898": dict(role="ffpe", platform="EPIC v2", material="FFPE",
                      names=["Normal", "Cancer"],
                      rules=[(r"^normal$", 0), (r"^cancer$", 1)]),
}
FILE = {"GSE210995": "GSE210995"}


def parse(gse):
    spec = SPEC[gse]
    f = gzip.open(f"{SRC[gse]}/{gse}.txt.gz", "rt", encoding="utf-8", errors="replace")
    head = []
    for line in f:
        if line.startswith("!series_matrix_table_begin"):
            break
        head.append(line.rstrip("\n"))
    samples = [x.strip('"') for x in f.readline().rstrip("\n").split("\t")[1:]]
    n = len(samples)

    best, hits_best, extra = None, -1, {}
    for line in head:
        if not (line.startswith("!Sample_characteristics_ch1")
                or line.startswith("!Sample_source_name_ch1")):
            continue
        vals = [v.strip('"').strip() for v in line.split("\t")[1:]]
        if len(vals) != n:
            continue
        lab, hits = [], 0
        for v in vals:
            s = re.sub(r"^[^:]*:\s*", "", v).strip().lower()
            y = None
            for pat, code in spec["rules"]:
                if re.search(pat, s):
                    y = code
                    break
            lab.append(y); hits += y is not None
        if hits > hits_best:
            best, hits_best = lab, hits
        if "pylori" in line.lower():
            extra["hp"] = [re.sub(r"^[^:]*:\s*", "", v).strip() for v in vals]
    keep = np.array([b is not None for b in best])
    y = np.array([b if b is not None else -1 for b in best])

    probes, rows = [], []
    for line in f:
        if line.startswith("!series_matrix_table_end"):
            break
        p = line.rstrip("\n").split("\t")
        pid = p[0].strip('"')
        if not pid.startswith("cg"):
            continue
        probes.append(pid)
        rows.append([np.nan if x in ("", "NA", "null", '"NA"') else float(x) for x in p[1:]])
    X = np.asarray(rows, dtype=np.float32)
    X, y, samples = X[:, keep], y[keep], list(np.array(samples)[keep])
    if "hp" in extra:
        extra["hp"] = list(np.array(extra["hp"])[keep])
    return np.array(probes), X, y, np.array(samples), extra


ann = json.load(gzip.open("data3/probe_annot.json.gz", "rt", encoding="utf-8"))
print(f"annotation: {len(ann):,} probes", flush=True)

coh, info = {}, {}
for gse in SPEC:
    if not os.path.exists(f"{SRC[gse]}/{gse}.txt.gz"):
        print(f"{gse}: file missing, skipped", flush=True)
        continue
    pr, X, y, s, extra = parse(gse)
    sp = SPEC[gse]
    coh[gse] = dict(probes=pr, X=X, y=y, s=s, extra=extra)
    cnt = [int((y == i).sum()) for i in range(len(sp["names"]))]
    info[gse] = dict(role=sp["role"], platform=sp["platform"], material=sp["material"],
                     names=sp["names"], n=int(len(y)), counts=cnt)
    print(f"{gse:10s} {sp['role']:9s} {X.shape[0]:,} probes x {len(y):3d}  "
          f"{dict(zip(sp['names'], cnt))}", flush=True)

sets = [set(coh[g]["probes"]) for g in coh]
common = sorted(set.intersection(*sets))
common = [p for p in common
          if ann.get(p, ["", "", "", ""])[1] not in ("X", "Y") and p in ann]
print(f"\ncommon autosomal annotated CpGs across {len(coh)} cohorts: {len(common):,}", flush=True)

out = {}
idxmap = {g: {p: i for i, p in enumerate(coh[g]["probes"])} for g in coh}
mask = np.ones(len(common), dtype=bool)
for g in coh:
    A = coh[g]["X"][[idxmap[g][p] for p in common], :]
    mask &= ~np.isnan(A).any(1)
    out[g] = A
common = list(np.array(common)[mask])
for g in out:
    out[g] = out[g][mask]
print(f"after removing probes with any missing value: {len(common):,}", flush=True)

genes = np.array([ann[p][0] for p in common])
island = np.array([ann[p][2] for p in common])
region = np.array([ann[p][3] for p in common])
save = dict(probes=np.array(common), genes=genes, island=island, region=region)
for g in out:
    save[f"beta_{g}"] = out[g].T.astype(np.float32)
    save[f"y_{g}"] = coh[g]["y"]
    save[f"s_{g}"] = coh[g]["s"]
    if "hp" in coh[g]["extra"]:
        save[f"hp_{g}"] = np.array(coh[g]["extra"]["hp"])
np.savez_compressed(f"{W}/meth5.npz", **save)
json.dump({"probes": len(common), "cohorts": info},
          open(f"{W}/cohorts.json", "w"), indent=2)
print("saved work4/meth5.npz", flush=True)
