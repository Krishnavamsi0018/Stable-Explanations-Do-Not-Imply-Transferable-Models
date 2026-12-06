"""Stream the GPL13534 platform table and keep only probe -> gene / context columns."""
import io, json, urllib.request, gzip, sys
URL = ("https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?"
       "acc=GPL13534&targ=self&form=text&view=data")
r = urllib.request.urlopen(URL, timeout=900)
out, hdr, idx = {}, None, {}
n = 0
buf = io.TextIOWrapper(r, encoding="utf-8", errors="replace")
for line in buf:
    if line.startswith("#") or line.startswith("^") or line.startswith("!"):
        continue
    p = line.rstrip("\n").split("\t")
    if hdr is None:
        if p and p[0].strip() == "ID":
            hdr = [c.strip() for c in p]
            for want in ["UCSC_RefGene_Name", "CHR", "Relation_to_UCSC_CpG_Island",
                         "UCSC_RefGene_Group"]:
                if want in hdr:
                    idx[want] = hdr.index(want)
            print("columns found:", idx, flush=True)
        continue
    if not p[0].startswith("cg"):
        continue
    g = p[idx["UCSC_RefGene_Name"]] if "UCSC_RefGene_Name" in idx and len(p) > idx["UCSC_RefGene_Name"] else ""
    c = p[idx["CHR"]] if "CHR" in idx and len(p) > idx["CHR"] else ""
    isl = p[idx["Relation_to_UCSC_CpG_Island"]] if "Relation_to_UCSC_CpG_Island" in idx and len(p) > idx["Relation_to_UCSC_CpG_Island"] else ""
    grp = p[idx["UCSC_RefGene_Group"]] if "UCSC_RefGene_Group" in idx and len(p) > idx["UCSC_RefGene_Group"] else ""
    out[p[0]] = [g.split(";")[0] if g else "", c, isl, grp.split(";")[0] if grp else ""]
    n += 1
    if n % 100000 == 0:
        print(f"  {n:,} probes", flush=True)
with gzip.open("data3/probe_annot.json.gz", "wt", encoding="utf-8") as f:
    json.dump(out, f)
print(f"saved {len(out):,} probe annotations", flush=True)
