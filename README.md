# Stable explanations do not imply transferable models

Code and run instructions for a study of what happens to feature attribution when the
representation a model is built on does not transfer between batches.

Two representations of one DNA-methylation marker panel are built and explained on
identical footing. The representation that **fails** to transfer between datasets produces
the **more stable** attributions (cross-cohort rank agreement 0.93, against 0.35 for the
representation that works). Stability and validity are not merely unrelated here but
inversely ordered. Because the working representation is additive by construction, each
feature's contribution to an individual prediction is exact rather than approximated,
which removes approximation error from the comparison.

Four public NCBI GEO cohorts (n = 550) are used as a benchmark, chosen because they offer
very high dimensionality against few instances, an ordered rather than binary outcome, and
genuine cross-platform distribution shift rather than a simulated one. No clinical claim
is made from the results.

| Cohort | Role | Platform | n | Material |
|---|---|---|---|---|
| GSE103186 | discovery | 450K | 191 | fresh biopsy |
| GSE127857 | cascade | 450K | 111 | fresh biopsy |
| GSE99553 | risk (case–control) | 450K | 84 | fresh biopsy |
| GSE199898 | archival | EPIC v2 | 164 | FFPE |

The three validation cohorts are deliberately heterogeneous — a different array
generation, a different preservation method, a different sampling frame. A score that
survives all of them is not surviving by accident of processing.

---

## 1. Environment

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows;  source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
```

Python 3.11.9. The versions in `requirements.txt` are the ones the reported numbers were
produced under, not floors.

## 2. Data

Nothing in `data3/` or `data4/` is committed — the raw matrices run to several gigabytes.
Download them from GEO and place them under the exact filenames below. All scripts are run
**from the repository root**, and the directory names are literals in the code, so the
layout matters.

| File | Directory | Source |
|---|---|---|
| `GSE103186.txt.gz` | `data3/` | GEO series matrix (discovery, 450K) |
| `GSE127857.txt.gz` | `data3/` | GEO series matrix (cascade, 450K) |
| `GSE99553.txt.gz` | `data4/` | GEO series matrix (risk, 450K) |
| `GSE199898_proc.txt.gz` | `data4/` | GEO supplementary processed matrix (archival, EPIC v2) |
| `probe_annot.json.gz` | `data3/` | **generated** — see below |

Series matrices come from
`https://ftp.ncbi.nlm.nih.gov/geo/series/GSEnnn/<ACCESSION>/matrix/`.

The CpG annotation is not downloaded by hand. `code/p3_annot.py` streams the GPL13534
platform table from GEO and writes `data3/probe_annot.json.gz`, keeping only probe → gene,
chromosome, island relation and gene region. Run it once, first:

```bash
mkdir -p data3 data4 work4 figs4
python code/p3_annot.py
```

> **On cohort count.** `code/p4_01_prepare.py` also declares an organoid cohort
> (`GSE210995`, EPIC). It was **not** included in the reported analysis. The script skips
> any cohort whose file is absent, and the downstream scripts derive their cohort list from
> what was actually assembled, so the four-cohort results reproduce without it. Supplying
> `data4/GSE210995.txt.gz` would add it and change the reported numbers.

## 3. Run order

The pipeline is deterministic under fixed seeds. Run from the repository root.

```bash
python code/p3_annot.py            # CpG annotation                         -> data3/
python code/p4_01_prepare.py       # assemble cohorts on a common CpG space -> work4/meth5.npz
python code/p4_01b_add_ffpe.py     # attach the archival EPIC v2 cohort
python code/p4_verify_map.py       # verify archival sample mapping by predicted sex
python code/p4_02_model.py         # both representations, internal + external
python code/p4_03_xai.py           # exact attribution and rank stability
python code/p4_06_benchmark.py     # external benchmarks, offset-vs-gain analysis
python code/p4_04_figures.py       # all figures                             -> figs4/
```

`p4_verify_map.py` is a check, not a transform. `GSE199898` deposits its matrix with
unlabelled sample columns; rather than assume the obvious ordering, the mapping is verified
independently from methylation-predicted sex. It writes `work4/gse199898_mapcheck.json`.
Run it before trusting any result from that cohort.

## 4. Expected outputs

| Path | Contents |
|---|---|
| `work4/cohorts.json` | cohort manifest — 337,676 common autosomal CpGs across 4 cohorts |
| `work4/meth5.npz` | assembled β matrices (large, ~660 MB) |
| `work4/results.json`, `scores.npz` | model performance and per-sample scores |
| `work4/xai.json`, `xai.npz` | attributions and cross-cohort rank agreement |
| `work4/gse199898_mapcheck.json` | sample-mapping verification |
| `work4/benchmark.json` | external benchmarks and the offset-vs-gain correlation |
| `figs4/` | figures as PNG |

`p4_01_prepare.py` prints the common-probe count and per-cohort class counts as it runs;
those lines are the quickest check that assembly matched what is reported — 337,676 probes,
and n = 191 / 111 / 84 / 164 for the four cohorts in the table above.

## 5. Scope

These scripts are the analysis pipeline only. Manuscript and table assembly scripts are
deliberately excluded; they contain no analysis and would not help a reader check a result.

## 6. Licence and citation

Code is released under the MIT Licence (see `LICENSE`). The GEO datasets remain under the
terms set by their depositors. If you use this code, please cite the study; the full
reference will be added here on publication.
