# Source data and terms

Set `WSI_DRUG_ROOT` to a directory with the layout below. Expected SHA-256 values are in `manifests/input_checksums.csv`.

**Licences and terms:**
- Each resource stays under its provider's licence and terms of use.
- None of these files is included in this repository.
- Obtain them from the providers. The "Terms" column is a summary; the providers' own pages are authoritative.

| Path under `WSI_DRUG_ROOT` | Source | Terms (summary; check the provider's page) |
|---|---|---|
| `01_raw/tcga_brca/expression/TCGA.BRCA.sampleMap_HiSeqV2_PANCAN`, `01_raw/tcga_brca/clinical/BRCA_clinicalMatrix` | UCSC Xena, TCGA hub | Open-access TCGA data. Cite Goldman et al., *Nat Biotechnol* 2020 |
| `01_raw/tcga_brca/clinical/TCGA-BRCA.clinical.tsv`, `TCGA-BRCA.somaticmutation_wxs.tsv` | UCSC Xena, GDC hub (open-access tier) | NCI GDC open-access data (dbGaP phs000178). No attempt at re-identification. Acknowledge the TCGA Research Network |
| `01_raw/tcga_pancan/` | UCSC Xena, PanCanAtlas hub | As above |
| `01_raw/tcga_brca/estimate/` | ESTIMATE scores (Yoshihara et al. 2013) | Cite |
| `01_raw/tcga_brca/grade_kim2025/` | Kim et al., *Breast Cancer Res* 2025, Table S1 | CC BY-NC-ND 4.0 (non-commercial; no adaptations). Regenerated locally by `build_grade.py` |
| `01_raw/gdsc/GDSC2_fitted_dose_response_27Oct23.xlsx`, `01_raw/gdsc1/…`, `Cell_Lines_Details.xlsx`, `screened_compounds_rel_8.5.csv` | GDSC release 8.5 (Wellcome Sanger Institute) | Free for academic research; no resale or commercial services. Cite Yang et al. 2013 and Iorio et al. 2016 |
| `01_raw/gdsc/rnaseq_merged_20260323/` | Cell Model Passports RNA-seq (Wellcome Sanger Institute) | Data usage policy: non-commercial research and education, non-transferable. Cite van der Meer et al. 2019 |
| `01_raw/annotation_gencode_v24lift37/`, `01_raw/housekeeping_eisenberg2013/` | GENCODE v24lift37; Eisenberg & Levanon 2013 | Cite |
| `04_checkpoints/tangle_brca_…_uni/` | TANGLE breast checkpoint (Jaume et al. 2024; github.com/mahmoodlab/TANGLE) | CC BY-NC-ND 4.0 |
| `data/fast/uni_tcga/` (project-relative) | UNI features of TCGA-BRCA tiles released by the TANGLE authors | UNI model terms: gated access; the access agreement does not permit redistribution |
| `data/fast/uni2h_tcga/` (project-relative) | MahmoodLab/UNI2-h-features (Hugging Face, gated); `code/uni2h_01_download.sh`, `uni2h_02_extract.py` | CC BY-NC-ND 4.0, gated access; the access agreement does not permit redistribution |

**Benchmark labels:** the benchmark paper's label transfer (Dashtiahangar & Yuan 2026) is rebuilt from its published description by `rq1_06_reproduction.py`. No files from that study are needed.
