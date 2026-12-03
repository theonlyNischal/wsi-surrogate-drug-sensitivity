#!/usr/bin/env python
"""
Data readiness audit for the shortcut-aware WSI drug-sensitivity project.

Run:  python audit_data.py
Edit ROOT below if your archive lives elsewhere.

Checks every input needed for Experiment 1 (label construction + Module 0),
reports real counts, and ends with the cohort intersection -- the number that
goes in the CONSORT flow.
"""

import os, glob, sys
from pathlib import Path

ROOT = Path(os.environ.get("WSI_DRUG_ROOT", "/mnt/d/WSI_DRUG"))
FAST = Path.home() / "research/wsi_drug/data/fast"

OK, WARN, BAD = "[ OK ]", "[WARN]", "[FAIL]"

def hdr(t):
    print("\n" + "=" * 72)
    print(t)
    print("=" * 72)

def line(status, label, detail=""):
    print(f"{status} {label:<42} {detail}")

def find(pattern, base=ROOT):
    return sorted(glob.glob(str(base / pattern), recursive=True))

try:
    import pandas as pd
    import numpy as np
except ImportError:
    print("pandas/numpy missing.  conda activate your env first.")
    sys.exit(1)

summary = {}

# ───────────────────────────────── 1. layout ─────────────────────────────────
hdr("1.  DIRECTORY LAYOUT")
for d in ["00_archive", "01_raw", "02_features", "03_rna_pt",
          "04_checkpoints", "05_meta", "99_unused"]:
    p = ROOT / d
    line(OK if p.exists() else WARN, d, "present" if p.exists() else "missing")

if FAST.exists():
    line(OK, "fast copy on ext4", str(FAST))
else:
    line(WARN, "fast copy on ext4", "not found - training will read from HDD")

# ───────────────────────────────── 2. GDSC ───────────────────────────────────
hdr("2.  GDSC  (drug response -- the target side)")

dr = find("01_raw/gdsc/GDSC2_fitted_dose_response*.xlsx")
if dr:
    d = pd.read_excel(dr[0])
    n_drug = d["DRUG_NAME"].nunique()
    n_line = d["SANGER_MODEL_ID"].nunique()
    line(OK, "GDSC2 dose-response", f"{len(d):,} rows")
    line(OK, "  unique drugs", f"{n_drug}")
    line(OK, "  unique cell lines", f"{n_line}")
    line(OK, "  SANGER_MODEL_ID present", "joins directly to RNA")
    line(OK, "  PATHWAY_NAME present", f"{d['PATHWAY_NAME'].nunique()} pathways")

    # extrapolation: LN_IC50 above the top screened concentration
    extrap = (d["LN_IC50"] > np.log(d["MAX_CONC"])).mean()
    line(OK, "  extrapolated LN_IC50", f"{extrap*100:.1f}% above MAX_CONC")

    # sparsity of the screening matrix
    dens = len(d) / (n_drug * n_line)
    line(OK if dens > .5 else WARN, "  matrix density", f"{dens*100:.1f}% of drug x line pairs")
    summary["gdsc_drugs"] = n_drug
    summary["gdsc_lines"] = n_line
    summary["gdsc_models"] = set(d["SANGER_MODEL_ID"].unique())
else:
    line(BAD, "GDSC2 dose-response", "NOT FOUND")

# wide TPM matrix: header rows are model_id, model_name, data_source (one source per model)
rna = find("01_raw/gdsc/**/rnaseq_merged_rsem_tpm_*.csv")
if rna:
    h = pd.read_csv(rna[0], header=None, nrows=3, low_memory=False)
    src = pd.Series(h.iloc[2, 3:].values, index=h.iloc[0, 3:].values)
    line(OK, "GDSC cell-line RNA (TPM, wide)",
         f"{len(src)} models  ({', '.join(f'{k}={n}' for k, n in src.value_counts().items())})")
    summary["gdsc_rna_models"] = set(src.index)
    summary["gdsc_rna_sanger"] = set(src.index[src.values == "Sanger"])
else:
    line(BAD, "GDSC cell-line RNA", "NOT FOUND")

if "gdsc_models" in summary and "gdsc_rna_models" in summary:
    ov = summary["gdsc_models"] & summary["gdsc_rna_models"]
    san = summary["gdsc_models"] & summary["gdsc_rna_sanger"]
    br = set(d.loc[d["CANCER_TYPE"] == "Breast Carcinoma", "SANGER_MODEL_ID"])
    line(OK if len(san) > 300 else WARN, "  response + Sanger RNA (primary)", f"{len(san)}")
    line(OK if len(ov) > 300 else WARN, "  response + any RNA (sensitivity)", f"{len(ov)}")
    line(OK if len(br & san) >= 20 else WARN, "  breast lines: Sanger / any RNA",
         f"{len(br & san)} / {len(br & ov)}")
    summary["gdsc_usable"] = len(san)

# ───────────────────────────── 3. TCGA expression ────────────────────────────
hdr("3.  TCGA-BRCA EXPRESSION  (the bridge)")

ex = find("01_raw/tcga_brca/expression/**/HiSeqV2_PANCAN")
if ex:
    cols = pd.read_csv(ex[0], sep="\t", nrows=0).columns.tolist()
    samples = cols[1:]
    pats = {s[:12] for s in samples}
    prim = {s[:12] for s in samples if s[13:15] == "01"}
    n_genes = sum(1 for _ in open(ex[0])) - 1
    line(OK, "HiSeqV2_PANCAN", f"{n_genes:,} genes x {len(samples):,} samples")
    line(OK, "  unique patients", f"{len(pats):,}")
    line(OK, "  primary tumour (-01) only", f"{len(prim):,}")
    summary["expr_patients"] = prim
else:
    line(BAD, "TCGA expression", "NOT FOUND")

# ─────────────────────────────── 4. covariates ───────────────────────────────
hdr("4.  CLINICAL COVARIATES")

cm = ROOT / "01_raw/tcga_brca/clinical/BRCA_clinicalMatrix"
if cm.exists():
    c = pd.read_csv(cm, sep="\t", low_memory=False)
    c["patient"] = c.iloc[:, 0].astype(str).str[:12]
    line(OK, "BRCA_clinicalMatrix", f"{len(c):,} samples, {c.shape[1]} columns")
    for name, col in [
        ("ER status",   "breast_carcinoma_estrogen_receptor_status"),
        ("PR status",   "breast_carcinoma_progesterone_receptor_status"),
        ("HER2 status", "HER2_Final_Status_nature2012"),
        ("PAM50",       "PAM50Call_RNAseq"),
    ]:
        if col in c.columns:
            v = c[col].dropna()
            v = v[~v.isin(["Indeterminate", "Equivocal"])]
            groups = ", ".join(f"{k}={n}" for k, n in v.value_counts().head(5).items())
            flag = OK if len(v) > 700 else WARN
            line(flag, f"  {name}", f"n={len(v):,}  ({groups})")
        else:
            line(BAD, f"  {name}", "column missing")
    summary["clin"] = c
else:
    line(BAD, "BRCA_clinicalMatrix", "NOT FOUND")

gc = ROOT / "01_raw/tcga_brca/clinical/TCGA-BRCA.clinical.tsv"
if gc.exists():
    g = pd.read_csv(gc, sep="\t", low_memory=False)
    line(OK, "GDC clinical", f"{len(g):,} rows, {g.shape[1]} columns")
    for name, col in [("race",         "race.demographic"),
                      ("ethnicity",    "ethnicity.demographic"),
                      ("AJCC stage",   "ajcc_pathologic_stage.diagnoses")]:
        if col in g.columns:
            v = g[col].dropna()
            v = v[~v.astype(str).str.lower().isin(
                ["not reported", "unknown", "not allowed to collect", "nan"])]
            flag = OK if len(v) > 300 else WARN
            top = ", ".join(f"{k}={n}" for k, n in v.value_counts().head(4).items())
            line(flag, f"  {name}", f"n={len(v):,}  ({top})" if len(v) else "ALL missing")
        else:
            line(WARN, f"  {name}", "column missing")
else:
    line(WARN, "GDC clinical", "NOT FOUND")

# GDC leaves tumor_grade empty for BRCA; grade comes from published annotations (§6.4)
gr = [f for f in find("01_raw/tcga_brca/**/*grade*") if Path(f).is_file()]
line(OK if gr else WARN, "histological grade (published)",
     Path(gr[0]).name if gr else "not downloaded - needed for E2 covariates")
summary["grade"] = bool(gr)

# ────────────────────────────────── 5. TMB ───────────────────────────────────
hdr("5.  TMB  (from somatic mutations)")

mt = ROOT / "01_raw/tcga_brca/clinical/TCGA-BRCA.somaticmutation_wxs.tsv"
if mt.exists():
    m = pd.read_csv(mt, sep="\t", low_memory=False)
    CODING = {"missense_variant", "stop_gained", "frameshift_variant",
              "splice_acceptor_variant", "splice_donor_variant",
              "inframe_deletion", "inframe_insertion",
              "start_lost", "stop_lost", "protein_altering_variant"}
    eff = m["effect"].fillna("")
    nonsyn = eff.apply(lambda e: bool(CODING & set(str(e).split(";"))))
    tmb = (m[nonsyn].groupby("sample").size() / 38.0)
    line(OK, "mutation table", f"{len(m):,} variants, {m['sample'].nunique():,} samples")
    line(OK, "  non-synonymous", f"{nonsyn.sum():,} ({nonsyn.mean()*100:.1f}%)")
    line(OK, "  TMB median", f"{tmb.median():.2f} mut/Mb")
    line(OK, "  TMB top quartile cut", f"{tmb.quantile(.75):.2f} mut/Mb")
    hi = (tmb >= 10).sum()
    line(OK if hi > 60 else WARN, "  TMB >= 10 mut/Mb", f"{hi} patients")
    summary["tmb_patients"] = {s[:12] for s in tmb.index}
else:
    line(WARN, "mutation table", "NOT FOUND - TMB unavailable")

# ──────────────────────────────── 6. imaging ─────────────────────────────────
hdr("6.  SLIDE FEATURES AND CHECKPOINTS")

for label, pat, base in [
        ("UNI TCGA features",  "02_features/uni_tcga/*.pt",  ROOT),
        ("UNI BCNB features",  "02_features/uni_bcnb/*.h5",  ROOT),
        ("UNI2-h features",    "02_features/uni2h_tcga/**/*", ROOT),
        ("CONCH features",     "02_features/conch_tcga/**/*", ROOT),
        ("TANGLE RNA .pt",     "03_rna_pt/*.pt",             ROOT),
        ("TANGLE checkpoints", "04_checkpoints/*/model.pt",  ROOT)]:
    f = find(pat, base)
    f = [x for x in f if Path(x).is_file()]
    if f:
        # primary-tumour (-01) files only, matching the manifest rule
        pats = {Path(x).name[:12] for x in f
                if Path(x).name.startswith("TCGA") and Path(x).name[13:15] == "01"}
        extra = f"{len(pats):,} patients" if pats else ""
        line(OK, label, f"{len(f):,} files   {extra}")
        if label == "UNI TCGA features":
            summary["slide_patients"] = pats
        if label == "TANGLE RNA .pt":
            summary["tangle_rna_patients"] = pats
    else:
        line(WARN, label, "none")

# shape check on one feature file
one = find("02_features/uni_tcga/*.pt")
if one:
    try:
        import torch
        t = torch.load(one[0], map_location="cpu", weights_only=False)
        if isinstance(t, dict):
            k = list(t.keys())
            line(OK, "  feature file keys", str(k))
            for kk in k:
                if hasattr(t[kk], "shape"):
                    line(OK, f"    {kk}", f"{tuple(t[kk].shape)}  {t[kk].dtype}")
        elif hasattr(t, "shape"):
            line(OK, "  feature tensor", f"{tuple(t.shape)}  {t.dtype}")
    except Exception as e:
        line(WARN, "  could not load .pt", str(e)[:60])

# ──────────────────────────── 7. the real cohort ─────────────────────────────
hdr("7.  COHORT INTERSECTION   <-- the number for your CONSORT flow")

need = ["slide_patients", "expr_patients"]
if all(k in summary for k in need):
    S = summary["slide_patients"]
    E = summary["expr_patients"]
    both = S & E
    line(OK, "patients with a slide", f"{len(S):,}")
    line(OK, "patients with expression", f"{len(E):,}")
    line(OK, "BOTH slide + expression", f"{len(both):,}")

    if "clin" in summary:
        c = summary["clin"]
        er = set(c.loc[c["breast_carcinoma_estrogen_receptor_status"]
                       .isin(["Positive", "Negative"]), "patient"])
        line(OK, "  ... and ER status", f"{len(both & er):,}")
        if "PAM50Call_RNAseq" in c.columns:
            pam = set(c.loc[c["PAM50Call_RNAseq"].notna(), "patient"])
            line(OK, "  ... and PAM50", f"{len(both & pam):,}")
    if "tmb_patients" in summary:
        line(OK, "  ... and TMB", f"{len(both & summary['tmb_patients']):,}")
    if "tangle_rna_patients" in summary:
        line(OK, "TANGLE's own RNA subset", f"{len(summary['tangle_rna_patients']):,}")

    sites = sorted({p[5:7] for p in both})
    line(OK, "tissue source sites", f"{len(sites)} distinct")
else:
    line(BAD, "cohort intersection", "missing inputs above")

# ──────────────────────────────── 8. verdict ─────────────────────────────────
hdr("8.  READINESS")
checks = [
    ("Experiment 1 - label construction",
     summary.get("gdsc_usable", 0) > 300 and "expr_patients" in summary),
    ("Experiment 1 - Module 0 audit",
     "clin" in summary and "expr_patients" in summary),
    ("Experiment 2 - stratified tests (ER)", "clin" in summary),
    ("Experiment 2 - grade covariate", summary["grade"]),
    ("Experiment 3 - overlap control",
     bool(find("04_checkpoints/*/model.pt")) and "slide_patients" in summary),
    ("RQ4 - vision-only arm (UNI2-h)",
     bool([x for x in find("02_features/uni2h_tcga/**/*") if Path(x).is_file()])),
    ("RQ4 - vision-language arm (CONCH)",
     bool([x for x in find("02_features/conch_tcga/**/*") if Path(x).is_file()])),
]
for name, ready in checks:
    line(OK if ready else WARN, name, "ready" if ready else "blocked")
print()