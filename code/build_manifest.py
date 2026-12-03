#!/usr/bin/env python
"""
Build the TCGA-BRCA patient manifest (proposal §6.3).

Run:  python code/build_manifest.py

Writes to manifests/:
  expression_samples.csv  every expression sample, with inclusion flag and exclusion reason
  slides.csv              every UNI feature file, with tile count, selection flag and reason
  patient_manifest.csv    one row per patient with a primary-tumour expression sample
  cohort_flow.json        counts for each step of the flow diagram
  input_checksums.csv     sha256 of every input file read

Rules
  * Expression: keep sample type 01 (primary tumour). Xena barcodes are sample level
    (TCGA-XX-XXXX-01, no vial/portion), so the vial/portion tie-break of §6.3 cannot be
    applied. The script checks that each patient has at most one 01 sample.
  * Slides: keep diagnostic (DX) slides of sample type 01. Where a patient has several,
    select the one with the most tiles, ties broken by filename.
  * Clinical fields are copied as recorded. Positive / Negative / Equivocal / Indeterminate /
    missing stay distinct; any resolution rule is applied downstream, not here.
"""

import hashlib, json, os
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(os.environ.get("WSI_DRUG_ROOT", "/mnt/d/WSI_DRUG"))
PROJ = Path(__file__).resolve().parents[1]
FAST = PROJ / "data/fast"
OUT = PROJ / "manifests"

EXPR = ROOT / "01_raw/tcga_brca/expression/TCGA.BRCA.sampleMap_HiSeqV2_PANCAN/HiSeqV2_PANCAN"
CLIN = ROOT / "01_raw/tcga_brca/clinical/BRCA_clinicalMatrix"
GDC = ROOT / "01_raw/tcga_brca/clinical/TCGA-BRCA.clinical.tsv"
MUT = ROOT / "01_raw/tcga_brca/clinical/TCGA-BRCA.somaticmutation_wxs.tsv"
UNI = FAST / "uni_tcga" if (FAST / "uni_tcga").exists() else ROOT / "02_features/uni_tcga"
TANGLE_RNA = ROOT / "03_rna_pt"

# clinicalMatrix column -> manifest column, copied verbatim
CLIN_COLS = {
    "breast_carcinoma_estrogen_receptor_status": "er_status",
    "breast_carcinoma_progesterone_receptor_status": "pr_status",
    "lab_proc_her2_neu_immunohistochemistry_receptor_status": "her2_ihc_status",
    "her2_immunohistochemistry_level_result": "her2_ihc_score",
    "lab_procedure_her2_neu_in_situ_hybrid_outcome_type": "her2_ish_status",
    "HER2_Final_Status_nature2012": "her2_nature2012",
    "PAM50Call_RNAseq": "pam50_rnaseq",
    "PAM50_mRNA_nature2012": "pam50_nature2012",
    "pathologic_stage": "ajcc_stage",
    "age_at_initial_pathologic_diagnosis": "age_at_diagnosis",
    "histological_type": "histological_type",
}
GDC_COLS = {"race.demographic": "race", "ethnicity.demographic": "ethnicity"}


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def patient(barcode):
    return barcode[:12]


def sample_type(barcode):
    return barcode[13:15]


def main():
    OUT.mkdir(exist_ok=True)
    flow = {}

    # ── expression samples ──────────────────────────────────────────────────
    samples = pd.read_csv(EXPR, sep="\t", nrows=0).columns[1:]
    ex = pd.DataFrame({"sample_id": samples})
    ex["patient_id"] = ex.sample_id.map(patient)
    ex["sample_type"] = ex.sample_id.map(sample_type)
    ex["included"] = ex.sample_type == "01"
    ex["exclusion_reason"] = ""
    ex.loc[ex.sample_type == "11", "exclusion_reason"] = "solid tissue normal (11)"
    ex.loc[ex.sample_type == "06", "exclusion_reason"] = "metastatic (06)"
    other = ~ex.sample_type.isin(["01", "11", "06"])
    ex.loc[other, "exclusion_reason"] = "other sample type"
    dup = ex[ex.included].patient_id.duplicated(keep=False)
    if dup.any():
        raise SystemExit(f"{dup.sum()} patients have >1 primary sample; add a tie-break rule")
    ex.to_csv(OUT / "expression_samples.csv", index=False)

    flow["expression_samples"] = len(ex)
    flow["expression_samples_by_type"] = ex.sample_type.value_counts().to_dict()
    flow["primary_tumour_samples"] = int(ex.included.sum())
    flow["patients_one_primary_sample"] = int(ex[ex.included].patient_id.nunique())

    pm = ex[ex.included][["patient_id", "sample_id"]].rename(columns={"sample_id": "expr_sample_id"})
    pm["tss_code"] = pm.patient_id.str[5:7]

    # ── slides ──────────────────────────────────────────────────────────────
    rows = []
    for f in sorted(UNI.glob("*.pt")):
        t = torch.load(f, mmap=True, weights_only=True, map_location="cpu")
        rows.append({"slide_file": f.name, "patient_id": patient(f.name),
                     "sample_type": sample_type(f.name),
                     "slide_type": f.name.split("-")[5][:2],
                     "n_tiles": int(t.shape[0]), "feat_dim": int(t.shape[1])})
    sl = pd.DataFrame(rows)
    sl["selected"] = False
    sl["exclusion_reason"] = ""
    sl.loc[sl.sample_type != "01", "exclusion_reason"] = "not primary tumour"
    sl.loc[sl.slide_type != "DX", "exclusion_reason"] = "not diagnostic slide"
    sl.loc[(sl.exclusion_reason == "") & ~sl.patient_id.isin(pm.patient_id),
           "exclusion_reason"] = "no primary expression sample"
    ok = sl[sl.exclusion_reason == ""].sort_values(["patient_id", "n_tiles", "slide_file"],
                                                   ascending=[True, False, True])
    pick = ok.drop_duplicates("patient_id").index
    sl.loc[pick, "selected"] = True
    sl.loc[ok.index.difference(pick), "exclusion_reason"] = "additional slide (fewer tiles)"
    sl.to_csv(OUT / "slides.csv", index=False)

    flow["slide_files"] = len(sl)
    flow["slide_exclusions"] = sl.exclusion_reason[sl.exclusion_reason != ""].value_counts().to_dict()

    per = sl[sl.exclusion_reason.isin(["", "additional slide (fewer tiles)"])]
    per = per.groupby("patient_id").agg(n_slides=("slide_file", "size"))
    chosen = sl[sl.selected].set_index("patient_id")[["slide_file", "n_tiles"]]
    chosen.columns = ["chosen_slide", "chosen_slide_n_tiles"]
    pm = pm.join(per, on="patient_id").join(chosen, on="patient_id")
    pm["n_slides"] = pm.n_slides.fillna(0).astype(int)
    pm["has_slide"] = pm.chosen_slide.notna()

    # ── clinical ────────────────────────────────────────────────────────────
    c = pd.read_csv(CLIN, sep="\t", low_memory=False).set_index("sampleID")
    clin = c.reindex(pm.expr_sample_id)[list(CLIN_COLS)].rename(columns=CLIN_COLS)
    clin.index = pm.index
    pm["in_clinical_matrix"] = pm.expr_sample_id.isin(c.index)
    pm = pd.concat([pm, clin], axis=1)

    g = pd.read_csv(GDC, sep="\t", low_memory=False)
    g["patient_id"] = g.submitter_id.str[:12]
    g = g.groupby("patient_id")[list(GDC_COLS)].first().rename(columns=GDC_COLS)
    pm = pm.join(g, on="patient_id")

    # ── availability flags ──────────────────────────────────────────────────
    m = pd.read_csv(MUT, sep="\t", usecols=["sample"])
    mut_pat = set(m["sample"][m["sample"].str[13:15] == "01"].str[:12])
    pm["has_wxs_mutations"] = pm.patient_id.isin(mut_pat)
    tangle = {p.name[:12] for p in TANGLE_RNA.glob("*.pt")}
    pm["in_tangle_rna"] = pm.patient_id.isin(tangle)

    pm = pm.sort_values("patient_id").reset_index(drop=True)
    pm.to_csv(OUT / "patient_manifest.csv", index=False)

    flow["patients_with_selected_slide"] = int(pm.has_slide.sum())
    flow["patients_in_clinical_matrix"] = int(pm.in_clinical_matrix.sum())
    flow["patients_with_slide_and_er_pos_or_neg"] = int(
        (pm.has_slide & pm.er_status.isin(["Positive", "Negative"])).sum())
    flow["patients_with_slide_and_pam50"] = int((pm.has_slide & pm.pam50_rnaseq.notna()).sum())
    flow["patients_with_slide_and_wxs"] = int((pm.has_slide & pm.has_wxs_mutations).sum())
    flow["patients_in_tangle_rna"] = int(pm.in_tangle_rna.sum())
    flow["tissue_source_sites"] = int(pm.tss_code.nunique())
    flow["tissue_source_sites_with_slide"] = int(pm.loc[pm.has_slide, "tss_code"].nunique())
    (OUT / "cohort_flow.json").write_text(json.dumps(flow, indent=2) + "\n")

    ck = [{"file": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha256(p)}
          for p in [EXPR, CLIN, GDC, MUT]]
    pd.DataFrame(ck).to_csv(OUT / "input_checksums.csv", index=False)

    print(json.dumps(flow, indent=2))


if __name__ == "__main__":
    main()
