#!/usr/bin/env python
"""
RQ1 Step 5f -- does Celligner alignment work here? Pan-cancer lineage check.

Run:  python code/rq1_05f_celligner_lineage.py [sanger]
Needs: code/celligner/run_celligner.py <panel> pancan.

For every reference tumour of a cancer type that has matching GDSC lines, asks whether its
most similar cell line (and its 10 most similar) come from the matching lineage:
  before  our primary representation applied pan-cancer: top 5,000 genes by cell-line variance,
          per-dataset z-scores (tumours across all reference tumours), Spearman similarity
  after   Celligner-aligned values: top 5,000 genes by aligned cell-line variance, both datasets
          standardised with the cell-line mean/SD, Spearman similarity
  chance  share of the panel's lines that belong to the matching lineage
Both use the same tumours (PanCanAtlas EB++ primary tumours) and the same genes.

Writes to outputs/rq1/step5f/<panel>/: lineage_by_cancer.csv, step5f_meta.json
"""

import json, os, subprocess, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rq1_04_targets import standardised_ranks  # noqa: E402

PROJ = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("WSI_DRUG_ROOT", "/mnt/d/WSI_DRUG"))
PANCAN = ROOT / "01_raw/tcga_pancan/EB++AdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz"
N_GENES, K = 5000, 10

# TCGA primary disease -> matching GDSC2 CANCER_TYPE labels (cancers without lines omitted)
LINEAGE = {
    "breast invasive carcinoma": ["Breast Carcinoma"],
    "glioblastoma multiforme": ["Glioblastoma", "Glioma"],
    "brain lower grade glioma": ["Glioma", "Glioblastoma"],
    "ovarian serous cystadenocarcinoma": ["Ovarian Carcinoma"],
    "uterine corpus endometrioid carcinoma": ["Endometrial Carcinoma"],
    "uterine carcinosarcoma": ["Endometrial Carcinoma"],
    "kidney clear cell carcinoma": ["Kidney Carcinoma"],
    "kidney papillary cell carcinoma": ["Kidney Carcinoma"],
    "kidney chromophobe": ["Kidney Carcinoma"],
    "head & neck squamous cell carcinoma": ["Head and Neck Carcinoma", "Oral Cavity Carcinoma"],
    "lung adenocarcinoma": ["Non-Small Cell Lung Carcinoma"],
    "lung squamous cell carcinoma": ["Non-Small Cell Lung Carcinoma", "Squamous Cell Lung Carcinoma"],
    "thyroid carcinoma": ["Thyroid Gland Carcinoma"],
    "prostate adenocarcinoma": ["Prostate Carcinoma"],
    "stomach adenocarcinoma": ["Gastric Carcinoma"],
    "colon adenocarcinoma": ["Colorectal Carcinoma"],
    "rectum adenocarcinoma": ["Colorectal Carcinoma"],
    "bladder urothelial carcinoma": ["Bladder Carcinoma"],
    "liver hepatocellular carcinoma": ["Hepatocellular Carcinoma"],
    "cervical & endocervical cancer": ["Cervical Carcinoma"],
    "sarcoma": ["Other Sarcomas", "Chondrosarcoma", "Osteosarcoma", "Rhabdomyosarcoma", "Ewing's Sarcoma"],
    "acute myeloid leukemia": ["Acute Myeloid Leukemia"],
    "pancreatic adenocarcinoma": ["Pancreatic Carcinoma"],
    "esophageal carcinoma": ["Esophageal Carcinoma", "Esophageal Squamous Cell Carcinoma"],
    "skin cutaneous melanoma": ["Melanoma"],
    "uveal melanoma": ["Melanoma"],
    "mesothelioma": ["Mesothelioma"],
    "diffuse large B-cell lymphoma": ["B-Cell Non-Hodgkin's Lymphoma"],
    "cholangiocarcinoma": ["Biliary Tract Carcinoma"],
}


def code_version():
    def git(*a):
        return subprocess.run(["git", *a], cwd=PROJ, capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", "code"))}


def similarity(Zt, Zl, chunk=2000):
    Rl = standardised_ranks(Zl)
    return np.vstack([standardised_ranks(Zt[i:i + chunk]) @ Rl.T / Zl.shape[1]
                      for i in range(0, len(Zt), chunk)])


def lineage_hits(S, cancers, line_type):
    top = np.argsort(-S, axis=1)[:, :K]
    rows = []
    for c, types in LINEAGE.items():
        m = cancers == c
        if not m.any():
            continue
        match = np.isin(line_type, types)
        rows.append({"cancer": c, "n_tumours": int(m.sum()), "matching_lines": int(match.sum()),
                     "top1": float(match[top[m, 0]].mean()),
                     "top10_any": float(match[top[m]].any(axis=1).mean()),
                     "top10_share": float(match[top[m]].mean()),
                     "chance": float(match.mean())})
    return pd.DataFrame(rows)


def main():
    panel = sys.argv[1] if len(sys.argv) > 1 else "sanger"
    src, out = PROJ / f"outputs/rq1/celligner/{panel}_pancan", PROJ / f"outputs/rq1/step5f/{panel}"
    out.mkdir(parents=True, exist_ok=True)

    genes = pd.read_csv(src / "genes.csv").gene.tolist()
    idx = pd.read_csv(src / "tumours_index.csv", index_col=0)      # index = sample id
    cancers = idx.cancer.values
    lines = pd.read_csv(PROJ / f"outputs/rq1/step1/{panel}/lines.csv", index_col=0)

    # after: aligned
    ta = np.load(src / "tumours_aligned.npy").astype(np.float64)
    ca = pd.read_csv(src / "celllines_aligned.csv", index_col=0)[genes]
    sel = np.argsort(-ca.var(ddof=1).values, kind="mergesort")[:N_GENES]
    mu, sd = ca.values[:, sel].mean(0), ca.values[:, sel].std(0)
    sd[sd == 0] = np.inf
    S_after = similarity((ta[:, sel] - mu) / sd, (ca.values[:, sel] - mu) / sd)
    line_type = lines.loc[ca.index, "CANCER_TYPE"].values

    # before: primary representation, same tumours and genes
    x = pd.read_csv(PANCAN, sep="\t", index_col=0).loc[genes, idx.index].T.values
    cl = pd.read_csv(PROJ / f"outputs/rq1/step1/{panel}/expression_log2tpm.csv", index_col=0).loc[ca.index, genes]
    sel_b = np.argsort(-cl.var(ddof=1).values, kind="mergesort")[:N_GENES]
    zl = (cl.values[:, sel_b] - cl.values[:, sel_b].mean(0)) / cl.values[:, sel_b].std(0)
    xs = x[:, sel_b]
    sdt = xs.std(0)
    sdt[sdt == 0] = np.inf
    S_before = similarity((xs - xs.mean(0)) / sdt, zl)

    b, a = lineage_hits(S_before, cancers, line_type), lineage_hits(S_after, cancers, line_type)
    res = b.merge(a[["cancer", "top1", "top10_any", "top10_share"]], on="cancer", suffixes=("_before", "_after"))
    res.to_csv(out / "lineage_by_cancer.csv", index=False, float_format="%.4f")

    w = res.n_tumours / res.n_tumours.sum()
    summ = {f"{m}_{t}": {"macro": round(float(res[f"{m}_{t}"].mean()), 3),
                         "tumour_weighted": round(float((res[f"{m}_{t}"] * w).sum()), 3)}
            for m in ["top1", "top10_any", "top10_share"] for t in ["before", "after"]}
    summ["chance"] = {"macro": round(float(res.chance.mean()), 3), "tumour_weighted": round(float((res.chance * w).sum()), 3)}
    br = res.set_index("cancer").loc["breast invasive carcinoma"]
    meta = {"code": code_version(), "panel": panel, "n_tumours_scored": int(res.n_tumours.sum()),
            "cancers_scored": len(res), "summary": summ,
            "breast": {k: round(float(br[k]), 3) for k in ["top1_before", "top1_after", "top10_any_before",
                                                          "top10_any_after", "chance"]}}
    (out / "step5f_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
