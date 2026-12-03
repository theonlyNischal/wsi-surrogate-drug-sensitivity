#!/usr/bin/env python
"""
Celligner alignment of GDSC cell lines to TCGA-BRCA tumours with the ORIGINAL package
(celligner 1.1.0, Broad), proposal §7.1 / §7.2 sensitivity setting.

Runs in the isolated conda env `celligner` (spec in code/celligner/environment.yml), with R on
PATH (export PATH=<env>/bin:$PATH; export R_HOME=$(<env>/bin/R RHOME)):
  <env>/bin/python code/celligner/run_celligner.py [sanger|merged] [brca|pancan]

Reference ("fit") tumours:
  brca    the 1,097 TCGA-BRCA patients from the per-cohort Xena matrix (first run; documented
          negative result: lineage matching degraded)
  pancan  all primary tumours of the PanCanAtlas batch-adjusted matrix (EB++, ~9,900 samples,
          33 cancers), as in the published workflow; genes with any missing value among those
          tumours are dropped. BRCA patients are taken from this matrix.

Inputs: Step 1 cell-line log2(TPM+1) (16,943 genes) and the TCGA-BRCA Xena matrix (same
genes, 1,097 primary-tumour patients). Package defaults are used unchanged: mean-centring per
dataset, Louvain clusters (20 neighbours, 70 PCs, resolution 5), limma F-test top 1,000
genes per dataset, 4 contrastive PCs (alpha 1) regressed out of both datasets, then Marioni
MNN (k1 = 5, k2 = 50) moving cell lines onto tumours. One deviation: the gene universe is our
16,943 shared genes instead of the package's Ensembl "useful biotype" list (which it would
download from an archived BioMart server).

Tumours are the reference ("fit"), cell lines are corrected ("transform"), as in the
published workflow. All tumours are used: the alignment is transductive (descriptive).

Writes to outputs/rq1/celligner/<panel> (brca) or <panel>_pancan (pancan):
  patients_aligned.csv   tumours after centring and cPC removal (patients x genes)
  celllines_aligned.csv  cell lines after cPC removal and MNN correction (lines x genes)
  celligner_meta.json    versions, parameters, genes used, MNN pairs, timings
  pancan only: tumours_aligned.npy (float32, all reference tumours) + tumours_index.csv
"""

import json, os, sys, time
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

import celligner
from celligner import Celligner, params

PROJ = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("WSI_DRUG_ROOT", "/mnt/d/WSI_DRUG"))
TCGA = ROOT / "01_raw/tcga_brca/expression/TCGA.BRCA.sampleMap_HiSeqV2_PANCAN/HiSeqV2_PANCAN"
PANCAN = ROOT / "01_raw/tcga_pancan/EB++AdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz"
PHENO = ROOT / "01_raw/tcga_pancan/TCGA_phenotype_denseDataOnlyDownload.tsv.gz"
PRIMARY = ("Primary Tumor", "Primary Blood Derived Cancer - Peripheral Blood")


def load_pancan(genes):
    """Primary tumours (one per patient) x genes without missing values; index = sample id."""
    x = pd.read_csv(PANCAN, sep="\t", index_col=0)
    ph = pd.read_csv(PHENO, sep="\t").set_index("sample")
    samples = [c for c in x.columns if ph.sample_type.get(c) in PRIMARY]
    tc = x.loc[[g for g in genes if g in x.index], samples].T
    assert tc.index.str[:12].is_unique
    info = pd.DataFrame({"sample": tc.index, "patient_id": tc.index.str[:12],
                         "cancer": ph.loc[tc.index, "_primary_disease"].values})
    return tc.loc[:, ~tc.isna().any()], info


def main():
    panel = sys.argv[1] if len(sys.argv) > 1 else "sanger"
    reference = sys.argv[2] if len(sys.argv) > 2 else "brca"
    out = PROJ / "outputs/rq1/celligner" / (panel if reference == "brca" else f"{panel}_{reference}")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    cl = pd.read_csv(PROJ / f"outputs/rq1/step1/{panel}/expression_log2tpm.csv", index_col=0)
    genes = list(cl.columns)
    man = pd.read_csv(PROJ / "manifests/patient_manifest.csv")
    if reference == "brca":
        tc = pd.read_csv(TCGA, sep="\t", index_col=0).loc[genes, man.expr_sample_id].T
        tc.index = man.patient_id.values
        info = None
    else:
        tc, info = load_pancan(genes)
        cl = cl.loc[:, tc.columns]
    assert not tc.isna().any().any() and not cl.isna().any().any()

    # genes constant in either dataset break the per-dataset steps; drop and record them
    keep = (tc.std() > 0) & (cl.std() > 0)
    tc, cl = tc.loc[:, keep], cl.loc[:, keep]

    # Our genes are passed as the package's gene file, so it does not query the archived
    # Ensembl BioMart server and does not apply its biotype filter (deviation, recorded).
    # (A DataFrame cannot be passed: the constructor tests `if gene_file:`.)
    gene_file = SimpleNamespace(ensembl_gene_id=pd.Series(list(tc.columns)))
    model = Celligner(gene_file=gene_file, make_plots=False)
    model.fit(tc)                                   # tumours = reference
    corrected, fit_centred, mnn_pairs = model.transform(cl, only_transform=False)

    # tumours as the package aligns them: centred, then the contrastive PCs regressed out
    L = model.cpca_loadings
    tumours = fit_centred - LinearRegression(fit_intercept=False).fit(L.T, fit_centred.T).predict(L.T).T
    tumours = pd.DataFrame(np.asarray(tumours), index=fit_centred.index, columns=fit_centred.columns)
    # Celligner reorders genes internally (set of common genes): keep ITS labels, never ours
    if not isinstance(corrected, pd.DataFrame):
        corrected = pd.DataFrame(np.asarray(corrected), index=model.transform_input.index,
                                 columns=model.transform_input.columns)
    assert set(corrected.columns) == set(tumours.columns) and set(corrected.index) == set(cl.index)
    order = sorted(tumours.columns)
    tumours, corrected = tumours[order], corrected.loc[cl.index, order]

    if info is None:
        tumours.to_csv(out / "patients_aligned.csv", float_format="%.5f")
    else:
        np.save(out / "tumours_aligned.npy", tumours.values.astype(np.float32))
        info.set_index("sample").loc[tumours.index].rename_axis("sample").to_csv(out / "tumours_index.csv")
        pd.Series(tumours.columns).to_csv(out / "genes.csv", index=False, header=["gene"])
        brca = tumours.loc[man.expr_sample_id.values]
        brca.index = man.patient_id.values
        brca.to_csv(out / "patients_aligned.csv", float_format="%.5f")
    corrected.to_csv(out / "celllines_aligned.csv", float_format="%.5f")
    meta = {
        "panel": panel, "reference": reference, "celligner_version": getattr(celligner, "__version__", "1.1.0"),
        "params": {"top_k_genes": params.TOP_K_GENES, "cpca": params.CPCA_PARAMS, "cpca_ncomp": params.CPCA_NCOMP,
                   "mnn": params.MNN_PARAMS, "louvain": params.LOUVAIN_PARAMS, "neighbors": params.SC_NEIGH_PARAMS,
                   "method": model.method},
        "n_patients": int(len(tumours)) if info is None else int(len(man)), "n_lines": int(len(corrected)),
        "gene_file": "Step 1 shared genes (no Ensembl biotype filter)" + ("" if info is None else "; genes with missing values in the pan-cancer matrix dropped"),
        "reference_tumours": int(len(tumours)),
        "reference_cancers": None if info is None else info.cancer.value_counts().to_dict(),
        "genes_in": len(genes), "genes_dropped_constant": int((~keep).sum()), "genes_used": int(keep.sum()),
        "tumour_clusters": int(len(set(model.fit_clusters))),
        "cellline_clusters": int(len(set(model.transform_clusters))),
        "differential_genes_used_for_mnn": len(set(model.differential_genes_names)),
        "mnn_pairs": int(len(mnn_pairs)) if mnn_pairs is not None else None,
        "seconds": round(time.time() - t0),
    }
    (out / "celligner_meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    print(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
