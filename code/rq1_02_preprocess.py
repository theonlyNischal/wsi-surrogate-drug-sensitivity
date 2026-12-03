#!/usr/bin/env python
"""
RQ1 Step 2 -- gene selection, patient folds, and per-dataset scaling (proposal §7.1, §7.2, §7.5).

Run:  python code/rq1_02_preprocess.py                      # sanger and merged, 5,000 genes
      python code/rq1_02_preprocess.py --panel sanger --n-genes 2000   # a sensitivity setting

Reads Step 1 outputs (cell-line log2 TPM), the TCGA-BRCA matrix and the patient manifest.

Writes manifests/patient_folds.csv (tracked): patient_id, er_group, fold (0-4).

Writes to outputs/rq1/step2/<panel>_g<n>/:
  genes.csv                  every candidate gene: cell-line variance, rank, selected flag
  celllines_z.csv            lines x selected genes, z-scored across the panel's lines
  patients_z_fold<k>.csv     1,097 patients x genes, scaled with mean/SD of the patients
                             NOT in fold k (fold k's patients are the held-out ones)
  patients_z_transductive.csv  scaled with all 1,097 patients (descriptive audit only)
  patient_scalers.csv        mean and SD per gene for each fold and the transductive fit
  pca.csv, pca_variance.csv  joint PCA of cell lines + patients (transductive), for the explorer
  step2_meta.json            settings, counts, fold balance, code version, input checksums

Rules
  * Genes are ranked by variance across the panel's cell lines only, so selection uses
    no patient data and is identical across folds.
  * Cell lines are z-scored across the panel's lines; patients across training patients.
    SD uses ddof=0. A gene with SD = 0 in a fit gets z = 0 for every sample it is applied to.
  * Folds: 5 folds stratified by ER group (Positive / Negative / other), seed 42.
"""

import argparse, hashlib, json, os, subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from rq1_config import BREAST, GDSC_FILE, MSUFFIX, OUTROOT, SCREEN  # noqa: E402,F401

ROOT = Path(os.environ.get("WSI_DRUG_ROOT", "/mnt/d/WSI_DRUG"))
PROJ = Path(__file__).resolve().parents[1]
STEP1 = OUTROOT / "step1"
OUT = OUTROOT / "step2"
MANIFEST = PROJ / "manifests/patient_manifest.csv"
FOLDS = PROJ / "manifests/patient_folds.csv"
TCGA = ROOT / "01_raw/tcga_brca/expression/TCGA.BRCA.sampleMap_HiSeqV2_PANCAN/HiSeqV2_PANCAN"

N_FOLDS, SEED = 5, 42
N_PCS = 10


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def code_version():
    def git(*a):
        return subprocess.run(["git", *a], cwd=PROJ, capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", "code"))}


# ── folds ───────────────────────────────────────────────────────────────────

def make_folds(manifest):
    """ER-stratified patient folds. Rebuilt every run and checked against the saved file."""
    m = manifest.sort_values("patient_id").reset_index(drop=True)
    er = m.er_status.where(m.er_status.isin(["Positive", "Negative"]), "other")
    folds = np.empty(len(m), dtype=int)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for k, (_, test) in enumerate(skf.split(m, er)):
        folds[test] = k
    f = pd.DataFrame({"patient_id": m.patient_id, "er_group": er, "fold": folds})

    if FOLDS.exists():
        old = pd.read_csv(FOLDS)
        if not old.equals(f):
            raise SystemExit(f"{FOLDS} differs from the folds rebuilt now; refusing to overwrite")
    else:
        f.to_csv(FOLDS, index=False)
    return f


# ── scaling ─────────────────────────────────────────────────────────────────

def fit_scaler(x):
    mu, sd = x.mean(axis=0), x.std(axis=0, ddof=0)
    return mu, sd


def apply_scaler(x, mu, sd):
    z = (x - mu) / sd.where(sd > 0, np.inf)   # SD = 0 -> z = 0
    return z


# ── one configuration ───────────────────────────────────────────────────────

def run(panel, n_genes, tcga, manifest, folds):
    tag = f"{panel}_g{n_genes if n_genes else 'all'}"
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)

    cl = pd.read_csv(STEP1 / panel / "expression_log2tpm.csv", index_col=0)
    lines = pd.read_csv(STEP1 / panel / "lines.csv", index_col=0)

    # gene selection: variance across cell lines only
    var = cl.var(axis=0, ddof=1).sort_values(ascending=False, kind="mergesort")
    genes = pd.DataFrame({"gene": var.index, "cellline_variance": var.values,
                          "rank": np.arange(1, len(var) + 1)})
    n = len(var) if not n_genes else n_genes
    genes["selected"] = genes["rank"] <= n
    sel = genes.loc[genes.selected, "gene"].tolist()

    # patients: rows ordered as in the folds file
    pt = tcga.loc[sel, manifest.set_index("patient_id").loc[folds.patient_id, "expr_sample_id"]].T
    pt.index = folds.patient_id.values
    genes["tcga_sd_all_patients"] = genes.gene.map(tcga.std(axis=1, ddof=0))
    genes.to_csv(out / "genes.csv", index=False, float_format="%.6f")

    # cell lines
    mu, sd = fit_scaler(cl[sel])
    cz = apply_scaler(cl[sel], mu, sd)
    cz.to_csv(out / "celllines_z.csv", float_format="%.4f")
    zero_sd = {"celllines": int((sd == 0).sum())}

    # patients: one scaler per fold (fit on the other folds) + transductive
    scalers = []
    fits = {f"fold{k}": folds.fold.values != k for k in range(N_FOLDS)}
    fits["transductive"] = np.ones(len(folds), dtype=bool)
    for name, train in fits.items():
        mu_p, sd_p = fit_scaler(pt[train])
        z = apply_scaler(pt, mu_p, sd_p)
        z.to_csv(out / f"patients_z_{name}.csv", float_format="%.4f")
        scalers.append(pd.DataFrame({"fit": name, "gene": sel, "mean": mu_p.values, "sd": sd_p.values}))
        zero_sd[name] = int((sd_p == 0).sum())
    pd.concat(scalers).to_csv(out / "patient_scalers.csv", index=False, float_format="%.6f")

    # joint PCA (transductive patient scaling) for the explorer's map
    zt = pd.read_csv(out / "patients_z_transductive.csv", index_col=0)
    both = pd.concat([cz, zt])
    pca = PCA(n_components=N_PCS, random_state=SEED).fit(both.values)
    pcs = pd.DataFrame(pca.transform(both.values), index=both.index,
                       columns=[f"PC{i + 1}" for i in range(N_PCS)])
    man = manifest.set_index("patient_id")
    info = pd.concat([
        pd.DataFrame({"source": "cell line", "label": lines.CELL_LINE_NAME,
                      "group": lines.CANCER_TYPE, "er_status": "", "pam50": ""}, index=lines.index),
        pd.DataFrame({"source": "TCGA patient", "label": zt.index,
                      "group": "TCGA-BRCA tumour", "er_status": man.loc[zt.index, "er_status"].values,
                      "pam50": man.loc[zt.index, "pam50_rnaseq"].values}, index=zt.index),
    ])
    info.join(pcs).rename_axis("id").to_csv(out / "pca.csv", float_format="%.4f")
    pd.DataFrame({"pc": pcs.columns, "explained_variance_ratio": pca.explained_variance_ratio_}) \
        .to_csv(out / "pca_variance.csv", index=False, float_format="%.5f")

    sel_zero_tcga = genes.loc[genes.selected & (genes.tcga_sd_all_patients == 0), "gene"].tolist()
    return tag, {
        "panel": panel,
        "n_lines": len(cl),
        "n_candidate_genes": len(var),
        "n_selected_genes": len(sel),
        "variance_cutoff": float(var.iloc[n - 1]),
        "selected_genes_constant_in_tcga": sel_zero_tcga,
        "zero_sd_genes_per_fit": zero_sd,
        "pca_explained_variance_first3": [round(float(v), 4) for v in pca.explained_variance_ratio_[:3]],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", choices=["sanger", "merged"], action="append")
    ap.add_argument("--n-genes", type=int, default=5000, help="0 = all genes")
    a = ap.parse_args()
    panels = a.panel or ["sanger", "merged"]

    manifest = pd.read_csv(MANIFEST)
    folds = make_folds(manifest)
    used = open(STEP1 / "genes_used.txt").read().split()
    tcga = pd.read_csv(TCGA, sep="\t", index_col=0).loc[used, manifest.expr_sample_id]

    balance = pd.crosstab(folds.fold, folds.er_group)
    meta = {
        "code": code_version(),
        "inputs": [{"file": str(p.relative_to(ROOT)), "sha256": sha256(p)} for p in [TCGA]]
                  + [{"file": str(MANIFEST.relative_to(PROJ)), "sha256": sha256(MANIFEST)}],
        "step1_code": json.load(open(STEP1 / "step1_meta.json"))["code"],
        "folds": {"n_folds": N_FOLDS, "seed": SEED, "stratify": "er_group",
                  "sizes": folds.fold.value_counts().sort_index().tolist(),
                  "er_by_fold": balance.to_dict(orient="index")},
        "scaling": "per gene z-score, ddof=0; SD=0 -> z=0",
        "configs": {},
    }
    for p in panels:
        tag, info = run(p, a.n_genes, tcga, manifest, folds)
        meta["configs"][tag] = info
        mp = OUT / tag / "step2_meta.json"
        mp.write_text(json.dumps({**meta, "configs": {tag: info}}, indent=2, default=int) + "\n")
    print(json.dumps({k: meta[k] for k in ["folds", "configs"]}, indent=2, default=int))


if __name__ == "__main__":
    main()
