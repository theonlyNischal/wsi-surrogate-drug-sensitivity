#!/usr/bin/env python
"""
RQ1 reproduction track -- the label transfer of Dashtiahangar & Yuan 2026 (IEEE Access 14:40340,
doi:10.1109/ACCESS.2026.3674022), Methods III-A to III-C, rebuilt as published (proposal §7.1).

Run:  python code/rq1_06_reproduction.py            # both confounder variants

Steps as stated in the paper:
  1  TCGA-BRCA Xena HiSeqV2 (log2 normalised counts + 1, NOT mean-centred), 1,097 primary
     tumours; GDSC cell-line RNA-seq log2(TPM + 1).
  2  Protein-coding genes only (GENCODE v24, GRCh37 mapping).
  3  Remove the curated confounder genes (see deviations).
  4  Expression >= 1.0 in at least 50% of samples, within each cohort.
  5  TCGA only: drop genes with |Spearman rho| >= 0.3 with the ESTIMATE stromal or immune score.
  6  Intersect the TCGA and GDSC gene sets; rank by MAD in GDSC (reported only; all genes used).
  7  Per-gene z-score within each dataset (all samples).
  8  Pearson correlation between every tumour and every cell line over the shared genes.
  9  Top k = 10 lines; keep the rank-1 line plus any other with rho >= 0.15; weights rho^2;
     weighted average of GDSC2 LN_IC50 over the kept lines measured for the drug (untested
     pairs skipped); missing if none is measured.
 Reported by the paper, used as checks: TCGA 10,705 genes, GDSC 9,823, shared 8,022;
 mean rank-1 rho 0.2525; 1.8% missing targets.

Deviations (all recorded in the meta):
  * The 221 confounder genes are unpublished (authors emailed 2026-10-14, no reply). Variant
    "hk_eisenberg" removes the Eisenberg & Levanon 2013 housekeeping list instead; variant
    "none" removes nothing. Together they bound the effect of this step.
  * Cell lines: our Sanger panel (397 GDSC2 lines with Sanger RNA, Cell Model Passports
    release 2026-03-23) instead of the paper's 457 lines.
  * AUC targets are built with the same weights in addition to LN_IC50.

Writes to outputs/rq1/step6_reproduction/<variant>/: targets_ln_ic50.csv, targets_auc.csv,
neighbours.csv, genes.csv; and outputs/rq1/step6_reproduction/step6_meta.json
"""

import gzip, hashlib, json, os, re, subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("WSI_DRUG_ROOT", "/mnt/d/WSI_DRUG"))
PROJ = Path(__file__).resolve().parents[1]
OUT = PROJ / "outputs/rq1/step6_reproduction"
HISEQ = ROOT / "01_raw/tcga_brca/expression_hiseqv2_raw/TCGA.BRCA.sampleMap_HiSeqV2.gz"
TPM = ROOT / "01_raw/gdsc/rnaseq/rnaseq_merged_rsem_tpm_20260323.csv"
GTF = ROOT / "01_raw/annotation_gencode_v24lift37/gencode.v24lift37.annotation.gtf.gz"
HK = ROOT / "01_raw/housekeeping_eisenberg2013/HK_genes.txt"
ESTIMATE = ROOT / "01_raw/tcga_brca/estimate/breast_cancer_RNAseqV2.txt"
MANIFEST = PROJ / "manifests/patient_manifest.csv"
STEP1, STEP4 = PROJ / "outputs/rq1/step1/sanger", PROJ / "outputs/rq1/step4/sanger_g5000"

EXPR_MIN, EXPR_FRAC, TME_RHO = 1.0, 0.5, 0.3
K, RHO_MIN = 10, 0.15
PAPER = {"tcga_genes": 10705, "gdsc_genes": 9823, "shared_genes": 8022, "rank1_rho_mean": 0.2525,
         "missing_share": 0.018, "cell_lines": 457}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def code_version():
    def git(*a):
        return subprocess.run(["git", *a], cwd=PROJ, capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", "code"))}


# ── inputs ──────────────────────────────────────────────────────────────────

def protein_coding():
    genes = set()
    with gzip.open(GTF, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            col = line.split("\t", 9)
            if col[2] != "gene":
                continue
            if 'gene_type "protein_coding"' in col[8]:
                genes.add(re.search(r'gene_name "([^"]+)"', col[8]).group(1))
    return genes


def housekeeping():
    genes = []
    for line in HK.read_text().splitlines():
        tok = line.strip().split()
        if tok:
            genes.append(tok[0])
    return set(genes)


def load_tcga(man):
    x = pd.read_csv(HISEQ, sep="\t", index_col=0)
    x = x[man.expr_sample_id].T
    x.index = man.patient_id.values
    return x


def load_gdsc(lines):
    hdr = pd.read_csv(TPM, header=None, nrows=1, low_memory=False).iloc[0]
    col = {m: i for i, m in enumerate(hdr) if i >= 3}
    t = pd.read_csv(TPM, header=None, skiprows=4, usecols=[0] + [col[m] for m in lines], low_memory=False)
    t.columns = ["gene"] + list(lines)
    t = t.groupby("gene").mean()            # no duplicated symbols among used genes (Step 1)
    t = t.loc[~t.isna().any(axis=1)]        # genes not quantified in every line
    return t.T                              # already log2(TPM + 1) (checked in Step 1)


def expressed(x):
    return set(x.columns[(x >= EXPR_MIN).mean() >= EXPR_FRAC])


def tme_genes(tcga, man):
    est = pd.read_csv(ESTIMATE, sep="\t").set_index("ID")
    sid = man.set_index("patient_id").loc[tcga.index, "expr_sample_id"]
    have = sid.isin(est.index).values
    rk = tcga[have].rank()
    out = set()
    for s in ["Stromal_score", "Immune_score"]:
        sc = est.loc[sid[have].values, s].rank().set_axis(rk.index)
        rho = rk.corrwith(sc)
        out |= set(rho.index[rho.abs() >= TME_RHO])
    return out, int(have.sum())


# ── transfer ────────────────────────────────────────────────────────────────

def zscore(x):
    return (x - x.mean()) / x.std(ddof=1)


def transfer(zt, zc, Y):
    """Pearson similarity, top-10, rank-1 + rho >= 0.15, rho^2-weighted average skipping NaN."""
    a = zt.values - zt.values.mean(axis=1, keepdims=True)
    b = zc.values - zc.values.mean(axis=1, keepdims=True)
    S = (a / np.linalg.norm(a, axis=1, keepdims=True)) @ (b / np.linalg.norm(b, axis=1, keepdims=True)).T
    order = np.argsort(-S, axis=1, kind="mergesort")[:, :K]
    s = np.take_along_axis(S, order, axis=1)
    keep = s >= RHO_MIN
    keep[:, 0] = True                                    # the rank-1 neighbour is mandatory
    w = np.where(keep, s ** 2, 0.0)                      # n_patients x K
    out = {}
    for m, y in Y.items():
        yk = y.values[order]                             # n_patients x K x drugs
        mask = ~np.isnan(yk)
        ww = w[:, :, None] * mask
        num = np.einsum("pkd,pkd->pd", ww, np.nan_to_num(yk))
        den = ww.sum(axis=1)
        out[m] = pd.DataFrame(np.where(den > 0, num / np.where(den > 0, den, 1), np.nan),
                              index=zt.index, columns=y.columns)
    nb = pd.DataFrame({"patient_id": np.repeat(zt.index, K), "rank": np.tile(np.arange(1, K + 1), len(zt)),
                       "SANGER_MODEL_ID": zc.index.values[order.ravel()], "rho": s.ravel(),
                       "kept": keep.ravel()})
    return out, nb, S


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(MANIFEST)
    lines = pd.read_csv(STEP1 / "lines.csv", index_col=0).index
    Y = {m: pd.read_csv(STEP1 / f"{m.lower()}.csv", index_col=0).loc[lines] for m in ["LN_IC50", "AUC"]}

    pc = protein_coding()
    hk = housekeeping()
    tcga = load_tcga(man)
    gdsc = load_gdsc(lines)
    tme, n_est = tme_genes(tcga, man)

    meta = {"code": code_version(), "paper_reported": PAPER,
            "inputs": [{"file": str(p.relative_to(ROOT)), "sha256": sha256(p)} for p in [HISEQ, GTF, HK, ESTIMATE]],
            "settings": {"expr_min": EXPR_MIN, "expr_frac": EXPR_FRAC, "tme_rho": TME_RHO, "k": K, "rho_min": RHO_MIN},
            "counts": {"protein_coding_gencode_v24": len(pc), "housekeeping_list": len(hk),
                       "patients": len(tcga), "patients_with_estimate": n_est, "cell_lines": len(lines),
                       "tcga_genes_in": tcga.shape[1], "gdsc_genes_in": gdsc.shape[1],
                       "tme_associated_genes": len(tme)},
            "variants": {}}

    for variant, confound in [("none", set()), ("hk_eisenberg", hk)]:
        tc_pc = set(tcga.columns) & pc
        gd_pc = set(gdsc.columns) & pc
        tc_set = (tc_pc - confound) & expressed(tcga[sorted(tc_pc - confound)])
        tc_set -= tme
        gd_set = (gd_pc - confound) & expressed(gdsc[sorted(gd_pc - confound)])
        shared = sorted(tc_set & gd_set)

        zt, zc = zscore(tcga[shared]), zscore(gdsc[shared])
        T, nb, S = transfer(zt, zc, Y)
        d = OUT / variant
        d.mkdir(exist_ok=True)
        for m, t in T.items():
            t.rename_axis("patient_id").to_csv(d / f"targets_{m.lower()}.csv", float_format="%.5f")
        nb.to_csv(d / "neighbours.csv", index=False, float_format="%.5f")
        mad = (gdsc[shared] - gdsc[shared].median()).abs().median().sort_values(ascending=False)
        pd.DataFrame({"gene": mad.index, "gdsc_mad": mad.values}).to_csv(d / "genes.csv", index=False, float_format="%.5f")

        rank1 = nb[nb["rank"] == 1].rho
        kept = nb.groupby("patient_id").kept.sum()
        info = {
            "confounders_removed_from_pc": len((tc_pc | gd_pc) & confound),
            "tcga_genes_after_filters": len(tc_set), "gdsc_genes_after_filters": len(gd_set),
            "shared_genes": len(shared),
            "rank1_rho_mean": round(float(rank1.mean()), 4), "rank1_rho_quantiles": [round(float(q), 3) for q in rank1.quantile([0, .5, 1])],
            "kept_neighbours_quantiles": [int(q) for q in kept.quantile([0, .25, .5, .75, 1])],
            "patients_with_only_rank1": int((kept == 1).sum()),
            "missing_share_ln_ic50": round(float(T["LN_IC50"].isna().values.mean()), 4),
        }
        # agreement with our primary targets (per-drug Spearman across patients)
        for c in ["knn", "ridge"]:
            for m in ["LN_IC50", "AUC"]:
                prim = pd.read_csv(STEP4 / f"targets/{c}_{m.lower()}_transductive.csv", index_col=0).loc[T[m].index]
                r = T[m].rank().corrwith(prim.rank())
                info[f"spearman_vs_primary_{c}_{m.lower()}_median"] = round(float(r.median()), 3)
        meta["variants"][variant] = info
        print(variant, json.dumps(info), flush=True)

    a = pd.read_csv(OUT / "none/targets_ln_ic50.csv", index_col=0)
    b = pd.read_csv(OUT / "hk_eisenberg/targets_ln_ic50.csv", index_col=0)
    meta["hk_vs_none_ln_ic50_spearman_median"] = round(float(a.rank().corrwith(b.rank()).median()), 3)
    (OUT / "step6_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ["counts", "hk_vs_none_ln_ic50_spearman_median"]}, indent=1))


if __name__ == "__main__":
    main()
