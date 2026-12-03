#!/usr/bin/env python
"""
RQ1 Step 1 -- cell-line source tables (proposal §6.5, §7.1).

Run:  python code/rq1_01_celllines.py

Builds, for each cell-line panel, the tables every later RQ1 step reads:

  panel "sanger"  GDSC2 lines with Sanger RNA-seq        (primary, Decision 1)
  panel "merged"  GDSC2 lines with Sanger or Broad RNA   (sensitivity / breast checks)

Writes to outputs/rq1/step1/<panel>/:
  ln_ic50.csv             lines x DRUG_ID   fitted ln(IC50, uM); blank = not screened
  auc.csv                 lines x DRUG_ID   fitted AUC over the tested range (0-1)
  extrap_high.csv         lines x DRUG_ID   1 if LN_IC50 > ln(MAX_CONC) of that screen
  extrap_low.csv          lines x DRUG_ID   1 if LN_IC50 < ln(MIN_CONC) of that screen
  response_long.csv       one row per (line, drug) with conc range, fit RMSE, flags
  drugs.csv               one row per DRUG_ID: annotation, coverage, spread, extrapolation
  lines.csv               one row per line: name, cancer type, RNA source, drugs screened
  expression_log2tpm.csv  lines x genes     log2(TPM + 1), genes in genes_used.txt
and to outputs/rq1/step1/:
  shared_genes.txt        gene symbols present in both GDSC RNA and TCGA-BRCA
  genes_used.txt          shared genes quantified in every line of the merged panel
  step1_meta.json         input checksums, code version, counts, handling decisions

Rules
  * One response per (line, DRUG_ID); the script stops if GDSC2 has duplicates.
  * DRUG_ID is the compound key (Decision 2): same-name IDs stay separate.
  * Extrapolation is judged against each screen's own MIN/MAX_CONC, because one
    DRUG_ID can have been screened over different ranges.
  * No patient data is read except the TCGA gene list (to define shared genes).
"""

import hashlib, json, os, subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from rq1_config import BREAST, GDSC_FILE, MSUFFIX, OUTROOT, SCREEN  # noqa: F401

ROOT = Path(os.environ.get("WSI_DRUG_ROOT", "/mnt/d/WSI_DRUG"))
PROJ = Path(__file__).resolve().parents[1]
OUT = OUTROOT / "step1"

TPM = ROOT / "01_raw/gdsc/rnaseq/rnaseq_merged_rsem_tpm_20260323.csv"
TCGA = ROOT / "01_raw/tcga_brca/expression/TCGA.BRCA.sampleMap_HiSeqV2_PANCAN/HiSeqV2_PANCAN"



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


# ── inputs ──────────────────────────────────────────────────────────────────

def load_response():
    d = pd.read_excel(GDSC_FILE)
    assert set(d.DATASET) == {SCREEN.upper()}
    if "CANCER_TYPE" not in d:      # GDSC1 names the TCGA-style label TCGA_DESC
        d["CANCER_TYPE"] = d["TCGA_DESC"].fillna("UNCLASSIFIED")
    if d.duplicated(["SANGER_MODEL_ID", "DRUG_ID"]).any():
        raise SystemExit("duplicate (line, DRUG_ID) rows in GDSC2; add a replicate rule")
    d["extrap_high"] = d.LN_IC50 > np.log(d.MAX_CONC)
    d["extrap_low"] = d.LN_IC50 < np.log(d.MIN_CONC)
    return d


def load_rna_header():
    """Model id -> RNA source ('Sanger' / 'Broad') from the 3 header rows of the TPM file."""
    h = pd.read_csv(TPM, header=None, nrows=3, low_memory=False)
    return pd.Series(h.iloc[2, 3:].values, index=h.iloc[0, 3:].values, name="rna_source")


def load_expression(models, genes):
    """log2(TPM + 1) for the given models (rows) and genes (columns).

    The Cell Model Passports "rsem_tpm" matrix is already log2(TPM + 1): undoing the
    log gives per-model sums near 1e6, as TPM must. The check below stops the script
    if a different file (raw TPM, FPKM) is ever pointed at TPM.
    """
    hdr = pd.read_csv(TPM, header=None, nrows=1, low_memory=False).iloc[0]
    col = {m: i for i, m in enumerate(hdr) if i >= 3}
    use = [0] + [col[m] for m in models]
    t = pd.read_csv(TPM, header=None, skiprows=4, usecols=use, low_memory=False)
    t.columns = ["gene_symbol"] + list(models)

    tpm_sums = (2.0 ** t.iloc[:, 1:] - 1).sum()
    if not 0.9e6 < tpm_sums.median() < 1.01e6:
        raise SystemExit(f"TPM file is not log2(TPM+1): median 2^x-1 sum = {tpm_sums.median():.0f}")
    t = t[t.gene_symbol.isin(genes)]

    # duplicated symbols: average them (recorded in meta; none among shared genes so far)
    dups = sorted(t.gene_symbol[t.gene_symbol.duplicated()].unique())
    t = t.groupby("gene_symbol").mean()

    # genes not quantified in every line are annotation gaps (all-blank snoRNAs,
    # genes absent from the Broad annotation), so drop them for every panel
    unmeasured = sorted(t.index[t.isna().any(axis=1)])
    t = t.drop(index=unmeasured)
    x = t.T.astype("float64")
    return x[sorted(x.columns)], {"median_model_tpm_sum": round(float(tpm_sums.median())),
                                  "duplicated_symbols_averaged": dups,
                                  "dropped_not_measured_in_all_lines": len(unmeasured),
                                  "dropped_gene_list": unmeasured}


# ── tables ──────────────────────────────────────────────────────────────────

def wide(d, value, lines, drugs):
    w = d.pivot(index="SANGER_MODEL_ID", columns="DRUG_ID", values=value)
    return w.reindex(index=lines, columns=drugs)


def drug_table(d, lines, breast):
    g = d.groupby("DRUG_ID")
    t = g[["DRUG_NAME", "PUTATIVE_TARGET", "PATHWAY_NAME"]].first()
    t["n_lines"] = g.SANGER_MODEL_ID.nunique()
    t["coverage"] = t.n_lines / len(lines)
    t["n_breast_lines"] = d[d.SANGER_MODEL_ID.isin(breast)].groupby("DRUG_ID").size()
    t["n_breast_lines"] = t.n_breast_lines.fillna(0).astype(int)
    t["share_extrap_high"] = g.extrap_high.mean()
    t["share_extrap_low"] = g.extrap_low.mean()
    for v in ["LN_IC50", "AUC"]:
        t[f"{v.lower()}_mean"] = g[v].mean()
        t[f"{v.lower()}_sd"] = g[v].std()
    t["ln_ic50_sd_measured_only"] = (d[~d.extrap_high & ~d.extrap_low]
                                     .groupby("DRUG_ID").LN_IC50.std())
    t["n_conc_ranges"] = g.MAX_CONC.nunique()
    t["max_conc_min"] = g.MAX_CONC.min()
    t["max_conc_max"] = g.MAX_CONC.max()
    t["median_fit_rmse"] = g.RMSE.median()
    t["name_shared_with_other_id"] = t.DRUG_NAME.duplicated(keep=False)
    return t


def line_table(d, src, lines):
    t = (d.drop_duplicates("SANGER_MODEL_ID")
          .set_index("SANGER_MODEL_ID")[["CELL_LINE_NAME", "CANCER_TYPE"]]
          .reindex(lines))
    t["is_breast"] = t.CANCER_TYPE == BREAST
    t["rna_source"] = src.reindex(lines)
    t["n_drugs_screened"] = d.groupby("SANGER_MODEL_ID").DRUG_ID.nunique().reindex(lines)
    t.index.name = "SANGER_MODEL_ID"
    return t


def write_panel(name, d, src, lines, expr):
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    d = d[d.SANGER_MODEL_ID.isin(lines)]
    drugs = sorted(d.DRUG_ID.unique())
    breast = set(d.loc[d.CANCER_TYPE == BREAST, "SANGER_MODEL_ID"])

    wide(d, "LN_IC50", lines, drugs).to_csv(out / "ln_ic50.csv", float_format="%.5f")
    wide(d, "AUC", lines, drugs).to_csv(out / "auc.csv", float_format="%.5f")
    for f in ["extrap_high", "extrap_low"]:
        wide(d.assign(**{f: d[f].astype(int)}), f, lines, drugs).to_csv(out / f"{f}.csv")

    keep = ["SANGER_MODEL_ID", "CELL_LINE_NAME", "CANCER_TYPE", "DRUG_ID", "DRUG_NAME",
            "MIN_CONC", "MAX_CONC", "LN_IC50", "AUC", "RMSE", "Z_SCORE",
            "extrap_high", "extrap_low"]
    d[keep].sort_values(["DRUG_ID", "SANGER_MODEL_ID"]).to_csv(out / "response_long.csv", index=False)

    dt = drug_table(d, lines, breast)
    dt.to_csv(out / "drugs.csv", float_format="%.5f")
    lt = line_table(d, src, lines)
    lt.to_csv(out / "lines.csv")
    expr.loc[lines].to_csv(out / "expression_log2tpm.csv", float_format="%.4f")

    cells = len(lines) * len(drugs)
    return {
        "n_lines": len(lines),
        "n_breast_lines": int(lt.is_breast.sum()),
        "rna_source": lt.rna_source.value_counts().to_dict(),
        "n_drugs": len(drugs),
        "matrix_cells": cells,
        "screened_cells": len(d),
        "share_missing": round(1 - len(d) / cells, 4),
        "share_extrap_high_all_values": round(float(d.extrap_high.mean()), 4),
        "share_extrap_low_all_values": round(float(d.extrap_low.mean()), 4),
        "share_extrap_high_median_drug": round(float(dt.share_extrap_high.median()), 4),
        "drugs_over_half_extrap_high": int((dt.share_extrap_high > .5).sum()),
        "lines_per_drug_min_median_max": [int(dt.n_lines.min()), int(dt.n_lines.median()),
                                          int(dt.n_lines.max())],
        "cancer_types": int(lt.CANCER_TYPE.nunique()),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load_response()
    src = load_rna_header()

    screened = set(d.SANGER_MODEL_ID)
    panels = {
        "sanger": sorted(screened & set(src.index[src.values == "Sanger"])),
        "merged": sorted(screened & set(src.index)),
    }

    tcga_genes = set(pd.read_csv(TCGA, sep="\t", usecols=[0]).iloc[:, 0])
    rna_genes = set(pd.read_csv(TPM, header=None, skiprows=4, usecols=[0]).iloc[:, 0])
    shared = sorted(tcga_genes & rna_genes)
    (OUT / "shared_genes.txt").write_text("\n".join(shared) + "\n")

    # one read of the merged panel; the Sanger panel is a subset of it
    expr, expr_notes = load_expression(panels["merged"], set(shared))
    (OUT / "genes_used.txt").write_text("\n".join(expr.columns) + "\n")

    meta = {
        "code": code_version(),
        "inputs": [{"file": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha256(p)}
                   for p in [GDSC_FILE, TPM, TCGA]],
        "genes": {"gdsc_rna": len(rna_genes), "tcga": len(tcga_genes), "shared": len(shared),
                  "used": expr.shape[1], **expr_notes},
        "transform": "none: source matrix is already log2(TPM + 1) (checked via TPM sums)",
        "extrapolation_rule": "per screen: LN_IC50 > ln(MAX_CONC) high; < ln(MIN_CONC) low",
        "panels": {},
    }
    for name, lines in panels.items():
        meta["panels"][name] = write_panel(name, d, src, lines, expr)

    (OUT / "step1_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ["genes", "panels"]}, indent=2))


if __name__ == "__main__":
    main()
