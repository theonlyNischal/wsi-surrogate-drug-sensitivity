#!/usr/bin/env python
"""
RQ1 Step 4 -- patient drug-response targets from both constructors (proposal §7.1, §8.1).

Run:  python code/rq1_04_targets.py                 # primary: sanger panel, 5,000 genes
      python code/rq1_04_targets.py --panel merged  # sensitivity panel

Inputs (Steps 1-2): cell-line z-scores and response tables, and the patient z-score matrices
of outputs/rq1/step2/<panel>_g5000/. One target set is built per patient matrix:

  version "fold<k>"       patients scaled with the mean/SD of the patients NOT in fold k.
                          For outer fold k, E3 uses this file for both its training and
                          its held-out patients (proposal §7.2 access table).
  version "transductive"  patients scaled with all 1,097 patients. Descriptive audit only.

Constructors (identical to Step 3, now applied to patients)
  k-NN   Spearman similarity over the selected genes, k = 10 among lines screened for
         the drug, weights = positive similarity, missing if < 3 positive neighbours.
  ridge  one model per (drug, measure), fitted on every line screened for the drug,
         penalty by 5-fold CV over those lines. Fits do not depend on patients, so the
         same models are applied to every version.

Writes to outputs/rq1/step4/<panel>_g5000/:
  targets/<knn|ridge>_<ln_ic50|auc>_<version>.csv   1,097 patients x 295 DRUG_IDs
  support/knn_support_<version>.csv     one row per (patient, drug): neighbour count,
                                        effective n, similarity, response spread, tissue mix
  support/patient_support_<version>.csv one row per patient: best-match similarity,
                                        distance to the cell lines, ridge out-of-range share
  support/patient_neighbours_<version>.csv  each patient's 10 most similar lines (any drug)
  ridge_fits.csv                        penalty and training size per (drug, measure)
  step4_meta.json                       settings, sanity summaries, code version
"""

import argparse, json, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from rq1_config import BREAST, GDSC_FILE, MSUFFIX, OUTROOT, SCREEN  # noqa: E402,F401

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rq1_03_validate_celllines import ALPHAS, K, MIN_POS, choose_alpha, ridge_path  # noqa: E402

PROJ = Path(__file__).resolve().parents[1]
STEP1, STEP2, OUT = (OUTROOT / f"step{i}" for i in (1, 2, 4))
MEASURES = ["LN_IC50", "AUC"]
VERSIONS = [f"fold{k}" for k in range(5)] + ["transductive"]
N_PCS_DIST = 50


def code_version():
    def git(*a):
        return subprocess.run(["git", *a], cwd=PROJ, capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", "code"))}


def standardised_ranks(z):
    r = rankdata(z, axis=1)
    return (r - r.mean(axis=1, keepdims=True)) / r.std(axis=1, keepdims=True)


# ── k-NN with support ───────────────────────────────────────────────────────

def knn_support(sim, Y, is_breast, tissue_code):
    """sim: patients x screened lines; Y: screened lines x measures.

    Returns predictions (patients x measures) and a dict of per-patient support arrays.
    """
    order = np.argsort(-sim, axis=1, kind="mergesort")[:, :K]
    s = np.take_along_axis(sim, order, axis=1)
    w = np.clip(s, 0, None)
    n_pos = (w > 0).sum(axis=1)
    wsum = w.sum(axis=1)
    wn = w / np.where(wsum > 0, wsum, np.nan)[:, None]
    yk = Y[order]                                                # patients x K x measures
    pred = np.einsum("ik,ikm->im", wn, yk)
    spread = np.sqrt(np.einsum("ik,ikm->im", wn, (yk - pred[:, None, :]) ** 2))
    pred[n_pos < MIN_POS] = np.nan
    tc = tissue_code[order]
    top = np.array([np.bincount(row, weights=wr).argmax() if wr.sum() > 0 else -1
                    for row, wr in zip(tc, w)])
    sup = {"n_pos": n_pos, "eff_n": 1.0 / (wn ** 2).sum(axis=1), "sim_sum": wsum,
           "best_sim": s[:, 0], "mean_sim": s.mean(axis=1),
           "share_breast": (wn * is_breast[order]).sum(axis=1), "top_tissue_code": top}
    for mi, m in enumerate(MEASURES):
        sup[f"spread_{m.lower()}"] = spread[:, mi]
    return pred, sup


# ── main ────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", choices=["sanger", "merged"], default="sanger")
    a = ap.parse_args()
    tag = f"{a.panel}_g5000"
    out = OUT / tag
    (out / "targets").mkdir(parents=True, exist_ok=True)
    (out / "support").mkdir(exist_ok=True)

    zl = pd.read_csv(STEP2 / tag / "celllines_z.csv", index_col=0)
    lines = pd.read_csv(STEP1 / a.panel / "lines.csv", index_col=0).loc[zl.index]
    Yd = {m: pd.read_csv(STEP1 / a.panel / f"{m.lower()}.csv", index_col=0).loc[zl.index] for m in MEASURES}
    drugs = Yd["LN_IC50"].columns
    Yv = np.stack([Yd[m].values for m in MEASURES], axis=2)     # lines x drugs x measures
    tissues = np.array(sorted(lines.CANCER_TYPE.unique()))
    tissue_code = np.searchsorted(tissues, lines.CANCER_TYPE.values)
    is_breast = (lines.CANCER_TYPE == BREAST).values.astype(float)

    Zl = zl.values
    Rl = standardised_ranks(Zl)
    G = Zl @ Zl.T

    # ridge: one fit per drug (both measures), independent of patients
    t0 = time.time()
    fits, ridge_dual = [], {}
    for j, d in enumerate(drugs):
        idx = np.where(~np.isnan(Yv[:, j, 0]))[0]
        y = Yv[idx, j, :]
        ai = choose_alpha(G, idx, y)
        ridge_dual[d] = (idx, y, ai)
        for mi, m in enumerate(MEASURES):
            fits.append({"DRUG_ID": d, "measure": m, "n_lines": len(idx), "alpha": ALPHAS[ai[mi]],
                         "alpha_at_edge": ai[mi] in (0, len(ALPHAS) - 1),
                         "line_min": y[:, mi].min(), "line_max": y[:, mi].max(),
                         "line_sd": y[:, mi].std(ddof=1)})
    fits = pd.DataFrame(fits)
    fits.to_csv(out / "ridge_fits.csv", index=False, float_format="%.6g")
    print(f"ridge penalties chosen for {len(drugs)} drugs: {time.time() - t0:.0f}s", flush=True)

    # distance of each sample to the cell-line distribution (PCA of the lines)
    pca = PCA(n_components=N_PCS_DIST, random_state=42).fit(Zl)
    pc_sd = np.sqrt(pca.explained_variance_)
    d_lines = np.sqrt(((pca.transform(Zl) / pc_sd) ** 2).sum(axis=1))
    ref = {"p95": float(np.percentile(d_lines, 95)), "p99": float(np.percentile(d_lines, 99)),
           "max": float(d_lines.max())}

    meta = {"code": code_version(), "panel": a.panel,
            "settings": {"k": K, "min_positive_neighbours": MIN_POS, "n_genes": Zl.shape[1],
                         "ridge_alpha_grid": [float(ALPHAS[0]), float(ALPHAS[-1]), len(ALPHAS)],
                         "distance": f"Mahalanobis in the first {N_PCS_DIST} PCs of the cell lines"},
            "ridge_alpha_at_edge_share": float(fits.alpha_at_edge.mean()),
            "cellline_distance_reference_in_sample": ref,
            "versions": {}}

    lo = fits.pivot(index="DRUG_ID", columns="measure", values="line_min").loc[drugs]
    hi = fits.pivot(index="DRUG_ID", columns="measure", values="line_max").loc[drugs]
    lsd = fits.pivot(index="DRUG_ID", columns="measure", values="line_sd").loc[drugs]

    for v in VERSIONS:
        t0 = time.time()
        zp = pd.read_csv(STEP2 / tag / f"patients_z_{v}.csv", index_col=0)
        Zp = zp.values
        S = standardised_ranks(Zp) @ Rl.T / Zp.shape[1]          # patients x lines, Spearman
        Kp = Zp @ Zl.T
        T = {(c, m): np.full((len(zp), len(drugs)), np.nan) for c in ["knn", "ridge"] for m in MEASURES}
        sup_rows = []
        for j, d in enumerate(drugs):
            idx, y, ai = ridge_dual[d]
            pk, sup = knn_support(S[:, idx], y, is_breast[idx], tissue_code[idx])
            pr = ridge_path(G[np.ix_(idx, idx)], Kp[:, idx], y, ALPHAS)
            for mi, m in enumerate(MEASURES):
                T[("knn", m)][:, j] = pk[:, mi]
                T[("ridge", m)][:, j] = pr[:, mi, ai[mi]]
            sup_rows.append(pd.DataFrame({"patient_id": zp.index, "DRUG_ID": d, **sup}))

        for (c, m), arr in T.items():
            pd.DataFrame(arr, index=zp.index, columns=drugs).rename_axis("patient_id") \
              .to_csv(out / "targets" / f"{c}_{m.lower()}_{v}.csv", float_format="%.5f")
        sup = pd.concat(sup_rows, ignore_index=True)
        sup["top_tissue"] = np.where(sup.top_tissue_code >= 0,
                                     tissues[sup.top_tissue_code.clip(lower=0)], "")
        sup.drop(columns="top_tissue_code").to_csv(out / "support" / f"knn_support_{v}.csv",
                                                   index=False, float_format="%.4f")

        # patient-level support (drug independent)
        best = S.argmax(axis=1)
        top10 = np.argsort(-S, axis=1)[:, :K]
        d_pat = np.sqrt(((pca.transform(Zp) / pc_sd) ** 2).sum(axis=1))
        ps = pd.DataFrame({
            "patient_id": zp.index, "best_match_sim": S.max(axis=1),
            "best_match_line": lines.CELL_LINE_NAME.values[best],
            "best_match_tissue": lines.CANCER_TYPE.values[best],
            "mean_top10_sim": np.take_along_axis(S, top10, axis=1).mean(axis=1),
            "breast_lines_in_top10": is_breast[top10].sum(axis=1).astype(int),
            "distance_to_lines": d_pat,
            "distance_above_line_p99": d_pat > ref["p99"]})
        for m in MEASURES:
            r = T[("ridge", m)]
            ps[f"ridge_out_of_range_share_{m.lower()}"] = (
                (r < lo[m].values) | (r > hi[m].values)).mean(axis=1)
        ps.to_csv(out / "support" / f"patient_support_{v}.csv", index=False, float_format="%.4f")
        nb = pd.DataFrame({"patient_id": np.repeat(zp.index, K), "rank": np.tile(np.arange(1, K + 1), len(zp)),
                           "SANGER_MODEL_ID": zl.index.values[top10.ravel()],
                           "similarity": np.take_along_axis(S, top10, axis=1).ravel()})
        nb = nb.join(lines[["CELL_LINE_NAME", "CANCER_TYPE"]], on="SANGER_MODEL_ID")
        nb.to_csv(out / "support" / f"patient_neighbours_{v}.csv", index=False, float_format="%.4f")

        # sanity summaries only; the audit is Step 5
        sv = {"patients": len(zp),
              "best_match_sim_quantiles": [round(float(q), 3) for q in np.quantile(S.max(axis=1), [0, .25, .5, .75, 1])],
              "patients_with_breast_best_match": int((ps.best_match_tissue == BREAST).sum()),
              "patients_distance_above_line_p99": int(ps.distance_above_line_p99.sum()),
              "knn_median_eff_n": round(float(sup.eff_n.median()), 2),
              "knn_median_share_breast_neighbours": round(float(sup.share_breast.median()), 3)}
        for (c, m), arr in T.items():
            sv[f"{c}_{m.lower()}"] = {
                "coverage": round(float(np.isfinite(arr).mean()), 4),
                "median_target_sd_over_line_sd": round(float(np.median(np.nanstd(arr, axis=0, ddof=1) / lsd[m].values)), 3)}
        for m in MEASURES:
            sv[f"ridge_out_of_range_share_{m.lower()}"] = round(float(ps[f"ridge_out_of_range_share_{m.lower()}"].mean()), 4)
        meta["versions"][v] = sv
        print(f"{v}: {time.time() - t0:.0f}s", flush=True)

    (out / "step4_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta["versions"]["transductive"], indent=2))


if __name__ == "__main__":
    main()
