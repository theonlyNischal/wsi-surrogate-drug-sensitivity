#!/usr/bin/env python
"""
E3 Step 4b -- how much of the image's gain over the clinical record is the general factor
of the labels, and how much is drug-specific?

Run:  python code/e3_04b_factor_split.py      (after code/e3_04_clinical_vs_image.py)

No refitting: uses the Step 4 out-of-fold predictions. Per outer fold k:
  Y   fold-k targets of the 178 eligible drugs, standardised with training-fold statistics
      (exactly as in Step 4)
  V   top-K right singular vectors of Y[train] (drug loadings), K = 1 and 3
  For test patients, labels and prediction errors are split per patient into
      general part   = projection onto span(V)
      specific part  = the remainder
  The two are orthogonal across drugs, so for each patient
      squared error summed over drugs = general part + specific part   (exact)
  and dMSE (covariates - combined, etc.) splits the same way. Equal weight over drugs, as
  in Step 4 (sum over drugs / number of drugs).

Reported per run x K x patient group x comparison:
  dMSE total, general part, specific part, share general, 95% paired patient bootstrap CIs
And per run x K x group x model:
  share of label variance in the general part (test patients)
  Spearman of predicted vs true general score (K = 1: PC1 score)
  mean over drugs of Spearman between predicted and true specific parts

Writes to outputs/e3/step4b/: dmse_split.csv, spearman_split.csv, step4b_meta.json
"""

import json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e3_02_benchmark_image_check import code_version, col_spearman, standardise  # noqa: E402

PROJ = Path(__file__).resolve().parents[1]
STEP4 = PROJ / "outputs/rq1/step4/sanger_g5000/targets"
OOF = PROJ / "outputs/e3/step4"
EMB = PROJ / "outputs/e3/step1/tangle_tcga_embeddings.csv"
FOLDS = PROJ / "manifests/patient_folds.csv"
ELIG = PROJ / "manifests/drug_eligibility.csv"
OUT = PROJ / "outputs/e3/step4b"

RUNS = [("ridge", "LN_IC50"), ("knn", "LN_IC50")]
KS = [1, 3]
MODELS = ["covariates", "image", "combined", "covariates_nopam50", "combined_nopam50"]
COMPARISONS = [("covariates", "combined"), ("covariates", "image"),
               ("covariates_nopam50", "combined_nopam50")]
N_BOOT, SEED = 1000, 42


def split(c, m, K, pats, fold, cols):
    """Pooled out-of-fold: per-patient squared error (general, specific) per model, and the
    general / specific parts of labels and predictions."""
    n, d = len(pats), len(cols)
    P = {k: pd.read_csv(OOF / f"oof_{c}_{m.lower()}_{k}.csv", index_col=0).loc[pats].to_numpy()[:, cols]
         for k in MODELS}
    YG, YS = np.full((n, d), np.nan), np.full((n, d), np.nan)
    YSC = np.full((n, K), np.nan)                       # true general scores
    PG = {k: np.full((n, d), np.nan) for k in MODELS}
    PS = {k: np.full((n, d), np.nan) for k in MODELS}
    PSC = {k: np.full((n, K), np.nan) for k in MODELS}
    eG = {k: np.full(n, np.nan) for k in MODELS}
    eS = {k: np.full(n, np.nan) for k in MODELS}
    for f in range(5):
        tr, te = fold != f, fold == f
        raw = pd.read_csv(STEP4 / f"{c}_{m.lower()}_fold{f}.csv", index_col=0).loc[pats].to_numpy()
        Y = standardise(raw, tr)[:, cols]
        V = np.linalg.svd(Y[tr], full_matrices=False)[2][:K].T          # d x K
        if (V[:, 0] > 0).mean() < 0.5:
            V[:, 0] = -V[:, 0]                                          # high PC1 = less sensitive
        proj = lambda A: A @ V @ V.T
        Yt = Y[te]
        YSC[te], YG[te] = Yt @ V, proj(Yt)
        YS[te] = Yt - YG[te]
        for k in MODELS:
            Pt = P[k][te]
            E = Yt - Pt
            EG = proj(E)
            eG[k][te] = (EG ** 2).sum(1) / d
            eS[k][te] = ((E - EG) ** 2).sum(1) / d
            PSC[k][te], PG[k][te] = Pt @ V, proj(Pt)
            PS[k][te] = Pt - PG[k][te]
    return YG, YS, YSC, PG, PS, PSC, eG, eS


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    emb = pd.read_csv(EMB).set_index("patient_id")
    pats = emb.index
    exposed = emb.in_tangle_rna.to_numpy().astype(bool)
    fold = pd.read_csv(FOLDS).set_index("patient_id").fold.loc[pats].to_numpy()
    elig = pd.read_csv(ELIG).set_index("DRUG_ID").eligible
    groups = {"all": np.arange(len(pats)), "exposed": np.flatnonzero(exposed),
              "unexposed": np.flatnonzero(~exposed)}

    drows, srows = [], []
    for c, m in RUNS:
        drugs = pd.read_csv(OOF / f"oof_{c}_{m.lower()}_image.csv", index_col=0, nrows=1).columns
        cols = np.flatnonzero(elig.reindex(drugs.astype(int)).fillna(False).to_numpy().astype(bool))
        for K in KS:
            YG, YS, YSC, PG, PS, PSC, eG, eS = split(c, m, K, pats, fold, cols)
            for g, rows in groups.items():
                rng = np.random.default_rng(SEED)
                idx = [rng.integers(0, len(rows), len(rows)) for _ in range(N_BOOT)]
                base = {"constructor": c, "measure": m, "K": K, "patients": g,
                        "n_patients": len(rows), "n_drugs": len(cols)}
                for a, b in COMPARISONS:
                    dg = eG[a][rows] - eG[b][rows]
                    ds = eS[a][rows] - eS[b][rows]
                    bg = np.array([dg[i].mean() for i in idx])
                    bs = np.array([ds[i].mean() for i in idx])
                    bt, bsh = bg + bs, bg / (bg + bs)
                    q = lambda x: np.percentile(x, [2.5, 97.5])
                    drows.append(base | {
                        "comparison": f"{a}_minus_{b}",
                        "dmse_total": dg.mean() + ds.mean(), "total_ci_low": q(bt)[0], "total_ci_high": q(bt)[1],
                        "dmse_general": dg.mean(), "general_ci_low": q(bg)[0], "general_ci_high": q(bg)[1],
                        "dmse_specific": ds.mean(), "specific_ci_low": q(bs)[0], "specific_ci_high": q(bs)[1],
                        "share_general": dg.mean() / (dg.mean() + ds.mean()),
                        "share_ci_low": q(bsh)[0], "share_ci_high": q(bsh)[1]})
                var_g = float((YG[rows] ** 2).sum() / ((YG[rows] + YS[rows]) ** 2).sum())
                for k in MODELS:
                    srows.append(base | {
                        "model": k, "label_var_share_general": var_g,
                        "mse_general": eG[k][rows].mean(), "mse_specific": eS[k][rows].mean(),
                        "spearman_pc1_score": float(col_spearman(PSC[k][rows][:, :1], YSC[rows][:, :1])[0]),
                        "spearman_general_part": float(np.nanmean(col_spearman(PG[k][rows], YG[rows]))),
                        "spearman_specific_part": float(np.nanmean(col_spearman(PS[k][rows], YS[rows])))})
        print(f"{c} {m} done ({time.time() - t0:.0f}s)", flush=True)

    dm, sp = pd.DataFrame(drows), pd.DataFrame(srows)
    dm.to_csv(OUT / "dmse_split.csv", index=False, float_format="%.5g")
    sp.to_csv(OUT / "spearman_split.csv", index=False, float_format="%.5g")
    meta = {"code": code_version(), "oof_from": str(OOF.relative_to(PROJ)), "runs": RUNS, "K": KS,
            "drugs": "178 eligible", "n_boot": N_BOOT, "seed": SEED,
            "note": "per-patient orthogonal split across drugs; general + specific = total exactly",
            "runtime_s": round(time.time() - t0)}
    (OUT / "step4b_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    pd.set_option("display.width", 250)
    print(dm[["constructor", "K", "patients", "comparison", "dmse_total", "dmse_general", "general_ci_low",
              "general_ci_high", "dmse_specific", "specific_ci_low", "specific_ci_high", "share_general"]]
          .round(3).to_string(index=False))
    print(sp[["constructor", "K", "patients", "model", "label_var_share_general", "spearman_pc1_score",
              "spearman_specific_part"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
