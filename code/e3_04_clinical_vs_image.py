#!/usr/bin/env python
"""
E3 Step 4 -- RQ2 main test: on our own patient targets, does the slide lower the error
beyond the clinical record? (proposal §8.3, §9.1; E3 decisions of 2026-11-05)

Run:  python code/e3_04_clinical_vs_image.py

Patients: the 1,052 with RNA and a slide (E3 Step 1). Folds: the 5 ER-stratified patient
folds. Image: TANGLE slide embeddings (1,024 values).

Targets (RQ1 Step 4, sanger panel, 5,000 genes), inductive: outer fold k uses the fold-k
target file, in which patients were scaled with fold-k training patients only. The
transductive file is not used. Each drug is standardised with training-fold mean and SD.

Runs (constructor x measure):
  ridge  LN_IC50   primary
  knn    LN_IC50   sensitivity
  ridge  AUC       sensitivity
  knn    AUC       sensitivity

Models, refit per fold and drug (helpers from E3 Step 2):
  covariates          OLS on ER, PR, HER2, PAM50, stage, age, TMB (Step 5c coding)
  image               ridge on the embedding, penalty by leave-one-out CV in the training fold
  combined            one ridge on [covariates x 1000, image]; covariates ~unpenalised
  covariates_nopam50  as covariates without PAM50 (sensitivity: PAM50 is expression-derived)
  combined_nopam50    as combined without PAM50

Endpoint (primary = ridge LN_IC50, 178 eligible drugs, all patients):
  dMSE = MSE(covariates) - MSE(combined) on pooled out-of-fold standardised predictions,
  equal weight over drugs; 95% interval from 1,000 paired patient bootstrap resamples.
  Positive = the slide adds beyond the clinical record. Also covariates - image and the
  no-PAM50 pair. The same bootstrap draws are used for every comparison within a group.
Secondary: per-drug Spearman (fold mean and pooled), drugs where combined beats covariates.
Exposure (descriptive): the same quantities within the 868 patients TANGLE was pretrained
on and the 184 it was not (bootstrap within each group). E4 is the controlled test.

Writes to outputs/e3/step4/:
  oof_<constructor>_<measure>_<model>.csv   1,052 x drugs out-of-fold predictions
  per_drug.csv       per run x drug: pooled Spearman and MSE per model, eligible flag
  dmse.csv           per run x drug set x patient group x comparison: dMSE, CI, n drugs better
  spearman.csv       per run x drug set x patient group x model: mean pooled Spearman,
                     plus fold-mean Spearman (all patients)
  step4_meta.json    settings, primary result, fold info, code version
"""

import json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rq1_05c_covariates import GROUPS, design_matrix          # noqa: E402
from e3_02_benchmark_image_check import (                     # noqa: E402
    ALPHAS, COV_SCALE, code_version, col_spearman, combined, ols, ridge, standardise)

PROJ = Path(__file__).resolve().parents[1]
STEP4 = PROJ / "outputs/rq1/step4/sanger_g5000/targets"
EMB = PROJ / "outputs/e3/step1/tangle_tcga_embeddings.csv"
FOLDS = PROJ / "manifests/patient_folds.csv"
COVARIATES = PROJ / "manifests/patient_covariates.csv"
ELIG = PROJ / "manifests/drug_eligibility.csv"
OUT = PROJ / "outputs/e3/step4"

RUNS = [("ridge", "LN_IC50"), ("knn", "LN_IC50"), ("ridge", "AUC"), ("knn", "AUC")]
PRIMARY = ("ridge", "LN_IC50", "eligible", "all", "covariates_minus_combined")
MODELS = ["covariates", "image", "combined", "covariates_nopam50", "combined_nopam50"]
COMPARISONS = [("covariates", "combined"), ("covariates", "image"),
               ("covariates_nopam50", "combined_nopam50"), ("covariates_nopam50", "image")]
N_BOOT, SEED = 1000, 42
NO_PAM50 = [g for g in GROUPS if g != "pam50"]


def boot_dmse(sq, rows, cols, comparisons):
    """dMSE = mean over drugs of MSE(a) - MSE(b) on the given rows, with one shared set of
    paired patient bootstrap draws for all comparisons. sq[m]: squared errors (patients x drugs)."""
    rng = np.random.default_rng(SEED)
    idx = [rng.integers(0, len(rows), len(rows)) for _ in range(N_BOOT)]
    out = []
    for a, b in comparisons:
        da, db = sq[a][rows][:, cols], sq[b][rows][:, cols]
        per_drug = np.nanmean(da, 0) - np.nanmean(db, 0)
        bs = [np.mean(np.nanmean(da[i], 0) - np.nanmean(db[i], 0)) for i in idx]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out.append({"comparison": f"{a}_minus_{b}", "dmse": float(np.mean(per_drug)),
                    "ci_low": float(lo), "ci_high": float(hi),
                    "share_boot_le_0": float(np.mean(np.array(bs) <= 0)),
                    "n_drugs": len(cols), "n_drugs_b_better": int((per_drug > 0).sum())})
    return out


def run(constructor, measure, pats, X_all, cov, fold):
    """Out-of-fold predictions and standardised targets for one constructor x measure."""
    files = {k: pd.read_csv(STEP4 / f"{constructor}_{measure.lower()}_fold{k}.csv",
                            index_col=0).loc[pats] for k in range(5)}
    drugs = files[0].columns
    assert all((f.columns == drugs).all() for f in files.values())
    oof = {m: np.full((len(pats), len(drugs)), np.nan) for m in MODELS}
    Y_std = np.full((len(pats), len(drugs)), np.nan)
    fold_info, fold_spearman = [], {m: [] for m in MODELS}
    for k in range(5):
        tr, te = fold != k, fold == k
        Y = standardise(files[k].to_numpy(), tr)        # fold-k targets, training stats only
        X = standardise(X_all, tr)
        trs = pd.Series(tr, index=pats)
        C = np.column_stack([np.ones(len(pats)), design_matrix(cov, GROUPS, trs)])
        Cn = np.column_stack([np.ones(len(pats)), design_matrix(cov, NO_PAM50, trs)])
        Y_tr = Y[tr]
        p = {"covariates": ols(C[tr], Y_tr, C[te]),
             "covariates_nopam50": ols(Cn[tr], Y_tr, Cn[te])}
        p["image"], a_img = ridge(X[tr], Y_tr, X[te])
        p["combined"], a_cmb = combined(C[tr], X[tr], Y_tr, C[te], X[te])
        p["combined_nopam50"], _ = combined(Cn[tr], X[tr], Y_tr, Cn[te], X[te])
        Y_std[te] = Y[te]
        for m, P in p.items():
            oof[m][te] = P
            fold_spearman[m].append(col_spearman(P, Y[te]))
        fold_info.append({"fold": k, "n_train": int(tr.sum()), "n_test": int(te.sum()),
                          "n_cov_columns": C.shape[1] - 1, "n_cov_columns_nopam50": Cn.shape[1] - 1,
                          "image_median_alpha": float(np.median(a_img)),
                          "combined_median_alpha": float(np.median(a_cmb)),
                          "image_alpha_at_grid_edge": int(np.isin(a_img, ALPHAS[[0, -1]]).sum())})
    return drugs, oof, Y_std, fold_info, {m: np.vstack(v) for m, v in fold_spearman.items()}


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    emb = pd.read_csv(EMB).set_index("patient_id")
    pats = emb.index
    X_all = emb.filter(regex=r"^e\d+$").to_numpy()
    exposed = emb.in_tangle_rna.to_numpy().astype(bool)
    fold = pd.read_csv(FOLDS).set_index("patient_id").fold.loc[pats].to_numpy()
    cov = pd.read_csv(COVARIATES).set_index("patient_id").loc[pats]
    elig = pd.read_csv(ELIG).set_index("DRUG_ID").eligible
    groups = {"all": np.arange(len(pats)), "exposed": np.flatnonzero(exposed),
              "unexposed": np.flatnonzero(~exposed)}

    dmse_rows, sp_rows, per_drug, folds_meta = [], [], [], {}
    for c, m in RUNS:
        drugs, oof, Y, finfo, fsp = run(c, m, pats, X_all, cov, fold)
        folds_meta[f"{c}_{m}"] = finfo
        is_elig = elig.reindex(drugs.astype(int)).fillna(False).to_numpy().astype(bool)
        sets = {"eligible": np.flatnonzero(is_elig), "all": np.arange(len(drugs))}
        sq = {k: (P - Y) ** 2 for k, P in oof.items()}
        for k, P in oof.items():
            pd.DataFrame(P, index=pats, columns=drugs).to_csv(
                OUT / f"oof_{c}_{m.lower()}_{k}.csv", float_format="%.5g")
        per_drug.append(pd.DataFrame(
            {"constructor": c, "measure": m, "DRUG_ID": drugs.astype(int), "eligible": is_elig}
            | {f"{k}_spearman": col_spearman(P, Y) for k, P in oof.items()}
            | {f"{k}_mse": np.nanmean(sq[k], 0) for k in oof}))
        for dset, cols in sets.items():
            for g, rows in groups.items():
                for r in boot_dmse(sq, rows, cols, COMPARISONS):
                    dmse_rows.append({"constructor": c, "measure": m, "drugs": dset, "patients": g,
                                      "n_patients": len(rows)} | r)
                for k, P in oof.items():
                    s = {"constructor": c, "measure": m, "drugs": dset, "patients": g,
                         "n_patients": len(rows), "model": k,
                         "pooled_spearman": float(np.nanmean(col_spearman(P[rows], Y[rows])[cols]))}
                    if g == "all":
                        fm = np.nanmean(fsp[k][:, cols], 1)        # per fold: mean over drugs
                        s |= {"fold_mean_spearman": float(fm.mean()),
                              "fold_sd_spearman": float(fm.std(ddof=1))}
                    sp_rows.append(s)
        print(f"{c} {m} done ({time.time() - t0:.0f}s)", flush=True)

    dmse = pd.DataFrame(dmse_rows)
    sp = pd.DataFrame(sp_rows)
    dmse.to_csv(OUT / "dmse.csv", index=False, float_format="%.5g")
    sp.to_csv(OUT / "spearman.csv", index=False, float_format="%.5g")
    pd.concat(per_drug).to_csv(OUT / "per_drug.csv", index=False, float_format="%.5g")

    c, m, dset, g, comp = PRIMARY
    prim = dmse[(dmse.constructor == c) & (dmse.measure == m) & (dmse.drugs == dset)
                & (dmse.patients == g) & (dmse.comparison == comp)].iloc[0]
    meta = {"code": code_version(), "targets": f"{STEP4.relative_to(PROJ)}/<constructor>_<measure>_fold<k>.csv",
            "n_patients": len(pats), "n_exposed": int(exposed.sum()), "n_unexposed": int((~exposed).sum()),
            "covariates": GROUPS, "covariates_nopam50": NO_PAM50, "cov_scale": COV_SCALE,
            "alphas": [float(ALPHAS[0]), float(ALPHAS[-1]), len(ALPHAS)], "n_boot": N_BOOT, "seed": SEED,
            "primary": {"spec": dict(zip(["constructor", "measure", "drugs", "patients", "comparison"], PRIMARY)),
                        "dmse": round(float(prim.dmse), 4),
                        "ci95": [round(float(prim.ci_low), 4), round(float(prim.ci_high), 4)],
                        "n_drugs_combined_better": int(prim.n_drugs_b_better), "n_drugs": int(prim.n_drugs)},
            "folds": folds_meta, "runtime_s": round(time.time() - t0)}
    (OUT / "step4_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    pd.set_option("display.width", 200)
    print("\nPRIMARY:", json.dumps(meta["primary"]))
    show = dmse[dmse.drugs == "eligible"].drop(columns=["drugs", "share_boot_le_0", "n_drugs"])
    print(show.round(4).to_string(index=False))
    print(sp[(sp.drugs == "eligible")].pivot_table(index=["constructor", "measure", "patients"],
                                                   columns="model", values="pooled_spearman").round(3))


if __name__ == "__main__":
    main()
