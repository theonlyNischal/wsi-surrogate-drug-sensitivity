#!/usr/bin/env python
"""
E4 Step 4 -- downstream evaluation of the pretraining arms on one outer fold (RQ3 pilot).

Run:  python code/e4_04_pilot_eval.py --fold 0 [--seed 1234] [--rna z|minmax]

Slide embeddings: our aggregators pretrained on the common, disjoint and exposed pools
(E4 Step 3), plus the released TANGLE checkpoint (E3 Step 1) as a protocol reference only.
Downstream exactly as E3 Step 4, restricted to one outer fold: train on the other folds,
test on fold k, fold-k inductive targets, training-only standardisation; models image ridge
(LOO-CV penalty) and combined [covariates x 1000, image]; covariates once.
Targets: ridge LN_IC50 (primary), k-NN LN_IC50; 178 eligible drugs.

Test patients are split into the exposed half A (in the exposed arm's pool) and the other
half B. Per-patient loss = squared error averaged over drugs (targets have no gaps, so the
mean over patients equals the drug-averaged MSE).
  between arms   dMSE = MSE(disjoint) - MSE(exposed) on all test patients, on A, on B
                 (positive = exposed arm better); paired bootstrap over test patients
  within design  DiD = dMSE on A - dMSE on B: the exposure advantage specific to the
                 patients whose RNA entered pretraining; bootstrap within A and B
  Spearman       pooled per-drug Spearman, mean over drugs, per arm and patient set

Writes to outputs/e4/fold<k>/eval_s<seed>/: spearman.csv, dmse.csv, eval_meta.json
"""

import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rq1_05c_covariates import GROUPS, design_matrix                              # noqa: E402
from e3_02_benchmark_image_check import code_version, col_spearman, combined, ols, ridge, standardise  # noqa: E402

PROJ = Path(__file__).resolve().parents[1]
STEP4 = PROJ / "outputs/rq1/step4/sanger_g5000/targets"
RELEASED = PROJ / "outputs/e3/step1/tangle_tcga_embeddings.csv"
COVARIATES = PROJ / "manifests/patient_covariates.csv"
ELIG = PROJ / "manifests/drug_eligibility.csv"
RUNS = [("ridge", "LN_IC50"), ("knn", "LN_IC50")]
ARMS = ["common", "disjoint", "exposed"]
N_BOOT, BOOT_SEED = 1000, 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--rna", choices=["z", "minmax"], default="z")
    a = ap.parse_args()
    tag = f"s{a.seed}" + ("_minmax" if a.rna == "minmax" else "")
    fdir = PROJ / f"outputs/e4/fold{a.fold}"
    out = fdir / f"eval_{tag}"
    out.mkdir(parents=True, exist_ok=True)

    pools = pd.read_csv(fdir / "pools.csv")
    pats = pools.patient_id
    test = pools.test.to_numpy()
    A = pools.in_exposed_t.to_numpy()[test]                   # within the test fold
    sources = {arm: pd.read_csv(fdir / f"{arm}_{tag}/embeddings.csv").set_index("patient_id").loc[pats]
               for arm in ARMS}
    sources["released"] = pd.read_csv(RELEASED).set_index("patient_id").loc[pats].filter(regex=r"^e\d+$")
    cov = pd.read_csv(COVARIATES).set_index("patient_id").loc[pats]
    C = np.column_stack([np.ones(len(pats)), design_matrix(cov, GROUPS, pd.Series(~test, index=pats))])
    elig = pd.read_csv(ELIG).set_index("DRUG_ID").eligible
    meta_runs = {arm: json.loads((fdir / f"{arm}_{tag}/run_meta.json").read_text()) for arm in ARMS}

    sp_rows, d_rows = [], []
    rng = np.random.default_rng(BOOT_SEED)
    nA, nB = int(A.sum()), int((~A).sum())
    iA = [rng.integers(0, nA, nA) for _ in range(N_BOOT)]
    iB = [rng.integers(0, nB, nB) for _ in range(N_BOOT)]
    for c, m in RUNS:
        T = pd.read_csv(STEP4 / f"{c}_{m.lower()}_fold{a.fold}.csv", index_col=0).loc[pats]
        cols = elig.reindex(T.columns.astype(int)).fillna(False).to_numpy().astype(bool)
        Y = standardise(T.to_numpy()[:, cols], ~test)
        Ytr, Yte = Y[~test], Y[test]
        preds = {"covariates": ols(C[~test], Ytr, C[test])}
        for s, E in sources.items():
            X = standardise(E.to_numpy(), ~test)
            preds[f"image_{s}"], _ = ridge(X[~test], Ytr, X[test])
            preds[f"combined_{s}"], _ = combined(C[~test], X[~test], Ytr, C[test], X[test])
        loss = {k: ((P - Yte) ** 2).mean(1) for k, P in preds.items()}     # per test patient
        for k, P in preds.items():
            for name, sel in [("test", np.ones(len(A), bool)), ("exposed_half", A), ("other_half", ~A)]:
                sp_rows.append({"constructor": c, "measure": m, "model": k, "patients": name, "n": int(sel.sum()),
                                "spearman": float(np.nanmean(col_spearman(P[sel], Yte[sel]))),
                                "mse": float(loss[k][sel].mean())})
        for kind in ["image", "combined"]:
            for ref in ["disjoint", "common", "released"]:
                la, lb = loss[f"{kind}_{ref}"], loss[f"{kind}_exposed"]
                d = la - lb                                     # positive = exposed arm better
                dA, dB = d[A], d[~A]
                bA = np.array([dA[i].mean() for i in iA])
                bB = np.array([dB[i].mean() for i in iB])
                ball = (bA * nA + bB * nB) / (nA + nB)
                q = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]
                d_rows.append({"constructor": c, "measure": m, "model": kind, "comparison": f"{ref}_minus_exposed",
                               "dmse_test": float(d.mean()), "ci_test": q(ball),
                               "dmse_exposed_half": float(dA.mean()), "ci_exposed_half": q(bA),
                               "dmse_other_half": float(dB.mean()), "ci_other_half": q(bB),
                               "did": float(dA.mean() - dB.mean()), "ci_did": q(bA - bB),
                               "share_boot_did_le_0": float(np.mean(bA - bB <= 0))})

    sp, dm = pd.DataFrame(sp_rows), pd.DataFrame(d_rows)
    sp.to_csv(out / "spearman.csv", index=False, float_format="%.5g")
    dm.to_csv(out / "dmse.csv", index=False, float_format="%.5g")
    meta = {"code": code_version(), "fold": a.fold, "seed": a.seed, "n_test": int(test.sum()),
            "n_exposed_half": nA, "n_other_half": nB, "n_drugs": int(cols.sum()), "n_boot": N_BOOT,
            "pretraining": {arm: {k: r[k] for k in ["pool_size", "n_test_in_pool", "best_rank_epoch",
                                                     "final_loss", "sec_per_epoch_median", "peak_gpu_gb", "er_auc"]}
                            for arm, r in meta_runs.items()}}
    (out / "eval_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    pd.set_option("display.width", 220)
    print(json.dumps(meta["pretraining"], indent=1))
    print(sp.pivot_table(index=["constructor", "model"], columns="patients", values="spearman").round(3))
    print(dm.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
