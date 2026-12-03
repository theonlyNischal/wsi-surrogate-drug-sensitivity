#!/usr/bin/env python
"""
Verification X3/X4 (technical review, 26 Nov 2026). Descriptive only; no training.

Run:  python -I code/v04_e4_descriptives.py

X3  Fold 0, identical test patients, split by membership of the released TANGLE checkpoint's
    pretraining set (in_tangle_rna): mean per-compound Spearman (178 eligible, ridge LN_IC50, image
    ridge) for the released checkpoint (saved e3_04 out-of-fold predictions, fold-0 rows) and for
    the retrained fold-0 encoders (disjoint, common and exposed; min-max and z-score; seed 1234),
    fitted exactly as e4_07 (training = the other folds).
X4  The shuffled control's derangements, regenerated from the recorded perm_seed (checked against
    run_meta): share of half-A slides paired with RNA of another ER group and of another PAM50 call
    (both calls known), per fold and seed, with the share expected under random pairing.

Writes outputs/verify/v04_e4_descriptives/: x3_fold0_strata.csv, x4_shuffle_mismatch.csv
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e3_02_benchmark_image_check import col_spearman, ridge, standardise  # noqa: E402

PROJ = Path(__file__).resolve().parents[1]
E4 = PROJ / "outputs/e4"
STEP4 = PROJ / "outputs/rq1/step4/sanger_g5000/targets"
OUT = PROJ / "outputs/verify/v04_e4_descriptives"


def x3():
    emb = pd.read_csv(PROJ / "outputs/e3/step1/tangle_tcga_embeddings.csv").set_index("patient_id")
    elig = pd.read_csv(PROJ / "manifests/drug_eligibility.csv").set_index("DRUG_ID").eligible
    pools = pd.read_csv(E4 / "fold0/pools.csv")
    pats, test = pools.patient_id, pools.test.to_numpy()
    inset = emb.in_tangle_rna.loc[pats].to_numpy().astype(bool)
    T = pd.read_csv(STEP4 / "ridge_ln_ic50_fold0.csv", index_col=0).loc[pats]
    cols = elig.reindex(T.columns.astype(int)).fillna(False).to_numpy().astype(bool)
    Y = standardise(T.to_numpy()[:, cols], ~test)
    rel = pd.read_csv(PROJ / "outputs/e3/step4/oof_ridge_ln_ic50_image.csv", index_col=0).loc[pats]
    P = {"released checkpoint": rel.to_numpy()[:, cols][test]}
    for d in ["disjoint_s1234_minmax", "common_s1234_minmax", "exposed_s1234_minmax",
              "disjoint_s1234", "common_s1234", "exposed_s1234"]:
        E = pd.read_csv(E4 / f"fold0/{d}/embeddings.csv").set_index("patient_id").loc[pats].to_numpy()
        X = standardise(E, ~test)
        P[d] = ridge(X[~test], Y[~test], X[test])[0]
    Yte, ins = Y[test], inset[test]
    A = pools.in_exposed_t.to_numpy()[test]
    rows = []
    for name, p in P.items():
        r = {"representation": name}
        for g, sel in [("all fold-0 test", np.ones(len(ins), bool)), ("in released set", ins),
                       ("not in released set", ~ins), ("half A", A), ("half B", ~A)]:
            r[f"spearman: {g}"] = float(np.nanmean(col_spearman(p[sel], Yte[sel])))
            r[f"n: {g}"] = int(sel.sum())
        rows.append(r)
    return pd.DataFrame(rows)


def x4():
    cov = pd.read_csv(PROJ / "manifests/patient_covariates.csv").set_index("patient_id")
    rows = []
    for f in range(5):
        pools = pd.read_csv(E4 / f"fold{f}/pools.csv")
        sub = np.flatnonzero(pools.in_exposed_t.to_numpy())
        ids = pools.patient_id.to_numpy()[sub]
        er = pools.er_group.to_numpy()[sub]
        pam = cov.pam50.reindex(ids).to_numpy()
        pam_known = ~pd.isna(pam) & (pam != "Unknown")
        for s in (1234, 1235, 1236):
            meta = json.loads((E4 / f"fold{f}/exposed_shuffled_s{s}_minmax/run_meta.json").read_text())
            seed = 10_000 + 100 * f + s
            assert meta["shuffle"]["perm_seed"] == seed and meta["shuffle"]["n_shuffled"] == len(sub)
            prng = np.random.default_rng(seed)
            while True:
                perm = prng.permutation(len(sub))
                if not (perm == np.arange(len(sub))).any():
                    break
            # slide of sub[i] trained with the RNA of sub[perm[i]]
            er_mis = er != er[perm]
            both = pam_known & pam_known[perm]
            pam_mis = (pam != pam[perm])[both]
            pe = pd.Series(er).value_counts(normalize=True)
            pp = pd.Series(pam[pam_known]).value_counts(normalize=True)
            rows.append({"fold": f, "seed": s, "n_half_A": len(sub),
                         "er_mismatch_share": float(er_mis.mean()),
                         "er_mismatch_expected_random": float(1 - (pe ** 2).sum()),
                         "pos_vs_neg_mismatch_share": float(((er == "Positive") & (er[perm] == "Negative") |
                                                             (er == "Negative") & (er[perm] == "Positive")).mean()),
                         "pam50_pairs_known": int(both.sum()), "pam50_mismatch_share": float(pam_mis.mean()),
                         "pam50_mismatch_expected_random": float(1 - (pp ** 2).sum())})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30)
    a = x4(); a.to_csv(OUT / "x4_shuffle_mismatch.csv", index=False, float_format="%.4g")
    print(a.round(3).to_string(index=False))
    print(a.drop(columns=["fold", "seed"]).mean().round(3).to_string())
    b = x3(); b.to_csv(OUT / "x3_fold0_strata.csv", index=False, float_format="%.4g")
    print(b.round(3).T.to_string())


if __name__ == "__main__":
    main()
