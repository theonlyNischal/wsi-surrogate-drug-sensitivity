#!/usr/bin/env python
"""
E3 Step 5 -- RQ2 with slide representations that never saw the evaluation patients
(strengthening plan of 2026-11-25, options A and B; readings fixed in PROGRESS.md, commit 3e17fb2).

Run:  python code/e3_05_rq2_alternative_embeddings.py --rep disjoint
      python code/e3_05_rq2_alternative_embeddings.py --rep meanpool_uni

The RQ2 analysis of E3 Step 4 (e3_04) is repeated unchanged -- same 1,052 patients, folds,
fold-k inductive targets, training-only standardisation, covariate coding, models (OLS on
covariates; image ridge with leave-one-out penalty; combined ridge with covariates x 1000),
1,000 paired patient bootstrap draws (seed 42) -- with only the slide representation replaced:

  disjoint      option A. For outer fold k, the embeddings of the E4 *disjoint* encoders of fold k
                (outputs/e4/fold<k>/disjoint_s<seed>_minmax/embeddings.csv; min-max RNA; seeds
                1234-1236). These TANGLE-style encoders were pretrained on 735 training patients of
                the other folds and never on fold k, so every test prediction is patient-disjoint.
                Image and combined models are fitted per seed; per-patient, per-drug squared errors
                are averaged over the three seeds (as in e4_07); per-seed dMSE also reported.
                Spearman uses the seed-averaged predictions.
  released      validation only: the released TANGLE embeddings used by e3_04; the primary dMSE
                must equal outputs/e3/step4 (checks that this script reproduces e3_04).
  meanpool_uni  option B. The mean of all UNI tile features of the patient's selected slide
                (data/fast/uni_tcga; slide choice from manifests/slides.csv). No slide-level
                pretraining; UNI's reported pretraining corpus excludes TCGA.

Endpoint (pre-specified): dMSE = MSE(covariates) - MSE(combined), ridge LN_IC50, 178 eligible
drugs, all patients; reading: the gain persists without exposure if the 95% CI excludes 0; size
compared descriptively with the released checkpoint (+0.307). Also reported, as in e3_04 and
e3_04b: covariates - image; no-PAM50 pair; k-NN and AUC target sets; factor split (K = 1, 3);
and, descriptively, the patients inside / outside the released checkpoint's pretraining set
(their meaning changes here: no representation used in this step saw any test patient).

Writes to outputs/e3/step5_alt/<rep>/: dmse.csv, dmse_by_seed.csv (disjoint), spearman.csv,
dmse_split.csv, embeddings.csv (meanpool_uni), meta.json.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rq1_05c_covariates import GROUPS, design_matrix                     # noqa: E402
from e3_02_benchmark_image_check import code_version, col_spearman, combined, ols, ridge, standardise  # noqa: E402
from e3_04_clinical_vs_image import COMPARISONS, NO_PAM50, N_BOOT, SEED, boot_dmse  # noqa: E402

PROJ = Path(__file__).resolve().parents[1]
STEP4 = PROJ / "outputs/rq1/step4/sanger_g5000/targets"
EMB = PROJ / "outputs/e3/step1/tangle_tcga_embeddings.csv"
FOLDS = PROJ / "manifests/patient_folds.csv"
COVARIATES = PROJ / "manifests/patient_covariates.csv"
ELIG = PROJ / "manifests/drug_eligibility.csv"
SLIDES = PROJ / "manifests/slides.csv"
UNI = PROJ / "data/fast/uni_tcga"
E4 = PROJ / "outputs/e4"
REF = PROJ / "outputs/e3/step4/dmse.csv"
RUNS = [("ridge", "LN_IC50"), ("knn", "LN_IC50"), ("ridge", "AUC"), ("knn", "AUC")]
SEEDS = [1234, 1235, 1236]
COV_MODELS = ["covariates", "covariates_nopam50"]
IMG_MODELS = ["image", "combined", "combined_nopam50"]
KS = [1, 3]


def meanpool_uni(pats, out_dir):
    import torch
    s = pd.read_csv(SLIDES)
    s = s[s.selected].set_index("patient_id").loc[pats]
    rows = []
    for i, (p, f) in enumerate(s.slide_file.items()):
        x = torch.load(UNI / f, map_location="cpu", weights_only=True)
        x = x.float()
        assert x.ndim == 2 and x.shape[1] == 1024 and x.shape[0] == s.loc[p, "n_tiles"], (f, tuple(x.shape))
        rows.append(x.mean(0).numpy())
        if i % 200 == 0:
            print(f"  meanpool {i}/{len(s)}", flush=True)
    X = np.vstack(rows)
    pd.DataFrame(X, index=pats, columns=[f"e{j}" for j in range(X.shape[1])]).rename_axis(
        "patient_id").to_csv(out_dir / "embeddings.csv", float_format="%.6g")
    return {k: [X] for k in range(5)}


def disjoint_embeddings(pats):
    X = {}
    for k in range(5):
        X[k] = []
        for sd in SEEDS:
            d = E4 / f"fold{k}" / f"disjoint_s{sd}_minmax"
            meta = json.loads((d / "run_meta.json").read_text())
            assert meta["arm"] == "disjoint" and meta["fold"] == k and meta["seed"] == sd and meta["n_test_in_pool"] == 0
            e = pd.read_csv(d / "embeddings.csv").set_index("patient_id").loc[pats]
            X[k].append(e.filter(regex=r"^e\d+$").to_numpy())
    return X


def run(c, m, pats, X, cov, fold):
    """Out-of-fold squared errors (seed-averaged for image models), predictions, targets."""
    files = {k: pd.read_csv(STEP4 / f"{c}_{m.lower()}_fold{k}.csv", index_col=0).loc[pats] for k in range(5)}
    drugs = files[0].columns
    n, d, ns = len(pats), len(drugs), len(X[0])
    Ystd = np.full((n, d), np.nan)
    P = {mm: np.full((ns, n, d), np.nan) for mm in COV_MODELS + IMG_MODELS}
    for k in range(5):
        tr, te = fold != k, fold == k
        Y = standardise(files[k].to_numpy(), tr)
        trs = pd.Series(tr, index=pats)
        C = np.column_stack([np.ones(n), design_matrix(cov, GROUPS, trs)])
        Cn = np.column_stack([np.ones(n), design_matrix(cov, NO_PAM50, trs)])
        Ystd[te] = Y[te]
        pc, pcn = ols(C[tr], Y[tr], C[te]), ols(Cn[tr], Y[tr], Cn[te])
        for si, Xk in enumerate(X[k]):
            Xs = standardise(Xk, tr)
            P["covariates"][si][te], P["covariates_nopam50"][si][te] = pc, pcn
            P["image"][si][te] = ridge(Xs[tr], Y[tr], Xs[te])[0]
            P["combined"][si][te] = combined(C[tr], Xs[tr], Y[tr], C[te], Xs[te])[0]
            P["combined_nopam50"][si][te] = combined(Cn[tr], Xs[tr], Y[tr], Cn[te], Xs[te])[0]
    sq = {mm: ((A - Ystd[None]) ** 2).mean(0) for mm, A in P.items()}
    return drugs, P, Ystd, sq


def factor_split(c, m, pats, fold, cols, P, K):
    """Per-patient general/specific squared error per model (seed-averaged), as in e3_04b."""
    n, d = len(pats), len(cols)
    eG = {mm: np.full(n, np.nan) for mm in P}
    eS = {mm: np.full(n, np.nan) for mm in P}
    for f in range(5):
        tr, te = fold != f, fold == f
        raw = pd.read_csv(STEP4 / f"{c}_{m.lower()}_fold{f}.csv", index_col=0).loc[pats].to_numpy()
        Y = standardise(raw, tr)[:, cols]
        V = np.linalg.svd(Y[tr], full_matrices=False)[2][:K].T
        for mm, A in P.items():
            g, s_ = [], []
            for si in range(A.shape[0]):
                E = Y[te] - A[si][te][:, cols]
                EG = E @ V @ V.T
                g.append((EG ** 2).sum(1) / d)
                s_.append(((E - EG) ** 2).sum(1) / d)
            eG[mm][te], eS[mm][te] = np.mean(g, 0), np.mean(s_, 0)
    return eG, eS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", choices=["disjoint", "meanpool_uni", "released"], required=True)
    rep = ap.parse_args().rep
    t0 = time.time()
    out = PROJ / "outputs/e3/step5_alt" / rep
    out.mkdir(parents=True, exist_ok=True)
    emb = pd.read_csv(EMB).set_index("patient_id")
    pats = emb.index
    in_ckpt = emb.in_tangle_rna.to_numpy().astype(bool)
    fold = pd.read_csv(FOLDS).set_index("patient_id").fold.loc[pats].to_numpy()
    cov = pd.read_csv(COVARIATES).set_index("patient_id").loc[pats]
    elig = pd.read_csv(ELIG).set_index("DRUG_ID").eligible
    groups = {"all": np.arange(len(pats)), "in_released_ckpt": np.flatnonzero(in_ckpt),
              "not_in_released_ckpt": np.flatnonzero(~in_ckpt)}
    if rep == "released":                       # validation: must reproduce e3_04 exactly
        X = {k: [emb.filter(regex=r"^e\d+$").to_numpy()] for k in range(5)}
    else:
        X = disjoint_embeddings(pats) if rep == "disjoint" else meanpool_uni(pats, out)
    print(f"embeddings ready: {len(X[0])} per fold, dim {X[0][0].shape[1]} ({time.time() - t0:.0f}s)", flush=True)

    dm, dms, sp, spl = [], [], [], []
    for c, m in RUNS:
        drugs, P, Y, sq = run(c, m, pats, X, cov, fold)
        is_elig = elig.reindex(drugs.astype(int)).fillna(False).to_numpy().astype(bool)
        sets = {"eligible": np.flatnonzero(is_elig), "all": np.arange(len(drugs))}
        for dset, cols in sets.items():
            for g, rows in groups.items():
                for r in boot_dmse(sq, rows, cols, COMPARISONS):
                    dm.append({"constructor": c, "measure": m, "drugs": dset, "patients": g, "n_patients": len(rows)} | r)
                for mm, A in P.items():
                    sp.append({"constructor": c, "measure": m, "drugs": dset, "patients": g, "model": mm,
                               "pooled_spearman": float(np.nanmean(col_spearman(A.mean(0)[rows], Y[rows])[cols]))})
            if len(X[0]) > 1:
                for si, sd in enumerate(SEEDS):
                    sq1 = {mm: (A[si] - Y) ** 2 for mm, A in P.items()}
                    for r in boot_dmse(sq1, groups["all"], cols, COMPARISONS[:1]):
                        dms.append({"constructor": c, "measure": m, "drugs": dset, "seed": sd} | r)
        if m == "LN_IC50":
            cols = sets["eligible"]
            for K in KS:
                eG, eS = factor_split(c, m, pats, fold, cols, P, K)
                for g, rows in groups.items():
                    rng = np.random.default_rng(SEED)
                    idx = [rng.integers(0, len(rows), len(rows)) for _ in range(N_BOOT)]
                    for a, b in COMPARISONS[:2]:
                        dg, ds = eG[a][rows] - eG[b][rows], eS[a][rows] - eS[b][rows]
                        bg = np.array([dg[i].mean() for i in idx]); bs = np.array([ds[i].mean() for i in idx])
                        q = lambda x: np.percentile(x, [2.5, 97.5])
                        spl.append({"constructor": c, "measure": m, "K": K, "patients": g, "comparison": f"{a}_minus_{b}",
                                    "dmse_total": dg.mean() + ds.mean(), "dmse_general": dg.mean(),
                                    "general_ci_low": q(bg)[0], "general_ci_high": q(bg)[1],
                                    "dmse_specific": ds.mean(), "specific_ci_low": q(bs)[0], "specific_ci_high": q(bs)[1],
                                    "share_general": dg.mean() / (dg.mean() + ds.mean())})
        print(f"{c} {m} done ({time.time() - t0:.0f}s)", flush=True)

    D = pd.DataFrame(dm); D.to_csv(out / "dmse.csv", index=False, float_format="%.5g")
    pd.DataFrame(sp).to_csv(out / "spearman.csv", index=False, float_format="%.5g")
    pd.DataFrame(spl).to_csv(out / "dmse_split.csv", index=False, float_format="%.5g")
    if dms:
        pd.DataFrame(dms).to_csv(out / "dmse_by_seed.csv", index=False, float_format="%.5g")
    sel = lambda T: T[(T.constructor == "ridge") & (T.measure == "LN_IC50") & (T.drugs == "eligible")
                      & (T.patients == "all") & (T.comparison == "covariates_minus_combined")].iloc[0]
    prim, ref = sel(D), sel(pd.read_csv(REF))
    reading = "gain persists without exposure (CI excludes 0)" if prim.ci_low > 0 else "CI includes or is below 0"
    meta = {"code": code_version(), "representation": rep, "seeds": SEEDS if rep == "disjoint" else None,
            "n_patients": len(pats), "n_boot": N_BOOT, "seed": SEED,
            "primary": {"dmse": round(float(prim.dmse), 4), "ci95": [round(float(prim.ci_low), 4), round(float(prim.ci_high), 4)],
                        "n_drugs_combined_better": int(prim.n_drugs_b_better), "n_drugs": int(prim.n_drugs),
                        "pre_specified_reading": reading},
            "released_checkpoint_reference": {"dmse": round(float(ref.dmse), 4),
                                              "ci95": [round(float(ref.ci_low), 4), round(float(ref.ci_high), 4)]},
            "runtime_s": round(time.time() - t0)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    pd.set_option("display.width", 200)
    print(D[D.drugs == "eligible"].drop(columns=["drugs", "share_boot_le_0", "n_drugs"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
