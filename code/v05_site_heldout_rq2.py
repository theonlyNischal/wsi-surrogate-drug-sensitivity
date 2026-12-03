#!/usr/bin/env python
"""
Verification V5 (citation-gap audit; senior decision of 27 Nov 2026): RQ2 with site-held-out folds.
CPU only; no encoder training. Plan and interpretation rules fixed in PROGRESS.md before the run.

Run:  python -I code/v05_site_heldout_rq2.py --check     reproduction checks only (ER folds)
      python -I code/v05_site_heldout_rq2.py             site-held-out analysis

Why: RQ2 uses ER-stratified patient folds; TCGA slides carry tissue-source-site signatures that
can inflate performance (Howard et al. 2021). Here no site is in both training and test.

1. Site folds. GroupKFold(5) on the tissue-source site (tss_code) over the 1,097 label patients,
   the rule of the RQ1 site_cv check (rq1_05c). Checked: no site in two folds.
2. Patient preprocessing, rebuilt per site fold k (the ER-fold files are NOT reused): the 5,000
   genes selected on cell-line variance (patient-independent; rq1_02 genes.csv), patients z-scored
   with the mean and SD of the patients NOT in site fold k (rq1_02 fit_scaler / apply_scaler,
   written at 4 decimals as rq1_02 does).
3. Inductive targets per site fold, with the unchanged rq1_04 constructors (ridge: penalty chosen
   on cell lines, patient-independent; k-NN: Spearman, k = 10, >= 3 positive neighbours), both
   measures.
4. RQ2 models exactly as e3_04 / e3_05 (OLS on covariates; image ridge, leave-one-out penalty;
   combined ridge on [covariates x 1000, image]; no-PAM50 variants), refitted per site fold, for
   two representations: the released TANGLE embeddings (exposed to 868 of the patients; site
   separation here does not remove that exposure) and mean-pooled UNI tiles (option B; no slide-
   level pretraining).
5. Outputs, per representation and target set (ridge/k-NN x LN_IC50/AUC; 178 eligible and all 295):
   dMSE = MSE(covariates) - MSE(combined) (primary: ridge LN_IC50, eligible), covariates - image,
   no-PAM50 pair; 95% paired patient bootstrap (1,000, seed 42; as e3_04, for comparability);
   site-level variability reported separately: dMSE per site fold, per site (sites with >= 20
   patients), and a site-cluster bootstrap (sites resampled, 1,000, seed 42); pooled Spearman per
   model; factor split (top-1 / top-3 factors of the fold's training targets).

--check: (a) rebuilds the ER-fold-0 patient z-scores and ridge/k-NN LN_IC50 targets with this
code and compares them with outputs/rq1/step2 and step4 (must agree to file precision); (b) runs
the RQ2 part on the ER folds and original target files and must reproduce outputs/e3/step4
(primary dMSE +0.30708) and outputs/e3/step5_alt/meanpool_uni.

Writes outputs/verify/v05_site_heldout/: site_folds.csv, targets/<c>_<m>_site<k>.csv,
dmse.csv, dmse_site_level.csv, spearman.csv, dmse_split.csv, check.json (--check), meta.json
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rq1_02_preprocess import MANIFEST, TCGA, apply_scaler, fit_scaler          # noqa: E402
from rq1_03_validate_celllines import ALPHAS as LINE_ALPHAS, choose_alpha, ridge_path  # noqa: E402
from rq1_04_targets import MEASURES, knn_support, standardised_ranks            # noqa: E402
from rq1_config import BREAST, OUTROOT                                           # noqa: E402
from rq1_05c_covariates import GROUPS, design_matrix                             # noqa: E402
from e3_02_benchmark_image_check import code_version, col_spearman, combined, ols, ridge, standardise  # noqa: E402
from e3_04_clinical_vs_image import COMPARISONS, NO_PAM50, N_BOOT, SEED, boot_dmse  # noqa: E402

PROJ = Path(__file__).resolve().parents[1]
TAG = "sanger_g5000"
STEP1, STEP2, STEP4 = OUTROOT / "step1", OUTROOT / "step2" / TAG, OUTROOT / "step4" / TAG
EMB = PROJ / "outputs/e3/step1/tangle_tcga_embeddings.csv"
MEANPOOL = PROJ / "outputs/e3/step5_alt/meanpool_uni/embeddings.csv"
ER_FOLDS = PROJ / "manifests/patient_folds.csv"
COVARIATES = PROJ / "manifests/patient_covariates.csv"
ELIG = PROJ / "manifests/drug_eligibility.csv"
OUT = PROJ / "outputs/verify/v05_site_heldout"
RUNS = [("ridge", "LN_IC50"), ("knn", "LN_IC50"), ("ridge", "AUC"), ("knn", "AUC")]
MODELS = ["covariates", "covariates_nopam50", "image", "combined", "combined_nopam50"]
KS, MIN_SITE = [1, 3], 20


# ── labels: patient scaling and targets for an arbitrary fold assignment ────────────────────

class Constructors:
    """rq1_04's ridge and k-NN constructors (cell-line side computed once)."""

    def __init__(self):
        zl = pd.read_csv(STEP2 / "celllines_z.csv", index_col=0)
        lines = pd.read_csv(STEP1 / "sanger/lines.csv", index_col=0).loc[zl.index]
        Yd = {m: pd.read_csv(STEP1 / "sanger" / f"{m.lower()}.csv", index_col=0).loc[zl.index] for m in MEASURES}
        self.drugs = Yd["LN_IC50"].columns
        self.Yv = np.stack([Yd[m].values for m in MEASURES], axis=2)
        tissues = np.array(sorted(lines.CANCER_TYPE.unique()))
        self.tissue_code = np.searchsorted(tissues, lines.CANCER_TYPE.values)
        self.is_breast = (lines.CANCER_TYPE == BREAST).values.astype(float)
        self.Zl, self.genes = zl.values, zl.columns
        self.Rl = standardised_ranks(self.Zl)
        self.G = self.Zl @ self.Zl.T
        self.dual = {}
        for j, d in enumerate(self.drugs):
            idx = np.where(~np.isnan(self.Yv[:, j, 0]))[0]
            y = self.Yv[idx, j, :]
            self.dual[d] = (idx, y, choose_alpha(self.G, idx, y))

    def targets(self, zp):
        Zp = zp.values
        S = standardised_ranks(Zp) @ self.Rl.T / Zp.shape[1]
        Kp = Zp @ self.Zl.T
        T = {(c, m): np.full((len(zp), len(self.drugs)), np.nan) for c in ["knn", "ridge"] for m in MEASURES}
        for j, d in enumerate(self.drugs):
            idx, y, ai = self.dual[d]
            pk, _ = knn_support(S[:, idx], y, self.is_breast[idx], self.tissue_code[idx])
            pr = ridge_path(self.G[np.ix_(idx, idx)], Kp[:, idx], y, LINE_ALPHAS)
            for mi, m in enumerate(MEASURES):
                T[("knn", m)][:, j] = pk[:, mi]
                T[("ridge", m)][:, j] = pr[:, mi, ai[mi]]
        return {k: pd.DataFrame(v, index=zp.index, columns=self.drugs).round(5) for k, v in T.items()}


def patient_expression(pids):
    manifest = pd.read_csv(MANIFEST)
    genes = pd.read_csv(STEP2 / "genes.csv")
    sel = genes.loc[genes.selected, "gene"].tolist()
    tcga = pd.read_csv(TCGA, sep="\t", index_col=0)
    pt = tcga.loc[sel, manifest.set_index("patient_id").loc[pids, "expr_sample_id"]].T
    pt.index = pids
    return pt


def scaled(pt, train):
    mu, sd = fit_scaler(pt[train])
    return apply_scaler(pt, mu, sd).round(4)            # rq1_02 writes z at 4 decimals


# ── RQ2 for an arbitrary fold assignment and target loader ──────────────────────────────────

def rq2(target, pats, X, cov, fold, folds):
    """Out-of-fold predictions for one target set; target(k) -> DataFrame (patients x drugs)."""
    files = {k: target(k).loc[pats] for k in folds}
    drugs = files[folds[0]].columns
    n, d = len(pats), len(drugs)
    Ystd, P = np.full((n, d), np.nan), {mm: np.full((n, d), np.nan) for mm in MODELS}
    alphas = []
    for k in folds:
        tr, te = fold != k, fold == k
        Y = standardise(files[k].to_numpy(), tr)
        Xs = standardise(X, tr)
        trs = pd.Series(tr, index=pats)
        C = np.column_stack([np.ones(n), design_matrix(cov, GROUPS, trs)])
        Cn = np.column_stack([np.ones(n), design_matrix(cov, NO_PAM50, trs)])
        Ystd[te] = Y[te]
        P["covariates"][te], P["covariates_nopam50"][te] = ols(C[tr], Y[tr], C[te]), ols(Cn[tr], Y[tr], Cn[te])
        P["image"][te], a = ridge(Xs[tr], Y[tr], Xs[te])
        P["combined"][te] = combined(C[tr], Xs[tr], Y[tr], C[te], Xs[te])[0]
        P["combined_nopam50"][te] = combined(Cn[tr], Xs[tr], Y[tr], Cn[te], Xs[te])[0]
        alphas.append(float(np.median(a)))
    sq = {mm: (A - Ystd) ** 2 for mm, A in P.items()}
    return drugs, P, Ystd, sq, files, alphas


def factor_split(files, pats, fold, folds, cols, P, K):
    n, d = len(pats), len(cols)
    eG = {mm: np.full(n, np.nan) for mm in P}
    eS = {mm: np.full(n, np.nan) for mm in P}
    for f in folds:
        tr, te = fold != f, fold == f
        Y = standardise(files[f].to_numpy(), tr)[:, cols]
        V = np.linalg.svd(Y[tr], full_matrices=False)[2][:K].T
        for mm, A in P.items():
            E = Y[te] - A[te][:, cols]
            EG = E @ V @ V.T
            eG[mm][te], eS[mm][te] = (EG ** 2).sum(1) / d, ((E - EG) ** 2).sum(1) / d
    return eG, eS


def site_level(sq, cols, fold, folds, site, rows):
    """dMSE (covariates - combined) per site fold, per site with >= MIN_SITE patients, and a
    site-cluster bootstrap over sites."""
    a, b = sq["covariates"][:, cols], sq["combined"][:, cols]
    dm = lambda r: float(np.mean(np.nanmean(a[r], 0) - np.nanmean(b[r], 0)))
    out = [{"level": "site_fold", "unit": int(k), "n_patients": int((fold[rows] == k).sum()),
            "dmse": dm(rows[fold[rows] == k])} for k in folds]
    s_rows = pd.Series(rows).groupby(site[rows]).apply(lambda x: x.to_numpy())
    out += [{"level": "site", "unit": s, "n_patients": len(r), "dmse": dm(r)} for s, r in s_rows.items()
            if len(r) >= MIN_SITE]
    rng = np.random.default_rng(SEED)
    keys = list(s_rows.index)
    bs = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(keys), len(keys))
        bs.append(dm(np.concatenate([s_rows[keys[i]] for i in pick])))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    out.append({"level": "site_cluster_bootstrap", "unit": f"{len(keys)} sites", "n_patients": len(rows),
                "dmse": dm(rows), "ci_low": float(lo), "ci_high": float(hi),
                "share_boot_le_0": float(np.mean(np.array(bs) <= 0))})
    return out


def analyse(rep, X, target_for, pats, cov, fold, folds, site, elig, groups):
    dm, sl, sp, spl = [], [], [], []
    for c, m in RUNS:
        drugs, P, Y, sq, files, alphas = rq2(lambda k: target_for(c, m, k), pats, X, cov, fold, folds)
        is_elig = elig.reindex(drugs.astype(int)).fillna(False).to_numpy().astype(bool)
        for dset, cols in {"eligible": np.flatnonzero(is_elig), "all": np.arange(len(drugs))}.items():
            for g, rows in groups.items():
                for r in boot_dmse(sq, rows, cols, COMPARISONS):
                    dm.append({"representation": rep, "constructor": c, "measure": m, "drugs": dset,
                               "patients": g, "n_patients": len(rows)} | r)
                for mm, A in P.items():
                    sp.append({"representation": rep, "constructor": c, "measure": m, "drugs": dset,
                               "patients": g, "model": mm,
                               "pooled_spearman": float(np.nanmean(col_spearman(A[rows], Y[rows])[cols]))})
            for r in site_level(sq, cols, fold, folds, site, groups["all"]):
                sl.append({"representation": rep, "constructor": c, "measure": m, "drugs": dset} | r)
            if m == "LN_IC50" and dset == "eligible":
                total = np.mean(np.nanmean(sq["covariates"][:, cols], 0) - np.nanmean(sq["combined"][:, cols], 0))
                for K in KS:
                    eG, eS = factor_split(files, pats, fold, folds, cols, P, K)
                    g_ = float(np.mean(eG["covariates"] - eG["combined"]))
                    spl.append({"representation": rep, "constructor": c, "measure": m, "K": K,
                                "dmse_total": float(total), "dmse_general": g_,
                                "dmse_rest": float(np.mean(eS["covariates"] - eS["combined"])),
                                "share_general": g_ / float(total)})
        print(f"  {rep} {c} {m} done; image median alpha per fold {alphas}", flush=True)
    return dm, sl, sp, spl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    cov_all = pd.read_csv(COVARIATES).set_index("patient_id")
    er = pd.read_csv(ER_FOLDS)
    pids = er.patient_id.to_numpy()                                  # 1,097, rq1_02 row order
    emb = pd.read_csv(EMB).set_index("patient_id")
    pats = emb.index                                                 # 1,052 with a slide
    cov = cov_all.loc[pats]
    elig = pd.read_csv(ELIG).set_index("DRUG_ID").eligible
    in_ckpt = emb.in_tangle_rna.to_numpy().astype(bool)
    groups = {"all": np.arange(len(pats)), "in_released_ckpt": np.flatnonzero(in_ckpt),
              "not_in_released_ckpt": np.flatnonzero(~in_ckpt)}
    site_p = cov_all.tss_code.loc[pats].astype(str).to_numpy()
    reps = {"released": emb.filter(regex=r"^e\d+$").to_numpy(),
            "meanpool_uni": pd.read_csv(MEANPOOL).set_index("patient_id").loc[pats].to_numpy()}

    if a.check:
        chk = {}
        pt = patient_expression(pids)
        z0 = scaled(pt, er.fold.to_numpy() != 0)
        ref = pd.read_csv(STEP2 / "patients_z_fold0.csv", index_col=0).loc[pids]
        chk["z_fold0_max_abs_diff"] = float(np.abs(z0.to_numpy() - ref[z0.columns].to_numpy()).max())
        T = Constructors().targets(z0)
        for c in ["ridge", "knn"]:
            r = pd.read_csv(STEP4 / f"targets/{c}_ln_ic50_fold0.csv", index_col=0).loc[pids]
            d = np.abs(T[(c, "LN_IC50")].to_numpy() - r.to_numpy())
            chk[f"{c}_ln_ic50_fold0_max_abs_diff"] = float(np.nanmax(d))
            chk[f"{c}_ln_ic50_fold0_nan_pattern_equal"] = bool((np.isnan(T[(c, 'LN_IC50')].to_numpy()) == r.isna().to_numpy()).all())
        fold = er.set_index("patient_id").fold.loc[pats].to_numpy()
        tf = lambda c, m, k: pd.read_csv(STEP4 / f"targets/{c}_{m.lower()}_fold{k}.csv", index_col=0)
        for rep, refdir in [("released", "outputs/e3/step4/dmse.csv"), ("meanpool_uni", "outputs/e3/step5_alt/meanpool_uni/dmse.csv")]:
            dm, *_ = analyse(rep, reps[rep], tf, pats, cov, fold, list(range(5)), site_p, elig, groups)
            mine = pd.DataFrame(dm)
            orig = pd.read_csv(PROJ / refdir)
            key = ["constructor", "measure", "drugs", "patients", "comparison"]
            j = mine.merge(orig, on=key, suffixes=("", "_ref"))
            chk[f"{rep}_rows_compared"] = len(j)
            chk[f"{rep}_max_abs_dmse_diff"] = float((j.dmse - j.dmse_ref).abs().max())
            chk[f"{rep}_max_abs_ci_diff"] = float(np.maximum((j.ci_low - j.ci_low_ref).abs(), (j.ci_high - j.ci_high_ref).abs()).max())
        chk["pass"] = (chk["z_fold0_max_abs_diff"] < 1e-9 and chk["ridge_ln_ic50_fold0_max_abs_diff"] < 2e-5
                       and chk["knn_ln_ic50_fold0_max_abs_diff"] < 2e-5 and chk["released_max_abs_dmse_diff"] < 1e-4
                       and chk["meanpool_uni_max_abs_dmse_diff"] < 1e-4)
        (OUT / "check.json").write_text(json.dumps({"code": code_version()} | chk, indent=2) + "\n")
        print(json.dumps(chk, indent=2))
        sys.exit(0 if chk["pass"] else 1)

    # 1. site folds on the 1,097 label patients
    site_all = cov_all.tss_code.loc[pids].astype(str).to_numpy()
    sfold = np.empty(len(pids), dtype=int)
    for k, (_, te) in enumerate(GroupKFold(n_splits=5).split(pids, groups=site_all)):
        sfold[te] = k
    sf = pd.DataFrame({"patient_id": pids, "tss_code": site_all, "site_fold": sfold})
    assert (sf.groupby("tss_code").site_fold.nunique() == 1).all(), "a site is in two folds"
    sf.to_csv(OUT / "site_folds.csv", index=False)

    # 2-3. preprocessing and targets per site fold
    pt = patient_expression(pids)
    cons = Constructors()
    (OUT / "targets").mkdir(exist_ok=True)
    for k in range(5):
        T = cons.targets(scaled(pt, sfold != k))
        for (c, m), df in T.items():
            df.rename_axis("patient_id").to_csv(OUT / "targets" / f"{c}_{m.lower()}_site{k}.csv", float_format="%.5f")
        print(f"site fold {k}: targets built ({time.time() - t0:.0f}s)", flush=True)

    # 4-5. RQ2 on site folds
    fold = sf.set_index("patient_id").site_fold.loc[pats].to_numpy()
    tf = lambda c, m, k: pd.read_csv(OUT / "targets" / f"{c}_{m.lower()}_site{k}.csv", index_col=0)
    res = [analyse(rep, X, tf, pats, cov, fold, list(range(5)), site_p, elig, groups) for rep, X in reps.items()]
    for i, name in enumerate(["dmse", "dmse_site_level", "spearman", "dmse_split"]):
        pd.DataFrame([r for x in res for r in x[i]]).to_csv(OUT / f"{name}.csv", index=False, float_format="%.5g")
    fsz = pd.Series(fold).value_counts().sort_index()
    meta = {"code": code_version(), "site_folds": {
                "n_sites_label_patients": int(sf.tss_code.nunique()),
                "n_sites_slide_patients": int(pd.Series(site_p).nunique()),
                "sites_per_fold": sf.groupby("site_fold").tss_code.nunique().tolist(),
                "patients_per_fold_slide": fsz.tolist(),
                "er_positive_share_per_fold": [round(float((cov.er.to_numpy()[fold == k] == "Positive").mean()), 3) for k in range(5)]},
            "n_boot": N_BOOT, "seed": SEED, "min_site_patients": MIN_SITE, "runtime_s": round(time.time() - t0)}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    d = pd.read_csv(OUT / "dmse.csv")
    print(d[(d.drugs == "eligible") & (d.patients == "all") & (d.comparison == "covariates_minus_combined")].to_string(index=False))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
