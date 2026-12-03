#!/usr/bin/env python
"""
Verification V1 (technical review, 26 Nov 2026): is the RQ2 combined model's 1000x covariate
scaling numerically equivalent to leaving the covariates exactly unpenalised?

Run:  python -I code/v01_exact_combined_ridge.py

Reported model (e3_02.combined): sklearn RidgeCV (intercept unpenalised, exact LOO, one alpha per
compound) on [1000 * C, X], grid logspace(-1, 6, 29). The covariates then carry penalty alpha/1e6.

Exact model, same grid, same folds and targets: minimise ||y - C b - X w||^2 + alpha ||w||^2 with
C = [1, covariates] unpenalised. With Q an orthonormal basis of col(C) and M = I - QQ', the fit is
y_hat = QQ'y + Xr (Xr'Xr + alpha I)^-1 Xr' My, Xr = MX, and the hat matrix is H = QQ' + H_X. LOO
errors are computed exactly as e_i / (1 - H_ii) from the full hat matrix (residualising C first
does not bias LOO here because QQ' stays in H). alpha per compound by minimum mean LOO error.

Both models are fitted in this script at full precision (no reading of rounded saved predictions,
which are compared only as a check). For each of the four target sets: dMSE (covariates - combined)
with the e3_04 bootstrap, mean per-compound pooled Spearman, factor split K = 1 and 3 (as e3_04b),
selected penalties, penalties at the grid edges, and the condition number of the scaled design.
Pre-specified reading (PROGRESS.md, 4f5f0b9): equivalent if |delta dMSE| <= 0.005 on the primary,
factor shares within 1 percentage point and Spearman within 0.005.

Writes outputs/verify/v01_exact_ridge/: comparison.csv, alphas.csv, meta.json
"""
import json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rq1_05c_covariates import GROUPS, design_matrix                                  # noqa: E402
from e3_02_benchmark_image_check import (ALPHAS, COV_SCALE, code_version, col_spearman,  # noqa: E402
                                         combined, ols, standardise)
from e3_04_clinical_vs_image import (COVARIATES, ELIG, EMB, FOLDS, NO_PAM50, RUNS, STEP4,  # noqa: E402
                                     boot_dmse)

PROJ = Path(__file__).resolve().parents[1]
OUT = PROJ / "outputs/verify/v01_exact_ridge"
SAVED = PROJ / "outputs/e3/step4"


def exact_combined(C_tr, X_tr, Y_tr, C_te, X_te):
    """Ridge on X with C (incl. intercept column) exactly unpenalised; exact LOO per compound."""
    assert not np.isnan(Y_tr).any()
    U0, s0, _ = np.linalg.svd(C_tr, full_matrices=False)
    Q = U0[:, s0 > s0[0] * 1e-10]                                  # basis of col(C); dummies are collinear
    Mx = X_tr - Q @ (Q.T @ X_tr)
    My = Y_tr - Q @ (Q.T @ Y_tr)
    U, s, Vt = np.linalg.svd(Mx, full_matrices=False)
    keep = s > s[0] * 1e-10
    U, s, Vt = U[:, keep], s[keep], Vt[keep]
    UtY = U.T @ My
    # I - H = (M - UU') + U diag(alpha / (s^2 + alpha)) U'. Written this way, 1 - H_ii and the
    # residual carry no cancellation when p > n and H_ii -> 1 at small alpha (the first version
    # computed 1 - (hq + U^2 f), which is rounding noise there and selected erratic penalties).
    R0 = My - U @ UtY                                              # part of y outside col(C) + col(Xr)
    d0 = np.clip(1 - (Q ** 2).sum(1) - (U ** 2).sum(1), 0, None)    # diag(M - UU'); ~0 when p > n
    U2 = U ** 2
    # Training patients with covariate leverage 1 (alone in a covariate pattern; one patient, PR
    # "Unknown" with known ER) have no defined LOO error when C is exactly unpenalised: leaving
    # them out leaves a coefficient unidentified. They are kept in the fit and excluded from the
    # penalty-selection criterion only. (The reported model's tiny covariate penalty keeps their
    # LOO error finite instead.)
    ok = (Q ** 2).sum(1) < 1 - 1e-8
    exact_combined.n_excluded_from_loo = int((~ok).sum())
    loo = np.empty((len(ALPHAS), Y_tr.shape[1]))
    for i, a in enumerate(ALPHAS):
        g = a / (s ** 2 + a)
        one_minus_h = d0 + U2 @ g
        resid = R0 + U @ (g[:, None] * UtY)
        loo[i] = ((resid[ok] / one_minus_h[ok, None]) ** 2).mean(0)
    ai = loo.argmin(0)
    P = np.empty((len(X_te), Y_tr.shape[1]))
    for i in np.unique(ai):
        j = ai == i
        W = Vt.T @ ((s / (s ** 2 + ALPHAS[i]))[:, None] * UtY[:, j])          # image coefficients
        B = np.linalg.lstsq(C_tr, Y_tr[:, j] - X_tr @ W, rcond=None)[0]       # covariate coefficients
        P[:, j] = C_te @ B + X_te @ W
    return P, ALPHAS[ai]


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    emb = pd.read_csv(EMB).set_index("patient_id")
    pats = emb.index
    X_all = emb.filter(regex=r"^e\d+$").to_numpy()
    fold = pd.read_csv(FOLDS).set_index("patient_id").fold.loc[pats].to_numpy()
    cov = pd.read_csv(COVARIATES).set_index("patient_id").loc[pats]
    elig = pd.read_csv(ELIG).set_index("DRUG_ID").eligible
    rows, arows, conds = [], [], []
    for c, m in RUNS:
        files = {k: pd.read_csv(STEP4 / f"{c}_{m.lower()}_fold{k}.csv", index_col=0).loc[pats] for k in range(5)}
        drugs = files[0].columns
        cols = np.flatnonzero(elig.reindex(drugs.astype(int)).fillna(False).to_numpy().astype(bool))
        n, d = len(pats), len(drugs)
        P = {k: np.full((n, d), np.nan) for k in ["covariates", "reported", "exact",
                                                  "covariates_nopam50", "reported_nopam50", "exact_nopam50"]}
        Ystd = np.full((n, d), np.nan)
        G = {K: {k: np.full((n, len(cols)), np.nan) for k in P} for K in (1, 3)}   # general part of error
        YG = {K: np.full((n, len(cols)), np.nan) for K in (1, 3)}
        for k in range(5):
            tr, te = fold != k, fold == k
            Y = standardise(files[k].to_numpy(), tr)
            X = standardise(X_all, tr)
            trs = pd.Series(tr, index=pats)
            for suf, groups in [("", GROUPS), ("_nopam50", NO_PAM50)]:
                C = np.column_stack([np.ones(n), design_matrix(cov, groups, trs)])
                P["covariates" + suf][te] = ols(C[tr], Y[tr], C[te])
                P["reported" + suf][te], a_rep = combined(C[tr], X[tr], Y[tr], C[te], X[te])
                P["exact" + suf][te], a_ex = exact_combined(C[tr], X[tr], Y[tr], C[te], X[te])
                arows.append(pd.DataFrame({"constructor": c, "measure": m, "fold": k, "covariates": suf or "all",
                                           "DRUG_ID": drugs, "alpha_reported": a_rep, "alpha_exact": a_ex}))
                if suf == "":
                    Z = np.hstack([COV_SCALE * C[tr][:, 1:], X[tr]])
                    Z = Z - Z.mean(0)
                    ev = np.linalg.eigvalsh(Z.T @ Z)
                    conds.append({"constructor": c, "measure": m, "fold": k,
                                  "cond_at_min_alpha": float((ev.max() + ALPHAS[0]) / (max(ev.min(), 0) + ALPHAS[0])),
                                  "cond_at_median_selected_alpha": float(
                                      (ev.max() + np.median(a_rep)) / (max(ev.min(), 0) + np.median(a_rep))),
                                  "max_covariate_penalty": float(a_rep.max() / COV_SCALE ** 2)})
            Ystd[te] = Y[te]
            Yc = Y[:, cols]
            Vfull = np.linalg.svd(Yc[tr], full_matrices=False)[2]
            for K in (1, 3):
                V = Vfull[:K].T
                YG[K][te] = Yc[te] @ V @ V.T
                for key in P:
                    E = Yc[te] - P[key][te][:, cols]
                    G[K][key][te] = E @ V @ V.T
        sq = {k: (v - Ystd) ** 2 for k, v in P.items()}
        for suf in ["", "_nopam50"]:
            comps = [("covariates" + suf, "reported" + suf), ("covariates" + suf, "exact" + suf),
                     ("reported" + suf, "exact" + suf)]
            for dset, dc in [("eligible", cols), ("all", np.arange(d))]:
                for r in boot_dmse(sq, np.arange(n), dc, comps):
                    rows.append({"constructor": c, "measure": m, "covariates": suf or "all", "drugs": dset,
                                 "quantity": "dmse"} | r)
                for key in ["reported" + suf, "exact" + suf]:
                    rows.append({"constructor": c, "measure": m, "covariates": suf or "all", "drugs": dset,
                                 "quantity": "mean_pooled_spearman", "comparison": key,
                                 "value": float(np.nanmean(col_spearman(P[key], Ystd)[dc]))})
            for K in (1, 3):
                tot = {k: ((P[k][:, cols] - Ystd[:, cols]) ** 2).mean() for k in P}
                gen = {k: (G[K][k] ** 2).mean() for k in P}
                for key in ["reported" + suf, "exact" + suf]:
                    dt = tot["covariates" + suf] - tot[key]
                    dg = gen["covariates" + suf] - gen[key]
                    rows.append({"constructor": c, "measure": m, "covariates": suf or "all", "drugs": "eligible",
                                 "quantity": f"factor_share_top{K}", "comparison": key,
                                 "value": float(dg / dt), "dmse_general": float(dg), "dmse_rest": float(dt - dg)})
        # agreement of predictions, and of the refit with the saved (rounded) predictions
        for suf in ["", "_nopam50"]:
            a, b = P["reported" + suf], P["exact" + suf]
            saved = pd.read_csv(SAVED / f"oof_{c}_{m.lower()}_combined{suf}.csv", index_col=0).loc[pats].to_numpy()
            rows.append({"constructor": c, "measure": m, "covariates": suf or "all", "drugs": "all",
                         "quantity": "prediction_agreement",
                         "max_abs_diff_reported_exact": float(np.abs(a - b).max()),
                         "rms_diff_reported_exact": float(np.sqrt(((a - b) ** 2).mean())),
                         "corr_reported_exact": float(np.corrcoef(a.ravel(), b.ravel())[0, 1]),
                         "max_abs_diff_refit_vs_saved": float(np.abs(a - saved).max())})
        print(f"{c} {m} done ({time.time() - t0:.0f}s)", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "comparison.csv", index=False, float_format="%.6g")
    A = pd.concat(arows, ignore_index=True)
    A["same_alpha"] = A.alpha_reported == A.alpha_exact
    A.to_csv(OUT / "alphas.csv", index=False, float_format="%.6g")
    asum = A.groupby(["constructor", "measure", "covariates"]).agg(
        reported_median=("alpha_reported", "median"), exact_median=("alpha_exact", "median"),
        same_alpha_share=("same_alpha", "mean"),
        reported_at_max=("alpha_reported", lambda s: float((s == ALPHAS[-1]).mean())),
        reported_at_min=("alpha_reported", lambda s: float((s == ALPHAS[0]).mean())),
        exact_at_max=("alpha_exact", lambda s: float((s == ALPHAS[-1]).mean())),
        exact_at_min=("alpha_exact", lambda s: float((s == ALPHAS[0]).mean()))).reset_index()
    meta = {"code": code_version(), "grid": {"low": float(ALPHAS[0]), "high": float(ALPHAS[-1]), "n": len(ALPHAS),
                                             "spacing": "log10, step 0.25"},
            "cov_scale": COV_SCALE, "alpha_summary": asum.to_dict("records"), "conditioning": conds,
            "runtime_s": round(time.time() - t0)}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2, default=float) + "\n")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(res.round(5).to_string(index=False))
    print(asum.round(4).to_string(index=False))
    print(pd.DataFrame(conds).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
