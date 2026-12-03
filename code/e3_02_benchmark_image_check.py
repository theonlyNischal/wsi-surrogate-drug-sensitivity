#!/usr/bin/env python
"""
E3 Step 2 -- image half of the benchmark reproduction: do TANGLE slide embeddings predict
the benchmark's own targets better than clinical covariates? (proposal §8.3, §9.1)

Run:  python code/e3_02_benchmark_image_check.py

Targets: our reproduction of Dashtiahangar & Yuan 2026 (Step 6, primary variant "none"),
pseudo-LN_IC50 for 295 GDSC2 drugs. Patients: the 1,052 with a slide (Step E3-1).
Folds: our 5 ER-stratified patient folds (the paper used a random 5-fold split).

Per outer fold, features and targets are standardised with training-fold statistics only
(as in the paper and proposal §9.1). Models:

  covariates       OLS on the RQ1 covariates (ER, PR, HER2, PAM50, stage, age, TMB; one-hot
                   + standardised numerics with missing indicators, as Step 5c)
  image_ridge_cv   ridge per drug on the 1,024 embedding values, penalty per drug by
                   efficient leave-one-out CV inside the training fold
  image_ridge_a1   the paper's ridge baseline: alpha = 1.0 per drug
  image_ensemble   the paper's PerDrugEnsemble: shared Lin(1024,256)-ReLU-Dropout(.25),
                   295 heads Lin(256,128)-ReLU-Dropout(.25)-Lin(128,1); masked Huber loss
                   (delta 1), Adam lr 8e-4, weight decay 1e-4, batch 128; 85/15 inner split,
                   early stopping (patience 15) on validation mean Spearman
  combined         one ridge on [covariates x 1000, image]: the covariate block is effectively
                   unpenalised, the image block penalised with CV per drug

Unknown in the paper and fixed here: maximum epochs (500), inner-split seed, Dropout at
evaluation off.

Metrics
  paper metric     per fold: mean over drugs of the masked test Spearman; mean +- SD over
                   the 5 folds (all 295 drugs, and the 178 eligible drugs)
  dMSE (§9.1)      per drug MSE over all out-of-fold standardised predictions, averaged with
                   equal weight over the 178 eligible drugs; covariates minus combined
                   (positive favours the image), plus covariates minus each image model;
                   95% interval from 1,000 paired patient bootstrap resamples
  exposure         per-drug Spearman of pooled out-of-fold predictions, separately for the
                   patients in TANGLE's pretraining set and the rest (descriptive only)

Writes to outputs/e3/step2/:
  oof_<model>.csv        1,052 x 295 out-of-fold predictions (standardised units)
  per_drug.csv           per drug: per-model fold-mean Spearman and pooled MSE
  step2_meta.json        settings, summaries, code version
"""

import json, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import rankdata
from sklearn.linear_model import Ridge, RidgeCV

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rq1_05c_covariates import GROUPS, design_matrix  # noqa: E402

PROJ = Path(__file__).resolve().parents[1]
TARGETS = PROJ / "outputs/rq1/step6_reproduction/none/targets_ln_ic50.csv"
EMB = PROJ / "outputs/e3/step1/tangle_tcga_embeddings.csv"
FOLDS = PROJ / "manifests/patient_folds.csv"
COVARIATES = PROJ / "manifests/patient_covariates.csv"
ELIG = PROJ / "manifests/drug_eligibility.csv"
OUT = PROJ / "outputs/e3/step2"

ALPHAS = np.logspace(-1, 6, 29)
N_BOOT, SEED = 1000, 42
COV_SCALE = 1000.0                                  # combined model: covariates ~unpenalised
ENS = {"hidden": 256, "head": 128, "dropout": 0.25, "lr": 8e-4, "wd": 1e-4, "batch": 128,
       "patience": 15, "max_epochs": 500, "val_frac": 0.15, "huber_delta": 1.0}
MODELS = ["covariates", "image_ridge_cv", "image_ridge_a1", "image_ensemble", "combined"]


def code_version():
    def git(*a):
        return subprocess.run(["git", *a], cwd=PROJ, capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", "code"))}


def standardise(A, train):
    mu, sd = np.nanmean(A[train], 0), np.nanstd(A[train], 0)
    sd[sd == 0] = 1
    return (A - mu) / sd


def col_spearman(P, Y):
    """Spearman per column over rows where Y is observed."""
    out = np.full(Y.shape[1], np.nan)
    for j in range(Y.shape[1]):
        m = ~np.isnan(Y[:, j])
        if m.sum() > 2 and np.std(Y[m, j]) > 0 and np.std(P[m, j]) > 0:
            out[j] = np.corrcoef(rankdata(P[m, j]), rankdata(Y[m, j]))[0, 1]
    return out


# ── linear models ───────────────────────────────────────────────────────────

def ols(C_tr, Y_tr, C_te):
    P = np.empty((len(C_te), Y_tr.shape[1]))
    for j in range(Y_tr.shape[1]):
        m = ~np.isnan(Y_tr[:, j])
        b = np.linalg.lstsq(C_tr[m], Y_tr[m, j], rcond=None)[0]
        P[:, j] = C_te @ b
    return P


def ridge(X_tr, Y_tr, X_te, alpha=None):
    """Per drug on observed rows; alpha=None -> leave-one-out CV per drug."""
    P, alphas = np.empty((len(X_te), Y_tr.shape[1])), np.empty(Y_tr.shape[1])
    full = ~np.isnan(Y_tr).any(0)
    if full.any():                                  # one fit for all complete drugs
        m = RidgeCV(alphas=ALPHAS, alpha_per_target=True) if alpha is None else Ridge(alpha=alpha)
        m.fit(X_tr, Y_tr[:, full])
        P[:, full] = m.predict(X_te)
        alphas[full] = m.alpha_ if alpha is None else alpha
    for j in np.flatnonzero(~full):
        r = ~np.isnan(Y_tr[:, j])
        m = RidgeCV(alphas=ALPHAS) if alpha is None else Ridge(alpha=alpha)
        m.fit(X_tr[r], Y_tr[r, j])
        P[:, j] = m.predict(X_te)
        alphas[j] = m.alpha_ if alpha is None else alpha
    return P, alphas


def combined(C_tr, X_tr, Y_tr, C_te, X_te):
    """y = C b + X w with (almost) no penalty on b: the covariate columns are scaled by
    COV_SCALE, so their effective penalty is alpha / COV_SCALE^2. Leave-one-out CV stays valid
    because nothing is fitted before the ridge. (Residualising on C first and then running
    LOO-CV picks the smallest penalty every time, since the residualisation already used the
    left-out patient.)"""
    return ridge(np.hstack([COV_SCALE * C_tr[:, 1:], X_tr]), Y_tr,
                 np.hstack([COV_SCALE * C_te[:, 1:], X_te]))


# ── the paper's PerDrugEnsemble ─────────────────────────────────────────────

class PerDrugEnsemble(nn.Module):
    def __init__(self, d_in, n_drugs):
        super().__init__()
        h, k, p = ENS["hidden"], ENS["head"], ENS["dropout"]
        self.base = nn.Sequential(nn.Linear(d_in, h), nn.ReLU(), nn.Dropout(p))
        self.W1 = nn.Parameter(torch.empty(n_drugs, h, k))
        self.b1 = nn.Parameter(torch.zeros(n_drugs, k))
        self.W2 = nn.Parameter(torch.empty(n_drugs, k))
        self.b2 = nn.Parameter(torch.zeros(n_drugs))
        self.drop = nn.Dropout(p)
        for j in range(n_drugs):                     # nn.Linear default initialisation per head
            l1, l2 = nn.Linear(h, k), nn.Linear(k, 1)
            with torch.no_grad():
                self.W1[j], self.b1[j] = l1.weight.T, l1.bias
                self.W2[j], self.b2[j] = l2.weight[0], l2.bias[0]

    def forward(self, x):
        g = self.base(x)                                             # (B, h)
        z = self.drop(torch.relu(torch.einsum("bh,dhk->bdk", g, self.W1) + self.b1))
        return (z * self.W2).sum(-1) + self.b2                       # (B, n_drugs)


def masked_huber(P, Y, M):
    return (nn.functional.huber_loss(P, Y, reduction="none", delta=ENS["huber_delta"]) * M).sum() / M.sum()


def ensemble(X_tr, Y_tr, X_te, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    idx = rng.permutation(len(X_tr))
    n_val = int(round(ENS["val_frac"] * len(X_tr)))
    va, tr = idx[:n_val], idx[n_val:]
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    Xt, Yt, Mt = t(X_tr[tr]), t(np.nan_to_num(Y_tr[tr])), t(~np.isnan(Y_tr[tr]))
    model = PerDrugEnsemble(X_tr.shape[1], Y_tr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=ENS["lr"], weight_decay=ENS["wd"])
    best, best_state, wait, epoch = -np.inf, None, 0, 0
    for epoch in range(ENS["max_epochs"]):
        model.train()
        for b in torch.randperm(len(tr)).split(ENS["batch"]):
            opt.zero_grad()
            masked_huber(model(Xt[b]), Yt[b], Mt[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            score = np.nanmean(col_spearman(model(t(X_tr[va])).numpy(), Y_tr[va]))
        if score > best:
            best, wait = score, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= ENS["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(t(X_te)).numpy(), {"epochs": epoch + 1, "best_val_spearman": round(float(best), 4)}


# ── evaluation ──────────────────────────────────────────────────────────────

def pooled_mse(P, Y):
    return np.nanmean((P - Y) ** 2, axis=0)


def boot_dmse(Pa, Pb, Y, cols, rng):
    """Mean over drugs in cols of MSE(a) - MSE(b), with a paired patient bootstrap."""
    da, db = (Pa - Y) ** 2, (Pb - Y) ** 2
    point = np.nanmean(np.nanmean(da[:, cols], 0) - np.nanmean(db[:, cols], 0))
    n, bs = len(Y), []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        bs.append(np.nanmean(np.nanmean(da[i][:, cols], 0) - np.nanmean(db[i][:, cols], 0)))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"dmse": round(float(point), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def main():
    torch.set_num_threads(8)
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    emb = pd.read_csv(EMB).set_index("patient_id")
    pats = emb.index
    T = pd.read_csv(TARGETS, index_col=0).loc[pats]
    drugs = T.columns
    elig = pd.read_csv(ELIG).set_index("DRUG_ID").eligible
    e_cols = np.flatnonzero(elig.reindex(drugs.astype(int)).fillna(False).to_numpy())
    fold = pd.read_csv(FOLDS).set_index("patient_id").fold.loc[pats].to_numpy()
    cov = pd.read_csv(COVARIATES).set_index("patient_id").loc[pats]
    X_all = emb.filter(regex=r"^e\d+$").to_numpy()
    Y_raw = T.to_numpy()
    exposed = emb.in_tangle_rna.to_numpy().astype(bool)

    oof = {m: np.full(Y_raw.shape, np.nan) for m in MODELS}
    Y_std = np.full(Y_raw.shape, np.nan)
    per_fold = {m: [] for m in MODELS}
    per_fold_elig = {m: [] for m in MODELS}
    fold_info = []
    for k in range(5):
        tr, te = fold != k, fold == k
        Y = standardise(Y_raw, tr)
        X = standardise(X_all, tr)
        C = np.column_stack([np.ones(len(pats)), design_matrix(cov, GROUPS, pd.Series(tr, index=pats))])
        Y_tr = Y[tr]
        preds, info = {}, {"fold": k, "n_train": int(tr.sum()), "n_test": int(te.sum())}
        preds["covariates"] = ols(C[tr], Y_tr, C[te])
        preds["image_ridge_cv"], a = ridge(X[tr], Y_tr, X[te])
        info["image_ridge_cv_median_alpha"] = float(np.median(a))
        preds["image_ridge_a1"], _ = ridge(X[tr], Y_tr, X[te], alpha=1.0)
        preds["image_ensemble"], info["ensemble"] = ensemble(X[tr], Y_tr, X[te], SEED + k)
        preds["combined"], a = combined(C[tr], X[tr], Y_tr, C[te], X[te])
        info["combined_median_alpha"] = float(np.median(a))
        Y_std[te] = Y[te]
        for m, P in preds.items():
            oof[m][te] = P
            s = col_spearman(P, Y[te])
            per_fold[m].append(float(np.nanmean(s)))
            per_fold_elig[m].append(float(np.nanmean(s[e_cols])))
        info["paper_metric"] = {m: round(v[-1], 4) for m, v in per_fold.items()}
        fold_info.append(info)
        print(f"fold {k} ({time.time() - t0:.0f}s):", info["paper_metric"], info["ensemble"])

    rng = np.random.default_rng(SEED)
    summary = {m: {"mean_spearman_295": round(float(np.mean(per_fold[m])), 4),
                   "sd_over_folds_295": round(float(np.std(per_fold[m], ddof=1)), 4),
                   "mean_spearman_178": round(float(np.mean(per_fold_elig[m])), 4),
                   "sd_over_folds_178": round(float(np.std(per_fold_elig[m], ddof=1)), 4)}
               for m in MODELS}
    dmse = {f"covariates_minus_{m}": boot_dmse(oof["covariates"], oof[m], Y_std, e_cols, rng)
            for m in MODELS if m != "covariates"}
    exposure = {}
    for m in MODELS:
        exposure[m] = {g: round(float(np.nanmean(col_spearman(oof[m][sel], Y_std[sel])[e_cols])), 4)
                       for g, sel in [("exposed", exposed), ("unexposed", ~exposed)]}
    exposure["n"] = {"exposed": int(exposed.sum()), "unexposed": int((~exposed).sum())}

    for m in MODELS:
        pd.DataFrame(oof[m], index=pats, columns=drugs).to_csv(OUT / f"oof_{m}.csv", float_format="%.5g")
    pd.DataFrame({f"{m}_spearman_pooled": col_spearman(oof[m], Y_std) for m in MODELS} |
                 {f"{m}_mse_pooled": pooled_mse(oof[m], Y_std) for m in MODELS},
                 index=drugs).assign(eligible=lambda d: np.isin(np.arange(len(d)), e_cols)) \
        .to_csv(OUT / "per_drug.csv", float_format="%.5g")

    meta = {"code": code_version(), "targets": str(TARGETS.relative_to(PROJ)),
            "n_patients": len(pats), "n_drugs": len(drugs), "n_eligible": int(len(e_cols)),
            "paper_reported": {"ridge": "~0.09 (Fig. 5)", "mlp": "~0.20", "ensemble": "0.237 +- 0.017"},
            "ensemble_settings": ENS, "alphas": [float(ALPHAS[0]), float(ALPHAS[-1]), len(ALPHAS)],
            "paper_metric": summary, "dmse_178_eligible": dmse, "exposure_pooled_spearman_178": exposure,
            "folds": fold_info, "runtime_s": round(time.time() - t0)}
    (OUT / "step2_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"paper_metric": summary, "dmse": dmse, "exposure": exposure}, indent=2))


if __name__ == "__main__":
    main()
