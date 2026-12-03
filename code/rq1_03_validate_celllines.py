#!/usr/bin/env python
"""
RQ1 Step 3 -- validate both constructors against measured response in cell lines
(proposal §7.1 "Validation against measured response", §8.1).

Run:  python code/rq1_03_validate_celllines.py                     # measured responses
      python code/rq1_03_validate_celllines.py --response residual  # drug-specific part only

--response residual replaces each response by its drug-specific part: z-score each drug
across the panel's lines, then subtract the line's mean z-score over the drugs it was
screened on (its "general sensitivity"). Outputs get the suffix _residual.

Each held-out cell line is treated as a pseudo-patient. Its response is predicted from
the training lines only, with the same recipes Step 4 will apply to patients:

  k-NN   Spearman similarity on the selected genes, k = 10 among training lines screened
         for the drug, weights = positive similarity, missing if < 3 positive neighbours
  ridge  one ridge model per drug on the training lines screened for it; penalty chosen
         by 5-fold CV inside the training lines
  mean   the drug's mean response over the training lines (the baseline to beat)
  tissue the drug's mean over training lines of the same cancer type (no RNA used);
         falls back to the drug mean when no training line shares the cancer type

Validation designs
  sanger_cv      primary: Sanger panel (397 lines), 5 line folds, seed 42
  merged_cv      Sanger + Broad panel (944 lines), 5 line folds, seed 42
  merged_breast  train on the 893 non-breast lines, predict the 51 breast lines

No information from held-out lines enters training: gene selection (top 5,000 by
variance) and z-scoring are refitted on the training lines of every split, then applied
to the held-out lines. Ridge's penalty is chosen without the held-out lines.

Writes manifests/cellline_folds.csv (tracked) and, to outputs/rq1/step3/:
  predictions_<design>.csv   one row per (drug, held-out line, measure)
  metrics_<design>.csv       one row per (drug, measure): accuracy of each method
  step3_meta.json            settings, summary numbers, code version
"""

import argparse, json, subprocess, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.model_selection import KFold
from rq1_config import BREAST, GDSC_FILE, MSUFFIX, OUTROOT, SCREEN  # noqa: E402,F401

PROJ = Path(__file__).resolve().parents[1]
STEP1 = OUTROOT / "step1"
OUT = OUTROOT / "step3"
LINE_FOLDS = PROJ / f"manifests/cellline_folds{MSUFFIX}.csv"

N_GENES, K, MIN_POS = 5000, 10, 3
N_FOLDS, INNER_FOLDS, SEED = 5, 5, 42
ALPHAS = np.logspace(1, 7, 25)
MEASURES = ["LN_IC50", "AUC"]


def code_version():
    def git(*a):
        return subprocess.run(["git", *a], cwd=PROJ, capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", "code"))}


# ── data ────────────────────────────────────────────────────────────────────

def residualise(y):
    """Descriptive, full-panel residualisation. Do NOT use for held-out validation."""
    z = (y - y.mean()) / y.std(ddof=1)
    return z.sub(z.mean(axis=1), axis=0)


def residualise_fold(y, train):
    """Fold-inductive residual targets, with response-scale stats fit on TRAIN only.

    y: (lines, drugs, measures), missing values for unscreened line-drug pairs.
    Held-out responses enter only the evaluation target, never training targets.
    """
    ref = y[train]
    mu = np.nanmean(ref, axis=0)
    sd = np.nanstd(ref, axis=0, ddof=1)
    sd = np.where(sd > 0, sd, np.nan)
    z = (y - mu[None, :, :]) / sd[None, :, :]
    return z - np.nanmean(z, axis=1, keepdims=True)


def load_panel(panel, response="raw"):
    p = STEP1 / panel
    expr = pd.read_csv(p / "expression_log2tpm.csv", index_col=0)
    lines = pd.read_csv(p / "lines.csv", index_col=0).loc[expr.index]
    Y = {m: pd.read_csv(p / f"{m.lower()}.csv", index_col=0).loc[expr.index] for m in MEASURES}
    assert (Y["LN_IC50"].isna() == Y["AUC"].isna()).all().all()
    return expr, lines, Y


def line_folds(lines, panel):
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    f = np.empty(len(lines), dtype=int)
    for k, (_, te) in enumerate(kf.split(lines)):
        f[te] = k
    return pd.DataFrame({"panel": panel, "SANGER_MODEL_ID": lines.index, "fold": f})


# ── preprocessing, refitted per split on training lines ────────────────────

def preprocess(expr, train):
    tr = expr.values[train]
    var = tr.var(axis=0, ddof=1)
    genes = np.argsort(-var, kind="mergesort")[:N_GENES]
    mu, sd = tr[:, genes].mean(axis=0), tr[:, genes].std(axis=0, ddof=0)
    return (expr.values[:, genes] - mu) / np.where(sd > 0, sd, np.inf)


def spearman_matrix(z):
    """Spearman correlation between every pair of rows (samples), across genes."""
    r = rankdata(z, axis=1)
    r = (r - r.mean(axis=1, keepdims=True)) / r.std(axis=1, keepdims=True)
    return r @ r.T / z.shape[1]


# ── constructors ────────────────────────────────────────────────────────────

def knn(sim, y_tr):
    """sim: held-out x training-lines similarities; y_tr: (n_train, n_measures)."""
    order = np.argsort(-sim, axis=1, kind="mergesort")[:, :K]
    s = np.take_along_axis(sim, order, axis=1)
    w = np.clip(s, 0, None)
    n_pos = (w > 0).sum(axis=1)
    wsum = w.sum(axis=1)
    wn = w / np.where(wsum > 0, wsum, np.nan)[:, None]
    pred = np.einsum("ik,ikm->im", wn, y_tr[order])
    pred[n_pos < MIN_POS] = np.nan
    eff_n = 1.0 / (wn ** 2).sum(axis=1)
    return pred, n_pos, eff_n, s[:, 0]


def ridge_path(K_tr, K_te_tr, Y, alphas):
    """Linear-kernel ridge with intercept, all penalties at once.

    K_tr: train x train Gram matrix, K_te_tr: test x train, Y: (n_train, n_measures).
    Returns predictions of shape (n_test, n_measures, n_alphas).
    """
    cm = K_tr.mean(axis=0)
    gm = cm.mean()
    Kc = K_tr - cm[None, :] - cm[:, None] + gm
    Kte = K_te_tr - cm[None, :] - K_te_tr.mean(axis=1, keepdims=True) + gm
    lam, Q = np.linalg.eigh(Kc)
    lam = np.clip(lam, 0, None)
    ym = Y.mean(axis=0)
    qy = Q.T @ (Y - ym)                                         # n x m
    A = np.einsum("ij,jma->ima", Q, qy[:, :, None] / (lam[:, None, None] + alphas))
    return np.einsum("tj,jma->tma", Kte, A) + ym[None, :, None]


def choose_alpha(G, idx, Y):
    """Penalty per measure by inner K-fold CV over the training lines `idx`."""
    sse = np.zeros((Y.shape[1], len(ALPHAS)))
    kf = KFold(n_splits=INNER_FOLDS, shuffle=True, random_state=SEED)
    for tr, va in kf.split(idx):
        a, b = idx[tr], idx[va]
        p = ridge_path(G[np.ix_(a, a)], G[np.ix_(b, a)], Y[tr], ALPHAS)
        sse += ((p - Y[va][:, :, None]) ** 2).sum(axis=0)
    return sse.argmin(axis=1)


# ── one validation design ───────────────────────────────────────────────────

def run_design(name, expr, Y, tissue, splits, response="raw"):
    """splits: list of (fold_id, train_mask, test_mask) over the panel's lines."""
    drugs = Y["LN_IC50"].columns
    tissue = np.asarray(tissue)
    Yv = np.stack([Y[m].values for m in MEASURES], axis=2)      # lines x drugs x measures
    rows = []
    for fold, train, test in splits:
        t0 = time.time()
        z = preprocess(expr, train)
        S = spearman_matrix(z)
        G = z @ z.T
        Yfold = residualise_fold(Yv, train) if response == "residual" else Yv
        for j, d in enumerate(drugs):
            scr = ~np.isnan(Yfold[:, j, 0])
            tr, te = np.where(train & scr)[0], np.where(test & scr)[0]
            if len(te) == 0:
                continue
            y_tr = Yfold[tr, j, :]
            base = y_tr.mean(axis=0)
            t_tr = pd.DataFrame(y_tr).groupby(tissue[tr]).mean()
            t_pred = t_tr.reindex(tissue[te]).to_numpy(copy=True)
            t_fallback = np.isnan(t_pred[:, 0])
            t_pred[t_fallback] = base
            pk, n_pos, eff_n, best = knn(S[np.ix_(te, tr)], y_tr)
            ai = choose_alpha(G, tr, y_tr)
            pr = ridge_path(G[np.ix_(tr, tr)], G[np.ix_(te, tr)], y_tr, ALPHAS)
            for mi, m in enumerate(MEASURES):
                rows.append(pd.DataFrame({
                    "design": name, "fold": fold, "DRUG_ID": d, "measure": m,
                    "SANGER_MODEL_ID": expr.index[te], "true": Yfold[te, j, mi],
                    "pred_mean": base[mi], "pred_tissue": t_pred[:, mi],
                    "tissue_fallback_to_mean": t_fallback, "pred_knn": pk[:, mi],
                    "pred_ridge": pr[:, mi, ai[mi]],
                    "knn_n_pos": n_pos, "knn_eff_n": eff_n, "knn_best_sim": best,
                    "ridge_alpha": ALPHAS[ai[mi]],
                    "ridge_alpha_at_edge": ai[mi] in (0, len(ALPHAS) - 1),
                    "n_train_lines": len(tr)}))
        print(f"  {name} fold {fold}: {time.time() - t0:.0f}s", flush=True)
    return pd.concat(rows, ignore_index=True)


def drug_metrics(pred):
    """Accuracy per (drug, measure) on the pooled held-out predictions."""
    out = []
    for (d, m), g in pred.groupby(["DRUG_ID", "measure"]):
        r = {"DRUG_ID": d, "measure": m, "n_heldout": len(g),
             "true_sd": g.true.std(ddof=1)}
        for meth in ["tissue", "knn", "ridge"]:
            ok = g[f"pred_{meth}"].notna()
            y, p, b = g.true[ok], g[f"pred_{meth}"][ok], g.pred_mean[ok]
            r[f"{meth}_coverage"] = ok.mean()
            if ok.sum() >= 5 and y.std() > 0 and p.std() > 0:
                r[f"{meth}_spearman"] = spearmanr(y, p).statistic
                r[f"{meth}_pearson"] = pearsonr(y, p).statistic
                r[f"{meth}_r2_vs_mean"] = 1 - ((y - p) ** 2).sum() / ((y - b) ** 2).sum()
                r[f"{meth}_rmse"] = np.sqrt(((y - p) ** 2).mean())
        r["mean_rmse"] = np.sqrt(((g.true - g.pred_mean) ** 2).mean())
        r["tissue_fallback_share"] = g.tissue_fallback_to_mean.mean()
        r["ridge_alpha_at_edge_share"] = g.ridge_alpha_at_edge.mean()
        out.append(r)
    return pd.DataFrame(out)


def summarise(met):
    s = {}
    for m, g in met.groupby("measure"):
        s[m] = {"drugs": len(g)}
        for meth in ["tissue", "knn", "ridge"]:
            sp, r2 = g[f"{meth}_spearman"], g[f"{meth}_r2_vs_mean"]
            s[m][meth] = {
                "median_spearman": round(float(sp.median()), 3),
                "iqr_spearman": [round(float(sp.quantile(.25)), 3), round(float(sp.quantile(.75)), 3)],
                "drugs_spearman_gt_0.3": int((sp > .3).sum()),
                "median_r2_vs_mean": round(float(r2.median()), 3),
                "drugs_beating_mean (r2>0)": int((r2 > 0).sum()),
                "median_coverage": round(float(g[f"{meth}_coverage"].median()), 3),
            }
        s[m]["ridge_better_spearman"] = int((g.ridge_spearman > g.knn_spearman).sum())
        s[m]["median_ridge_alpha_at_edge_share"] = round(float(g.ridge_alpha_at_edge_share.median()), 3)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--response", choices=["raw", "residual"], default="raw")
    response = ap.parse_args().response
    sfx = "" if response == "raw" else f"_{response}"
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"code": code_version(), "response": response, "settings": {
        "n_genes": N_GENES, "k": K, "min_positive_neighbours": MIN_POS,
        "folds": N_FOLDS, "inner_folds": INNER_FOLDS, "seed": SEED,
        "ridge_alphas": [float(ALPHAS[0]), float(ALPHAS[-1]), len(ALPHAS)],
        "preprocessing": "refit per split on training lines"}, "designs": {}}

    folds = []
    for panel in ["sanger", "merged"]:
        expr, lines, Y = load_panel(panel, response)
        f = line_folds(lines, panel)
        folds.append(f)
        designs = {f"{panel}_cv": [(k, f.fold.values != k, f.fold.values == k) for k in range(N_FOLDS)]}
        if panel == "merged":
            br = (lines.CANCER_TYPE == BREAST).values
            designs["merged_breast"] = [(0, ~br, br)]
        for name, splits in designs.items():
            pred = run_design(name, expr, Y, lines.CANCER_TYPE.values, splits, response=response)
            pred.to_csv(OUT / f"predictions_{name}{sfx}.csv", index=False, float_format="%.5f")
            met = drug_metrics(pred)
            met.to_csv(OUT / f"metrics_{name}{sfx}.csv", index=False, float_format="%.5f")
            meta["designs"][name] = summarise(met)
            print(json.dumps({name: meta["designs"][name]}, indent=1), flush=True)

    folds = pd.concat(folds, ignore_index=True)
    if LINE_FOLDS.exists() and not pd.read_csv(LINE_FOLDS).equals(folds):
        raise SystemExit(f"{LINE_FOLDS} differs from the folds rebuilt now; refusing to overwrite")
    folds.to_csv(LINE_FOLDS, index=False)
    (OUT / f"step3{sfx}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
