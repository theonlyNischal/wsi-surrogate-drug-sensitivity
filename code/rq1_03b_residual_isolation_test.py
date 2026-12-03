#!/usr/bin/env python
"""
RQ1 Step 3b -- held-out-response isolation test for the residualised cell-line validation
(closes the residual-leak finding of the independent RQ1/RQ2 audit, fixed in cd82a1b).

Run:  python code/rq1_03b_residual_isolation_test.py [--fold 0]

Property tested: in a validation split, nothing computed for training (penalty, k-NN and
ridge predictions, mean and tissue baselines) may depend on the held-out lines' responses.

  1. fixed     rq1_03.run_design(..., response="residual") on the primary design
               (sanger_cv, one outer fold), with the real responses and with the held-out
               lines' responses perturbed (x3 + 5, missing pattern kept). Every column
               except `true` must be bitwise identical; `true` must change.
  2. control   the pre-fix pipeline (full-panel residualise() before splitting, then
               response="raw"), same perturbation. Training-side columns are expected to
               change: this shows the test can detect the leak.
  3. saved     the fixed run with real responses must reproduce the saved
               outputs/rq1/step3/predictions_sanger_cv_residual.csv rows for this fold
               (saved at 5 decimals), and metrics recomputed from the saved predictions
               must match metrics_sanger_cv_residual.csv (per-measure median ridge Spearman
               to 1e-4; per drug to 2e-3, because 5-decimal rounding creates ties).

All drugs are kept, because the residual subtracts each line's mean over every drug it
was screened on. Writes outputs/rq1/step3/isolation_test/fold<k>.json; exits non-zero on
failure.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq1_03_validate_celllines as v  # noqa: E402

TRAIN_COLS = ["pred_mean", "pred_tissue", "pred_knn", "pred_ridge", "ridge_alpha",
              "knn_n_pos", "knn_eff_n", "knn_best_sim", "tissue_fallback_to_mean", "n_train_lines"]


def perturb(Y, test):
    out = {}
    for m, df in Y.items():
        d = df.copy()
        d.iloc[test] = d.iloc[test] * 3 + 5
        out[m] = d
    return out


def n_diff(a, b, cols):
    return {c: int((~np.isclose(a[c].astype(float), b[c].astype(float), rtol=0, atol=0,
                                equal_nan=True)).sum()) for c in cols}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    k = ap.parse_args().fold
    out_dir = v.OUT / "isolation_test"
    out_dir.mkdir(parents=True, exist_ok=True)

    expr, lines, Y = v.load_panel("sanger")
    f = pd.read_csv(v.LINE_FOLDS)
    f = f[f.panel == "sanger"].set_index("SANGER_MODEL_ID").loc[expr.index, "fold"].values
    train, test = f != k, f == k
    split = [(k, train, test)]
    tissue = lines.CANCER_TYPE.values
    Yp = perturb(Y, test)
    res = {"fold": k, "screen": v.SCREEN, "n_train": int(train.sum()), "n_test": int(test.sum()),
           "code": v.code_version()}

    # 1. fixed pipeline
    a = v.run_design("sanger_cv", expr, Y, tissue, split, response="residual")
    b = v.run_design("sanger_cv", expr, Yp, tissue, split, response="residual")
    assert (a[["DRUG_ID", "measure", "SANGER_MODEL_ID"]].values
            == b[["DRUG_ID", "measure", "SANGER_MODEL_ID"]].values).all()
    res["fixed_training_side_diffs"] = n_diff(a, b, TRAIN_COLS)
    res["fixed_true_changed"] = n_diff(a, b, ["true"])["true"]
    res["fixed_pass"] = (sum(res["fixed_training_side_diffs"].values()) == 0
                         and res["fixed_true_changed"] > 0)

    # 2. positive control: pre-fix full-panel residualisation
    la = v.run_design("sanger_cv", expr, {m: v.residualise(d) for m, d in Y.items()}, tissue, split)
    lb = v.run_design("sanger_cv", expr, {m: v.residualise(d) for m, d in Yp.items()}, tissue, split)
    res["control_training_side_diffs"] = n_diff(la, lb, TRAIN_COLS)
    res["control_detects_leak"] = res["control_training_side_diffs"]["pred_ridge"] > 0

    # 3. saved outputs
    sp = pd.read_csv(v.OUT / "predictions_sanger_cv_residual.csv")
    s = sp[sp.fold == k].reset_index(drop=True)
    keys = ["DRUG_ID", "measure", "SANGER_MODEL_ID"]
    a = a.assign(DRUG_ID=a.DRUG_ID.astype(str))
    s = s.assign(DRUG_ID=s.DRUG_ID.astype(str))
    m = a.merge(s, on=keys, suffixes=("", "_saved"), how="outer", indicator=True)
    num = ["true", "pred_mean", "pred_tissue", "pred_knn", "pred_ridge"]
    res["saved_rows_matched"] = bool((m._merge == "both").all()) and len(m) == len(s)
    res["saved_max_abs_diff"] = {c: float(np.nanmax(np.abs(m[c] - m[f"{c}_saved"]))) for c in num}
    res["saved_pass"] = res["saved_rows_matched"] and max(res["saved_max_abs_diff"].values()) <= 5.1e-6
    met = v.drug_metrics(sp)
    ms = pd.read_csv(v.OUT / "metrics_sanger_cv_residual.csv")
    mm = met.assign(DRUG_ID=met.DRUG_ID.astype(str)).merge(
        ms.assign(DRUG_ID=ms.DRUG_ID.astype(str)), on=["DRUG_ID", "measure"], suffixes=("", "_saved"))
    # The saved metrics were computed from full-precision predictions; the saved predictions
    # are rounded to 5 decimals, which creates ties and moves per-drug Spearman by up to ~1e-3.
    # So per-drug values are bounded at 2e-3 and the reported per-measure medians at 1e-4.
    res["metrics_max_abs_diff_per_drug"] = float(np.nanmax(np.abs(mm.ridge_spearman - mm.ridge_spearman_saved)))
    med = mm.groupby("measure")[["ridge_spearman", "ridge_spearman_saved"]].median()
    res["median_ridge_spearman_saved"] = med.ridge_spearman_saved.round(5).to_dict()
    res["median_ridge_spearman_recomputed"] = med.ridge_spearman.round(5).to_dict()
    res["metrics_pass"] = (len(mm) == len(ms) == len(met)
                           and res["metrics_max_abs_diff_per_drug"] <= 2e-3
                           and float((med.ridge_spearman - med.ridge_spearman_saved).abs().max()) <= 1e-4)

    res["pass"] = bool(res["fixed_pass"] and res["control_detects_leak"]
                       and res["saved_pass"] and res["metrics_pass"])
    (out_dir / f"fold{k}.json").write_text(json.dumps(res, indent=2, default=bool) + "\n")
    print(json.dumps(res, indent=2, default=bool))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
