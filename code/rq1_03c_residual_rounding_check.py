#!/usr/bin/env python
"""
RQ1 Step 3c -- does 5-decimal rounding of the saved predictions explain the per-drug
metric differences seen in the isolation test (rq1_03b)?

Run:  python code/rq1_03c_residual_rounding_check.py

rq1_03b found that per-drug Spearman recomputed from the saved
outputs/rq1/step3/predictions_sanger_cv_residual.csv differs from the saved
metrics_sanger_cv_residual.csv by up to ~1e-3, while the medians agree. The explanation
offered was rounding: the metrics were computed from full-precision predictions, the
predictions file is written with float_format "%.5f", and rounding creates ties.

This check regenerates the full-precision predictions for all 5 Sanger CV folds with the
fixed code (rq1_03.run_design, response="residual"; no model differs from rq1_03), then:
  A  metrics from full-precision predictions        vs saved metrics file
     (expected: equal up to the metrics file's own 5-decimal rounding)
  B  the same predictions rounded exactly as rq1_03 writes them (to_csv "%.5f", read back)
     vs the saved predictions file                  (expected: identical)
  C  metrics from the rounded predictions            vs metrics from the saved predictions
     (expected: identical)
  D  per-drug difference full-precision minus rounded vs the difference observed in rq1_03b
     (saved metrics minus metrics from saved predictions)  (expected: identical up to 1e-5)

Writes outputs/rq1/step3/isolation_test/rounding_check.json (rq1_03b results untouched).
"""
import io, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq1_03_validate_celllines as v  # noqa: E402

KEYS = ["DRUG_ID", "measure"]
COLS = ["ridge_spearman", "knn_spearman", "tissue_spearman"]


def str_ids(df):
    return df.assign(DRUG_ID=df.DRUG_ID.astype(str))


def maxdiff(a, b, cols, keys):
    m = str_ids(a).merge(str_ids(b), on=keys, suffixes=("_a", "_b"), validate="one_to_one")
    assert len(m) == len(a) == len(b)
    return {c: float(np.nanmax(np.abs(m[f"{c}_a"] - m[f"{c}_b"]))) for c in cols}, m


def main():
    out = v.OUT / "isolation_test"
    out.mkdir(parents=True, exist_ok=True)
    expr, lines, Y = v.load_panel("sanger")
    f = pd.read_csv(v.LINE_FOLDS)
    f = f[f.panel == "sanger"].set_index("SANGER_MODEL_ID").loc[expr.index, "fold"].values
    splits = [(k, f != k, f == k) for k in range(v.N_FOLDS)]
    full = v.run_design("sanger_cv", expr, Y, lines.CANCER_TYPE.values, splits, response="residual")

    buf = io.StringIO()
    full.to_csv(buf, index=False, float_format="%.5f")          # exactly as rq1_03 writes it
    buf.seek(0)
    rounded = pd.read_csv(buf)
    saved_pred = pd.read_csv(v.OUT / "predictions_sanger_cv_residual.csv")
    saved_met = pd.read_csv(v.OUT / "metrics_sanger_cv_residual.csv")

    res = {"screen": v.SCREEN, "code": v.code_version(), "n_rows": len(full)}
    # B: rounded regeneration == saved predictions file
    pk = ["fold", "DRUG_ID", "measure", "SANGER_MODEL_ID"]
    num = ["true", "pred_mean", "pred_tissue", "pred_knn", "pred_ridge"]
    rb = str_ids(rounded).sort_values(pk).reset_index(drop=True)
    sb = str_ids(saved_pred).sort_values(pk).reset_index(drop=True)
    res["B_rows_equal"] = bool(len(rb) == len(sb) and (rb[pk].values == sb[pk].values).all())
    res["B_pred_max_abs_diff"] = {c: float(np.nanmax(np.abs(rb[c] - sb[c]))) for c in num}

    m_full, m_round, m_saved = v.drug_metrics(full), v.drug_metrics(rounded), v.drug_metrics(saved_pred)
    res["A_full_vs_saved_metrics"], _ = maxdiff(m_full, saved_met, COLS, KEYS)
    res["C_rounded_vs_savedpred_metrics"], _ = maxdiff(m_round, m_saved, COLS, KEYS)
    # D: is the rounding effect the same as the discrepancy observed in rq1_03b?
    _, fr = maxdiff(m_full, m_round, COLS, KEYS)
    _, ss = maxdiff(saved_met, m_saved, COLS, KEYS)
    d = fr[KEYS].copy()
    d["rounding_effect"] = fr.ridge_spearman_a - fr.ridge_spearman_b
    d = d.merge(ss[KEYS].assign(observed=ss.ridge_spearman_a - ss.ridge_spearman_b), on=KEYS)
    res["D_ridge_max_rounding_effect"] = float(d.rounding_effect.abs().max())
    res["D_ridge_max_observed"] = float(d.observed.abs().max())
    res["D_max_abs_mismatch"] = float((d.rounding_effect - d.observed).abs().max())
    res["D_n_drugs_measures"] = len(d)
    res["median_ridge_spearman_full"] = m_full.groupby("measure").ridge_spearman.median().round(5).to_dict()
    res["median_ridge_spearman_rounded"] = m_round.groupby("measure").ridge_spearman.median().round(5).to_dict()

    res["pass"] = bool(res["B_rows_equal"]
                       and max(res["B_pred_max_abs_diff"].values()) == 0
                       and max(res["A_full_vs_saved_metrics"].values()) <= 5.1e-6
                       and max(res["C_rounded_vs_savedpred_metrics"].values()) == 0
                       and res["D_max_abs_mismatch"] <= 1e-5)
    (out / "rounding_check.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
