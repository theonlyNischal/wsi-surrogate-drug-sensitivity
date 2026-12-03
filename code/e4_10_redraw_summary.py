#!/usr/bin/env python
"""
E4 Step 10 -- compact summary of the allocation re-draws (plan fixed in PROGRESS.md before results).

Run:  python code/e4_10_redraw_summary.py

Reads outputs/e4/redraw_analysis/{original,redraw_1,redraw_2}/ (e4_07 with --runs seed1234:
image ridge, ridge LN_IC50 labels, min-max RNA, pretraining seed 1234) and the allocation records.
Per allocation: DiD with its patient-bootstrap CI (conditional on the encoders and on that
allocation), ΔMSE on A and on B, the five per-fold DiDs and their range, and ER balance.
No pooled CI across allocations is computed (allocations share the test folds and overlap).

Writes outputs/e4/redraw_analysis/summary.csv and summary_by_fold.csv; prints both.
"""

import json
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parents[1]
RA = PROJ / "outputs/e4/redraw_analysis"
ALLOC = [("original", PROJ / "outputs/e4", "seed 42 + k (E4 Step 2)"),
         ("redraw_1", PROJ / "outputs/e4/redraw_1", "51,000 + k"),
         ("redraw_2", PROJ / "outputs/e4/redraw_2", "52,000 + k")]


def main():
    rows, frows = [], []
    for name, exp, seed in ALLOC:
        D = pd.read_csv(RA / name / "did.csv")
        F = pd.read_csv(RA / name / "did_by_fold.csv")
        sel = lambda X: X[(X.contrast == "main") & (X.constructor == "ridge") & (X.model == "image")]
        d, f = sel(D).iloc[0], sel(F).sort_values("fold")
        overlap = []
        if name != "original":
            for k in range(5):
                mt = json.loads((exp / f"fold{k}/pools_meta.json").read_text())
                overlap.append(mt["overlap_with_original"]["half_A_shared_with_original"])
        rows.append({"allocation": name, "allocation_seed": seed, "did": d.did, "ci_low": d.did_ci_low,
                     "ci_high": d.did_ci_high, "dmse_A": d.dmse_A, "dmse_B": d.dmse_B,
                     "fold_min": f.did.min(), "fold_max": f.did.max(), "n_A": d.n_A, "n_B": d.n_B,
                     "half_A_shared_with_original": sum(overlap) if overlap else d.n_A})
        for _, r in f.iterrows():
            frows.append({"allocation": name, "fold": int(r.fold), "dmse_A": r.dmse_A, "dmse_B": r.dmse_B,
                          "did": r.did})
    S, SF = pd.DataFrame(rows), pd.DataFrame(frows)
    S.to_csv(RA / "summary.csv", index=False, float_format="%.5g")
    SF.to_csv(RA / "summary_by_fold.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 200)
    print(S.round(4).to_string(index=False))
    print(SF.pivot(index="fold", columns="allocation", values="did").round(4))


if __name__ == "__main__":
    main()
