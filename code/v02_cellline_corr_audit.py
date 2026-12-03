#!/usr/bin/env python
"""
Verification V2 (technical review, 26 Nov 2026): the measured cell-line compound x compound
correlation matrices behind the RQ1 participation ratios (rq1_05a.part_dimension).

Run:  python -I code/v02_cellline_corr_audit.py

Reported method: pandas pairwise Pearson over lines screened for both compounds (min_periods=30),
undefined pairs set to 0, eigenvalues clipped at 0, PR = (sum l)^2 / sum l^2.

For each panel (sanger, merged) x measure (LN_IC50, AUC) x target (raw, residual):
  missingness   share of missing line x compound cells; pairs below 30 shared lines; shared-line
                count quantiles
  spectrum      minimum eigenvalue, number of negative eigenvalues, their total magnitude
                relative to the trace (= number of compounds), PR with and without clipping
  alternatives  (b) pairwise Spearman, same rule
                (c) dense complete-case block: compounds and lines removed greedily (largest
                    missing share first) until no cell is missing; Pearson PR on that block, and
                    the patient-target PR on the SAME compounds (like-for-like)
                (d) nearest correlation matrix to (a) (Higham 2002, alternating projections),
                    diagnostic only
Pre-specified reading (PROGRESS.md, 4f5f0b9): the cell-line vs patient comparison stands if the
cell-line PR stays above 4.5 (1.5 x the largest patient LN_IC50 PR, 3.0) under (b)-(d).

Writes outputs/verify/v02_cellline_corr/: audit.csv, meta.json
"""
import json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rq1_05a_audit import CONSTRUCTORS, MEASURES, PANELS, STEP, participation_ratio, residual, targets  # noqa: E402
from rq1_05c_covariates import code_version  # noqa: E402

PROJ = Path(__file__).resolve().parents[1]
OUT = PROJ / "outputs/verify/v02_cellline_corr"
MINP = 30


def spectrum(C):
    lam = np.linalg.eigvalsh(C)
    neg = lam[lam < 0]
    pr_noclip = float(lam.sum() ** 2 / (lam ** 2).sum())
    return {"min_eig": float(lam.min()), "n_neg_eig": int(len(neg)),
            "neg_mass_over_trace": float(-neg.sum() / lam.sum()), "pr_unclipped": pr_noclip}


def nearest_corr(A, tol=1e-9, it=2000):
    """Higham (2002) alternating projections with Dykstra's correction; unit diagonal, PSD."""
    Y, dS = A.copy(), np.zeros_like(A)
    for _ in range(it):
        R = Y - dS
        w, V = np.linalg.eigh(R)
        X = (V * np.clip(w, 0, None)) @ V.T
        dS = X - R
        Yn = X.copy(); np.fill_diagonal(Yn, 1)
        if np.linalg.norm(Yn - Y) / np.linalg.norm(Y) < tol:
            Y = Yn; break
        Y = Yn
    return Y


def dense_block(y):
    """Drop the compound or line with the largest missing share until no cell is missing."""
    y = y.copy()
    while y.isna().any().any():
        cm, rm = y.isna().mean(0), y.isna().mean(1)
        if cm.max() >= rm.max():
            y = y.drop(columns=cm.idxmax())
        else:
            y = y.drop(index=rm.idxmax())
    return y


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for panel in PANELS:
        for m in MEASURES:
            y = pd.read_csv(STEP[1] / f"{panel}/{m.lower()}.csv", index_col=0)
            T = {c: targets(panel, c, m) for c in CONSTRUCTORS}
            for kind, yy in {"raw": y, "residual": residual(y)}.items():
                obs = yy.notna().astype(float)
                shared = (obs.T @ obs).to_numpy()[np.triu_indices(yy.shape[1], 1)]
                base = {"panel": panel, "measure": m, "target": kind, "n_lines": yy.shape[0],
                        "n_compounds": yy.shape[1], "missing_share": float(yy.isna().to_numpy().mean()),
                        "pairs_below_30_shared": int((shared < MINP).sum()), "n_pairs": len(shared),
                        "shared_lines_min": int(shared.min()), "shared_lines_median": float(np.median(shared))}
                Ca = yy.corr(min_periods=MINP).fillna(0).to_numpy()
                Cb = yy.corr(method="spearman", min_periods=MINP).fillna(0).to_numpy()
                Cd = nearest_corr(Ca)
                for name, C in [("a_pairwise_pearson (reported)", Ca), ("b_pairwise_spearman", Cb),
                                ("d_nearest_correlation", Cd)]:
                    pr, top = participation_ratio(C)
                    rows.append(base | {"method": name, "participation_ratio": pr, "pc1_share": top} | spectrum(C))
                blk = dense_block(yy)
                Cc = np.corrcoef(blk.to_numpy(), rowvar=False)
                pr, top = participation_ratio(Cc)
                r = base | {"method": "c_dense_complete_block", "participation_ratio": pr, "pc1_share": top,
                            "block_lines": blk.shape[0], "block_compounds": blk.shape[1]} | spectrum(Cc)
                for c in CONSTRUCTORS:          # patient targets on the same compounds
                    tt = T[c][[d for d in T[c].columns if d in set(blk.columns.astype(str)) | set(blk.columns)]]
                    tt = residual(tt) if kind == "residual" else tt
                    r[f"patient_{c}_pr_same_compounds"] = participation_ratio(
                        np.corrcoef(tt.dropna().to_numpy(), rowvar=False))[0]
                    r[f"patient_{c}_n_compounds"] = tt.shape[1]
                rows.append(r)
                print(f"{panel} {m} {kind} done ({time.time() - t0:.0f}s)", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "audit.csv", index=False, float_format="%.6g")
    (OUT / "meta.json").write_text(json.dumps({"code": code_version(), "min_periods": MINP,
                                               "runtime_s": round(time.time() - t0)}, indent=2) + "\n")
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
