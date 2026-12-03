#!/usr/bin/env python
"""
RQ1 Step 5e -- targets after Celligner alignment (proposal §7.1 "tumour-cell line alignment
in the style of Celligner"; §7.2).

Run (project env), after code/celligner/run_celligner.py has produced the aligned data:
      python code/rq1_05e_celligner.py [sanger|merged] [brca|pancan]

Uses the aligned matrices from outputs/rq1/celligner/<panel>/. Alignment replaces the
primary per-dataset z-scoring: genes = top 5,000 by variance across the aligned cell lines;
both datasets are standardised with the CELL LINES' mean and SD, so the alignment between
them is kept. k-NN (Spearman, k = 10, >= 3 positive neighbours) and ridge (per drug, penalty
by 5-fold CV over lines) are exactly as in Step 4. Transductive (Celligner used all tumours).

Compared per drug with the primary transductive targets (Step 4), and support (best-match
similarity, share of each profile outside the cell lines' first 50 PCs) before vs after.

Writes to outputs/rq1/step5e/<panel>/: comparison.csv, patient_support.csv, step5e_meta.json
"""

import json, subprocess, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rq1_03_validate_celllines import ALPHAS, choose_alpha, ridge_path  # noqa: E402
from rq1_04_targets import standardised_ranks  # noqa: E402
from rq1_05b_stability import compare, knn_k, residual  # noqa: E402

PROJ = Path(__file__).resolve().parents[1]
MEASURES, K, N_GENES, N_PCS = ["LN_IC50", "AUC"], 10, 5000, 50


def code_version():
    def git(*a):
        return subprocess.run(["git", *a], cwd=PROJ, capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", "code"))}


def offspace(pca, z):
    rec = pca.inverse_transform(pca.transform(z))
    return ((z - rec) ** 2).sum(axis=1) / ((z - pca.mean_) ** 2).sum(axis=1)


def main():
    panel = sys.argv[1] if len(sys.argv) > 1 else "sanger"
    reference = sys.argv[2] if len(sys.argv) > 2 else "brca"
    tag = panel if reference == "brca" else f"{panel}_{reference}"
    src, out = PROJ / f"outputs/rq1/celligner/{tag}", PROJ / f"outputs/rq1/step5e/{tag}"
    out.mkdir(parents=True, exist_ok=True)

    cl = pd.read_csv(src / "celllines_aligned.csv", index_col=0)
    pt = pd.read_csv(src / "patients_aligned.csv", index_col=0)
    folds = pd.read_csv(PROJ / "manifests/patient_folds.csv").patient_id
    pt = pt.loc[folds.values]
    Yd = {m: pd.read_csv(PROJ / f"outputs/rq1/step1/{panel}/{m.lower()}.csv", index_col=0).loc[cl.index]
          for m in MEASURES}
    drugs = Yd["LN_IC50"].columns
    Yv = np.stack([Yd[m].values for m in MEASURES], axis=2)

    sel = cl.var(ddof=1).sort_values(ascending=False, kind="mergesort").index[:N_GENES]
    mu, sd = cl[sel].mean(), cl[sel].std(ddof=0)
    Zl = ((cl[sel] - mu) / sd.where(sd > 0, np.inf)).values
    Zp = ((pt[sel] - mu) / sd.where(sd > 0, np.inf)).values      # cell-line scale for both

    S = standardised_ranks(Zp) @ standardised_ranks(Zl).T / Zl.shape[1]
    G, Kp = Zl @ Zl.T, Zp @ Zl.T
    T = {(c, m): np.full((len(pt), len(drugs)), np.nan) for c in ["knn", "ridge"] for m in MEASURES}
    for j in range(len(drugs)):
        idx = np.where(~np.isnan(Yv[:, j, 0]))[0]
        y = Yv[idx, j, :]
        pk = knn_k(S[:, idx], y, K)
        ai = choose_alpha(G, idx, y)
        pr = ridge_path(G[np.ix_(idx, idx)], Kp[:, idx], y, ALPHAS)
        for mi, m in enumerate(MEASURES):
            T[("knn", m)][:, j] = pk[:, mi]
            T[("ridge", m)][:, j] = pr[:, mi, ai[mi]]
    T = {k: pd.DataFrame(v, index=pt.index, columns=drugs) for k, v in T.items()}
    tdir = out / "targets"
    tdir.mkdir(exist_ok=True)
    for (c, m), t in T.items():
        t.rename_axis("patient_id").to_csv(tdir / f"{c}_{m.lower()}_celligner.csv", float_format="%.5f")

    rows = []
    for (c, m), t in T.items():
        prim = pd.read_csv(PROJ / f"outputs/rq1/step4/{panel}_g5000/targets/{c}_{m.lower()}_transductive.csv",
                           index_col=0).loc[t.index]
        for kind, f in [("raw", lambda x: x), ("residual", residual)]:
            r, ov = compare(f(prim), f(t))
            rows.append(pd.DataFrame({"constructor": c, "measure": m, "target": kind, "DRUG_ID": drugs.astype(int),
                                      "spearman_vs_primary": r.values, "top10_overlap_vs_primary": ov.values}))
    comp = pd.concat(rows, ignore_index=True)
    comp["eligible"] = comp.DRUG_ID.map(pd.read_csv(PROJ / "manifests/drug_eligibility.csv", index_col=0).eligible)
    comp.to_csv(out / "comparison.csv", index=False, float_format="%.5f")

    before = pd.read_csv(PROJ / f"outputs/rq1/step4/{panel}_g5000/support/patient_support_transductive.csv",
                         index_col=0).loc[pt.index]
    pca = PCA(n_components=N_PCS, random_state=42).fit(Zl)
    ps = pd.DataFrame({"best_match_sim_primary": before.best_match_sim, "best_match_sim_celligner": S.max(axis=1),
                       "offspace_fraction_celligner": offspace(pca, Zp)}, index=pt.index)
    ps.to_csv(out / "patient_support.csv", float_format="%.5f")

    summ = comp.groupby(["constructor", "measure", "target"]).agg(
        median_spearman=("spearman_vs_primary", "median"),
        median_top10_overlap=("top10_overlap_vs_primary", "median")).round(3)
    q = lambda s: [round(float(v), 3) for v in s.quantile([.05, .5, .95])]
    meta = {"code": code_version(), "panel": panel, "reference": reference, "celligner_meta": json.loads((src / "celligner_meta.json").read_text()),
            "n_genes": N_GENES, "scaling": "cell-line mean/SD applied to both datasets",
            "targets_vs_primary": {" | ".join(k): v for k, v in summ.to_dict(orient="index").items()},
            "best_match_sim_p5_p50_p95": {"primary": q(ps.best_match_sim_primary), "celligner": q(ps.best_match_sim_celligner)},
            "offspace_fraction_celligner_p5_p50_p95": q(ps.offspace_fraction_celligner),
            "target_sd_over_line_sd_median": {f"{c} {m}": round(float(np.median(T[(c, m)].std().values / np.nanstd(Yd[m].values, axis=0, ddof=1))), 3)
                                             for c in ["knn", "ridge"] for m in MEASURES}}
    (out / "step5e_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ["targets_vs_primary", "best_match_sim_p5_p50_p95",
                                           "offspace_fraction_celligner_p5_p50_p95", "target_sd_over_line_sd_median"]}, indent=1))


if __name__ == "__main__":
    main()
