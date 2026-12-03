#!/usr/bin/env python
"""
RQ1 Step 5d -- remaining proposal §7.1 sensitivity settings: Pearson similarity and
breast-only neighbours.

Run:  python code/rq1_05d_sensitivity.py              # compute + summarise
      python code/rq1_05d_sensitivity.py --summarise  # summarise saved CSVs only

Part A, validation on cell lines (truth known; same machinery as Step 3, gene selection and
scaling refitted on training lines per split):
  A1 sanger panel, 5 line folds: k-NN with Spearman (primary) vs Pearson similarity
  A2 merged panel, the 51 breast lines in 5 folds: each held-out breast line predicted from
     (pool "all")    every training line (non-breast + other-fold breast)
     (pool "breast") training breast lines only
     for k-NN and ridge. Asks whether breast-only sources predict breast lines better.

Part B, patient targets (transductive, compared per drug with the matching primary build):
  B1 sanger: k-NN with Pearson vs Spearman similarity
  B2 merged: k-NN with breast-only neighbours, and ridge trained on breast lines only, vs the
     merged primary (all lines). Gene selection and scaling use all merged lines.
     Not run on the sanger panel: with 11 breast lines (fewer per drug), k = 10 would take
     nearly all of them for every patient.

Writes to outputs/rq1/step5d/: validation.csv, targets_comparison.csv, step5d_meta.json
"""

import json, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from rq1_config import BREAST, GDSC_FILE, MSUFFIX, OUTROOT, SCREEN  # noqa: E402,F401

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq1_03_validate_celllines as s3  # noqa: E402
import rq1_05b_stability as s5  # noqa: E402

PROJ = Path(__file__).resolve().parents[1]
STEP1, OUT = OUTROOT / "step1", OUTROOT / "step5d"
MEASURES, SEED, K = ["LN_IC50", "AUC"], 42, 10
ELIG = PROJ / f"manifests/drug_eligibility{MSUFFIX}.csv"


def code_version():
    def git(*a):
        return subprocess.run(["git", *a], cwd=PROJ, capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", "code"))}


def pearson_matrix(z):
    r = s5.row_standardise(z)
    return r @ r.T / z.shape[1]


def per_drug_spearman(df):
    out = []
    for (d, m, meth), g in df.groupby(["DRUG_ID", "measure", "method"]):
        ok = g.pred.notna()
        sp = spearmanr(g.true[ok], g.pred[ok]).statistic if ok.sum() >= 5 and g.pred[ok].std() > 0 else np.nan
        out.append({"DRUG_ID": int(d), "measure": m, "method": meth, "n": int(ok.sum()), "spearman": sp})
    return pd.DataFrame(out)


# ── part A: validation ──────────────────────────────────────────────────────

def validate_pearson():
    expr, lines, Y = s3.load_panel("sanger")
    Yv = np.stack([Y[m].values for m in MEASURES], axis=2)
    f = s3.line_folds(lines, "sanger").fold.values
    rows = []
    for k in range(5):
        tr_all, te_all = f != k, f == k
        z = s3.preprocess(expr, tr_all)
        sims = {"knn_spearman": s3.spearman_matrix(z), "knn_pearson": pearson_matrix(z)}
        for j, d in enumerate(Y["LN_IC50"].columns):
            scr = ~np.isnan(Yv[:, j, 0])
            tr, te = np.where(tr_all & scr)[0], np.where(te_all & scr)[0]
            for name, S in sims.items():
                p = s3.knn(S[np.ix_(te, tr)], Yv[tr, j, :])[0]
                for mi, m in enumerate(MEASURES):
                    rows.append(pd.DataFrame({"DRUG_ID": d, "measure": m, "method": name,
                                              "true": Yv[te, j, mi], "pred": p[:, mi]}))
    return per_drug_spearman(pd.concat(rows)).assign(design="sanger_cv")


def validate_breast_pool():
    expr, lines, Y = s3.load_panel("merged")
    Yv = np.stack([Y[m].values for m in MEASURES], axis=2)
    br = (lines.CANCER_TYPE == BREAST).values
    bidx = np.where(br)[0]
    fold = np.full(len(lines), -1)
    for k, (_, te) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(bidx)):
        fold[bidx[te]] = k
    rows = []
    for k in range(5):
        te_all = fold == k
        tr_all = ~te_all
        z = s3.preprocess(expr, tr_all)
        S, G = s3.spearman_matrix(z), z @ z.T
        for j, d in enumerate(Y["LN_IC50"].columns):
            scr = ~np.isnan(Yv[:, j, 0])
            te = np.where(te_all & scr)[0]
            if len(te) == 0:
                continue
            for pool, mask in [("all", tr_all), ("breast", tr_all & br)]:
                tr = np.where(mask & scr)[0]
                if len(tr) < 5:
                    continue
                y = Yv[tr, j, :]
                pk = s3.knn(S[np.ix_(te, tr)], y)[0]
                ai = s3.choose_alpha(G, tr, y) if len(tr) >= 10 else np.array([len(s3.ALPHAS) // 2] * 2)
                pr = s3.ridge_path(G[np.ix_(tr, tr)], G[np.ix_(te, tr)], y, s3.ALPHAS)
                for mi, m in enumerate(MEASURES):
                    for meth, p in [("knn", pk[:, mi]), ("ridge", pr[:, mi, ai[mi]])]:
                        rows.append(pd.DataFrame({"DRUG_ID": d, "measure": m, "method": f"{meth}_{pool}",
                                                  "true": Yv[te, j, mi], "pred": p}))
    return per_drug_spearman(pd.concat(rows)).assign(design="merged_breast_5fold")


# ── part B: patient targets ─────────────────────────────────────────────────

def panel_inputs(panel):
    cl = pd.read_csv(STEP1 / f"{panel}/expression_log2tpm.csv", index_col=0)
    Yd = {m: pd.read_csv(STEP1 / f"{panel}/{m.lower()}.csv", index_col=0).loc[cl.index] for m in MEASURES}
    lines = pd.read_csv(STEP1 / f"{panel}/lines.csv", index_col=0).loc[cl.index]
    return cl, np.stack([Yd[m].values for m in MEASURES], axis=2), Yd["LN_IC50"].columns, lines


def compare_targets(tcga):
    rows, cover = [], {}
    cl, Yv, drugs, _ = panel_inputs("sanger")
    allx = np.arange(len(cl))
    sp, _ = s5.build(cl, tcga, Yv, drugs, allx, list(cl.columns), 5000, (K,))
    pe, _ = s5.build(cl, tcga, Yv, drugs, allx, list(cl.columns), 5000, (K,), similarity="pearson")
    for m in MEASURES:
        a, b = sp[(f"knn_k{K}", m)], pe[(f"knn_k{K}", m)]
        r, ov = s5.compare(a, b)
        rows.append(pd.DataFrame({"comparison": "sanger: k-NN pearson vs spearman", "constructor": "knn",
                                  "measure": m, "DRUG_ID": drugs.astype(int), "spearman": r.values, "top10_overlap": ov.values}))

    cl, Yv, drugs, lines = panel_inputs("merged")
    allx = np.arange(len(cl))
    br = (lines.CANCER_TYPE == BREAST).values
    prim, _ = s5.build(cl, tcga, Yv, drugs, allx, list(cl.columns), 5000, (K,))
    bo, _ = s5.build(cl, tcga, Yv, drugs, allx, list(cl.columns), 5000, (K,), knn_pool=br, ridge_pool=br)
    for m in MEASURES:
        for c, key in [("knn", f"knn_k{K}"), ("ridge", "ridge")]:
            a, b = prim[(key, m)], bo[(key, m)]
            r, ov = s5.compare(a, b)
            rows.append(pd.DataFrame({"comparison": "merged: breast-only vs all lines", "constructor": c,
                                      "measure": m, "DRUG_ID": drugs.astype(int), "spearman": r.values,
                                      "top10_overlap": ov.values}))
            cover[f"breast-only {c} {m}"] = round(float(b.notna().mean().mean()), 4)
    n_br = (~np.isnan(Yv[br][:, :, 0])).sum(axis=0)
    cover["breast lines per drug (min/median/max)"] = [int(n_br.min()), int(np.median(n_br)), int(n_br.max())]
    return pd.concat(rows, ignore_index=True), cover


def summarise(cover=None):
    elig = pd.read_csv(ELIG, index_col=0).eligible
    val = pd.read_csv(OUT / "validation.csv")
    comp = pd.read_csv(OUT / "targets_comparison.csv")
    for df in (val, comp):
        df["DRUG_ID"] = df.DRUG_ID.astype(int)
        df["eligible"] = df.DRUG_ID.map(elig).astype(bool)
    val.to_csv(OUT / "validation.csv", index=False, float_format="%.5f")
    comp.to_csv(OUT / "targets_comparison.csv", index=False, float_format="%.5f")
    vs = pd.concat({"median": val.groupby(["design", "measure", "method"]).spearman.median(),
                    "eligible_median": val[val.eligible].groupby(["design", "measure", "method"]).spearman.median(),
                    "drugs": val.groupby(["design", "measure", "method"]).spearman.count()}, axis=1).round(3)
    cs = comp.groupby(["comparison", "constructor", "measure"]).agg(
        median_spearman=("spearman", "median"), median_top10_overlap=("top10_overlap", "median")).round(3)
    mp = OUT / "step5d_meta.json"
    meta = json.loads(mp.read_text()) if mp.exists() else {}
    meta.update({"summary_code": code_version(),
                 "validation_median_spearman": {" | ".join(k): v for k, v in vs.to_dict(orient="index").items()},
                 "targets_vs_primary": {" | ".join(k): v for k, v in cs.to_dict(orient="index").items()}})
    if cover is not None:
        meta["coverage"] = cover
    mp.write_text(json.dumps(meta, indent=2) + "\n")
    print(vs.to_string()); print(cs.to_string()); print(json.dumps(meta.get("coverage")))


def main():
    if "--summarise" in sys.argv:
        summarise()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    val = pd.concat([validate_pearson(), validate_breast_pool()], ignore_index=True)
    val.to_csv(OUT / "validation.csv", index=False, float_format="%.5f")
    print(f"validation done: {time.time() - t0:.0f}s", flush=True)

    man = pd.read_csv(s5.MANIFEST).set_index("patient_id")
    pids = pd.read_csv(s5.FOLDS).patient_id
    used = open(STEP1 / "genes_used.txt").read().split()
    tcga = pd.read_csv(s5.TCGA, sep="\t", index_col=0).loc[used, man.loc[pids, "expr_sample_id"]].T
    tcga.index = pids.values
    comp, cover = compare_targets(tcga)
    comp.to_csv(OUT / "targets_comparison.csv", index=False, float_format="%.5f")
    print(f"targets done: {time.time() - t0:.0f}s", flush=True)
    (OUT / "step5d_meta.json").write_text(json.dumps({"code": code_version()}, indent=2) + "\n")
    summarise(cover)


if __name__ == "__main__":
    main()
