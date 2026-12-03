#!/usr/bin/env python
"""
RQ1 Step 5b -- stability of each constructor under its own settings (proposal §7.1
sensitivity column, §8.2).

Run:  python code/rq1_05b_stability.py

Rebuilds transductive patient targets (sanger panel) under each variant and compares them,
drug by drug, with the primary build (k = 10, top 5,000 genes, all 397 lines, no ESTIMATE
filter):

  k5, k20       k-NN neighbourhood size (ridge unaffected)
  g2000, gall   top 2,000 genes / all 16,943 genes by cell-line variance
  estimate      drop genes whose Spearman |rho| >= 0.3 with the published ESTIMATE stromal
                or immune score (Yoshihara et al.) before selecting the top 5,000.
                Correlations use all patients with a score (transductive, descriptive).
  sub80_r<i>    20 runs, each on a random 80% of the cell lines (seed 42 + i)

Similarity, weighting, ridge penalty search and scaling are those of Steps 2-4; the script
first checks that its primary build reproduces Step 4's transductive targets.

Also writes manifests/drug_eligibility.csv (tracked; rule confirmed by the user 2026-10-13):
eligible = at least 10 Sanger lines with IC50 inside the tested range AND AUC SD >= 0.05.
Every summary is reported for all drugs and for eligible drugs.

Writes to outputs/rq1/step5b/: stability.csv (variant x constructor x measure x target x
drug), estimate_genes.csv, step5b_meta.json
"""

import hashlib, json, os, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from rq1_config import BREAST, GDSC_FILE, MSUFFIX, OUTROOT, SCREEN  # noqa: E402,F401

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rq1_03_validate_celllines import ALPHAS, choose_alpha, ridge_path  # noqa: E402
from rq1_04_targets import standardised_ranks  # noqa: E402

ROOT = Path(os.environ.get("WSI_DRUG_ROOT", "/mnt/d/WSI_DRUG"))
PROJ = Path(__file__).resolve().parents[1]
STEP1, STEP4, OUT = OUTROOT / "step1", OUTROOT / "step4", OUTROOT / "step5b"
TCGA = ROOT / "01_raw/tcga_brca/expression/TCGA.BRCA.sampleMap_HiSeqV2_PANCAN/HiSeqV2_PANCAN"
ESTIMATE = ROOT / "01_raw/tcga_brca/estimate/breast_cancer_RNAseqV2.txt"
MANIFEST, FOLDS = PROJ / "manifests/patient_manifest.csv", PROJ / "manifests/patient_folds.csv"
ELIGIBILITY = PROJ / f"manifests/drug_eligibility{MSUFFIX}.csv"

MEASURES = ["LN_IC50", "AUC"]
N_GENES, K_PRIMARY, KS, MIN_POS = 5000, 10, (5, 10, 20), 3
ESTIMATE_RHO = 0.3
N_SUB, SUB_FRAC, SEED = 20, 0.8, 42
TOP = 0.10


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_version():
    def git(*a):
        return subprocess.run(["git", *a], cwd=PROJ, capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", "code"))}


def eligibility():
    d = pd.read_csv(STEP1 / "sanger/drugs.csv", index_col=0)
    n_meas = ((1 - d.share_extrap_high - d.share_extrap_low) * d.n_lines).round().astype(int)
    e = pd.DataFrame({"DRUG_NAME": d.DRUG_NAME, "n_lines": d.n_lines, "n_lines_ic50_in_range": n_meas,
                      "auc_sd": d.auc_sd.round(5)})
    e["eligible"] = (e.n_lines_ic50_in_range >= 10) & (e.auc_sd >= 0.05)
    e["rule"] = "CONFIRMED 2026-10-13: >= 10 Sanger lines with IC50 in tested range AND AUC SD >= 0.05"
    e.to_csv(ELIGIBILITY)
    return e.eligible


# ── k-NN for any k (same rule as Steps 3-4) ─────────────────────────────────

def knn_k(sim, Y, k):
    order = np.argsort(-sim, axis=1, kind="mergesort")[:, :k]
    w = np.clip(np.take_along_axis(sim, order, axis=1), 0, None)
    wsum = w.sum(axis=1)
    pred = np.einsum("ik,ikm->im", w / np.where(wsum > 0, wsum, np.nan)[:, None], Y[order])
    pred[(w > 0).sum(axis=1) < MIN_POS] = np.nan
    return pred


# ── one build ───────────────────────────────────────────────────────────────

def row_standardise(z):
    return (z - z.mean(axis=1, keepdims=True)) / z.std(axis=1, keepdims=True)


def build(cl, tcga, Yv, drugs, lines_idx, pool, n_genes, ks,
          similarity="spearman", knn_pool=None, ridge_pool=None):
    """Transductive targets for one variant. Returns {(constructor, measure): DataFrame}.

    similarity  "spearman" (primary) or "pearson" (Pearson on the z-scored values)
    knn_pool, ridge_pool  optional boolean masks over lines_idx: lines k-NN may use as
                neighbours / ridge may train on (default: all). Gene selection and
                scaling always use every line in lines_idx.
    """
    x = cl.iloc[lines_idx][pool]
    var = x.var(axis=0, ddof=1).sort_values(ascending=False, kind="mergesort")
    sel = var.index[:n_genes] if n_genes else var.index
    mu, sd = x[sel].mean(), x[sel].std(ddof=0)
    Zl = ((x[sel] - mu) / sd.where(sd > 0, np.inf)).values
    p = tcga[sel]
    mp, sp = p.mean(), p.std(ddof=0)
    Zp = ((p - mp) / sp.where(sp > 0, np.inf)).values

    f = standardised_ranks if similarity == "spearman" else row_standardise
    S = f(Zp) @ f(Zl).T / Zl.shape[1]
    kp = np.ones(len(lines_idx), bool) if knn_pool is None else np.asarray(knn_pool)
    rp = np.ones(len(lines_idx), bool) if ridge_pool is None else np.asarray(ridge_pool)
    G, Kp = Zl @ Zl.T, Zp @ Zl.T
    Y = Yv[lines_idx]
    out = {(c, m): np.full((len(p), len(drugs)), np.nan)
           for c in [f"knn_k{k}" for k in ks] + ["ridge"] for m in MEASURES}
    for j in range(len(drugs)):
        scr = ~np.isnan(Y[:, j, 0])
        idx = np.where(scr & kp)[0]
        y = Y[idx, j, :]
        for k in ks:
            pk = knn_k(S[:, idx], y, k)
            for mi, m in enumerate(MEASURES):
                out[(f"knn_k{k}", m)][:, j] = pk[:, mi]
        idx = np.where(scr & rp)[0]
        y = Y[idx, j, :]
        ai = choose_alpha(G, idx, y)
        pr = ridge_path(G[np.ix_(idx, idx)], Kp[:, idx], y, ALPHAS)
        for mi, m in enumerate(MEASURES):
            out[("ridge", m)][:, j] = pr[:, mi, ai[mi]]
    return {key: pd.DataFrame(v, index=p.index, columns=drugs) for key, v in out.items()}, len(sel)


def residual(t):
    z = (t - t.mean()) / t.std(ddof=1)
    return z.sub(z.mean(axis=1), axis=0)


def compare(ref, var):
    n = int(round(TOP * len(ref)))
    sp = ref.rank().corrwith(var.rank())
    ov = ((ref.rank(method="first") <= n) & (var.rank(method="first") <= n)).sum() / n
    return sp, ov


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    elig = eligibility()

    cl = pd.read_csv(STEP1 / "sanger/expression_log2tpm.csv", index_col=0)
    Yd = {m: pd.read_csv(STEP1 / f"sanger/{m.lower()}.csv", index_col=0).loc[cl.index] for m in MEASURES}
    drugs = Yd["LN_IC50"].columns
    Yv = np.stack([Yd[m].values for m in MEASURES], axis=2)
    pool = list(cl.columns)

    man = pd.read_csv(MANIFEST).set_index("patient_id")
    pids = pd.read_csv(FOLDS).patient_id
    raw = pd.read_csv(TCGA, sep="\t", index_col=0).loc[pool, man.loc[pids, "expr_sample_id"]].T
    raw.index = pids.values

    # ESTIMATE-associated genes (Spearman with stromal / immune score, patients with a score)
    est = pd.read_csv(ESTIMATE, sep="\t").set_index("ID")
    sid = man.loc[pids, "expr_sample_id"].values
    have = np.isin(sid, est.index)
    rk = raw[have].rank()
    rho = {s: rk.corrwith(est.loc[sid[have], s].rank().set_axis(rk.index)) for s in ["Stromal_score", "Immune_score"]}
    eg = pd.DataFrame(rho)
    eg["removed"] = (eg.abs() >= ESTIMATE_RHO).any(axis=1)
    eg.rename_axis("gene").to_csv(OUT / "estimate_genes.csv", float_format="%.4f")
    pool_est = list(eg.index[~eg.removed])

    subsets = [np.sort(np.random.default_rng(SEED + i).choice(len(cl), int(round(SUB_FRAC * len(cl))), replace=False))
               for i in range(N_SUB)]
    variants = [("primary", np.arange(len(cl)), pool, N_GENES, KS),
                ("g2000", np.arange(len(cl)), pool, 2000, (K_PRIMARY,)),
                ("gall", np.arange(len(cl)), pool, 0, (K_PRIMARY,)),
                ("estimate", np.arange(len(cl)), pool_est, N_GENES, (K_PRIMARY,))]
    variants += [(f"sub80_r{i}", s, pool, N_GENES, (K_PRIMARY,)) for i, s in enumerate(subsets)]

    meta = {"code": code_version(),
            "inputs": [{"file": str(p.relative_to(ROOT)), "sha256": sha256(p)} for p in [ESTIMATE]],
            "estimate": {"patients_with_score": int(have.sum()), "rho_threshold": ESTIMATE_RHO,
                         "genes_removed": int(eg.removed.sum()), "genes_kept": len(pool_est)},
            "eligibility": {"eligible": int(elig.sum()), "of": len(elig), "status": "confirmed"},
            "variants": {}}

    ref, rows = None, []
    for name, lines_idx, gpool, ng, ks in variants:
        t0 = time.time()
        T, n_sel = build(cl, raw, Yv, drugs, lines_idx, gpool, ng, ks)
        if name == "primary":
            ref = {("knn", m): T[("knn_k10", m)] for m in MEASURES} | {("ridge", m): T[("ridge", m)] for m in MEASURES}
            check = {}
            for (c, m), t in ref.items():
                s4 = pd.read_csv(STEP4 / f"sanger_g5000/targets/{c}_{m.lower()}_transductive.csv", index_col=0)
                sp = t.rank().corrwith(s4.loc[t.index].rank())
                check[f"{c}_{m}"] = {"min_spearman_vs_step4": round(float(sp.min()), 5),
                                     "max_abs_diff": round(float((t - s4.loc[t.index]).abs().max().max()), 5)}
            meta["primary_reproduces_step4"] = check
            print("primary vs step 4:", json.dumps(check), flush=True)
            comps = [(f"k{k}", f"knn_k{k}", "knn") for k in KS if k != K_PRIMARY]
        else:
            comps = [(name, f"knn_k{K_PRIMARY}", "knn"), (name, "ridge", "ridge")]
        for vname, key, c in comps:
            for m in MEASURES:
                for kind, f in [("raw", lambda t: t), ("residual", residual)]:
                    sp, ov = compare(f(ref[(c, m)]), f(T[(key, m)]))
                    rows.append(pd.DataFrame({"variant": vname, "constructor": c, "measure": m, "target": kind,
                                              "DRUG_ID": drugs.astype(int), "spearman_vs_primary": sp.values,
                                              "top10_overlap_vs_primary": ov.values}))
        meta["variants"][name] = {"n_lines": len(lines_idx), "n_genes": n_sel, "seconds": round(time.time() - t0)}
        print(f"{name}: {len(lines_idx)} lines, {n_sel} genes, {time.time() - t0:.0f}s", flush=True)

    st = pd.concat(rows, ignore_index=True)
    st["eligible"] = st.DRUG_ID.map(elig)
    st.to_csv(OUT / "stability.csv", index=False, float_format="%.5f")

    st["family"] = st.variant.str.replace(r"_r\d+$", "", regex=True)
    summ = {}
    for (fam, c, m, kind), g in st.groupby(["family", "constructor", "measure", "target"]):
        per_drug = g.groupby("DRUG_ID")[["spearman_vs_primary", "top10_overlap_vs_primary"]].median()
        e = per_drug.index.map(elig).to_numpy(dtype=bool)
        summ[f"{fam} | {c} | {m} | {kind}"] = {
            "median_spearman_all": round(float(per_drug.spearman_vs_primary.median()), 3),
            "median_spearman_eligible": round(float(per_drug.spearman_vs_primary[e].median()), 3),
            "median_top10_overlap_all": round(float(per_drug.top10_overlap_vs_primary.median()), 3),
            "drugs_spearman_below_0.8_all": int((per_drug.spearman_vs_primary < .8).sum())}
    meta["summary"] = summ
    (OUT / "step5b_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ["primary_reproduces_step4", "estimate", "eligibility"]}, indent=1))
    for k, v in summ.items():
        if k.endswith("raw"):
            print(k, v)


if __name__ == "__main__":
    main()
