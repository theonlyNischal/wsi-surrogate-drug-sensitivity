#!/usr/bin/env python
"""
E4 Step 7 -- pooled analysis of the full E4 run (plan fixed in PROGRESS.md, 2026-11-23).

Run:  python code/e4_07_pooled_analysis.py        (works on whatever runs are finished)
      python code/e4_07_pooled_analysis.py --exp-dir outputs/e4/redraw_1 --runs seed1234 \
             --out outputs/e4/redraw_analysis/redraw_1      (allocation re-draws, E4 Step 8)

--exp-dir: experiment directory whose fold<k>/pools.csv and run folders are used (default
outputs/e4, the original). Every run used must have been trained on that directory's pools:
checked against run_meta.json (exp_dir and pools_sha256) where recorded; for a non-default
directory the record is required. --runs seed1234: only min-max disjoint/exposed seed 1234,
main contrast only.

Per outer fold k and per pretraining run (arm x seed x RNA scaling): slide embeddings ->
downstream exactly as E4 Step 4 (train on the other folds, fold-k inductive targets,
training-only standardisation; image ridge with LOO-CV penalty, and combined
[covariates x 1000, image]); 178 eligible drugs. Targets: ridge LN_IC50 (primary), k-NN LN_IC50.

Per test patient: loss = squared error averaged over drugs; then averaged over seeds.
Halves: A = substituted test patients (in the exposed pool), B = the other test half.

  primary   DiD = [MSE_disjoint(A) - MSE_exposed(A)] - [MSE_disjoint(B) - MSE_exposed(B)],
            min-max, image ridge, ridge LN_IC50; patients pooled over the 5 folds; 95% CI from
            1,000 bootstrap draws of patients within fold x half
  per seed  the same DiD per seed (seed spread), and per fold
  control   exposed vs exposed_shuffled and exposed_shuffled vs disjoint (same DiD form)
  z-score   disjoint vs exposed, seed 1234
  factor    split of each patient's error into general (top-1 / top-3 drug loadings of the
            fold's training targets) and remainder, as E3 Step 4b; DiD per part
  Spearman  pooled per-drug Spearman per arm and half (per seed, then averaged)

--train common (verification X1, technical review 26 Nov 2026): fit every downstream model
(standardisation, covariate coding, ridge, factor basis) on the training patients that are in the
pool in all three arms (pools.in_common) instead of all training patients. Test patients and the
estimator are unchanged. --folds: restrict to a subset of outer folds (e.g. 1,2,3,4).

Writes to --out (default outputs/e4/full/): did.csv, did_by_seed.csv, did_by_fold.csv, spearman.csv,
patient_loss.csv, analysis_meta.json
"""

import argparse, hashlib, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rq1_05c_covariates import GROUPS, design_matrix                                        # noqa: E402
from e3_02_benchmark_image_check import code_version, col_spearman, combined, ridge, standardise  # noqa: E402

PROJ = Path(__file__).resolve().parents[1]
E4 = PROJ / "outputs/e4"
STEP4 = PROJ / "outputs/rq1/step4/sanger_g5000/targets"
COVARIATES = PROJ / "manifests/patient_covariates.csv"
ELIG = PROJ / "manifests/drug_eligibility.csv"
OUT = E4 / "full"
FOLDS = range(5)
RUNS_DEF = [("minmax", "disjoint", s) for s in (1234, 1235, 1236)] + \
           [("minmax", "exposed", s) for s in (1234, 1235, 1236)] + \
           [("minmax", "exposed_shuffled", s) for s in (1234, 1235, 1236)] + \
           [("z", "disjoint", 1234), ("z", "exposed", 1234)]
TARGETS = [("ridge", "LN_IC50"), ("knn", "LN_IC50")]
MODELS = ["image", "combined"]
CONTRASTS = [("main", "minmax", "disjoint", "exposed"),
             ("control_shuffled_vs_exposed", "minmax", "exposed_shuffled", "exposed"),
             ("control_disjoint_vs_shuffled", "minmax", "disjoint", "exposed_shuffled"),
             ("zscore", "z", "disjoint", "exposed")]
N_BOOT, SEED = 1000, 42


def main():
    global RUNS_DEF, CONTRASTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", default="outputs/e4")
    ap.add_argument("--out", default=None)
    ap.add_argument("--runs", choices=["all", "seed1234"], default="all")
    ap.add_argument("--train", choices=["all", "common"], default="all")
    ap.add_argument("--folds", default="0,1,2,3,4")
    a = ap.parse_args()
    exp = (PROJ / a.exp_dir).resolve()
    out_dir = (PROJ / a.out).resolve() if a.out else OUT
    default_exp = exp == E4.resolve()
    if a.runs == "seed1234":
        RUNS_DEF = [("minmax", "disjoint", 1234), ("minmax", "exposed", 1234)]
        CONTRASTS = [c for c in CONTRASTS if c[0] == "main"]

    def run_dir(f, rna, arm, seed):
        return exp / f"fold{f}" / (f"{arm}_s{seed}" + ("_minmax" if rna == "minmax" else ""))

    def check_run(f, rna, arm, s, pools_hash):
        meta = json.loads((run_dir(f, rna, arm, s) / "run_meta.json").read_text())
        if "pools_sha256" not in meta:
            if not default_exp:
                raise SystemExit(f"{run_dir(f, rna, arm, s)}: no allocation record; refusing to use it")
            return
        if meta["pools_sha256"] != pools_hash or (PROJ / meta["exp_dir"]).resolve() != exp:
            raise SystemExit(f"{run_dir(f, rna, arm, s)} was trained on another allocation")

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    elig = pd.read_csv(ELIG).set_index("DRUG_ID").eligible
    cov_all = pd.read_csv(COVARIATES).set_index("patient_id")
    rows, sp_rows, found, n_train = [], [], [], []
    folds = [int(x) for x in a.folds.split(",")]
    for f in folds:
        pools_file = exp / f"fold{f}/pools.csv"
        pools_hash = hashlib.sha256(pools_file.read_bytes()).hexdigest()
        pools = pd.read_csv(pools_file)
        pats, test = pools.patient_id, pools.test.to_numpy()
        A = pools.in_exposed_t.to_numpy()[test]
        trn = ~test if a.train == "all" else (~test & pools.in_common.to_numpy())
        cov = cov_all.loc[pats]
        C = np.column_stack([np.ones(len(pats)), design_matrix(cov, GROUPS, pd.Series(trn, index=pats))])
        avail = [(rna, arm, s) for rna, arm, s in RUNS_DEF if (run_dir(f, rna, arm, s) / "embeddings.csv").exists()]
        for r_, a_, s_ in avail:
            check_run(f, r_, a_, s_, pools_hash)
        found += [{"fold": f, "rna": r, "arm": arm, "seed": s} for r, arm, s in avail]
        if not avail:
            continue
        for c, m in TARGETS:
            T = pd.read_csv(STEP4 / f"{c}_{m.lower()}_fold{f}.csv", index_col=0).loc[pats]
            cols = elig.reindex(T.columns.astype(int)).fillna(False).to_numpy().astype(bool)
            Y = standardise(T.to_numpy()[:, cols], trn)
            Yte = Y[test]
            V3 = np.linalg.svd(Y[trn], full_matrices=False)[2][:3].T              # drug loadings
            for rna, arm, s in avail:
                E = pd.read_csv(run_dir(f, rna, arm, s) / "embeddings.csv").set_index("patient_id").loc[pats]
                X = standardise(E.to_numpy(), trn)
                preds = {"image": ridge(X[trn], Y[trn], X[test])[0],
                         "combined": combined(C[trn], X[trn], Y[trn], C[test], X[test])[0]}
                for mod, P in preds.items():
                    err = Yte - P
                    g1 = (err @ V3[:, :1]) @ V3[:, :1].T
                    g3 = (err @ V3) @ V3.T
                    d = Yte.shape[1]
                    rows.append(pd.DataFrame({
                        "fold": f, "constructor": c, "rna": rna, "arm": arm, "seed": s, "model": mod,
                        "patient_id": pats[test].to_numpy(), "half": np.where(A, "A", "B"),
                        "loss": (err ** 2).mean(1),
                        "loss_general1": (g1 ** 2).sum(1) / d, "loss_rest1": ((err - g1) ** 2).sum(1) / d,
                        "loss_general3": (g3 ** 2).sum(1) / d, "loss_rest3": ((err - g3) ** 2).sum(1) / d}))
                    for h, sel in [("A", A), ("B", ~A)]:
                        sp_rows.append({"fold": f, "constructor": c, "rna": rna, "arm": arm, "seed": s,
                                        "model": mod, "half": h,
                                        "spearman": float(np.nanmean(col_spearman(P[sel], Yte[sel])))})
        n_train.append({"fold": f, "n_train": int(trn.sum())})
        print(f"fold {f}: {len(avail)} runs ({time.time() - t0:.0f}s)", flush=True)

    if not rows:
        raise SystemExit(f"no finished runs found in {exp}")
    L = pd.concat(rows, ignore_index=True)
    L.to_csv(out_dir / "patient_loss.csv", index=False, float_format="%.6g")
    SP = pd.DataFrame(sp_rows)
    SP.to_csv(out_dir / "spearman.csv", index=False, float_format="%.5g")

    rng = np.random.default_rng(SEED)
    parts = ["loss", "loss_general1", "loss_rest1", "loss_general3", "loss_rest3"]
    did_rows, seed_rows, fold_rows = [], [], []
    for name, rna, a_ref, a_cmp in CONTRASTS:
        for (c, mod), g in L[L.rna == rna].groupby(["constructor", "model"]):
            # seeds present for both arms in every fold that has them
            ref = g[g.arm == a_ref].groupby(["fold", "patient_id", "half"])[parts].mean()
            cmp_ = g[g.arm == a_cmp].groupby(["fold", "patient_id", "half"])[parts].mean()
            j = ref.join(cmp_, lsuffix="_ref", rsuffix="_cmp", how="inner")
            if j.empty:
                continue
            j = j.reset_index()
            strata = [np.flatnonzero(((j.fold == f) & (j.half == h)).to_numpy())
                      for f in sorted(j.fold.unique()) for h in "AB"]
            draws = [np.concatenate([st[rng.integers(0, len(st), len(st))] for st in strata]) for _ in range(N_BOOT)]
            rec = {"contrast": name, "rna": rna, "reference": a_ref, "compared": a_cmp, "constructor": c,
                   "model": mod, "folds": int(j.fold.nunique()), "n_A": int((j.half == "A").sum()),
                   "n_B": int((j.half == "B").sum()),
                   "seeds_ref": int(g[g.arm == a_ref].seed.nunique()), "seeds_cmp": int(g[g.arm == a_cmp].seed.nunique())}
            for p in parts:
                dd = (j[f"{p}_ref"] - j[f"{p}_cmp"]).to_numpy()            # positive = compared arm better
                isA = (j.half == "A").to_numpy()
                stat = lambda idx: dd[idx][isA[idx]].mean() - dd[idx][~isA[idx]].mean()
                bs = np.array([stat(i) for i in draws])
                tag = "" if p == "loss" else "_" + p.removeprefix("loss_")
                rec |= {f"dmse_A{tag}": float(dd[isA].mean()), f"dmse_B{tag}": float(dd[~isA].mean()),
                        f"did{tag}": float(stat(np.arange(len(dd)))),
                        f"did{tag}_ci_low": float(np.percentile(bs, 2.5)),
                        f"did{tag}_ci_high": float(np.percentile(bs, 97.5))}
                if p == "loss":
                    rec["share_boot_did_le_0"] = float(np.mean(bs <= 0))
            did_rows.append(rec)
            # per seed and per fold (total loss only)
            for s in sorted(set(g[g.arm == a_ref].seed) & set(g[g.arm == a_cmp].seed)):
                r_ = g[(g.arm == a_ref) & (g.seed == s)].set_index(["fold", "patient_id"])
                c_ = g[(g.arm == a_cmp) & (g.seed == s)].set_index(["fold", "patient_id"])
                k = r_.join(c_[["loss"]], rsuffix="_cmp", how="inner")
                dd = k.loss - k.loss_cmp
                seed_rows.append({"contrast": name, "constructor": c, "model": mod, "seed": s,
                                  "folds": int(k.index.get_level_values(0).nunique()),
                                  "did": float(dd[k.half == "A"].mean() - dd[k.half == "B"].mean())})
            for f in sorted(j.fold.unique()):
                jf = j[j.fold == f]
                dd = jf.loss_ref - jf.loss_cmp
                fold_rows.append({"contrast": name, "constructor": c, "model": mod, "fold": int(f),
                                  "dmse_A": float(dd[jf.half == "A"].mean()),
                                  "dmse_B": float(dd[jf.half == "B"].mean()),
                                  "did": float(dd[jf.half == "A"].mean() - dd[jf.half == "B"].mean())})

    D, DS, DF = pd.DataFrame(did_rows), pd.DataFrame(seed_rows), pd.DataFrame(fold_rows)
    D.to_csv(out_dir / "did.csv", index=False, float_format="%.5g")
    DS.to_csv(out_dir / "did_by_seed.csv", index=False, float_format="%.5g")
    DF.to_csv(out_dir / "did_by_fold.csv", index=False, float_format="%.5g")
    prim = D[(D.contrast == "main") & (D.constructor == "ridge") & (D.model == "image")]
    meta = {"code": code_version(), "exp_dir": str(exp.relative_to(PROJ)), "runs_subset": a.runs, "train": a.train, "folds": folds, "n_train": n_train,
            "runs_found": len(found),
            "runs_expected": len(RUNS_DEF) * len(folds), "n_boot": N_BOOT, "seed": SEED,
            "primary": prim.iloc[0][["folds", "seeds_ref", "seeds_cmp", "n_A", "n_B", "dmse_A", "dmse_B",
                                     "did", "did_ci_low", "did_ci_high", "share_boot_did_le_0"]].to_dict()
            if len(prim) else None,
            "runtime_s": round(time.time() - t0)}
    (out_dir / "analysis_meta.json").write_text(json.dumps(meta, indent=2, default=float) + "\n")

    pd.set_option("display.width", 250)
    print(json.dumps(meta, indent=2, default=float))
    show = ["contrast", "constructor", "model", "folds", "seeds_ref", "seeds_cmp", "dmse_A", "dmse_B", "did",
            "did_ci_low", "did_ci_high", "did_general3", "did_rest3"]
    print(D[show].round(4).to_string(index=False))
    print(DS.round(4).to_string(index=False))
    print(SP.groupby(["constructor", "model", "rna", "arm", "half"]).spearman.mean().unstack("half").round(3))


if __name__ == "__main__":
    main()
