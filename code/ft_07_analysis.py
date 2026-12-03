#!/usr/bin/env python
"""
FT step 7 -- fail-closed RQ3 analysis of the full-tile FP32 runs (CPU; run on the laptop after the
verified run directories are copied back). Locked before examination of the new full-tile downstream
results (analysis-plan freeze: reports/review/manuscript_prep_2026-11-28/07_ft_analysis_plan_freeze.md).

  python -I code/ft_07_analysis.py --results-root outputs/ft_server_results --encoder uni   [--representation selected|mean]
  python -I code/ft_07_analysis.py --self-test --out outputs/ft_localtest/analysis_selftest

Fail closed: EVERY run of the encoder in <results-root>/queue/run_manifest.csv (UNI 45, UNI2-h 45)
must be present with verified.json pass, run_meta hash equal, and embeddings / index hashes
re-computed locally equal to run_meta. Otherwise nothing is computed (exit 2).

Downstream (the formulas of the historical E4 Step 7, code/e4_07_pooled_analysis.py, reproduced on
identical embeddings by reports/review/analysis_audit/a2_ft07_ext_vs_e4_07.py):
  per outer fold k and run: embeddings and fold-k inductive LN_IC50 targets (178 eligible drugs)
  standardised on the downstream training patients; models
    image     ridge on the embedding, per-drug LOO-CV penalty over 29 values 1e-1..1e6
    combined  ridge on [covariates x 1000, embedding] (covariates effectively unpenalised)
  targets: ridge LN_IC50 (primary), k-NN LN_IC50 (secondary)
  downstream training patients ('train'): all non-test patients (primary) or only the common-set
    patients, who are in the pretraining pool of every arm (secondary; developed post hoc in the
    historical analysis, planned for the FT analysis)
  per test patient: loss = squared error averaged over drugs, then averaged over the 3 seeds; factor
    parts: error projected on the top-1 / top-3 drug loadings of the fold's standardised training
    targets ('general1', 'general3') and the orthogonal remainder ('rest1', 'rest3'); parts sum to
    the loss exactly.
  contrast X - Y:  DiD = [L_X(A) - L_Y(A)] - [L_X(B) - L_Y(B)], patients pooled over the 5 folds
    main = disjoint - exposed (primary); shuffled - exposed; disjoint - shuffled (controls)
  95% percentile CI: N_BOOT (default 10,000) bootstrap draws of patients within fold x half. Random
    stream: for each (contrast, constructor, model, train) a fresh numpy default_rng(42); each draw
    concatenates, stratum by stratum (fold 0 A, fold 0 B, ..., fold 4 B), rng.integers(0, n, n);
    the same draws serve every loss part of that group. (Identical construction to the earlier
    ft_07 primary, so the primary CI at a given N_BOOT is unchanged.)
  per seed: DiD per pretraining seed; per fold: DMSE_A, DMSE_B, DiD; Spearman: mean per-drug
    Spearman per fold x constructor x model x train x arm x seed x half, summarised over seeds then folds.
PRIMARY = main contrast, ridge LN_IC50, image model, train 'all', loss.
Representation: 'selected' (primary; the patient's selected diagnostic slide) or 'mean' (secondary).
Outputs: did.csv, did_by_seed.csv, did_by_fold.csv, spearman.csv, spearman_summary.csv,
patient_loss.csv, analysis_meta.json.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ft_common as C  # noqa: E402

TARGETS = C.PROJ / "outputs/rq1/step4/sanger_g5000/targets"
ELIG = C.PROJ / "manifests/drug_eligibility.csv"
COVARIATES = C.PROJ / "manifests/patient_covariates.csv"
CONTRASTS = [("main", "disjoint", "exposed"), ("control_shuffled_vs_exposed", "exposed_shuffled", "exposed"),
             ("control_disjoint_vs_shuffled", "disjoint", "exposed_shuffled")]
TARGET_SETS = ("ridge", "knn")                 # LN_IC50 targets; ridge primary
MODELS = ("image", "combined")                 # image primary
TRAIN_SETS = ("all", "common")                 # all primary
PARTS = ["loss", "loss_general1", "loss_rest1", "loss_general3", "loss_rest3"]
GROUP = ["constructor", "model", "train"]
PRIMARY = {"contrast": "main", "constructor": "ridge", "model": "image", "train": "all"}
N_BOOT, SEED = 10_000, 42


class Incomplete(Exception):
    pass


def check_complete(results_root, encoder, arms=None):
    """Return the verified manifest rows for the encoder (optionally only the given arms: 15 runs per
    arm), or raise Incomplete listing every problem."""
    man = pd.read_csv(results_root / "queue/run_manifest.csv")
    rows = man[man.encoder == encoder]
    expect = {"uni": 45, "uni2h": 45}[encoder]
    if arms is not None:
        rows = rows[rows.arm.isin(arms)]
        expect = 15 * len(arms)
    probs = []
    if len(rows) != expect:
        probs.append(f"manifest lists {len(rows)} {encoder} runs, expected {expect}")
    for r in rows.itertuples():
        d = results_root / "runs" / r.run_id
        v, m = d / "verified.json", d / "run_meta.json"
        if not v.exists() or not m.exists():
            probs.append(f"{r.run_id}: missing verified.json or run_meta.json"); continue
        vj, mj = json.loads(v.read_text()), json.loads(m.read_text())
        if not vj.get("pass") or vj.get("run_meta_sha256") != C.sha256(m):
            probs.append(f"{r.run_id}: not verified or run_meta changed after verification"); continue
        if mj["test_only"] or mj["config"] != C.FROZEN or (mj["encoder"], mj["arm"], int(mj["fold"]), int(mj["seed"])) != (r.encoder, r.arm, r.fold, r.seed):
            probs.append(f"{r.run_id}: run_meta does not match the frozen primary design"); continue
        for f in ("embeddings.npy", "embeddings_index.csv"):
            if C.sha256(d / f) != mj["files_sha256"][f]:
                probs.append(f"{r.run_id}: {f} hash differs from run_meta")
    if probs:
        raise Incomplete("\n".join(probs))
    return rows


def patient_matrix(run_dir, patients, representation):
    E = np.load(run_dir / "embeddings.npy")
    ix = pd.read_csv(run_dir / "embeddings_index.csv")
    if representation == "selected":
        s = ix[ix.selected]
        if not s.patient_id.is_unique:
            raise RuntimeError("more than one selected slide per patient")
        pos = dict(zip(s.patient_id, s.index))
        return E[[pos[p] for p in patients]]
    df = pd.DataFrame(E).assign(patient_id=ix.patient_id).groupby("patient_id").mean()
    return df.loc[patients].to_numpy()


def losses_for(results_root, rows, representation, train_sets=TRAIN_SETS, target_sets=TARGET_SETS, models=MODELS):
    """Per-patient losses (and factor parts) and per-half Spearman for every run x train x target x model."""
    from rq1_05c_covariates import GROUPS, design_matrix
    from e3_02_benchmark_image_check import col_spearman, combined, ridge, standardise
    elig = pd.read_csv(ELIG).set_index("DRUG_ID").eligible
    cov_all = pd.read_csv(COVARIATES).set_index("patient_id")
    out, sp = [], []
    for k in sorted(rows.fold.unique()):
        pools = pd.read_csv(C.E4 / f"fold{k}/pools.csv")
        pats, test = pools.patient_id.tolist(), pools.test.to_numpy()
        A = pools.in_exposed_t.to_numpy()[test]
        cov = cov_all.loc[pats]
        E_runs = {r.run_id: patient_matrix(results_root / "runs" / r.run_id, pats, representation) for r in rows[rows.fold == k].itertuples()}
        for tr_name in train_sets:
            trn = ~test if tr_name == "all" else (~test & pools.in_common.to_numpy())
            Cm = np.column_stack([np.ones(len(pats)), design_matrix(cov, GROUPS, pd.Series(trn, index=pats))])
            for c in target_sets:
                T = pd.read_csv(TARGETS / f"{c}_ln_ic50_fold{k}.csv", index_col=0).loc[pats]
                cols = elig.reindex(T.columns.astype(int)).fillna(False).to_numpy().astype(bool)
                if cols.sum() != 178:
                    raise RuntimeError(f"fold {k}: {cols.sum()} eligible drugs")
                Y = standardise(T.to_numpy()[:, cols], trn)
                Yte = Y[test]
                if np.isnan(Yte).any() or np.isnan(Y[trn]).any():
                    raise RuntimeError(f"fold {k} {c}: missing targets (the loss and factor parts assume complete targets)")
                V3 = np.linalg.svd(Y[trn], full_matrices=False)[2][:3].T
                for r in rows[rows.fold == k].itertuples():
                    X = standardise(E_runs[r.run_id], trn)
                    preds = {}
                    if "image" in models:
                        preds["image"] = ridge(X[trn], Y[trn], X[test])[0]
                    if "combined" in models:
                        preds["combined"] = combined(Cm[trn], X[trn], Y[trn], Cm[test], X[test])[0]
                    for mod, P in preds.items():
                        err = Yte - P
                        g1 = (err @ V3[:, :1]) @ V3[:, :1].T
                        g3 = (err @ V3) @ V3.T
                        d = Yte.shape[1]
                        out.append(pd.DataFrame({
                            "fold": k, "constructor": c, "model": mod, "train": tr_name, "arm": r.arm, "seed": r.seed,
                            "run_id": r.run_id, "patient_id": np.asarray(pats)[test], "half": np.where(A, "A", "B"),
                            "loss": (err ** 2).mean(1),
                            "loss_general1": (g1 ** 2).sum(1) / d, "loss_rest1": ((err - g1) ** 2).sum(1) / d,
                            "loss_general3": (g3 ** 2).sum(1) / d, "loss_rest3": ((err - g3) ** 2).sum(1) / d}))
                        for h, sel in (("A", A), ("B", ~A)):
                            sp.append({"fold": k, "constructor": c, "model": mod, "train": tr_name, "arm": r.arm, "seed": r.seed,
                                       "half": h, "spearman": float(np.nanmean(col_spearman(P[sel], Yte[sel])))})
        print(f"fold {k}: {len(E_runs)} runs", flush=True)
    return pd.concat(out, ignore_index=True), pd.DataFrame(sp)


def _draws(strata, n_boot):
    """Yields bootstrap index arrays; the construction is fixed (see module docstring)."""
    rng = np.random.default_rng(SEED)
    for _ in range(n_boot):
        yield np.concatenate([st[rng.integers(0, len(st), len(st))] for st in strata])


def did_tables(L, n_boot=N_BOOT):
    """DiD tables for every contrast x (constructor, model, train). Missing grouping columns or parts
    (e.g. a synthetic table with only 'loss') default to the primary group."""
    L = L.copy()
    for k, v in (("constructor", "ridge"), ("model", "image"), ("train", "all")):
        if k not in L:
            L[k] = v
    parts = [p for p in PARTS if p in L]
    did_rows, seed_rows, fold_rows = [], [], []
    for (c, mod, tr), g in L.groupby(GROUP, sort=True):
        for name, ref, cmp_ in CONTRASTS:
            if not {ref, cmp_} <= set(g.arm):
                continue
            a = g[g.arm == ref].groupby(["fold", "patient_id", "half"])[parts].mean()
            b = g[g.arm == cmp_].groupby(["fold", "patient_id", "half"])[parts].mean()
            j = a.join(b, lsuffix="_ref", rsuffix="_cmp", how="inner").reset_index()
            if len(j) != len(a) or len(j) != len(b):
                raise RuntimeError(f"{name} {c}/{mod}/{tr}: patients differ between arms")
            isA = (j.half == "A").to_numpy()
            dd = {p: (j[f"{p}_ref"] - j[f"{p}_cmp"]).to_numpy() for p in parts}      # positive = compared arm better
            stat = lambda x, i: x[i][isA[i]].mean() - x[i][~isA[i]].mean()
            strata = [np.flatnonzero(((j.fold == f) & (j.half == h)).to_numpy()) for f in sorted(j.fold.unique()) for h in "AB"]
            bs = {p: np.empty(n_boot) for p in parts}
            for t, i in enumerate(_draws(strata, n_boot)):
                for p in parts:
                    bs[p][t] = stat(dd[p], i)
            rec = {"contrast": name, "reference": ref, "compared": cmp_, "constructor": c, "model": mod, "train": tr,
                   "n_A": int(isA.sum()), "n_B": int((~isA).sum()), "folds": int(j.fold.nunique()),
                   "seeds_ref": int(g[g.arm == ref].seed.nunique()), "seeds_cmp": int(g[g.arm == cmp_].seed.nunique()), "n_boot": n_boot}
            allidx = np.arange(len(j))
            for p in parts:
                tag = "" if p == "loss" else "_" + p.removeprefix("loss_")
                rec |= {f"dmse_A{tag}": float(dd[p][isA].mean()), f"dmse_B{tag}": float(dd[p][~isA].mean()),
                        f"did{tag}": float(stat(dd[p], allidx)),
                        f"did{tag}_ci_low": float(np.percentile(bs[p], 2.5)), f"did{tag}_ci_high": float(np.percentile(bs[p], 97.5))}
            rec["share_boot_did_le_0"] = float(np.mean(bs["loss"] <= 0))
            did_rows.append(rec)
            for s in sorted(set(g[g.arm == ref].seed) & set(g[g.arm == cmp_].seed)):
                r_ = g[(g.arm == ref) & (g.seed == s)].set_index(["fold", "patient_id"])
                c_ = g[(g.arm == cmp_) & (g.seed == s)].set_index(["fold", "patient_id"])
                d_ = (r_.loss - c_.loss.loc[r_.index]).to_numpy(); hA = (r_.half == "A").to_numpy()
                seed_rows.append({"contrast": name, "constructor": c, "model": mod, "train": tr, "seed": int(s),
                                  "did": float(d_[hA].mean() - d_[~hA].mean()),
                                  "dmse_A": float(d_[hA].mean()), "dmse_B": float(d_[~hA].mean())})
            for f in sorted(j.fold.unique()):
                sel = (j.fold == f).to_numpy()
                x = dd["loss"]
                fold_rows.append({"contrast": name, "constructor": c, "model": mod, "train": tr, "fold": int(f),
                                  "dmse_A": float(x[sel & isA].mean()), "dmse_B": float(x[sel & ~isA].mean()),
                                  "did": float(x[sel & isA].mean() - x[sel & ~isA].mean())})
    return pd.DataFrame(did_rows), pd.DataFrame(seed_rows), pd.DataFrame(fold_rows)


def spearman_summary(SP):
    """Mean per-drug Spearman: averaged over seeds within fold, then over folds (with fold range)."""
    f = SP.groupby(GROUP + ["arm", "half", "fold"]).spearman.mean().reset_index()
    return f.groupby(GROUP + ["arm", "half"]).spearman.agg(mean="mean", fold_min="min", fold_max="max").reset_index()


def primary_row(D):
    q = D
    for k, v in PRIMARY.items():
        q = q[q[k] == v]
    if len(q) != 1:
        raise RuntimeError("primary row not unique")
    return q.iloc[0]


def self_test(out):
    """Synthetic, data-free checks: fail-closed completeness; DiD/bootstrap machinery recovers a known
    effect; factor parts are additive; bootstrap reproducible; group defaults; per-fold identity."""
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    root = out / "synthetic_root"
    (root / "queue").mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(C.PROJ / "code"))
    import ft_04_queue as Q
    Q.manifest_rows().to_csv(root / "queue/run_manifest.csv", index=False)
    try:
        check_complete(root, "uni"); res["empty_results_refused"] = False
    except Incomplete as e:
        res["empty_results_refused"] = True
        res["n_problems_reported"] = len(str(e).splitlines())
    rng = np.random.default_rng(0)
    rows = []
    for f in range(5):
        for p in range(40):
            half = "A" if p < 20 else "B"
            base = rng.normal(1.0, 0.2)
            for arm in ("disjoint", "exposed", "exposed_shuffled"):
                for s in (1234, 1235, 1236):
                    eff = -0.1 if (arm == "exposed" and half == "A") else 0.0
                    g3 = 0.6 * (base + eff) + rng.normal(0, 0.01)
                    r3 = (base + eff + rng.normal(0, 0.01)) - g3
                    g1 = 0.8 * g3
                    rows.append({"fold": f, "arm": arm, "seed": s, "patient_id": f"P{f}_{p}", "half": half,
                                 "loss": g3 + r3, "loss_general3": g3, "loss_rest3": r3,
                                 "loss_general1": g1, "loss_rest1": g3 + r3 - g1})
    Lsyn = pd.DataFrame(rows)
    D, DS, DF = did_tables(Lsyn, n_boot=2000)
    main = D[D.contrast == "main"].iloc[0]
    res["synthetic_main_did"] = round(main.did, 4)
    res["synthetic_ci"] = [round(main.did_ci_low, 4), round(main.did_ci_high, 4)]
    res["recovers_known_effect"] = bool(abs(main.did - 0.1) < 0.01 and main.did_ci_low < 0.1 < main.did_ci_high)
    res["control_disjoint_vs_shuffled_near_zero"] = bool(abs(D[D.contrast == "control_disjoint_vs_shuffled"].did.iloc[0]) < 0.01)
    res["parts_additive"] = bool(all(abs(r.did_general3 + r.did_rest3 - r.did) < 1e-12 and abs(r.did_general1 + r.did_rest1 - r.did) < 1e-12
                                     for r in D.itertuples()))
    D2 = did_tables(Lsyn, n_boot=2000)[0]
    res["bootstrap_reproducible"] = bool(np.array_equal(D[["did_ci_low", "did_ci_high"]].to_numpy(), D2[["did_ci_low", "did_ci_high"]].to_numpy()))
    res["defaults_to_primary_group"] = bool(primary_row(D).did == main.did)
    m_ = DF[DF.contrast == "main"]
    res["per_fold_identity"] = bool(np.allclose(m_.did, m_.dmse_A - m_.dmse_B))
    res["per_seed_rows"], res["per_fold_rows"] = len(DS), len(DF)
    res["pass"] = bool(res["empty_results_refused"] and res["recovers_known_effect"] and res["control_disjoint_vs_shuffled_near_zero"]
                       and res["parts_additive"] and res["bootstrap_reproducible"] and res["defaults_to_primary_group"]
                       and res["per_fold_identity"] and len(DS) == 9 and len(DF) == 15)
    res["label"] = "SYNTHETIC SELF-TEST; not a research result"
    (out / "self_test.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return res["pass"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default="outputs/ft_server_results")
    ap.add_argument("--encoder", choices=["uni", "uni2h"])
    ap.add_argument("--representation", choices=["selected", "mean"], default="selected")
    ap.add_argument("--n-boot", type=int, default=N_BOOT, help="locked at 10,000 for the revised manuscript")
    ap.add_argument("--out", default=None)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        sys.exit(0 if self_test(Path(a.out or "outputs/ft_localtest/analysis_selftest")) else 1)
    if not a.encoder:
        raise SystemExit("--encoder required")
    t0 = time.time()
    root = (C.PROJ / a.results_root).resolve()
    try:
        rows = check_complete(root, a.encoder)
    except Incomplete as e:
        print(f"REFUSED (fail-closed): the run set is incomplete or unverified:\n{e}", file=sys.stderr)
        sys.exit(2)
    L, SP = losses_for(root, rows, a.representation)
    D, DS, DF = did_tables(L, a.n_boot)
    out = Path(a.out) if a.out else root / f"analysis/{a.encoder}_{a.representation}"
    out.mkdir(parents=True, exist_ok=True)
    D.to_csv(out / "did.csv", index=False); DS.to_csv(out / "did_by_seed.csv", index=False)
    DF.to_csv(out / "did_by_fold.csv", index=False); L.to_csv(out / "patient_loss.csv", index=False)
    SP.to_csv(out / "spearman.csv", index=False); spearman_summary(SP).to_csv(out / "spearman_summary.csv", index=False)
    p = primary_row(D)
    meta = {"encoder": a.encoder, "representation": a.representation, "n_runs": len(rows), "n_boot": a.n_boot, "seed": SEED,
            "random_stream": "fresh default_rng(42) per (contrast, constructor, model, train); strata fold0A,fold0B,...,fold4B; shared across parts",
            "primary": {"definition": PRIMARY | {"part": "loss", "targets": "ridge LN_IC50"},
                        **{k: float(p[k]) for k in ("did", "did_ci_low", "did_ci_high", "dmse_A", "dmse_B", "share_boot_did_le_0")},
                        "n_A": int(p.n_A), "n_B": int(p.n_B)},
            "code": C.code_version(), "run_manifest_sha256": C.sha256(root / "queue/run_manifest.csv"),
            "embeddings_sha256": {r.run_id: C.sha256(root / "runs" / r.run_id / "embeddings.npy") for r in rows.itertuples()},
            "runtime_s": round(time.time() - t0)}
    (out / "analysis_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(D[(D.train == "all") & (D.constructor == "ridge")][["contrast", "model", "did", "did_ci_low", "did_ci_high", "dmse_A", "dmse_B"]].to_string(index=False))


if __name__ == "__main__":
    main()
