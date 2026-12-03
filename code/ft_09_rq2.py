#!/usr/bin/env python
"""
FT step 9 -- RQ2 re-evaluation with the patient-disjoint FULL-TILE FP32 encoders (CPU; laptop, after
the verified run directories are copied back). No encoder is trained for RQ2: the 15 disjoint runs
per encoder of the 90-run queue are reused (5 folds x 3 seeds).

  python -I code/ft_09_rq2.py --results-root outputs/ft_server_results --encoder uni   [--representation selected|mean]
  python -I code/ft_09_rq2.py --self-test

The analysis is the historical RQ2 option-A analysis (code/e3_05_rq2_alternative_embeddings.py,
--rep disjoint) unchanged -- same 1,052 patients, folds, fold-k inductive targets, training-only
standardisation, covariate coding, OLS / ridge (LOO penalty) / combined models, per-seed fits with
squared errors averaged over seeds, 1,000 paired patient bootstrap draws (seed 42), factor split --
with only the slide representation replaced: for outer fold k, the embeddings of the FT disjoint
encoders of fold k (runs <encoder>_disjoint_f<k>_s<seed>), which never saw a fold-k patient.
The model-fitting functions are imported from e3_05 / e3_04 / e3_02 (not copied); only the
driver loop is restated here, and the self-test proves it reproduces e3_05 byte for byte.

Representation: 'selected' (primary; the patient's selected diagnostic slide, as every existing RQ2
analysis) or 'mean' (secondary; mean over the patient's eligible slides), via ft_07.patient_matrix.
Endpoint (pre-specified, unchanged): dMSE = MSE(covariates) - MSE(combined), ridge LN_IC50, 178
eligible drugs, all patients. The released-checkpoint value (+0.307) is a descriptive reference
only; the released-vs-disjoint difference is NOT a causal estimate of exposure.

Fail closed: every one of the 15 disjoint runs must be present and verified (ft_07.check_complete).
Writes <results-root>/analysis/rq2_<encoder>_<representation>/: dmse.csv, dmse_by_seed.csv,
spearman.csv, dmse_split.csv, meta.json.

Self-test (outputs/ft_localtest/rq2_selftest/, TEST ONLY):
  R1 the restated driver on the historical E4 disjoint embeddings reproduces outputs/e3/step5_alt/
     disjoint/{dmse,dmse_by_seed,spearman,dmse_split}.csv byte for byte
  R2 a synthetic FT results root holding the historical embeddings in FT run format (1,123-slide
     embeddings.npy; non-selected slides filled with noise) gives the same primary dMSE and CI
     through the FT loader (|diff| <= 1e-5; FT stores float32)
  R3 fail-closed: a missing disjoint run and a tampered embeddings file are both refused
  R4 'mean' representation averages exactly the patient's eligible-slide rows
"""
import argparse, json, shutil, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ft_common as C  # noqa: E402
import ft_07_analysis as A7  # noqa: E402
import e3_05_rq2_alternative_embeddings as H  # noqa: E402
from e3_04_clinical_vs_image import COMPARISONS, SEED  # noqa: E402
N_BOOT_HIST = 1_000      # historical RQ2 (e3_04 / e3_05); the self-test reproduces it byte for byte
N_BOOT = 10_000          # locked for the revised manuscript (analysis-plan freeze)
from e3_02_benchmark_image_check import col_spearman  # noqa: E402

PROJ = C.PROJ
SEEDS = C.FROZEN["seeds"]
HIST_OUT = PROJ / "outputs/e3/step5_alt/disjoint"


def boot_dmse(sq, rows, cols, comparisons, n_boot):
    """= e3_04_clinical_vs_image.boot_dmse with the number of draws as a parameter: one shared set of
    paired patient draws (fresh default_rng(42)) for all comparisons."""
    rng = np.random.default_rng(SEED)
    idx = [rng.integers(0, len(rows), len(rows)) for _ in range(n_boot)]
    out = []
    for a, b in comparisons:
        da, db = sq[a][rows][:, cols], sq[b][rows][:, cols]
        per_drug = np.nanmean(da, 0) - np.nanmean(db, 0)
        bs = [np.mean(np.nanmean(da[i], 0) - np.nanmean(db[i], 0)) for i in idx]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out.append({"comparison": f"{a}_minus_{b}", "dmse": float(np.mean(per_drug)),
                    "ci_low": float(lo), "ci_high": float(hi),
                    "share_boot_le_0": float(np.mean(np.array(bs) <= 0)),
                    "n_drugs": len(cols), "n_drugs_b_better": int((per_drug > 0).sum())})
    return out


def cohort():
    emb = pd.read_csv(H.EMB).set_index("patient_id")
    pats = emb.index
    in_ckpt = emb.in_tangle_rna.to_numpy().astype(bool)
    fold = pd.read_csv(H.FOLDS).set_index("patient_id").fold.loc[pats].to_numpy()
    cov = pd.read_csv(H.COVARIATES).set_index("patient_id").loc[pats]
    return pats, in_ckpt, fold, cov


def ft_disjoint_embeddings(root, encoder, pats, representation):
    """X[k] = [seed 1234, 1235, 1236] patient x 1024 matrices from the FT disjoint runs of fold k."""
    X = {}
    for k in range(5):
        X[k] = []
        for sd in SEEDS:
            d = root / "runs" / f"{encoder}_disjoint_f{k}_s{sd}"
            m = json.loads((d / "run_meta.json").read_text())
            if (m["arm"], int(m["fold"]), int(m["seed"]), m["encoder"]) != ("disjoint", k, sd, encoder) or m["assignment"]["n_test_in_pool"] != 0:
                raise RuntimeError(f"{d.name}: run_meta is not the fold-{k} seed-{sd} disjoint run")
            X[k].append(A7.patient_matrix(d, list(pats), representation).astype(np.float64))
    return X


def analyse(X, pats, in_ckpt, fold, cov, out, label, n_boot=N_BOOT):
    """The e3_05 main() driver, restated with the representation as an argument."""
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    elig = pd.read_csv(H.ELIG).set_index("DRUG_ID").eligible
    groups = {"all": np.arange(len(pats)), "in_released_ckpt": np.flatnonzero(in_ckpt),
              "not_in_released_ckpt": np.flatnonzero(~in_ckpt)}
    dm, dms, sp, spl = [], [], [], []
    for c, m in H.RUNS:
        drugs, P, Y, sq = H.run(c, m, pats, X, cov, fold)
        is_elig = elig.reindex(drugs.astype(int)).fillna(False).to_numpy().astype(bool)
        sets = {"eligible": np.flatnonzero(is_elig), "all": np.arange(len(drugs))}
        for dset, cols in sets.items():
            for g, rows in groups.items():
                for r in boot_dmse(sq, rows, cols, COMPARISONS, n_boot):
                    dm.append({"constructor": c, "measure": m, "drugs": dset, "patients": g, "n_patients": len(rows)} | r)
                for mm, A in P.items():
                    sp.append({"constructor": c, "measure": m, "drugs": dset, "patients": g, "model": mm,
                               "pooled_spearman": float(np.nanmean(col_spearman(A.mean(0)[rows], Y[rows])[cols]))})
            if len(X[0]) > 1:
                for si, sd in enumerate(SEEDS):
                    sq1 = {mm: (A[si] - Y) ** 2 for mm, A in P.items()}
                    for r in boot_dmse(sq1, groups["all"], cols, COMPARISONS[:1], n_boot):
                        dms.append({"constructor": c, "measure": m, "drugs": dset, "seed": sd} | r)
        if m == "LN_IC50":
            cols = sets["eligible"]
            for K in H.KS:
                eG, eS = H.factor_split(c, m, pats, fold, cols, P, K)
                for g, rows in groups.items():
                    rng = np.random.default_rng(SEED)
                    idx = [rng.integers(0, len(rows), len(rows)) for _ in range(n_boot)]
                    for a, b in COMPARISONS[:2]:
                        dg, ds = eG[a][rows] - eG[b][rows], eS[a][rows] - eS[b][rows]
                        bg = np.array([dg[i].mean() for i in idx]); bs = np.array([ds[i].mean() for i in idx])
                        q = lambda x: np.percentile(x, [2.5, 97.5])
                        spl.append({"constructor": c, "measure": m, "K": K, "patients": g, "comparison": f"{a}_minus_{b}",
                                    "dmse_total": dg.mean() + ds.mean(), "dmse_general": dg.mean(),
                                    "general_ci_low": q(bg)[0], "general_ci_high": q(bg)[1],
                                    "dmse_specific": ds.mean(), "specific_ci_low": q(bs)[0], "specific_ci_high": q(bs)[1],
                                    "share_general": dg.mean() / (dg.mean() + ds.mean())})
        print(f"[{label}] {c} {m} done ({time.time() - t0:.0f}s)", flush=True)
    D = pd.DataFrame(dm); D.to_csv(out / "dmse.csv", index=False, float_format="%.5g")
    pd.DataFrame(sp).to_csv(out / "spearman.csv", index=False, float_format="%.5g")
    pd.DataFrame(spl).to_csv(out / "dmse_split.csv", index=False, float_format="%.5g")
    if dms:
        pd.DataFrame(dms).to_csv(out / "dmse_by_seed.csv", index=False, float_format="%.5g")
    return D, time.time() - t0


def primary(D):
    r = D[(D.constructor == "ridge") & (D.measure == "LN_IC50") & (D.drugs == "eligible") & (D.patients == "all")
          & (D.comparison == "covariates_minus_combined")].iloc[0]
    return {"dmse": float(r.dmse), "ci95": [float(r.ci_low), float(r.ci_high)],
            "n_drugs_combined_better": int(r.n_drugs_b_better), "n_drugs": int(r.n_drugs)}


# ── self-test ────────────────────────────────────────────────────────────────────────────────────
def build_synthetic_root(root, pats):
    """FT-format disjoint runs carrying the historical E4 disjoint embeddings on the selected slides."""
    import ft_04_queue as Q
    if root.exists():
        shutil.rmtree(root)
    (root / "queue").mkdir(parents=True)
    Q.manifest_rows().to_csv(root / "queue/run_manifest.csv", index=False)
    fm = C.load_feature_manifest("uni")
    rng = np.random.default_rng(0)
    for k in range(5):
        for sd in SEEDS:
            e = pd.read_csv(H.E4 / f"fold{k}" / f"disjoint_s{sd}_minmax" / "embeddings.csv").set_index("patient_id")
            E = rng.normal(0, 5, (len(fm), 1024)).astype(np.float32)          # non-selected slides: noise
            sel = fm.selected.to_numpy()
            E[sel] = e.loc[fm.patient_id[sel]].filter(regex=r"^e\d+$").to_numpy().astype(np.float32)
            d = root / "runs" / f"uni_disjoint_f{k}_s{sd}"
            d.mkdir(parents=True)
            np.save(d / "embeddings.npy", E)
            fm[["slide", "patient_id", "selected"]].assign(n_tiles_used=fm.n_tiles).to_csv(d / "embeddings_index.csv", index=False)
            meta = {"run_id": d.name, "test_only": False, "config": C.FROZEN, "encoder": "uni", "arm": "disjoint", "fold": k, "seed": sd,
                    "assignment": {"n_test_in_pool": 0},
                    "files_sha256": {f: C.sha256(d / f) for f in ("embeddings.npy", "embeddings_index.csv")}}
            (d / "run_meta.json").write_text(json.dumps(meta))
            (d / "verified.json").write_text(json.dumps({"pass": True, "run_meta_sha256": C.sha256(d / "run_meta.json")}))


def self_test():
    out = PROJ / "outputs/ft_localtest/rq2_selftest"
    out.mkdir(parents=True, exist_ok=True)
    pats, in_ckpt, fold, cov = cohort()
    res = {}

    # R1 restated driver == e3_05 on the historical embeddings, byte for byte
    D1, sec = analyse(H.disjoint_embeddings(pats), pats, in_ckpt, fold, cov, out / "r1_historical", "R1", n_boot=N_BOOT_HIST)
    same = {f: (out / "r1_historical" / f).read_bytes() == (HIST_OUT / f).read_bytes()
            for f in ("dmse.csv", "dmse_by_seed.csv", "spearman.csv", "dmse_split.csv")}
    res["R1_reproduces_e3_05_bytewise"] = {"pass": all(same.values()), "files": same, "primary": primary(D1), "seconds": round(sec)}

    # R3 fail-closed (before R2 consumes the root)
    root = out / "synthetic_root"
    build_synthetic_root(root, pats)
    probs = {}
    try:
        A7.check_complete(root, "uni", arms=["disjoint"]); probs["complete_accepted"] = True
    except A7.Incomplete as e:
        probs["complete_accepted"] = False; probs["unexpected"] = str(e)[:300]
    victim = root / "runs/uni_disjoint_f2_s1235"
    shutil.move(victim, root / "moved_away")
    try:
        A7.check_complete(root, "uni", arms=["disjoint"]); probs["missing_refused"] = False
    except A7.Incomplete:
        probs["missing_refused"] = True
    shutil.move(root / "moved_away", victim)
    E = np.load(victim / "embeddings.npy"); E0 = E.copy(); E[0, 0] += 1e-3; np.save(victim / "embeddings.npy", E)
    try:
        A7.check_complete(root, "uni", arms=["disjoint"]); probs["tamper_refused"] = False
    except A7.Incomplete:
        probs["tamper_refused"] = True
    np.save(victim / "embeddings.npy", E0)
    probs["restored_accepted"] = len(A7.check_complete(root, "uni", arms=["disjoint"])) == 15
    res["R3_fail_closed"] = {"pass": all(probs.get(k) for k in ("complete_accepted", "missing_refused", "tamper_refused", "restored_accepted")), **probs}

    # R2 FT loader path reproduces the historical primary
    X2 = ft_disjoint_embeddings(root, "uni", pats, "selected")
    D2, sec = analyse(X2, pats, in_ckpt, fold, cov, out / "r2_ft_loader", "R2", n_boot=N_BOOT_HIST)
    p1, p2 = primary(D1), primary(D2)
    diff = max(abs(p1["dmse"] - p2["dmse"]), *(abs(a - b) for a, b in zip(p1["ci95"], p2["ci95"])))
    res["R2_ft_loader_reproduces_primary"] = {"pass": diff <= 1e-5 and p2["n_drugs_combined_better"] == p1["n_drugs_combined_better"],
                                              "historical": p1, "ft_loader": p2, "max_abs_diff": diff}

    # R4 mean representation
    d = root / "runs/uni_disjoint_f0_s1234"
    ix = pd.read_csv(d / "embeddings_index.csv"); E = np.load(d / "embeddings.npy")
    multi = ix.patient_id[ix.patient_id.duplicated()].iloc[0]
    M = A7.patient_matrix(d, [multi], "mean")[0]
    ref = E[ix.index[ix.patient_id == multi]].mean(0)
    S = A7.patient_matrix(d, [multi], "selected")[0]
    res["R4_mean_representation"] = {"pass": bool(np.allclose(M, ref, rtol=0, atol=1e-6) and not np.allclose(M, S)),
                                     "patient": multi, "n_slides": int((ix.patient_id == multi).sum())}
    ok = all(v["pass"] for v in res.values())
    (out / "rq2_selftest.json").write_text(json.dumps({"pass": ok, "label": "SELF-TEST; not a research result", **res}, indent=2) + "\n")
    for k, v in res.items():
        print(f"[{'PASS' if v['pass'] else 'FAIL'}] {k}  {json.dumps(v)[:300]}")
    print(f"\nRQ2 SELF-TEST: {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default="outputs/ft_server_results")
    ap.add_argument("--encoder", choices=["uni", "uni2h"])
    ap.add_argument("--representation", choices=["selected", "mean"], default="selected")
    ap.add_argument("--n-boot", type=int, default=N_BOOT, help="locked at 10,000 for the revised manuscript")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        sys.exit(0 if self_test() else 1)
    if not a.encoder:
        raise SystemExit("--encoder required")
    root = (PROJ / a.results_root).resolve()
    try:
        rows = A7.check_complete(root, a.encoder, arms=["disjoint"])
    except A7.Incomplete as e:
        print(f"REFUSED (fail-closed): the disjoint run set is incomplete or unverified:\n{e}", file=sys.stderr)
        sys.exit(2)
    pats, in_ckpt, fold, cov = cohort()
    X = ft_disjoint_embeddings(root, a.encoder, pats, a.representation)
    out = root / f"analysis/rq2_{a.encoder}_{a.representation}"
    D, sec = analyse(X, pats, in_ckpt, fold, cov, out, f"{a.encoder}/{a.representation}", n_boot=a.n_boot)
    p = primary(D)
    ref = primary(pd.read_csv(H.REF))
    meta = {"code": C.code_version(), "encoder": a.encoder, "representation": a.representation, "programme": "FT RQ2 (disjoint)",
            "runs": rows.run_id.tolist(), "n_patients": len(pats), "n_boot": a.n_boot, "seed": SEED,
            "random_stream": "one shared draw set per call, fresh default_rng(42), patients resampled with replacement (not stratified), shared across comparisons",
            "embeddings_sha256": {r: C.sha256(root / "runs" / r / "embeddings.npy") for r in rows.run_id},
            "primary": p | {"pre_specified_reading": "gain persists without exposure (CI excludes 0)" if p["ci95"][0] > 0
                            else "CI includes or is below 0"},
            "released_checkpoint_reference_descriptive_only": ref,
            "historical_capped_disjoint_reference": json.loads((HIST_OUT / "meta.json").read_text())["primary"],
            "note": "released-vs-disjoint is not a causal estimate of exposure; FT vs historical differ in hardware, "
                    "precision, sampling and tile coverage", "runtime_s": round(sec)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta["primary"], indent=2))


if __name__ == "__main__":
    main()
