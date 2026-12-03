#!/usr/bin/env python
"""POST-HOC step 2: partner table and the half-A data assembly, with mapping verification. Runs only after the parity
gate (ph01) passed. CPU only.

Writes partners.csv (fold, seed, i, patient_id, partner_id, ER/PAM50 of both, target distance) and assembly_checks.json.
Checks (exit 1 on any failure):
  M1 each (fold, seed) partner map is a derangement of that fold's half-A set and equals the trainer's recorded
     permutation (run_meta.perm_sha256) for both encoders;
  M2 for every encoder, representation and arm, the regenerated prediction rows of half A map to exactly the fold's
     half-A patients in sub order, with run_id = <enc>_<arm>_f<k>_s<seed>;
  M3 the locked per-patient losses of half A equal the losses recomputed from the regenerated predictions.
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ph_lib as L  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

C, F7, E = L.frozen_modules()
for f in ("parity_uni_selected.json", "parity_uni2h_selected.json", "parity_uni_mean.json", "parity_uni2h_mean.json"):
    r = json.loads((L.OUT / f).read_text())
    assert all(r[k] for k in r if k.startswith("G")), f"parity gate not passed: {f}"
cov = pd.read_csv(L.PROJ / "manifests/patient_covariates.csv").set_index("patient_id")
ERN = lambda v: v if v in ("Positive", "Negative") else None
PAMN = lambda v: None if v == "Unknown" or pd.isna(v) else v
rows, fail = [], []
for k in range(5):
    pools, test, Y, V3 = L.fold_targets(C, F7, E, k, "ridge")
    sub = np.flatnonzero(pools.in_exposed_t.to_numpy())
    ids = pools.patient_id.to_numpy()[sub]
    T = Y[sub]
    for s in L.SEEDS:
        sub2, perm = C.shuffle_permutation(pools, k, s)
        ok = np.array_equal(sub, sub2) and sorted(perm) == list(range(len(sub))) and not (perm == np.arange(len(sub))).any()
        h = C.sha256_bytes(perm.astype(np.int64).tobytes())
        for enc in ("uni", "uni2h"):
            m = json.loads((L.PROJ / f"outputs/ft_server_results/runs/{enc}_exposed_shuffled_f{k}_s{s}/run_meta.json").read_text())
            ok &= m["shuffle"]["perm_sha256"] == h
        if not ok:
            fail.append(f"M1 fold {k} seed {s}")
        for i in range(len(sub)):
            j = perm[i]
            rows.append({"fold": k, "seed": s, "i": i, "patient_id": ids[i], "partner_i": int(j), "partner_id": ids[j],
                         "er": cov.loc[ids[i]].er, "er_partner": cov.loc[ids[j]].er,
                         "pam50": cov.loc[ids[i]].pam50, "pam50_partner": cov.loc[ids[j]].pam50,
                         "target_dist": float(np.linalg.norm(T[i] - T[j]) / np.sqrt(L.ND))})
P = pd.DataFrame(rows)
P.to_csv(L.OUT / "partners.csv", index=False)

checks = {"M1_derangements_match_trainer": not any(f.startswith("M1") for f in fail)}
# M2 (unchanged): half-A rows of the primary setting map to the fold's half-A patients in sub order, with the right run_id
m2 = True
for enc in ("uni", "uni2h"):
    for rep in ("selected", "mean"):
        idx = pd.read_csv(L.OUT / f"index_{enc}_{rep}.csv")
        for k in range(5):
            pools = pd.read_csv(C.E4 / f"fold{k}/pools.csv")
            ids = pools.patient_id.to_numpy()[np.flatnonzero(pools.in_exposed_t.to_numpy())]
            for arm in ("disjoint", "exposed", "exposed_shuffled"):
                for s in L.SEEDS:
                    sel = ((idx.fold == k) & (idx.constructor == "ridge") & (idx.model == "image") & (idx.train == "all")
                           & (idx.arm == arm) & (idx.seed == s) & (idx.half == "A")).to_numpy()
                    blk = idx[sel]
                    m2 &= (blk.patient_id.to_numpy() == ids).all() and (blk.run_id == f"{enc}_{arm}_f{k}_s{s}").all()
checks["M2_prediction_rows_map_to_half_A_in_sub_order_and_run_id"] = bool(m2)

# M3 (Amendment 3): exact prediction identity, independent identifier checks, coverage; recomputation as a diagnostic
import hashlib  # noqa: E402
man = pd.read_csv(L.PROJ / "outputs/ft_server_results/queue/run_manifest.csv").set_index("run_id")
ident, idok, cover, diag = True, True, True, {}
for enc in ("uni", "uni2h"):
    for rep in ("selected", "mean"):
        bl = pd.read_csv(L.OUT / f"blocks_{enc}_{rep}.csv")
        idx = pd.read_csv(L.OUT / f"index_{enc}_{rep}.csv")
        Pr = np.load(L.OUT / f"predictions_{enc}_{rep}.npy")
        lk = pd.read_csv(L.PROJ / f"outputs/ft_server_results/analysis/{enc}_{rep}/patient_loss.csv")
        exp = {(f, r, t, c, m) for f in range(5) for r in man[(man.encoder == enc) & (man.fold == f)].index
               for t in ("all", "common") for c in ("ridge", "knn") for m in ("image", "combined")}
        got = [(int(b.fold), b.run_id, b.train, b.constructor, b.model) for b in bl.itertuples()]
        cov_ok = len(got) == 360 and len(set(got)) == 360 and set(got) == exp
        cover &= cov_ok
        contiguous = (bl.start.to_numpy()[1:] == bl.end.to_numpy()[:-1]).all() and bl.start.iloc[0] == 0 and bl.end.iloc[-1] == len(idx) == len(Pr)
        cover &= bool(contiguous)
        ident &= Pr.dtype == np.float64 and Pr.ndim == 2 and Pr.shape[1] == L.ND
        maxd, ndiff, nfin, nval = 0.0, 0, True, 0
        ycache = {}
        for b in bl.itertuples():
            sl = np.ascontiguousarray(Pr[b.start:b.end])
            ident &= hashlib.sha256(sl.tobytes()).hexdigest() == b.sha256_captured and b.dtype == "float64" \
                and b.shape == f"{b.end - b.start}x{L.ND}" and b.representation == rep
            rows = idx.iloc[b.start:b.end]
            m = man.loc[b.run_id]
            key = (int(b.fold), b.constructor, b.train)
            if key not in ycache:
                ycache[key] = L.targets_for(C, F7, E, *key)
            pools, test, Y = ycache[key]
            idok &= (m.encoder == enc and int(m.fold) == b.fold and m.arm == b.arm and int(m.seed) == b.seed
                     and (rows.run_id == b.run_id).all() and (rows.fold == b.fold).all() and (rows.arm == b.arm).all()
                     and (rows.seed == b.seed).all() and (rows.constructor == b.constructor).all()
                     and (rows.model == b.model).all() and (rows.train == b.train).all()
                     and (rows.patient_id.to_numpy() == pools.patient_id.to_numpy()[test]).all()
                     and (rows.half.to_numpy() == np.where(pools.in_exposed_t.to_numpy()[test], "A", "B")).all())
            ref = lk.loss.to_numpy()[b.start:b.end]
            rec = ((Y[test] - sl) ** 2).mean(1)
            nfin &= bool(np.isfinite(sl).all() and np.isfinite(rec).all() and np.isfinite(ref).all())
            d = np.abs(rec - ref); maxd = max(maxd, float(d.max())); ndiff += int((d > 0).sum()); nval += len(d)
        assert (idx.patient_id.to_numpy() == lk.patient_id.to_numpy()).all() and (idx.run_id == lk.run_id).all()
        diag[f"{enc}_{rep}"] = {"blocks": len(bl), "coverage_ok": bool(cov_ok and contiguous), "loss_values": nval,
                                "loss_values_differing": ndiff, "max_abs_diff": maxd, "all_finite": nfin}
checks["M3a_saved_predictions_bitwise_identical_to_captured_sha256"] = bool(ident)
checks["M3b_block_identifiers_patient_order_fold_arm_seed_target_model_train_rep_shape_dtype"] = bool(idok)
checks["M3c_complete_coverage_360_blocks_per_combination_1440_total"] = bool(cover)
checks["M3d_recompute_within_documented_bound_1e-12_and_finite"] = bool(all(v["max_abs_diff"] <= 1e-12 and v["all_finite"] for v in diag.values()))
checks["M3_numerical_diagnostic_recompute_vs_locked_losses"] = diag
checks["n_half_A"] = int(P[P.seed == 1234].shape[0])
checks["n_partner_rows"] = len(P)
(L.OUT / "assembly_checks.json").write_text(json.dumps(checks, indent=1) + "\n")
print(json.dumps(checks))
if not all(v for k, v in checks.items() if k.startswith("M") and isinstance(v, bool)):
    print("ASSEMBLY CHECK FAILED -- stopping", fail); sys.exit(1)
print("ASSEMBLY CHECKS PASSED")
