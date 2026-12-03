#!/usr/bin/env python
"""POST-HOC step 1: regenerate the out-of-fold per-drug predictions with the UNCHANGED locked ft_07.losses_for (fc38550)
and require exact parity with the locked per-patient losses. CPU only.

  CUDA_VISIBLE_DEVICES= .venv/bin/python -I posthoc/POSTHOC_2026-12-02_shuffled_partner/ph01_predictions.py
Capture: the module-level ridge / combined of e3_02 are wrapped (losses_for imports them at call time); the wrapper
returns the original result unchanged and stores the prediction matrix. Each captured matrix is matched to the block of
rows that losses_for appends for that (fold, train, constructor, run, model), in order.
Gates (exit 1 on any failure, nothing is relaxed):
  G1 the returned per-patient table is byte-identical to the locked patient_loss.csv when written the same way;
  G2 the per-patient losses recomputed from the captured predictions and independently rebuilt targets equal the
     locked losses exactly;
  G3 every block maps to one run of the manifest with the right encoder, fold, arm and seed; the patient order is the
     fold's test patients; half labels equal in_exposed_t.
Outputs: predictions_<enc>_<rep>.npy (rows aligned with index_<enc>_<rep>.csv), parity_<enc>_<rep>.json.
"""
import hashlib, io, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ph_lib as L  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

C, F7, E = L.frozen_modules()
import threadpoolctl  # noqa: E402
_thr = {x["internal_api"]: x["num_threads"] for x in threadpoolctl.threadpool_info()}
assert _thr.get("openblas") == 4 and _thr.get("openmp", 4) == 4, f"thread environment differs from the locked run: {_thr}"
CAP = []
_r, _c = E.ridge, E.combined


DEPTH = [0]                                     # capture outermost calls only: combined() calls ridge() (Amendment 2)


def ridge_w(*a, **k):
    DEPTH[0] += 1
    try:
        out = _r(*a, **k)
    finally:
        DEPTH[0] -= 1
    if DEPTH[0] == 0:
        CAP.append(("image", np.array(out[0], copy=True)))
    return out


def combined_w(*a, **k):
    DEPTH[0] += 1
    try:
        out = _c(*a, **k)
    finally:
        DEPTH[0] -= 1
    if DEPTH[0] == 0:
        CAP.append(("combined", np.array(out[0], copy=True)))
    return out


E.ridge, E.combined = ridge_w, combined_w
RR = L.PROJ / "outputs/ft_server_results"
AN = RR / "analysis"
L.OUT.mkdir(parents=True, exist_ok=True)
fail = []
man = pd.read_csv(RR / "queue/run_manifest.csv").set_index("run_id")
for enc in ("uni", "uni2h"):
    for rep in ("selected", "mean"):
        t0 = time.time(); CAP.clear()
        rows = F7.check_complete(RR, enc)
        Lt, _ = F7.losses_for(RR, rows, rep)
        locked = AN / f"{enc}_{rep}/patient_loss.csv"
        buf = io.StringIO(); Lt.to_csv(buf, index=False)
        g1 = buf.getvalue().encode() == locked.read_bytes()
        # blocks: consecutive rows with the same (fold, constructor, model, train, run_id), in append order
        key = ["fold", "train", "constructor", "run_id", "model"]
        starts = np.flatnonzero(np.r_[True, (Lt[key].iloc[1:].to_numpy() != Lt[key].iloc[:-1].to_numpy()).any(1)])
        ends = np.r_[starts[1:], len(Lt)]
        g2, g3, P_all = True, True, np.empty((len(Lt), L.ND))
        blocks_rec = []
        if len(starts) != len(CAP):
            fail.append(f"{enc}/{rep}: {len(starts)} blocks vs {len(CAP)} captured predictions"); g2 = g3 = False
        cache = {}
        for (a, b), (mod, P) in zip(zip(starts, ends), CAP):
            blk = Lt.iloc[a:b]
            r0 = blk.iloc[0]
            if mod != r0.model or P.shape != (b - a, L.ND):
                g3 = False; break
            m = man.loc[r0.run_id]
            g3 &= (m.encoder, m.arm, int(m.fold), int(m.seed)) == (enc, r0.arm, int(r0.fold), int(r0.seed))
            ck = (int(r0.fold), r0.constructor, r0.train)
            if ck not in cache:
                pools, test, Y, V3 = L.fold_targets(C, F7, E, int(r0.fold), r0.constructor)
                if r0.train == "common":           # ft_07 standardises on the common-set training patients for 'common'
                    trn = ~test & pools.in_common.to_numpy()
                    T = pd.read_csv(F7.TARGETS / f"{r0.constructor}_ln_ic50_fold{int(r0.fold)}.csv", index_col=0).loc[pools.patient_id]
                    el = pd.read_csv(F7.ELIG).set_index("DRUG_ID").eligible
                    cols = el.reindex(T.columns.astype(int)).fillna(False).to_numpy().astype(bool)
                    Y = E.standardise(T.to_numpy()[:, cols], trn)
                cache[ck] = (pools, test, Y)
            pools, test, Y = cache[ck]
            g3 &= (blk.patient_id.to_numpy() == pools.patient_id.to_numpy()[test]).all()
            g3 &= (blk.half.to_numpy() == np.where(pools.in_exposed_t.to_numpy()[test], "A", "B")).all()
            g2 &= np.array_equal(((Y[test] - P) ** 2).mean(1), blk.loss.to_numpy())
            P_all[a:b] = P
            blocks_rec.append({"block": len(blocks_rec), "start": int(a), "end": int(b), "run_id": r0.run_id, "fold": int(r0.fold),
                               "arm": r0.arm, "seed": int(r0.seed), "constructor": r0.constructor, "model": mod, "train": r0.train,
                               "representation": rep, "n_rows": int(b - a), "shape": f"{P.shape[0]}x{P.shape[1]}", "dtype": str(P.dtype),
                               "c_contiguous": bool(P.flags["C_CONTIGUOUS"]),
                               "sha256_captured": hashlib.sha256(np.ascontiguousarray(P).tobytes()).hexdigest()})
        res = {"encoder": enc, "representation": rep, "rows": len(Lt), "blocks": int(len(starts)), "captured": len(CAP),
               "G1_byte_identical_to_locked_patient_loss": bool(g1), "G2_losses_from_captured_predictions_exact": bool(g2),
               "G3_block_mapping_run_fold_arm_seed_patients_half": bool(g3),
               "locked_patient_loss_sha256": hashlib.sha256(locked.read_bytes()).hexdigest(), "seconds": round(time.time() - t0)}
        print(json.dumps(res), flush=True)
        (L.OUT / f"parity_{enc}_{rep}.json").write_text(json.dumps(res, indent=1) + "\n")
        if not (g1 and g2 and g3):
            fail.append(f"{enc}/{rep}: G1 {g1} G2 {g2} G3 {g3}")
            continue
        np.save(L.OUT / f"predictions_{enc}_{rep}.npy", P_all)
        pd.DataFrame(blocks_rec).to_csv(L.OUT / f"blocks_{enc}_{rep}.csv", index=False)   # Amendment 3: hashes at capture
        Lt.drop(columns=[c for c in Lt.columns if c.startswith("loss_")]).to_csv(L.OUT / f"index_{enc}_{rep}.csv", index=False)
if fail:
    print("PARITY GATE FAILED -- stopping:", fail); sys.exit(1)
print("PARITY GATE PASSED for all encoder x representation combinations")
