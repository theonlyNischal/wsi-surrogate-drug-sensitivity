#!/usr/bin/env python
"""
FT step 5 -- independent verification of one finished run directory (CPU only).

Run:  python -I code/ft_05_verify_run.py --run-dir outputs/ft_server/runs/<run_id> \
            [--manifest outputs/ft_server/queue/run_manifest.csv] [--queue-meta .../queue_meta.json]

A run counts as successful ONLY if this script passes; the trainer's exit code and printed messages
are never sufficient. Checks (each recorded in verified.json):
  meta        run_meta.json present; run_id, encoder, fold, arm, seed equal the manifest row;
              test_only false; config identical to ft_common.FROZEN; no overrides; not resumed
  code        clean code tree; commit equal to the queue's frozen commit
  precision   TF32 off, matmul precision 'highest', deterministic algorithms, no autocast
  gpu         GPU UUID equal to the queue's designated GPU
  inputs      SHA-256 of pools, RNA, feature manifest, slides.csv and frozen config equal to the
              current files (and to the queue's frozen input hashes)
  files       SHA-256 of every output file equal to run_meta
  log         100 epochs 0..99, finite losses and ranks; selected epoch recomputed by the reference
              rule (rounded rank, strict >, best starts at 0) equals run_meta and the checkpoint
  rank        smooth rank recomputed from the saved training embeddings of the selected and last
              epochs equals the logged raw rank (relative tolerance 1e-5)
  assignment  pool rows recomputed from pools.csv: 735, hash equal; disjoint has no test patient;
              exposed arms contain exactly half A and no half B; shuffled = derangement
  embeddings  shape (1,123, 1,024), finite, slide order = feature manifest, tiles used = n_tiles
  checkpoint  loads; float32; both encoders present; epoch = selected; CPU re-embedding of the 3
              smallest slides agrees with the stored GPU embeddings (max abs diff <= 1e-4)
Writes <run-dir>/verified.json; exit 0 on pass, 5 on any failure.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ft_common as C  # noqa: E402

TOL_RANK_REL, TOL_CPU_GPU = 1e-5, 1e-4


def verify(run_dir, row=None, qmeta=None, allow_test=False):
    run_dir = Path(run_dir)
    chk, info = {}, {}

    def ok(name, cond, detail=None):
        chk[name] = bool(cond)
        if detail is not None:
            info[name] = detail
        return bool(cond)

    mp = run_dir / "run_meta.json"
    if not ok("meta_present", mp.exists()):
        return chk, info
    if not ok("no_failure_record", not (run_dir / "failure.json").exists()):
        return chk, info
    m = json.loads(mp.read_text())
    if row is not None:
        ok("meta_identity", all(str(m[k]) == str(row[k]) for k in ("run_id", "encoder", "fold", "arm", "seed")),
           {k: (m.get(k), row[k]) for k in ("run_id", "encoder", "fold", "arm", "seed")})
    ok("not_test_only", allow_test or not m["test_only"])
    if not allow_test:
        ok("config_frozen", m["config"] == C.FROZEN and not m["overrides"] and not m["resumed_from"])
    ok("code_clean", m["code"]["clean"], m["code"])
    if qmeta:
        ok("code_commit_frozen", m["code"]["commit"] == qmeta["code_commit"], (m["code"]["commit"], qmeta["code_commit"]))
        ok("gpu_designated", qmeta["gpu_uuid"] in (m["env"].get("gpu_uuid") or "") or
           (m["env"].get("gpu_uuid") or "").replace("GPU-", "") in qmeta["gpu_uuid"], (m["env"].get("gpu_uuid"), qmeta["gpu_uuid"]))
    p = m["precision"]
    ok("precision", not p["matmul_allow_tf32"] and not p["cudnn_allow_tf32"] and p["float32_matmul_precision"] == "highest"
       and p["deterministic_algorithms"] and p["autocast"] == "none")
    enc, fold, arm, seed = m["encoder"], int(m["fold"]), m["arm"], int(m["seed"])
    cur = {"pools_sha256": C.sha256(C.E4 / f"fold{fold}/pools.csv"), "rna_sha256": C.sha256(C.E4 / f"fold{fold}/rna_minmax.npy"),
           "feature_manifest_sha256": C.sha256(C.feature_manifest_path(enc)),
           "slides_csv_sha256": C.sha256(C.PROJ / "manifests/slides.csv"),
           "frozen_config_sha256": C.sha256_bytes(json.dumps(C.FROZEN, sort_keys=True).encode())}
    ok("inputs_unchanged", all(m["inputs"][k] == v for k, v in cur.items()), {k: m["inputs"][k] == v for k, v in cur.items()})
    if qmeta:
        q = qmeta["inputs"]
        ok("inputs_equal_queue_freeze", m["inputs"]["feature_manifest_sha256"] == q[f"feature_manifest_{enc}"]
           and m["inputs"]["pools_sha256"] == q[f"pools_fold{fold}"] and m["inputs"]["rna_sha256"] == q[f"rna_fold{fold}"])
    bad = [f for f, h in m["files_sha256"].items() if not (run_dir / f).exists() or C.sha256(run_dir / f) != h]
    if not ok("files_sha256", not bad, bad):
        return chk, info

    L = pd.read_csv(run_dir / "train_log.csv")
    n_ep = m["config"]["epochs"]
    ok("log_complete", len(L) == n_ep and (L.epoch.to_numpy() == np.arange(n_ep)).all() and m["epochs_run"] == n_ep)
    ok("log_finite", np.isfinite(L[["loss_mean", "rank_raw", "rank_sel", "lr_end"]].to_numpy()).all())
    best, sel = 0.0, None
    for e, r in zip(L.epoch, L.rank_sel):
        if r > best:
            best, sel = r, int(e)
    ok("selection_rule", sel == m["selected_epoch"] and all(C.rank_for_selection(float(x)) == float(y) for x, y in zip(L.rank_raw, L.rank_sel)), {"recomputed": sel, "meta": m["selected_epoch"]})
    for tag, ep in (("selected", m["selected_epoch"]), ("last", n_ep - 1)):
        E = torch.from_numpy(np.load(run_dir / f"train_emb_{tag}.npy"))
        r = C.smooth_rank(E)
        logged = float(L.loc[L.epoch == ep, "rank_raw"].iloc[0])
        ok(f"rank_recomputed_{tag}", abs(r - logged) <= TOL_RANK_REL * abs(logged), {"recomputed": r, "logged": logged})

    pools = pd.read_csv(C.E4 / f"fold{fold}/pools.csv")
    rows = np.flatnonzero(C.pool_members(pools, arm))
    test, A = pools.test.to_numpy(), pools.in_exposed_t.to_numpy()
    a = m["assignment"]
    lim = m.get("test_pool_limit") or 0
    if lim:                                   # TEST ONLY (reduced pool); never accepted as a primary run
        rows = rows[:lim]
        cond = (len(rows) == a["pool_size"] and C.sha256_bytes(np.asarray(rows, np.int64).tobytes()) == a["pool_rows_sha256"]
                and (test & ~A)[rows].sum() == 0)
        if arm == "disjoint":
            cond &= test[rows].sum() == 0
    else:
        cond = (len(rows) == C.FROZEN["pool_size"] == a["pool_size"]
                and C.sha256_bytes(np.asarray(rows, np.int64).tobytes()) == a["pool_rows_sha256"]
                and (test & ~A)[rows].sum() == 0)
        cond &= (test[rows].sum() == 0) if arm == "disjoint" else (A[rows].sum() == A.sum() and test[rows].sum() == A.sum())
    if arm == "exposed_shuffled":
        sub, perm = C.shuffle_permutation(pools, fold, seed)
        cond &= m["shuffle"]["fixed_points"] == 0 and m["shuffle"]["perm_sha256"] == C.sha256_bytes(perm.astype(np.int64).tobytes())
    else:
        cond &= m["shuffle"] is None
    for tag in ("selected", "last"):
        rr = pd.read_csv(run_dir / f"train_emb_{tag}_rows.csv").row.to_numpy()
        cond &= len(rr) == len(rows) and set(rr) == set(rows)
    ok("assignment", cond)

    fm = C.load_feature_manifest(enc)
    E = np.load(run_dir / "embeddings.npy")
    ix = pd.read_csv(run_dir / "embeddings_index.csv")
    full = not m.get("test_slide_limit")
    ok("embeddings", E.dtype == np.float32 and E.shape == ((len(fm) if full else len(ix)), C.FROZEN["dim"]) and np.isfinite(E).all()
       and (ix.slide.to_numpy() == fm.slide.to_numpy()[: len(ix)]).all()
       and (ix.n_tiles_used.to_numpy() == fm.n_tiles.to_numpy()[: len(ix)]).all())
    if full:
        ok("embeddings_all_slides", len(ix) == 1123 and ix.patient_id.nunique() == 1052)

    ck = torch.load(run_dir / "model_best_rank.pt", map_location="cpu", weights_only=False)
    wsi, rna = C.ABMIL(d_in=C.INPUT_DIM[enc]), C.RNAMLP()
    wsi.load_state_dict(ck["wsi"]); rna.load_state_dict(ck["rna"])
    ok("checkpoint", ck["epoch"] == m["selected_epoch"] and all(v.dtype == torch.float32 for v in list(ck["wsi"].values()) + list(ck["rna"].values())))
    wsi.eval()
    small = np.argsort(ix.n_tiles_used.to_numpy())[:3]
    with torch.no_grad():
        d = max(float(np.abs(wsi(torch.from_numpy(np.ascontiguousarray(C.open_features(enc, ix.slide[i])))[None]).numpy()[0] - E[i]).max())
                for i in small)
    ok("checkpoint_reembed_cpu", d <= TOL_CPU_GPU, {"max_abs_diff": d})
    return chk, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--queue-meta", default=None)
    ap.add_argument("--allow-test", action="store_true", help="Phase 0 benchmark runs only; never for primary results")
    a = ap.parse_args()
    C.set_precision(deterministic=True)
    rd = Path(a.run_dir)
    row = None
    if a.manifest:
        man = pd.read_csv(a.manifest)
        r = man[man.run_id == rd.name]
        if len(r) != 1:
            raise SystemExit(f"{rd.name} not (uniquely) in {a.manifest}")
        row = r.iloc[0].to_dict()
    qmeta = json.loads(Path(a.queue_meta).read_text()) if a.queue_meta else None
    try:
        chk, info = verify(rd, row, qmeta, a.allow_test)
        err = None
    except Exception as e:  # noqa: BLE001 -- any exception is a failed verification
        chk, info, err = {"exception": False}, {}, repr(e)
    passed = bool(chk) and all(chk.values()) and err is None
    res = {"run_id": rd.name, "pass": passed, "checks": chk, "details": info, "error": err,
           "verifier_code": C.code_version(), "run_meta_sha256": C.sha256(rd / "run_meta.json") if (rd / "run_meta.json").exists() else None}
    (rd / "verified.json").write_text(json.dumps(res, indent=2, default=str) + "\n")
    print(json.dumps({"run_id": rd.name, "pass": passed, "failed": [k for k, v in chk.items() if not v], "error": err}))
    sys.exit(0 if passed else C.EXIT_VERIFY)


if __name__ == "__main__":
    main()
