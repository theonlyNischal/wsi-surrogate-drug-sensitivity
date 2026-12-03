#!/usr/bin/env python
"""
FT step 3 -- full-tile FP32 TANGLE-style slide-RNA pretraining for one (encoder, fold, arm, seed).

Run (server; normally started by ft_04_queue.py, never by hand for primary runs):
  python -I code/ft_03_pretrain.py --encoder uni --fold 0 --arm exposed --seed 1234 \
         --out outputs/ft_server/runs/<run_id> --run-id <run_id>

Protocol (frozen in ft_common.FROZEN; reference TANGLE @ 266a756):
  data      every eligible diagnostic slide (1,123) available; PATIENT-BALANCED sampling: each of the
            735 pool patients contributes one example per epoch, a slide drawn uniformly from the
            patient's eligible slides; 2,048 tiles drawn uniformly WITH replacement from ALL the
            slide's tiles; the ORIGINAL fp32 feature files are read through exact memory maps
  random    stateless counter-based draws keyed by (seed, epoch, patient) for order, slide and
            tiles; model init and dropout from torch.manual_seed(seed) (CUDA generator); no
            DataLoader-worker RNG is used, so the stream is independent of worker count
  model     ABMIL (input -> 1024, gated attention 768) + RNA MLP 4999->4999->4999->1024
  loss      symmetric InfoNCE, temperature 0.01, in-batch negatives
  optimiser AdamW lr 1e-4 (wd 0.01, torch default as in the reference); LinearLR warm-up then
            cosine, created and stepped exactly as the reference (incl. its epoch<=5 rule)
  batch     64, shuffled, last batch kept (12 steps per epoch for 735)
  precision fp32, no autocast, TF32 off, deterministic algorithms; asserted and recorded
  selection after each epoch, the smooth rank of the epoch's training embeddings (eval-mode
            forward of each batch after its step), rounded to 2 decimals; checkpoint saved when it
            strictly exceeds the best so far (best starts at 0) -- the reference rule
  inference the selected checkpoint (reloaded from disk) embeds every eligible slide from ALL its
            tiles, eval mode, fp32, one slide at a time (exact; no chunking, no sampling)

Writes to --out:
  model_best_rank.pt   inference checkpoint: slide + RNA encoder state, epoch, config
  model_last_slide.pt  slide encoder at the last epoch
  train_log.csv        per epoch: loss, raw and rounded rank, lr, time, memory, data wait
  train_emb_selected.npy / train_emb_last.npy (+ _rows.csv)  training embeddings behind the rank
  embeddings.npy + embeddings_index.csv  (1,123 x 1024 float32; slide order of the feature manifest)
  sampling_stats.json  slide draws per patient, tile draws per slide
  run_meta.json        provenance (written last); failure.json on any failure
Exit codes: 0 ok, 1 technical (exception, OOM, I/O), 3 non-finite loss/gradient, 4 config/precision,
5 internal verification failed. The queue never treats a non-zero exit as success.

TEST-ONLY options (--test-*) change the configuration; the run is then marked test_only and must be
written under a 'phase0' or 'localtest' directory. ft_05 rejects any test_only run as a primary result.
"""
import argparse, json, math, os, resource, sys, time, traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ft_common as C  # noqa: E402


class Fail(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


def atomic_save(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_write(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def peak_rss_gb():
    s = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6      # KB -> GB (Linux)
    c = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6
    return round(s, 3), round(c, 3)


def nvsmi_own_mb():
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        for ln in out.strip().splitlines():
            pid, mb = [x.strip() for x in ln.split(",")]
            if int(pid) == os.getpid():
                return int(mb)
    except Exception:
        return None
    return None


def build_cohort(a, cfg):
    fm_path = Path(a.feature_manifest) if a.feature_manifest else C.feature_manifest_path(a.encoder)
    fm = C.load_feature_manifest(a.encoder, fm_path)
    pools_path = C.E4 / f"fold{a.fold}/pools.csv"
    rna_path = C.E4 / f"fold{a.fold}/rna_minmax.npy"
    pools = pd.read_csv(pools_path)
    if len(pools) != 1052 or pools.patient_id.duplicated().any():
        raise Fail(C.EXIT_CONFIG, "pools.csv must list 1,052 unique patients")
    rna = np.load(rna_path)
    if rna.shape != (1052, cfg["n_genes"]) or rna.dtype != np.float32 or not np.isfinite(rna).all():
        raise Fail(C.EXIT_CONFIG, f"RNA {rna.shape} {rna.dtype}")
    if not a.test_slide_limit and (len(fm) != 1123 or set(fm.patient_id) != set(pools.patient_id)):
        raise Fail(C.EXIT_CONFIG, "feature manifest must cover the 1,123 slides of the 1,052 pool-file patients")
    pid_row = {p: i for i, p in enumerate(pools.patient_id)}
    patient_slides = {}
    for s, p in zip(fm.slide, fm.patient_id):
        patient_slides.setdefault(pid_row[p], []).append(s)
    patient_slides = {k: sorted(v) for k, v in patient_slides.items()}
    slide_ntiles = dict(zip(fm.slide, fm.n_tiles.astype(int)))
    member = C.pool_members(pools, a.arm)
    rows = np.flatnonzero(member)
    if a.test_pool_limit:
        rows = rows[: a.test_pool_limit]
    missing = [r for r in rows if r not in patient_slides]
    if missing:
        raise Fail(C.EXIT_CONFIG, f"{len(missing)} pool patients without an eligible slide")
    shuffle = None
    if a.arm == "exposed_shuffled":
        sub, perm = C.shuffle_permutation(pools, a.fold, a.seed)
        rna = rna.copy()
        rna[sub] = rna[sub[perm]]
        shuffle = {"n_shuffled": int(len(sub)), "fixed_points": int((perm == np.arange(len(sub))).sum()),
                   "perm_seed": 10_000 + 100 * a.fold + a.seed, "perm_sha256": C.sha256_bytes(perm.astype(np.int64).tobytes())}
    test = pools.test.to_numpy()
    A = pools.in_exposed_t.to_numpy()
    assign = {"pool_size": int(len(rows)), "n_test_in_pool": int(test[rows].sum()),
              "n_halfA_in_pool": int(A[rows].sum()), "n_halfB_in_pool": int((test & ~A)[rows].sum()),
              "pool_rows_sha256": C.sha256_bytes(np.asarray(rows, np.int64).tobytes())}
    if assign["n_halfB_in_pool"] != 0:
        raise Fail(C.EXIT_CONFIG, "half-B test patient in a pretraining pool")
    if a.arm == "disjoint" and assign["n_test_in_pool"] != 0:
        raise Fail(C.EXIT_CONFIG, "test patient in the disjoint pool")
    if a.arm != "disjoint" and assign["n_test_in_pool"] != int(A.sum()) and not a.test_pool_limit:
        raise Fail(C.EXIT_CONFIG, "exposed pool must contain exactly half A")
    return {"fm": fm, "fm_path": fm_path, "pools": pools, "pools_path": pools_path, "rna": rna, "rna_path": rna_path,
            "rows": rows, "patient_slides": patient_slides, "slide_ntiles": slide_ntiles, "shuffle": shuffle, "assign": assign}


def main(a):
    t0 = time.monotonic()                     # durations: monotonic (wall clock can jump, e.g. WSL)
    out = Path(a.out).resolve()
    cfg = dict(C.FROZEN)
    overrides = {k: v for k, v in {"epochs": a.test_epochs, "batch": a.test_batch, "n_tokens": a.test_tokens}.items() if v}
    cfg.update(overrides)
    test_only = bool(overrides or a.test_pool_limit or a.test_slide_limit or a.stop_after_epoch is not None
                     or a.resume or a.save_epoch_embeddings or a.device == "cpu")
    if test_only and not ("phase0" in out.parts or "ft_localtest" in out.parts):
        raise Fail(C.EXIT_CONFIG, "test-only options require an output under .../phase0/ or outputs/ft_localtest/")
    benchmark = "phase0" in out.parts and not test_only
    if not test_only and not ("runs" in out.parts or benchmark):
        raise Fail(C.EXIT_CONFIG, "frozen-config runs must be written under outputs/ft_server/runs/ or .../phase0/")
    if a.resume is None and out.exists() and any(out.iterdir()):
        raise Fail(C.EXIT_CONFIG, f"output directory not empty (never overwritten): {out}")
    out.mkdir(parents=True, exist_ok=True)

    prec = C.set_precision(deterministic=True)
    code = C.code_version()
    try:
        C.assert_server_tmpdir(code)
    except RuntimeError as e:
        raise Fail(C.EXIT_CONFIG, str(e))
    if not code["clean"] and not test_only:
        raise Fail(C.EXIT_CONFIG, f"code tree not clean: {code}")
    dev = torch.device(a.device)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise Fail(C.EXIT_CONFIG, "CUDA not available")
        if torch.cuda.device_count() != 1:
            raise Fail(C.EXIT_CONFIG, f"expected exactly one visible GPU (set CUDA_VISIBLE_DEVICES), saw {torch.cuda.device_count()}")
        env = C.env_record(dev)
        if a.expect_gpu_uuid and a.expect_gpu_uuid not in (os.environ.get("CUDA_VISIBLE_DEVICES", ""), env.get("gpu_uuid", "")) \
                and a.expect_gpu_uuid.replace("GPU-", "") not in env.get("gpu_uuid", ""):
            raise Fail(C.EXIT_CONFIG, f"GPU {env.get('gpu_uuid')} is not the designated {a.expect_gpu_uuid}")
    else:
        env = C.env_record(None)

    co = build_cohort(a, cfg)
    rows, rna = co["rows"], co["rna"]
    d_in = C.INPUT_DIM[a.encoder]
    if not test_only and len(rows) != cfg["pool_size"]:
        raise Fail(C.EXIT_CONFIG, f"pool size {len(rows)} != {cfg['pool_size']}")
    steps = math.ceil(len(rows) / cfg["batch"])

    torch.manual_seed(a.seed)
    wsi, rnae = C.ABMIL(d_in=d_in).to(dev), C.RNAMLP().to(dev)
    params = list(wsi.parameters()) + list(rnae.parameters())
    if any(p.dtype != torch.float32 for p in params):
        raise Fail(C.EXIT_CONFIG, "parameters not float32")
    opt, warm, cos = C.build_optim(params, steps, cfg)

    log, best, best_epoch, start_epoch = [], 0.0, None, 0
    best_state = None
    slide_draws, tile_draws = {}, {}
    if a.resume:
        st = torch.load(a.resume, map_location="cpu", weights_only=False)
        wsi.load_state_dict(st["wsi"]); rnae.load_state_dict(st["rna"])
        opt.load_state_dict(st["opt"]); warm.load_state_dict(st["warm"]); cos.load_state_dict(st["cos"])
        torch.set_rng_state(st["rng_cpu"])
        if dev.type == "cuda":
            torch.cuda.set_rng_state(st["rng_cuda"])
        log, best, best_epoch, start_epoch = st["log"], st["best"], st["best_epoch"], st["epoch"] + 1
        slide_draws, tile_draws = st["slide_draws"], st["tile_draws"]
        best_state = st.get("best_state")

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    emb_dir = out / "epoch_emb"
    if a.save_epoch_embeddings:
        emb_dir.mkdir(exist_ok=True)
    nvsmi_peak = None
    for ep in range(start_epoch, cfg["epochs"]):
        te0, ep_loss, wait = time.monotonic(), 0.0, 0.0
        plan = C.EpochPlan(a.seed, ep, rows, co["patient_slides"], co["slide_ntiles"], cfg["n_tokens"])
        dl = DataLoader(C.EpochDataset(plan, a.encoder, rna), batch_size=cfg["batch"], shuffle=False, drop_last=False,
                        num_workers=a.workers, collate_fn=C.collate, pin_memory=dev.type == "cuda",
                        prefetch_factor=2 if a.workers else None)
        embs, erows, nb = [], [], 0
        tw = time.monotonic()
        for x, r, prow, pslide in dl:
            wait += time.monotonic() - tw
            if x.dtype != torch.float32 or r.dtype != torch.float32:
                raise Fail(C.EXIT_CONFIG, f"input dtype {x.dtype}/{r.dtype}")
            x, r = x.to(dev, non_blocking=True), r.to(dev, non_blocking=True)
            wsi.train(); rnae.train()
            ze, zr = wsi(x), rnae(r)
            if ze.dtype != torch.float32:
                raise Fail(C.EXIT_CONFIG, "activations not float32")
            loss = C.info_nce_sym(ze, zr, cfg["temperature"])
            if not torch.isfinite(loss):
                raise Fail(C.EXIT_NONFINITE, f"non-finite loss at epoch {ep} batch {nb}")
            opt.zero_grad()
            loss.backward()
            gn = torch.norm(torch.stack([p.grad.norm() for p in params if p.grad is not None]))
            if not torch.isfinite(gn):
                raise Fail(C.EXIT_NONFINITE, f"non-finite gradient at epoch {ep} batch {nb}")
            opt.step()
            C.scheduler_step(ep, warm, cos, cfg)
            ep_loss += loss.item()
            wsi.eval()
            with torch.no_grad():
                embs.append(wsi(x).cpu())
            erows += prow
            for pr, s in zip(prow, pslide):
                slide_draws.setdefault(int(pr), {}).setdefault(s, 0)
                slide_draws[int(pr)][s] += 1
                tile_draws[s] = tile_draws.get(s, 0) + cfg["n_tokens"]
            nb += 1
            tw = time.monotonic()
        if nb != steps or len(erows) != len(rows):
            raise Fail(C.EXIT_VERIFY, f"epoch {ep}: {nb} steps / {len(erows)} examples")
        E = torch.cat(embs)
        rank_raw = C.smooth_rank(E)
        rank_sel = C.rank_for_selection(rank_raw)
        rec = {"epoch": ep, "loss_mean": ep_loss / steps, "loss_sum": ep_loss, "rank_raw": rank_raw, "rank_sel": rank_sel,
               "lr_end": opt.param_groups[0]["lr"], "sec": time.monotonic() - te0, "data_wait_sec": wait,
               "peak_alloc_gb": torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == "cuda" else None,
               "peak_reserved_gb": torch.cuda.max_memory_reserved(dev) / 1e9 if dev.type == "cuda" else None,
               "saved": False}
        if dev.type == "cuda" and (ep == start_epoch or ep % 10 == 0):
            mb = nvsmi_own_mb()
            nvsmi_peak = max(nvsmi_peak or 0, mb or 0) or None
        if a.save_epoch_embeddings:
            np.save(emb_dir / f"ep{ep:03d}.npy", E.numpy())
        if rank_sel > best:
            best, best_epoch, rec["saved"] = rank_sel, ep, True
            best_state = {"wsi": {k: v.detach().cpu().clone() for k, v in wsi.state_dict().items()},
                          "rna": {k: v.detach().cpu().clone() for k, v in rnae.state_dict().items()}}
            atomic_save({**best_state, "epoch": ep, "rank_sel": rank_sel, "rank_raw": rank_raw, "config": cfg,
                         "encoder": a.encoder, "d_in": d_in, "arch": "ft_common.ABMIL+RNAMLP"}, out / "model_best_rank.pt")
            np.save(out / "train_emb_selected.npy", E.numpy())
            pd.DataFrame({"row": erows}).to_csv(out / "train_emb_selected_rows.csv", index=False)
        log.append(rec)
        print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
        atomic_write(out / "progress.json", json.dumps({"epoch": ep, "epochs": cfg["epochs"], "best_epoch": best_epoch,
                                                        "time": time.time(), "pid": os.getpid()}) + "\n")
        if a.stop_after_epoch is not None and ep == a.stop_after_epoch:
            st = {"wsi": wsi.state_dict(), "rna": rnae.state_dict(), "opt": opt.state_dict(), "warm": warm.state_dict(),
                  "cos": cos.state_dict(), "rng_cpu": torch.get_rng_state(),
                  "rng_cuda": torch.cuda.get_rng_state() if dev.type == "cuda" else None,
                  "epoch": ep, "best": best, "best_epoch": best_epoch, "log": log,
                  "slide_draws": slide_draws, "tile_draws": tile_draws, "best_state": best_state}
            atomic_save(st, out / f"train_state_ep{ep:03d}.pt")
            atomic_save({"wsi": wsi.state_dict(), "rna": rnae.state_dict()}, out / f"weights_ep{ep:03d}.pt")
            print(f"STOPPED after epoch {ep} (test-only training-state checkpoint written)")
            return C.EXIT_OK
    np.save(out / "train_emb_last.npy", E.numpy())
    pd.DataFrame({"row": erows}).to_csv(out / "train_emb_last_rows.csv", index=False)
    atomic_save({"wsi": wsi.state_dict(), "epoch": cfg["epochs"] - 1}, out / "model_last_slide.pt")
    if a.save_final_weights:
        atomic_save({"wsi": wsi.state_dict(), "rna": rnae.state_dict()}, out / "weights_final.pt")
    L = pd.DataFrame(log)
    L.to_csv(out / "train_log.csv", index=False)
    if not np.isfinite(L.loss_mean).all():
        raise Fail(C.EXIT_NONFINITE, "non-finite epoch loss in log")
    # selection recomputed from the log must agree with the saved checkpoint
    recomputed, b = None, 0.0
    for r_ in log:
        if r_["rank_sel"] > b:
            b, recomputed = r_["rank_sel"], r_["epoch"]
    if best_epoch is None or recomputed != best_epoch:
        raise Fail(C.EXIT_VERIFY, f"selected epoch {best_epoch} != recomputed {recomputed}")

    # reload the selected checkpoint from disk into fresh modules; must equal the in-memory copy bitwise
    ck = torch.load(out / "model_best_rank.pt", map_location="cpu", weights_only=False)
    if ck["epoch"] != best_epoch:
        raise Fail(C.EXIT_VERIFY, "checkpoint epoch mismatch")
    m_wsi, m_rna = C.ABMIL(d_in=d_in), C.RNAMLP()
    m_wsi.load_state_dict(ck["wsi"]); m_rna.load_state_dict(ck["rna"])
    for k, v in m_wsi.state_dict().items():
        if not torch.equal(v, best_state["wsi"][k]):
            raise Fail(C.EXIT_VERIFY, f"reloaded slide encoder differs at {k}")
    for k, v in m_rna.state_dict().items():
        if not torch.equal(v, best_state["rna"][k]):
            raise Fail(C.EXIT_VERIFY, f"reloaded RNA encoder differs at {k}")
    m_wsi = m_wsi.to(dev).eval()

    # full-tile inference: every eligible slide, ALL tiles
    fm = co["fm"]
    slides = fm.slide.tolist()[: a.test_slide_limit or None]
    Emb = np.empty((len(slides), cfg["dim"]), np.float32)
    used = np.empty(len(slides), np.int64)
    ti0 = time.monotonic()
    with torch.no_grad():
        for i, s in enumerate(slides):
            x = torch.from_numpy(np.ascontiguousarray(C.open_features(a.encoder, s)))
            if x.shape[0] != co["slide_ntiles"][s]:
                raise Fail(C.EXIT_VERIFY, f"{s}: {x.shape[0]} tiles vs manifest {co['slide_ntiles'][s]}")
            used[i] = x.shape[0]
            Emb[i] = m_wsi(x.to(dev)[None]).cpu().numpy()[0]
        again = [m_wsi(torch.from_numpy(np.ascontiguousarray(C.open_features(a.encoder, s))).to(dev)[None]).cpu().numpy()[0]
                 for s in slides[:3]]
    infer_sec = time.monotonic() - ti0
    if not np.isfinite(Emb).all():
        raise Fail(C.EXIT_NONFINITE, "non-finite slide embedding")
    if not all(np.array_equal(Emb[i], g) for i, g in enumerate(again)):
        raise Fail(C.EXIT_VERIFY, "inference not deterministic on repeat")
    np.save(out / "embeddings.npy", Emb)
    idx = fm.iloc[: len(slides)][["slide", "patient_id", "selected"]].assign(n_tiles_used=used)
    idx.to_csv(out / "embeddings_index.csv", index=False)

    td = np.array(list(tile_draws.values()))
    per_pat = {str(k): v for k, v in slide_draws.items()}
    (out / "sampling_stats.json").write_text(json.dumps({"slide_draws_per_patient": per_pat, "tile_draws_per_slide": tile_draws}) + "\n")
    ram_self, ram_child = peak_rss_gb()
    files = ["model_best_rank.pt", "model_last_slide.pt", "train_log.csv", "train_emb_selected.npy",
             "train_emb_selected_rows.csv", "train_emb_last.npy", "train_emb_last_rows.csv",
             "embeddings.npy", "embeddings_index.csv", "sampling_stats.json"]
    meta = {
        "run_id": a.run_id, "test_only": test_only, "encoder": a.encoder, "fold": a.fold, "arm": a.arm, "seed": a.seed,
        "programme": "FT-phase0-benchmark" if benchmark else ("FT-test" if test_only else "FT-primary"), "allocation": "original", "rna": "minmax", "tiles_train": "all", "tiles_infer": "all",
        "config": cfg, "overrides": overrides, "test_pool_limit": a.test_pool_limit, "test_slide_limit": a.test_slide_limit,
        "resumed_from": str(a.resume) if a.resume else None,
        "code": code, "tangle_reference": C.TANGLE_COMMIT, "precision": prec, "env": env, "workers": a.workers,
        "inputs": {"pools_sha256": C.sha256(co["pools_path"]), "rna_sha256": C.sha256(co["rna_path"]),
                   "feature_manifest_sha256": C.sha256(co["fm_path"]), "slides_csv_sha256": C.sha256(C.PROJ / "manifests/slides.csv"),
                   "frozen_config_sha256": C.sha256_bytes(json.dumps(C.FROZEN, sort_keys=True).encode())},
        "assignment": co["assign"], "shuffle": co["shuffle"],
        "steps_per_epoch": steps, "epochs_run": len(log), "selected_epoch": best_epoch, "selected_rank": best,
        "rank_vector_sha256": C.sha256_bytes(np.array([r_["rank_raw"] for r_ in log]).tobytes()),
        "final_loss_mean": log[-1]["loss_mean"], "final_rank_raw": log[-1]["rank_raw"],
        "sampling": {"slides_drawn": len(tile_draws), "tile_draws_min": int(td.min()), "tile_draws_median": float(np.median(td)),
                     "tile_draws_max": int(td.max()),
                     "patients_with_multiple_slides_drawn": int(sum(len(v) > 1 for v in slide_draws.values()))},
        "inference": {"n_slides": len(slides), "tiles_used_equal_n_tiles": True, "tiles_used_total": int(used.sum()),
                      "seconds": round(infer_sec, 1), "repeat_bitwise_equal": True},
        "resources": {"sec_per_epoch_median": float(np.median([r_["sec"] for r_ in log])),
                      "data_wait_sec_per_epoch_median": float(np.median([r_["data_wait_sec"] for r_ in log])),
                      "peak_alloc_gb": max((r_["peak_alloc_gb"] or 0) for r_ in log) if dev.type == "cuda" else None,
                      "peak_reserved_gb": max((r_["peak_reserved_gb"] or 0) for r_ in log) if dev.type == "cuda" else None,
                      "nvidia_smi_own_peak_mb": nvsmi_peak, "peak_rss_gb_main": ram_self, "peak_rss_gb_workers": ram_child,
                      "runtime_s": round(time.monotonic() - t0)},
        "files_sha256": {f: C.sha256(out / f) for f in files},
    }
    meta["resources"]["disk_bytes"] = int(sum((out / f).stat().st_size for f in files))
    atomic_write(out / "run_meta.json", json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ("run_id", "selected_epoch", "selected_rank", "resources")}, indent=2))
    return C.EXIT_OK


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=["uni", "uni2h"], required=True)
    ap.add_argument("--fold", type=int, choices=range(5), required=True)
    ap.add_argument("--arm", choices=C.ARMS, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--expect-gpu-uuid", default=None)
    ap.add_argument("--feature-manifest", default=None)
    ap.add_argument("--test-epochs", type=int, default=None)
    ap.add_argument("--test-batch", type=int, default=None)
    ap.add_argument("--test-tokens", type=int, default=None)
    ap.add_argument("--test-pool-limit", type=int, default=0)
    ap.add_argument("--test-slide-limit", type=int, default=0)
    ap.add_argument("--stop-after-epoch", type=int, default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--save-epoch-embeddings", action="store_true")
    ap.add_argument("--save-final-weights", action="store_true")
    a = ap.parse_args()
    import signal

    def _term(signum, frame):
        raise SystemExit(f"terminated by signal {signum}")
    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGHUP, _term)
    try:
        code = main(a)
    except Fail as e:
        code = e.code
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "failure.json").write_text(json.dumps({"exit_code": code, "error": str(e), "traceback": traceback.format_exc(),
                                                               "time": time.time()}, indent=2) + "\n")
        print(f"FAILED ({code}): {e}", file=sys.stderr)
    except BaseException as e:  # noqa: BLE001 -- OOM, I/O, KeyboardInterrupt, SIGTERM
        code = C.EXIT_TECHNICAL
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "failure.json").write_text(json.dumps({"exit_code": code, "error": repr(e), "traceback": traceback.format_exc(),
                                                               "time": time.time()}, indent=2) + "\n")
        print(f"FAILED ({code}): {e!r}", file=sys.stderr)
    sys.exit(code)
