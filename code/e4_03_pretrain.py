#!/usr/bin/env python
"""
E4 Step 3 -- TANGLE-style aggregator pretraining on one pool (RQ3, proposal §8.4).

Run:  python code/e4_03_pretrain.py --fold 0 --arm common|disjoint|exposed|exposed_shuffled [--epochs 100]
                                    [--seed 1234] [--amp bf16|none] [--rna z|minmax]

Recipe follows the public TANGLE code (github.com/mahmoodlab/TANGLE: train_tangle.py,
core/models/mmssl.py, core/models/abmil.py, core/loss/tangle_loss.py) and the released
BRCA config.json:
  slide encoder  ABMIL: pre_attn Linear-LN-GELU-Dropout(0.1) x2 (1024), gated attention
                 hidden 768 with Dropout(0.25) on both branches, softmax over tiles, sum
  RNA encoder    MLP 4999 -> 4999 -> 4999 -> 1024: Linear-LN-ReLU-Dropout(0.2) x2, Linear
  loss           symmetric InfoNCE on L2-normalised embeddings, temperature 0.01,
                 negatives = the rest of the batch
  optimiser      AdamW lr 1e-4 with PyTorch default weight decay (0.01): the repo passes
                 only lr, so the config's 1e-4 weight decay is not applied there either
  schedule       LinearLR warm-up (start factor 1e-5, 5 epochs of steps), then cosine to
                 1e-8; stepped exactly as in the repo (warm-up scheduler while epoch <= 5)
  batch          64 slides, shuffled, last batch kept; 2,048 tiles per slide drawn with
                 replacement each step
  selection      checkpoint with the highest smooth rank of the epoch's training
                 embeddings (eval-mode forward of each batch), as in the repo
Departures (recorded): tiles drawn from the 4,096-tile cache (E4 Step 1), not all tiles;
one slide per patient (TANGLE used every diagnostic slide); bf16 autocast by default to fit
8 GB (the config lists bfloat16, the repo code runs fp32), with activation checkpointing
in chunks of 8 slides (same model and loss; dropout masks are drawn per chunk, so runs are
not bit-identical to an unchunked pass); RNA from E4 Step 2 (training-only
gene selection and scaling), not TANGLE's shipped RNA files.

Control arm exposed_shuffled: the exposed pool, with RNA permuted among the substituted test
patients only (a derangement), so their slides and the same RNA values are present but no
correct slide-RNA pair.

After training, embeds all 1,052 slides with the selected checkpoint (eval mode, every
cached tile) and runs an ER sanity check: logistic regression fitted on the fold's training
patients, AUC on the test fold (and on its exposed / not-exposed halves).

Allocation re-draws (E4 Step 8): --exp-dir points to another experiment directory (e.g.
outputs/e4/redraw_1) whose fold<k>/pools.csv holds a different allocation. Pools are read from
and runs written to that directory; RNA is always read from the original outputs/e4/fold<k>/,
so preprocessing is identical to the original experiment. Default: outputs/e4 (unchanged).

Writes to <exp-dir>/fold<k>/<arm>_s<seed>/:
  model_best_rank.pt, model_last.pt, train_log.csv, embeddings.csv, run_meta.json

Second tile encoder (UNI2-h smoke test, approved 26-27 Nov 2026): --features uni2h reads the
separate cache outputs/e4_uni2h/cache/ (E4 Step 1 --features uni2h, 1,536-d tiles) and requires an
--exp-dir other than outputs/e4 (default outputs/e4_uni2h). The ONLY model change is the input width
of the first pre-attention layer (Linear 1536 -> 1024); hidden size, attention, RNA encoder, loss,
optimiser, schedule, epochs, batch, tokens and checkpoint rule are unchanged, and RNA is read from the
original outputs/e4/fold<k>/ as before. With uni2h the run stops on a non-finite loss, and run_meta
records the SHA-256 of pools, RNA and cache. --dry-run N (uni2h only): N optimiser steps, then
checks finite loss and gradients, parameter change, checkpoint save + reload (identical outputs),
and peak memory; writes <exp-dir>/dryrun/<run>/dryrun.json and exits. Defaults are unchanged.
"""

import argparse, hashlib, json, subprocess, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset

PROJ = Path(__file__).resolve().parents[1]
CACHE = PROJ / "outputs/e4/cache"
COVARIATES = PROJ / "manifests/patient_covariates.csv"
CFG = {"dim": 1024, "attn_hidden": 768, "n_genes": 4999, "temperature": 0.01, "lr": 1e-4,
       "end_lr": 1e-8, "warmup_epochs": 5, "warmup_start_factor": 1e-5, "batch": 64,
       "n_tokens": 2048, "weight_decay": 0.01}
CHUNK = 8                                                   # slides per checkpoint segment


def code_version():
    def git(*a):
        return subprocess.run(["git", *a], cwd=PROJ, capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", "code"))}


# ── model (TANGLE MMSSL, ABMIL + MLP) ───────────────────────────────────────

class ABMIL(nn.Module):
    def __init__(self, d=CFG["dim"], h=CFG["attn_hidden"], d_in=None):
        super().__init__()
        self.pre_attn = nn.Sequential(nn.Linear(d if d_in is None else d_in, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.1),
                                      nn.Linear(d, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.1))
        self.attention_a = nn.Sequential(nn.Linear(d, h), nn.Tanh(), nn.Dropout(0.25))
        self.attention_b = nn.Sequential(nn.Linear(d, h), nn.Sigmoid(), nn.Dropout(0.25))
        self.attention_c = nn.Linear(h, 1)

    def _embed(self, x):                                    # x: (B, N, d)
        e = self.pre_attn(x)
        a = F.softmax(self.attention_c(self.attention_a(e) * self.attention_b(e)), dim=1)
        return (e * a).sum(1)

    def forward(self, x, chunk=CHUNK):
        """Training: activation checkpointing in chunks of slides. Attention is within each
        slide, so the computation is the same as one pass; dropout masks are drawn per chunk
        and replayed exactly in the backward recompute."""
        if not (self.training and torch.is_grad_enabled()):
            return self._embed(x)
        return torch.cat([checkpoint(self._embed, x[i:i + chunk], use_reentrant=False)
                          for i in range(0, len(x), chunk)])


class RNAMLP(nn.Module):
    def __init__(self, g=CFG["n_genes"], out=CFG["dim"]):
        super().__init__()
        blk = lambda: [nn.Linear(g, g), nn.LayerNorm(g), nn.ReLU(), nn.Dropout(0.2)]
        self.blocks = nn.Sequential(nn.Sequential(*blk()), nn.Sequential(*blk()), nn.Linear(g, out))

    def forward(self, x):
        return self.blocks(x)


def info_nce_sym(q, k, t):
    q, k = F.normalize(q.float(), dim=-1), F.normalize(k.float(), dim=-1)
    logits, y = q @ k.T, torch.arange(len(q), device=q.device)
    return 0.5 * F.cross_entropy(logits / t, y) + 0.5 * F.cross_entropy(logits.T / t, y)


def smooth_rank(E, eps=1e-7):
    s = torch.linalg.svdvals(E)
    p = s / s.sum() + eps
    p = p[: E.shape[1]]
    return float(torch.exp(-(p * p.log()).sum()))


# ── data ────────────────────────────────────────────────────────────────────

class PoolData(Dataset):
    def __init__(self, rows, n_cached, rna, n_tokens, cache=CACHE):
        self.rows, self.n_cached, self.rna, self.n_tokens, self.cache = rows, n_cached, rna, n_tokens, cache
        self.tiles = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.tiles is None:                              # open the memmap inside each worker
            self.tiles = np.load(self.cache / "tiles_fp16.npy", mmap_mode="r")
        r = self.rows[i]
        idx = np.sort(np.random.randint(0, self.n_cached[r], self.n_tokens))
        return torch.from_numpy(np.ascontiguousarray(self.tiles[r, idx])), torch.from_numpy(self.rna[r])


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def dry_run(n_steps, dl, wsi, rnae, opt, amp, dev, out, d_in):
    """UNI2-h technical check only: finite loss/gradients, parameters move, checkpoint round trip."""
    out.mkdir(parents=True, exist_ok=True)
    w0 = {k: v.detach().clone() for k, v in wsi.state_dict().items()}
    torch.cuda.reset_peak_memory_stats()
    losses, grad_ok, step = [], True, 0
    while step < n_steps:
        for x, r in dl:
            x, r = x.to(dev, non_blocking=True), r.to(dev, non_blocking=True)
            wsi.train(); rnae.train()
            with torch.autocast(**amp):
                loss = info_nce_sym(wsi(x), rnae(r), CFG["temperature"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            g = [p.grad for p in list(wsi.parameters()) + list(rnae.parameters()) if p.grad is not None]
            grad_ok &= all(torch.isfinite(q).all().item() for q in g) and sum(q.abs().sum().item() for q in g) > 0
            opt.step()
            losses.append(loss.item()); step += 1
            if step >= n_steps:
                break
    moved = max((wsi.state_dict()[k].float() - w0[k].float()).abs().max().item() for k in w0)
    torch.save(wsi.state_dict(), out / "model_dryrun.pt")
    re = ABMIL(d_in=d_in).to(dev); re.load_state_dict(torch.load(out / "model_dryrun.pt")); re.eval(); wsi.eval()
    with torch.no_grad():
        diff = (re(x[:2].float()) - wsi(x[:2].float())).abs().max().item()
    res = {"steps": step, "batch_shape": list(x.shape), "rna_shape": list(r.shape), "losses": losses,
           "all_losses_finite": bool(np.isfinite(losses).all()), "grads_finite_and_nonzero": bool(grad_ok),
           "max_param_change": moved, "checkpoint_reload_max_abs_diff": diff,
           "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
    res["pass"] = res["all_losses_finite"] and res["grads_finite_and_nonzero"] and moved > 0 and diff == 0.0
    (out / "dryrun.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return res


def worker_seed(wid):
    np.random.seed((torch.initial_seed() + wid) % 2**32)


# ── main ────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--arm", choices=["common", "disjoint", "exposed", "exposed_shuffled"], required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--amp", choices=["bf16", "none"], default="bf16")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--rna", choices=["z", "minmax"], default="z")
    ap.add_argument("--exp-dir", default=None,
                    help="experiment directory holding fold<k>/pools.csv (relative to the project root); "
                         "default outputs/e4, or outputs/e4_uni2h with --features uni2h")
    ap.add_argument("--features", choices=["uni", "uni2h"], default="uni")
    ap.add_argument("--dry-run", type=int, default=0, help="uni2h only: N optimiser steps of technical checks, then exit")
    a = ap.parse_args()
    t0 = time.time()
    uni2h = a.features == "uni2h"
    if a.exp_dir is None:
        a.exp_dir = "outputs/e4_uni2h" if uni2h else "outputs/e4"
    exp = (PROJ / a.exp_dir).resolve()
    if uni2h and exp == (PROJ / "outputs/e4").resolve():
        raise SystemExit("--features uni2h must not write to outputs/e4")
    if a.dry_run and not uni2h:
        raise SystemExit("--dry-run is for --features uni2h only")
    cache = PROJ / "outputs/e4_uni2h/cache" if uni2h else CACHE
    d_in = 1536 if uni2h else None
    fdir = exp / f"fold{a.fold}"
    rna_dir = PROJ / f"outputs/e4/fold{a.fold}"                  # original preprocessing, always
    out = fdir / (f"{a.arm}_s{a.seed}" + ("_minmax" if a.rna == "minmax" else ""))
    if a.dry_run:
        out = exp / "dryrun" / f"fold{a.fold}_{out.name}"
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda")

    index = pd.read_csv(cache / "index.csv")
    pools = pd.read_csv(fdir / "pools.csv")
    assert (pools.patient_id.to_numpy() == index.patient_id.to_numpy()).all()
    member = {"common": pools.in_common,
              "disjoint": pools.in_common | pools.in_extra_tr,
              "exposed": pools.in_common | pools.in_exposed_t,
              "exposed_shuffled": pools.in_common | pools.in_exposed_t}[a.arm].to_numpy()
    rows = np.flatnonzero(member)
    n_test_in_pool = int((member & pools.test.to_numpy()).sum())
    rna_file = rna_dir / ("rna_minmax.npy" if a.rna == "minmax" else "rna.npy")
    rna = np.load(rna_file)
    shuffle_info = None
    if a.arm == "exposed_shuffled":
        # control: permute RNA among the substituted test patients only (derangement), so the
        # pool holds their slides and the same RNA values but never a correct pair
        sub = np.flatnonzero(pools.in_exposed_t.to_numpy())
        prng = np.random.default_rng(10_000 + 100 * a.fold + a.seed)
        while True:
            perm = prng.permutation(len(sub))
            if not (perm == np.arange(len(sub))).any():
                break
        rna = rna.copy()
        rna[sub] = rna[sub[perm]]
        shuffle_info = {"n_shuffled": len(sub), "fixed_points": 0, "perm_seed": 10_000 + 100 * a.fold + a.seed}
    n_cached = index.n_cached.to_numpy()

    dl = DataLoader(PoolData(rows, n_cached, rna, CFG["n_tokens"], cache), batch_size=CFG["batch"], shuffle=True,
                    num_workers=a.workers, worker_init_fn=worker_seed, pin_memory=True,
                    persistent_workers=a.workers > 0, prefetch_factor=2 if a.workers else None)
    wsi, rnae = ABMIL(d_in=d_in).to(dev), RNAMLP().to(dev)
    params = list(wsi.parameters()) + list(rnae.parameters())
    opt = torch.optim.AdamW(params, lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    steps = len(dl)
    warm = torch.optim.lr_scheduler.LinearLR(opt, start_factor=CFG["warmup_start_factor"],
                                             total_iters=CFG["warmup_epochs"] * steps)
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=(a.epochs - CFG["warmup_epochs"]) * steps,
                                                     eta_min=CFG["end_lr"])
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=a.amp == "bf16")
    if a.dry_run:
        dry_run(a.dry_run, dl, wsi, rnae, opt, amp, dev, out, d_in)
        return

    log, best = [], -1.0
    torch.cuda.reset_peak_memory_stats()
    for ep in range(a.epochs):
        te0, ep_loss, embs = time.time(), 0.0, []
        for x, r in dl:
            x, r = x.to(dev, non_blocking=True), r.to(dev, non_blocking=True)   # fp16 tiles; autocast casts
            wsi.train(); rnae.train()
            with torch.autocast(**amp):
                loss = info_nce_sym(wsi(x), rnae(r), CFG["temperature"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            (warm if ep <= CFG["warmup_epochs"] else cos).step()
            ep_loss += loss.item()
            if uni2h and not np.isfinite(loss.item()):
                raise SystemExit(f"non-finite loss at epoch {ep}; stopping (smoke-test stop condition)")
            wsi.eval()
            with torch.no_grad(), torch.autocast(**amp):
                embs.append(wsi(x).float().cpu())
        rank = smooth_rank(torch.cat(embs))
        rec = {"epoch": ep, "loss": ep_loss / steps, "train_rank": rank, "lr": opt.param_groups[0]["lr"],
               "sec": time.time() - te0, "peak_gb": torch.cuda.max_memory_allocated() / 1e9}
        log.append(rec)
        if rank > best:
            best = rank
            torch.save(wsi.state_dict(), out / "model_best_rank.pt")
            rec["saved"] = True
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
    torch.save(wsi.state_dict(), out / "model_last.pt")
    pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)

    # embed every slide with the selected checkpoint, all cached tiles, eval mode
    wsi.load_state_dict(torch.load(out / "model_best_rank.pt"))
    wsi.eval()
    tiles = np.load(cache / "tiles_fp16.npy", mmap_mode="r")
    E = np.empty((len(index), CFG["dim"]), np.float32)
    with torch.no_grad(), torch.autocast(**amp):
        for i in range(len(index)):
            x = torch.from_numpy(np.array(tiles[i, : n_cached[i]])).to(dev)[None]
            E[i] = wsi(x).float().cpu().numpy()[0]
    emb = pd.DataFrame(E, columns=[f"e{j}" for j in range(CFG["dim"])])
    emb.insert(0, "patient_id", index.patient_id)
    emb.to_csv(out / "embeddings.csv", index=False, float_format="%.6g")

    # ER sanity check: fit on the fold's training patients, score the test fold
    er = pd.read_csv(COVARIATES).set_index("patient_id").er.loc[index.patient_id].to_numpy()
    ok = np.isin(er, ["Positive", "Negative"])
    y = (er == "Positive").astype(int)
    test = pools.test.to_numpy()
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=5000))
    clf.fit(E[ok & ~test], y[ok & ~test])
    p = clf.predict_proba(E)[:, 1]
    sel = {"test": ok & test, "test_exposed_half": ok & test & pools.in_exposed_t.to_numpy(),
           "test_other_half": ok & test & ~pools.in_exposed_t.to_numpy()}
    er_auc = {k: round(float(roc_auc_score(y[s], p[s])), 4) for k, s in sel.items()}

    best_ep = max(log, key=lambda r: r["train_rank"])["epoch"]
    meta = {"code": code_version(), "exp_dir": str(exp.relative_to(PROJ)),
            "pools_sha256": hashlib.sha256((fdir / "pools.csv").read_bytes()).hexdigest(),
            "rna_file": str(rna_file.relative_to(PROJ)), "fold": a.fold, "arm": a.arm, "seed": a.seed, "amp": a.amp, "rna": a.rna, "shuffle": shuffle_info,
            "epochs": a.epochs, "pool_size": len(rows), "n_test_in_pool": n_test_in_pool,
            "steps_per_epoch": steps, "config": CFG, "best_rank_epoch": best_ep,
            "best_rank": round(best, 3), "final_loss": round(log[-1]["loss"], 4),
            "sec_per_epoch_median": round(float(np.median([r["sec"] for r in log])), 1),
            "peak_gpu_gb": round(max(r["peak_gb"] for r in log), 2), "er_auc": er_auc,
            "runtime_s": round(time.time() - t0)}
    if uni2h:
        meta |= {"features": "uni2h", "input_dim": d_in, "rna_sha256": sha256(rna_file),
                 "cache_meta": json.loads((cache / "cache_meta.json").read_text()),
                 "original_pools_sha256": hashlib.sha256((rna_dir / "pools.csv").read_bytes()).hexdigest()}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
