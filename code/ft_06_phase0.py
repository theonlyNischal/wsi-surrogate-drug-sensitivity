#!/usr/bin/env python
"""
FT step 6 -- Phase 0 acceptance tests (mandatory gate before any primary run).

  python -I code/ft_06_phase0.py --suite local                 (laptop: CPU + small GPU, reduced, TEST ONLY)
  python -I code/ft_06_phase0.py --suite server --gpu-uuid GPU-xxxx [--skip-benchmark]   (server)

Tolerances are fixed here BEFORE execution (TOL) and written into the result. Every test records
pass/fail, the measured value and the tolerance. The server suite writes
outputs/ft_server/phase0/phase0_result.json with pass = (every required test passed); ft_04 init
refuses to create the queue unless that file passes on the same code commit and the same GPU.
Local results go to outputs/ft_localtest/phase0_local.json and NEVER count as Phase 0.

Benchmark runs (server, frozen configuration, fold 0, seed 1234, exposed arm, one per encoder) are
written to outputs/ft_server/phase0/benchmark_<enc>/ and never enter any result.
"""
import argparse, json, math, os, re, shutil, subprocess, sys, time, traceback, types
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ft_common as C  # noqa: E402

REF = C.PROJ / "third_party/tangle_ref"
TOL = {
    "parity_forward_abs": 1e-6,        # our modules vs reference modules, identical weights, fp32, same device
    "parity_loss_abs": 1e-6,
    "parity_lr_abs": 0.0,              # lr trajectory must be identical
    "parity_rank_abs": 0.0,            # rounded smooth rank identical; raw within 1e-4 relative
    "parity_rank_raw_rel": 1e-4,
    "direct_float64_abs": 1e-5,        # ABMIL fp32 forward vs an independent float64 numpy computation
    "tf32_off_matmul_rel": 1e-5,       # fp32 matmul relative error vs float64 (TF32 would be ~1e-3)
    "determinism_abs": 0.0,            # repeated / resumed / different-worker runs: bitwise
    "uniform_chi2_p_min": 1e-3,        # slide-draw uniformity over epochs
    "coverage_sd": 4.0,                # tile coverage within 4 binomial SD of its expectation
    "cpu_gpu_reembed_abs": 1e-4,
}
RESULTS = []


def test(name, required=True):
    def deco(fn):
        def run(*a, **k):
            t0 = time.time()
            try:
                ok, measured = fn(*a, **k)
                err = None
            except Exception as e:  # noqa: BLE001
                ok, measured, err = False, None, traceback.format_exc()[-3000:]
            RESULTS.append({"test": name, "pass": bool(ok), "required": required, "measured": measured,
                            "error": err, "seconds": round(time.time() - t0, 1)})
            print(f"[{'PASS' if ok else 'FAIL'}] {name}  {json.dumps(measured, default=str)[:300 if ok else 6000] if measured is not None else ''}"
                  + (f"\n{err}" if err else ""), flush=True)
            return ok
        return run
    return deco


# ── reference import (vendored, read-only, pinned) ─────────────────────────────────────────────
def import_reference():
    if "einops" not in sys.modules:       # only the multi-head variant uses einops; stub it
        m = types.ModuleType("einops")
        m.rearrange = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("einops stub"))
        sys.modules["einops"] = m
    sys.path.insert(0, str(REF))
    from core.models.mmssl import ABMILEmbedder, MLP          # noqa
    from core.loss.tangle_loss import InfoNCE                  # noqa
    from core.utils.learning import smooth_rank_measure        # noqa
    sys.path.pop(0)
    return ABMILEmbedder, MLP, InfoNCE, smooth_rank_measure


def ref_abmil(ABMILEmbedder, d_in):
    # reference construction for wsi_encoder abmil: pre_attn input embedding_dim -> embedding_dim (=1024).
    # UNI2-h (1536-d) changes only the first Linear's input width (documented departure).
    m = ABMILEmbedder(pre_attention_params={"input_dim": d_in, "hidden_dim": 1024},
                      attention_params={"model": "ABMIL", "params": {"input_dim": 1024, "hidden_dim": 768, "dropout": True,
                                                                     "activation": "softmax", "n_classes": 1}})
    return m


def map_abmil_state(ours):
    sd = {}
    for k, v in ours.state_dict().items():
        sd[k if k.startswith("pre_attn") else "attn." + k] = v
    return sd


@test("T00 reference source is the pinned commit (file hashes)")
def t_ref_pinned():
    pin = json.loads((C.PROJ / "code/ft_tangle_ref_sha256.json").read_text())
    bad = [f for f, h in pin["files"].items() if not (REF / f).exists() or C.sha256(REF / f) != h]
    return not bad and pin["commit"] == C.TANGLE_COMMIT, {"commit": pin["commit"], "mismatched": bad}


@test("T07a parity: ABMIL forward = reference ABMILEmbedder (eval, identical weights)")
def t_parity_abmil(dev):
    ABMILEmbedder, *_ = import_reference()
    out = {}
    for d_in in (1024, 1536):
        torch.manual_seed(0)
        ours = C.ABMIL(d_in=d_in).to(dev).eval()
        ref = ref_abmil(ABMILEmbedder, d_in).to(dev).eval()
        ref.load_state_dict(map_abmil_state(ours), strict=True)
        x = torch.randn(3, 777, d_in, device=dev)
        with torch.no_grad():
            out[d_in] = float((ours(x) - ref(x)).abs().max())
        n_ours, n_ref = sum(p.numel() for p in ours.parameters()), sum(p.numel() for p in ref.parameters())
        out[f"params_{d_in}"] = [n_ours, n_ref]
    ok = all(out[d] <= TOL["parity_forward_abs"] for d in (1024, 1536)) and all(a == b for a, b in (out["params_1024"], out["params_1536"]))
    return ok, out


@test("T07b parity: ABMIL train-mode forward+backward = reference (same dropout RNG)")
def t_parity_train(dev):
    ABMILEmbedder, *_ = import_reference()
    torch.manual_seed(1)
    ours = C.ABMIL().to(dev).train()
    ref = ref_abmil(ABMILEmbedder, 1024).to(dev).train()
    ref.load_state_dict(map_abmil_state(ours))
    x = torch.randn(4, 300, 1024, device=dev)
    torch.manual_seed(7); yo = ours(x); yo.sum().backward()
    torch.manual_seed(7); yr = ref(x); yr.sum().backward()
    go = {k: p.grad for k, p in ours.named_parameters()}
    gr = {k: p.grad for k, p in ref.named_parameters()}
    gd = max(float((go[k] - gr[k if k.startswith("pre_attn") else "attn." + k]).abs().max()) for k in go)
    fd = float((yo - yr).abs().max())
    return fd <= TOL["parity_forward_abs"] and gd <= 1e-5, {"forward_abs": fd, "grad_abs": gd}


@test("T07c parity: RNA MLP = reference MLP(4999, 4999, 1024)")
def t_parity_mlp(dev):
    _, MLP, *_ = import_reference()
    torch.manual_seed(2)
    ours = C.RNAMLP().to(dev).eval()
    ref = MLP(input_dim=4999, hidden_dim=4999, output_dim=1024).to(dev).eval()
    ref.load_state_dict(ours.state_dict(), strict=True)
    x = torch.rand(8, 4999, device=dev)
    with torch.no_grad():
        d = float((ours(x) - ref(x)).abs().max())
    return d <= TOL["parity_forward_abs"], {"abs": d, "params": sum(p.numel() for p in ours.parameters())}


@test("T07d parity: symmetric InfoNCE = reference InfoNCE(symmetric=True, t=0.01)")
def t_parity_loss(dev):
    InfoNCE = import_reference()[2]
    torch.manual_seed(3)
    out = []
    for n in (64, 31):
        q, k = torch.randn(n, 1024, device=dev), torch.randn(n, 1024, device=dev)
        out.append(abs(float(C.info_nce_sym(q, k, 0.01) - InfoNCE(temperature=0.01)(query=q, positive_key=k, symmetric=True))))
    return max(out) <= TOL["parity_loss_abs"], {"abs": out}


@test("T07e parity: lr schedule over 100 epochs x 12 steps = reference loop")
def t_parity_lr():
    cfg = C.FROZEN
    steps = math.ceil(735 / 64)
    p1 = [torch.nn.Parameter(torch.zeros(1))]
    opt, warm, cos = C.build_optim(p1, steps, cfg)
    ours = []
    for ep in range(cfg["epochs"]):
        for _ in range(steps):
            opt.step(); C.scheduler_step(ep, warm, cos, cfg); ours.append(opt.param_groups[0]["lr"])
    # reference train_tangle.py, verbatim structure
    p2 = [torch.nn.Parameter(torch.zeros(1))]
    o2 = torch.optim.AdamW(p2, lr=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(o2, T_max=(100 - 5) * steps, eta_min=1e-8)
    sw = torch.optim.lr_scheduler.LinearLR(o2, start_factor=0.00001, total_iters=5 * steps)
    ref = []
    for epoch in range(100):
        for _ in range(steps):
            o2.step()
            if epoch <= 5:
                sw.step()
            else:
                sch.step()
            ref.append(o2.param_groups[0]["lr"])
    # historical e4_03 order (LinearLR created before cosine) for the audit record
    p3 = [torch.nn.Parameter(torch.zeros(1))]
    o3 = torch.optim.AdamW(p3, lr=1e-4)
    w3 = torch.optim.lr_scheduler.LinearLR(o3, start_factor=1e-5, total_iters=5 * steps)
    c3 = torch.optim.lr_scheduler.CosineAnnealingLR(o3, T_max=95 * steps, eta_min=1e-8)
    old = []
    for epoch in range(100):
        for _ in range(steps):
            o3.step(); (w3 if epoch <= 5 else c3).step(); old.append(o3.param_groups[0]["lr"])
    d = max(abs(a - b) for a, b in zip(ours, ref))
    d_old = max(abs(a - b) for a, b in zip(old, ref))
    return d <= TOL["parity_lr_abs"] and len(ours) == len(ref) == 1200, {
        "max_abs_vs_reference": d, "historical_e4_03_max_abs_vs_reference": d_old, "lr_first": ours[0],
        "lr_end_epoch4": ours[5 * steps - 1], "lr_end_epoch5": ours[6 * steps - 1], "lr_final": ours[-1],
        "cosine_steps_taken": 94 * steps, "cosine_T_max": 95 * steps}


@test("T07f parity: smooth rank and selection rounding = reference smooth_rank_measure")
def t_parity_rank():
    *_, srm = import_reference()
    g = torch.Generator().manual_seed(4)
    out = []
    for n, d in ((735, 1024), (100, 1024), (735, 64)):
        E = torch.randn(n, d, generator=g) @ torch.randn(d, d, generator=g) * 0.1
        r_ref = srm(E)
        r_raw = C.smooth_rank(E)
        out.append({"ref_rounded": r_ref, "ours_rounded": C.rank_for_selection(r_raw), "ours_raw": r_raw})
    ok = all(o["ref_rounded"] == o["ours_rounded"] or abs(o["ours_raw"] - o["ref_rounded"]) <= 0.005 + 1e-9 for o in out)
    ok &= all(abs(o["ours_raw"] - o["ref_rounded"]) / o["ref_rounded"] <= TOL["parity_rank_raw_rel"] for o in out)
    return ok, out


@test("T07g reference sampling semantics: with replacement, all tiles; patient-balanced is the declared departure")
def t_ref_sampling():
    src = (REF / "core/dataset/dataset.py").read_text()
    ok = "torch.randint(0, patch_emb.shape[0], (self.n_tokens,))" in src and "def __len__(self):\n        return len(self.slide_ids)" in src
    tr = (REF / "train_tangle.py").read_text()
    ok &= "shuffle=True" in tr and "if epoch <= args[\"warmup_epochs\"]:" in tr and "optim.AdamW(ssl_model.parameters(), lr=args[\"learning_rate\"])" in tr
    ok &= "if train_rank > best_rank:" in tr and "best_rank = 0." in tr
    lr = (REF / "core/utils/learning.py").read_text()
    ok &= "round(smooth_rank.item(), 2)" in lr
    return ok, {"reference_tile_draw": "torch.randint(0, n_tiles, (2048,)) per slide, with replacement",
                "reference_example_unit": "slide (TangleDataset over slide_ids)", "ours": "patient (one slide drawn per epoch)",
                "reference_weight_decay": "AdamW default 0.01 (config value 1e-4 not passed)", "rank_rounding": "2 decimals"}


@test("T08 precision: TF32 disabled and in effect; fp32 matmul error at fp32 level")
def t_precision(dev):
    rec = C.set_precision()
    g = torch.Generator().manual_seed(5)
    A, B = torch.randn(2048, 2048, generator=g, dtype=torch.float64), torch.randn(2048, 2048, generator=g, dtype=torch.float64)
    ref = A @ B
    got = (A.float().to(dev) @ B.float().to(dev)).double().cpu()
    rel = float((got - ref).norm() / ref.norm())
    return rel <= TOL["tf32_off_matmul_rel"] and not rec["matmul_allow_tf32"] and not rec["cudnn_allow_tf32"], {"rel_err": rel, **rec, "device": str(dev)}


@test("T06 direct reference: ABMIL fp32 forward on full slides = independent float64 computation; all tiles used")
def t_direct(dev, enc, slides):
    torch.manual_seed(6)
    m = C.ABMIL(d_in=C.INPUT_DIM[enc]).to(dev).eval()
    sd = {k: v.detach().cpu().double().numpy() for k, v in m.state_dict().items()}

    def ln(x, w, b):
        mu, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
        return (x - mu) / np.sqrt(var + 1e-5) * w + b

    from scipy.special import erf
    gelu = lambda x: 0.5 * x * (1 + erf(x / np.sqrt(2)))
    out = {}
    for s in slides:
        x = np.ascontiguousarray(C.open_features(enc, s))
        h = gelu(ln(x.astype(np.float64) @ sd["pre_attn.0.weight"].T + sd["pre_attn.0.bias"], sd["pre_attn.1.weight"], sd["pre_attn.1.bias"]))
        h = gelu(ln(h @ sd["pre_attn.4.weight"].T + sd["pre_attn.4.bias"], sd["pre_attn.5.weight"], sd["pre_attn.5.bias"]))
        a = np.tanh(h @ sd["attention_a.0.weight"].T + sd["attention_a.0.bias"])
        b = 1 / (1 + np.exp(-(h @ sd["attention_b.0.weight"].T + sd["attention_b.0.bias"])))
        z = (a * b) @ sd["attention_c.weight"].T + sd["attention_c.bias"]
        w = np.exp(z - z.max(0)); w /= w.sum(0)
        e64 = (h * w).sum(0)
        with torch.no_grad():
            e32 = m(torch.from_numpy(x).to(dev)[None]).cpu().double().numpy()[0]
        out[s[:23]] = {"n_tiles": int(x.shape[0]), "max_abs": float(np.abs(e32 - e64).max())}
    return all(v["max_abs"] <= TOL["direct_float64_abs"] for v in out.values()), out


@test("T01/T02 inputs: feature manifests complete, fp32, bitwise-verified; counts reconcile")
def t_inputs(encoders):
    out = {}
    ok = True
    sl = C.eligible_slides()
    mult = sl.groupby("patient_id").size().value_counts().sort_index().to_dict()
    ok &= len(sl) == 1123 and sl.patient_id.nunique() == 1052 and mult == {1: 986, 2: 62, 3: 3, 4: 1}
    ok &= int(sl.selected.sum()) == 1052 and sl[sl.selected].patient_id.is_unique
    out["slides"] = {"n": len(sl), "patients": int(sl.patient_id.nunique()), "multiplicity": {str(k): int(v) for k, v in mult.items()},
                     "patients_multi": int(sum(v for k, v in mult.items() if k > 1)), "median_tiles_uni_all": float(sl.n_tiles.median()),
                     "median_tiles_uni_selected": float(sl[sl.selected].n_tiles.median())}
    for e in encoders:
        m = C.load_feature_manifest(e)
        meta = json.loads((C.feature_manifest_path(e).parent / "manifest_meta.json").read_text())
        ok_e = (len(m) == 1123 and (m.slide.to_numpy() == sl.slide.to_numpy()).all() and m.bitwise_equal.all()
                and (m.dtype == "float32").all() and (m.dim == C.INPUT_DIM[e]).all() and not meta["test_only"]
                and meta["manifest_sha256"] == C.sha256(C.feature_manifest_path(e)))
        if e == "uni":
            ok_e &= (m.n_tiles.to_numpy() == sl.n_tiles.to_numpy()).all()
        ok &= ok_e
        out[e] = {"ok": bool(ok_e), "n": len(m), "median_tiles": float(m.n_tiles.median()), "max_tiles": int(m.n_tiles.max()),
                  "total_tiles": int(m.n_tiles.sum()), "source_gb": round(m.src_bytes.sum() / 1e9, 2)}
    # pools / RNA alignment: identical patient order across folds, RNA float32 1,052 x 4,999
    orders = [pd.read_csv(C.E4 / f"fold{f}/pools.csv").patient_id.tolist() for f in range(5)]
    ok &= all(o == orders[0] for o in orders) and set(orders[0]) == set(sl.patient_id)
    for f in range(5):
        r = np.load(C.E4 / f"fold{f}/rna_minmax.npy", mmap_mode="r")
        ok &= r.shape == (1052, 4999) and r.dtype == np.float32
    idx = C.E4 / "cache/index.csv"     # CSV index only (no tile cache is read); present on the laptop
    if idx.exists():
        ok &= pd.read_csv(idx).patient_id.tolist() == orders[0]
        out["pools_order_equals_rna_row_order_index_csv"] = True
    return bool(ok), out


@test("T01b transfer integrity: server source SHA-256 = laptop manifest (if shipped)")
def t_transfer(encoders):
    out = {}
    ok = True
    for e in encoders:
        lap = C.PROJ / f"manifests/ft_laptop_feature_manifest_{e}.csv"
        if not lap.exists():
            out[e] = "laptop manifest not shipped"; ok = False; continue
        a, b = pd.read_csv(lap), C.load_feature_manifest(e)
        same = (a.slide.tolist() == b.slide.tolist() and (a.src_sha256 == b.src_sha256).all() and (a.n_tiles == b.n_tiles).all())
        out[e] = {"identical": bool(same), "n": len(b)}
        ok &= same
    return ok, out


@test("T02b tile reach: draws span [0, n_tiles) for every slide; coverage matches with-replacement expectation")
def t_reach(enc):
    m = C.load_feature_manifest(enc)
    pools = pd.read_csv(C.E4 / "fold0/pools.csv")
    pid_row = {p: i for i, p in enumerate(pools.patient_id)}
    out, ok = {}, True
    lo, hi = 10**9, -1
    for s, p, n in zip(m.slide, m.patient_id, m.n_tiles):
        t = C.draw_tiles(1234, 0, pid_row[p], int(n), 2048)
        lo, hi = min(lo, t.min()), max(hi, int(t.max() - n))
    ok &= lo >= 0 and hi < 0
    out["min_index"], out["max_index_minus_n"] = int(lo), int(hi)
    # coverage over 100 epochs for the smallest, a median and the largest slide (as if drawn every epoch)
    for name, i in (("smallest", int(m.n_tiles.idxmin())), ("median", int((m.n_tiles - m.n_tiles.median()).abs().idxmin())),
                    ("largest", int(m.n_tiles.idxmax()))):
        n = int(m.n_tiles[i]); r = pid_row[m.patient_id[i]]
        seen = np.zeros(n, bool)
        for ep in range(100):
            seen[C.draw_tiles(1234, ep, r, n, 2048)] = True
        k = 100 * 2048
        pexp = 1 - (1 - 1 / n) ** k
        sd = math.sqrt(n * pexp * (1 - pexp)) or 1.0
        z = (seen.sum() - n * pexp) / sd
        out[name] = {"n_tiles": n, "covered": int(seen.sum()), "expected": round(n * pexp, 1), "z": round(float(z), 2)}
        ok &= abs(z) <= TOL["coverage_sd"]
    # static: no 4,096 cap or fp16 cache in the FT path
    srcs = {f: (C.PROJ / "code" / f).read_text() for f in ("ft_common.py", "ft_03_pretrain.py", "ft_02_feature_manifest.py")}
    hits = {f: [ln for ln in s.splitlines() if re.search(r"4096|4,096|tiles_fp16|float16|half\(|bfloat16|autocast\(", ln)
                and "assert_no_fp16_cache" not in ln and "tiles_fp16\" in p" not in ln
                and "CUBLAS_WORKSPACE_CONFIG" not in ln          # cuBLAS determinism workspace ":4096:8", not a tile cap
                and not ln.strip().startswith(("#", '"', "'"))]
            for f, s in srcs.items()}
    hits = {f: h for f, h in hits.items() if h}
    out["static_cap_or_fp16_hits"] = hits
    ok &= not hits
    return ok, out


@test("T04 assignment: pools, halves, shuffled derangement, 735 per epoch, patient-balanced uniform slide draws")
def t_assign(enc):
    m = C.load_feature_manifest(enc)
    out, ok = {}, True
    chi_p = []
    for f in range(5):
        pools = pd.read_csv(C.E4 / f"fold{f}/pools.csv")
        test, A = pools.test.to_numpy(), pools.in_exposed_t.to_numpy()
        B = test & ~A
        d, e = C.pool_members(pools, "disjoint"), C.pool_members(pools, "exposed")
        sub, perm = C.shuffle_permutation(pools, f, 1234)
        rec = {"disjoint": int(d.sum()), "exposed": int(e.sum()), "test": int(test.sum()), "A": int(A.sum()), "B": int(B.sum()),
               "disjoint_test": int((d & test).sum()), "exposed_test_eq_A": bool(((e & test) == A).all()), "B_in_any_pool": int(((d | e) & B).sum()),
               "shared_common": int((d & e).sum()), "derangement": bool((perm != np.arange(len(perm))).all() and sorted(perm) == list(range(len(perm))))}
        for s in (1235, 1236):
            _, p2 = C.shuffle_permutation(pools, f, s)
            rec["derangement"] &= bool((p2 != np.arange(len(p2))).all())
        ok &= (rec["disjoint"] == rec["exposed"] == 735 and rec["disjoint_test"] == 0 and rec["exposed_test_eq_A"]
               and rec["B_in_any_pool"] == 0 and rec["derangement"] and abs(rec["A"] - rec["B"]) <= 1)
        out[f"fold{f}"] = rec
        if f == 0:
            pid_row = {p: i for i, p in enumerate(pools.patient_id)}
            ps = {}
            for s, p in zip(m.slide, m.patient_id):
                ps.setdefault(pid_row[p], []).append(s)
            ps = {k: sorted(v) for k, v in ps.items()}
            ntl = dict(zip(m.slide, m.n_tiles))
            rows = np.flatnonzero(e)
            counts = {}
            for ep in range(100):
                plan = C.EpochPlan(1234, ep, rows, ps, ntl, 2048)
                ok &= len(plan.order) == 735 and len(set(plan.order.tolist())) == 735 and set(plan.order.tolist()) == set(rows.tolist())
                for r in rows:
                    if len(ps[r]) > 1:
                        counts.setdefault(r, {}).setdefault(plan.slide[int(r)], 0)
                        counts[r][plan.slide[int(r)]] += 1
            from scipy.stats import chisquare
            obs = []
            for r, c in counts.items():
                v = [c.get(s, 0) for s in ps[r]]
                obs.append(chisquare(v).statistic); chi_p.append(len(v) - 1)
            from scipy.stats import chi2
            stat, dof = float(sum(obs)), int(sum(chi_p))
            p = float(chi2.sf(stat, dof))
            out["slide_draw_uniformity_fold0_exposed"] = {"patients_multi_in_pool": len(counts), "chi2": round(stat, 1), "dof": dof, "p": p}
            ok &= p >= TOL["uniform_chi2_p_min"]
    return bool(ok), out


@test("T05 leakage: FT trainer never reads drug targets/test labels; selection uses training embeddings only")
def t_leak():
    src = (C.PROJ / "code/ft_03_pretrain.py").read_text() + (C.PROJ / "code/ft_common.py").read_text()
    banned = ["rq1", "targets", "ln_ic50", "LN_IC50", "drug_eligibility", "patient_covariates", "roc_auc", "embeddings.npy\")\n    sel"]
    hits = [b for b in banned if b in src]
    reads = sorted(set(re.findall(r'"(outputs/[^"]+|manifests/[^"]+)"', src)) | set(re.findall(r'fold\{a\.fold\}/([a-z_]+\.\w+)', src)))
    sel_ok = "rank_sel = C.rank_for_selection(rank_raw)" in src and "E = torch.cat(embs)" in src
    return not hits and sel_ok, {"banned_hits": hits, "files_read": reads,
                                 "note": "exposed arms deliberately include half-A test patients' slides+RNA (the studied exposure); "
                                         "no drug target, covariate or test label is read; RNA min-max statistics are training-fold-only (e4_02)"}


def trainer(args, out, env_extra=None, check=True):
    cmd = [sys.executable, "-I", str(C.PROJ / "code/ft_03_pretrain.py"), *args, "--out", str(out)]
    env = dict(os.environ, **(env_extra or {}))
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=C.PROJ)
    if check and p.returncode != 0:
        raise RuntimeError(f"trainer rc={p.returncode}\n{p.stdout[-2000:]}\n{p.stderr[-3000:]}")
    return p


def load_w(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def same_weights(a, b):
    d = 0.0
    for part in ("wsi", "rna"):
        for k in a[part]:
            d = max(d, float((a[part][k] - b[part][k]).abs().max()))
    return d


@test("T10/T14 determinism, worker independence and training-state resumption (bitwise)")
def t_determinism(base_args, root, workers_alt, stop_ep):
    root = Path(root)
    if root.exists():
        shutil.rmtree(root)
    trainer(base_args + ["--workers", "0", "--stop-after-epoch", str(stop_ep)], root / "a")
    trainer(base_args + ["--workers", "0", "--stop-after-epoch", str(stop_ep)], root / "b")
    trainer(base_args + ["--workers", str(workers_alt), "--stop-after-epoch", str(stop_ep)], root / "c")
    mid = max(0, stop_ep - 2)
    trainer(base_args + ["--workers", str(workers_alt), "--stop-after-epoch", str(mid)], root / "d")
    trainer(base_args + ["--workers", str(workers_alt), "--stop-after-epoch", str(stop_ep),
                         "--resume", str(root / f"d/train_state_ep{mid:03d}.pt")], root / "d")
    w = {k: load_w(root / k / f"weights_ep{stop_ep:03d}.pt") for k in "abcd"}
    st_a, st_d = load_w(root / f"a/train_state_ep{stop_ep:03d}.pt"), load_w(root / f"d/train_state_ep{stop_ep:03d}.pt")
    log_eq = [ (x["loss_mean"], x["rank_raw"]) for x in st_a["log"]] == [(x["loss_mean"], x["rank_raw"]) for x in st_d["log"]]
    res = {"repeat_abs": same_weights(w["a"], w["b"]), "workers_0_vs_%d_abs" % workers_alt: same_weights(w["a"], w["c"]),
           "resumed_vs_uninterrupted_abs": same_weights(w["a"], w["d"]), "logs_equal_resumed": log_eq,
           "optimizer_state_equal": all(torch.equal(st_a["opt"]["state"][i]["exp_avg"], st_d["opt"]["state"][i]["exp_avg"])
                                        for i in st_a["opt"]["state"]),
           "epochs_compared": stop_ep + 1, "resume_after_epoch": mid}
    ok = all(v == 0.0 for k, v in res.items() if k.endswith("_abs")) and log_eq and res["optimizer_state_equal"]
    return ok, res


@test("T12/T13 full run: serialization, reload, selection recomputation, full-tile embeddings (ft_05 verifier)")
def t_fullrun(base_args, out, allow_test):
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    trainer(base_args, out)
    p = subprocess.run([sys.executable, "-I", str(C.PROJ / "code/ft_05_verify_run.py"), "--run-dir", str(out)]
                       + (["--allow-test"] if allow_test else []), capture_output=True, text=True, cwd=C.PROJ)
    v = json.loads((out / "verified.json").read_text())
    meta = json.loads((out / "run_meta.json").read_text())
    return p.returncode == 0 and v["pass"], {"verifier": {k: x for k, x in v["checks"].items()}, "details": v["details"],
                                             "selected_epoch": meta["selected_epoch"], "resources": meta["resources"],
                                             "inference": meta["inference"], "sampling": meta["sampling"], "test_only": meta["test_only"]}


@test("T18 fail-closed: failing trainer exits non-zero with failure.json; tampered/missing artefacts fail verification")
def t_failclosed(base_args, good_run, root):
    root = Path(root)
    if root.exists():
        shutil.rmtree(root)
    res = {}
    p = trainer(base_args + ["--feature-manifest", str(root / "does_not_exist.csv")], root / "bad_input", check=False)
    res["missing_input_rc"] = p.returncode
    res["missing_input_failure_json"] = (root / "bad_input/failure.json").exists()
    p2 = trainer(base_args, Path(good_run), check=False)               # refuses to overwrite a non-empty run dir
    res["overwrite_refused_rc"] = p2.returncode
    tam = root / "tampered"
    shutil.copytree(good_run, tam)
    (tam / "verified.json").unlink(missing_ok=True)
    E = np.load(tam / "embeddings.npy"); E[0, 0] += 1e-3; np.save(tam / "embeddings.npy", E)
    v = subprocess.run([sys.executable, "-I", str(C.PROJ / "code/ft_05_verify_run.py"), "--run-dir", str(tam), "--allow-test"],
                       capture_output=True, text=True, cwd=C.PROJ)
    res["tampered_verify_rc"] = v.returncode
    miss = root / "missing_meta"
    shutil.copytree(good_run, miss); (miss / "run_meta.json").unlink()
    v2 = subprocess.run([sys.executable, "-I", str(C.PROJ / "code/ft_05_verify_run.py"), "--run-dir", str(miss), "--allow-test"],
                        capture_output=True, text=True, cwd=C.PROJ)
    res["missing_meta_verify_rc"] = v2.returncode
    sys.path.insert(0, str(C.PROJ / "code"))
    import ft_04_queue as Qm
    res["queue_has_no_ALL_DONE"] = "ALL DONE" not in (C.PROJ / "code/ft_04_queue.py").read_text()
    m = Qm.manifest_rows()
    res["manifest_rows"] = len(m)
    res["manifest_counts"] = m.groupby(["queue", "encoder", "arm"]).size().to_dict().__repr__()
    ok = (res["missing_input_rc"] != 0 and res["missing_input_failure_json"] and res["overwrite_refused_rc"] == C.EXIT_CONFIG
          and res["tampered_verify_rc"] == C.EXIT_VERIFY and res["missing_meta_verify_rc"] == C.EXIT_VERIFY
          and res["queue_has_no_ALL_DONE"] and len(m) == 90)
    return ok, res


@test("T19 analysis: manifest-driven, fail-closed on missing runs, computes on a complete synthetic set")
def t_analysis(root):
    p = subprocess.run([sys.executable, "-I", str(C.PROJ / "code/ft_07_analysis.py"), "--self-test", "--out", str(root)],
                       capture_output=True, text=True, cwd=C.PROJ)
    r = json.loads((Path(root) / "self_test.json").read_text()) if (Path(root) / "self_test.json").exists() else {}
    return p.returncode == 0 and r.get("pass", False), r or {"stderr": p.stderr[-2000:]}


def finish(path, extra):
    req = [r for r in RESULTS if r["required"]]
    res = {"pass": bool(req) and all(r["pass"] for r in req), "n_tests": len(RESULTS), "n_failed": sum(not r["pass"] for r in RESULTS),
           "tolerances": TOL, "tests": RESULTS, "code": C.code_version(), "env": C.env_record(torch.device("cuda") if torch.cuda.is_available() else None),
           "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **extra}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=2, default=str) + "\n")
    print(f"\nPHASE 0 {'(LOCAL, TEST ONLY) ' if 'local' in str(path) else ''}RESULT: {'PASS' if res['pass'] else 'FAIL'} "
          f"({res['n_tests'] - res['n_failed']}/{res['n_tests']} passed) -> {path}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["local", "server"], required=True)
    ap.add_argument("--gpu-uuid", default=None)
    ap.add_argument("--skip-benchmark", action="store_true", help="server: run every test except the two 100-epoch benchmarks")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    C.set_precision()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.suite == "server":
        if not a.gpu_uuid or torch.cuda.device_count() != 1:
            raise SystemExit("server suite: pass --gpu-uuid and expose exactly that GPU via CUDA_VISIBLE_DEVICES")
        env = C.env_record(dev)
        if a.gpu_uuid.replace("GPU-", "") not in (env.get("gpu_uuid") or ""):
            raise SystemExit(f"visible GPU {env.get('gpu_uuid')} is not {a.gpu_uuid}")
        code = C.code_version()
        if not code["clean"]:
            raise SystemExit(f"code tree not clean: {code}")
        C.assert_server_tmpdir(code)
    out_root = C.PROJ / ("outputs/ft_server/phase0" if a.suite == "server" else "outputs/ft_localtest/phase0_local")
    out_root.mkdir(parents=True, exist_ok=True)
    encs = ["uni", "uni2h"]
    t_ref_pinned()
    t_parity_abmil(dev); t_parity_train(dev); t_parity_mlp(dev); t_parity_loss(dev); t_parity_lr(); t_parity_rank(); t_ref_sampling()
    t_precision(dev)
    t_inputs(encs)
    if a.suite == "server":
        t_transfer(encs)
    for e in encs:
        m = C.load_feature_manifest(e)
        pick = [m.slide[int(m.n_tiles.idxmin())], m.slide[int((m.n_tiles - m.n_tiles.median()).abs().idxmin())]]
        if a.suite == "server":
            pick.append(m.slide[int(m.n_tiles.idxmax())])
        t_direct(dev, e, pick)
        t_reach(e)
    t_assign("uni")
    t_leak()
    extra = {"suite": a.suite}
    if a.suite == "local":
        # REDUCED, TEST-ONLY configuration so the 8 GB laptop GPU can execute the real code path on real
        # features. Never a research result. 32 patients, batch 8, 256 tiles, 4 epochs, 6 slides embedded.
        base = ["--encoder", "uni", "--fold", "0", "--arm", "exposed_shuffled", "--seed", "1234", "--run-id", "localtest",
                "--test-epochs", "4", "--test-batch", "8", "--test-tokens", "256", "--test-pool-limit", "32", "--test-slide-limit", "6",
                "--save-final-weights"]
        t_determinism(base, out_root / "determinism", workers_alt=3, stop_ep=3)
        t_fullrun(base + ["--workers", "2"], out_root / "fullrun_uni", allow_test=True)
        t_fullrun([x if x != "uni" else "uni2h" for x in base] + ["--workers", "2"], out_root / "fullrun_uni2h", allow_test=True)
        t_failclosed(base + ["--workers", "0"], out_root / "fullrun_uni", out_root / "failclosed")
        t_analysis(out_root / "analysis_selftest")
        path = C.PROJ / "outputs/ft_localtest/phase0_local.json"
        extra["label"] = "LOCAL REDUCED TEST ONLY -- does not constitute Phase 0"
    else:
        uuid = a.gpu_uuid
        extra["gpu_uuid"] = uuid
        base = lambda e: ["--encoder", e, "--fold", "0", "--arm", "exposed", "--seed", "1234", "--expect-gpu-uuid", uuid]
        # determinism / resumption on the REAL configuration (735 patients, batch 64, 2,048 tiles), first 4 epochs
        t_determinism(base("uni") + ["--run-id", "phase0_det", "--save-final-weights"], out_root / "determinism_uni", workers_alt=a.workers, stop_ep=3)
        if not a.skip_benchmark:
            for e in encs:
                t_fullrun(base(e) + ["--run-id", f"phase0_benchmark_{e}", "--workers", str(a.workers)], out_root / f"benchmark_{e}", allow_test=False)
            bench = out_root / "benchmark_uni"
        else:
            RESULTS.append({"test": "T15/T16 benchmarks", "pass": False, "required": True, "measured": "skipped (--skip-benchmark)", "error": None})
            bench = None
        if bench is not None and (bench / "run_meta.json").exists():
            t_failclosed(base("uni") + ["--run-id", "phase0_fc", "--workers", "0", "--test-epochs", "1"], bench, out_root / "failclosed")
        t_analysis(out_root / "analysis_selftest")
        path = out_root / "phase0_result.json"
    res = finish(path, extra)
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
