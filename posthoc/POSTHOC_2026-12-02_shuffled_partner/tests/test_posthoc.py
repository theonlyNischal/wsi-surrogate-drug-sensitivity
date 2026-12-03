#!/usr/bin/env python
"""POST-HOC software tests T0, T1, T2-T7 (PROTOCOL.md section 7 + Amendment 1). Synthetic data only, except T0, which
reads the frozen pools and the verified run metadata (no predictions, no diagnostic result).

  CUDA_VISIBLE_DEVICES= .venv/bin/python -I posthoc/POSTHOC_2026-12-02_shuffled_partner/tests/test_posthoc.py
Writes outputs/POSTHOC_2026-12-02_shuffled_partner/tests/test_results.json; exit 0 only if every test passes.
"""
import json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import ph_lib as L  # noqa: E402
import numpy as np  # noqa: E402

R = {}
OUTD = L.OUT / "tests"; OUTD.mkdir(parents=True, exist_ok=True)


def record(name, ok, **detail):
    R[name] = {"pass": bool(ok), **detail}
    print(("PASS " if ok else "FAIL ") + name, json.dumps(detail, default=float)[:300], flush=True)


C, F7, E = L.frozen_modules()
import pandas as pd  # noqa: E402

# ---- T0: real derangements reproduce the trainer's recorded permutation hashes (30/30), and the mapping direction
sizes, PERMS = {}, {}
ok = 0
for k in range(5):
    pools = pd.read_csv(C.E4 / f"fold{k}/pools.csv")
    for s in L.SEEDS:
        sub, perm = C.shuffle_permutation(pools, k, s)
        sizes[k] = len(sub); PERMS[(k, s)] = perm
        h = C.sha256_bytes(perm.astype(np.int64).tobytes())
        for enc in ("uni", "uni2h"):
            m = json.loads((L.PROJ / f"outputs/ft_server_results/runs/{enc}_exposed_shuffled_f{k}_s{s}/run_meta.json").read_text())
            ok += (m["shuffle"]["perm_sha256"] == h) and (m["shuffle"]["fixed_points"] == 0)
src = (L.WT / "code/ft_common.py").read_text()
record("T0 derangements = run_meta.perm_sha256 for all 30 shuffled runs", ok == 30, matched=ok)
tr = __import__("subprocess").run(["git", "-C", str(L.PROJ), "show", "c78452a:code/ft_03_pretrain.py"], capture_output=True, text=True).stdout
record("T0 mapping direction: trainer sets rna[sub] = rna[sub[perm]] (partner of sub[i] is sub[perm[i]])",
       "rna[sub] = rna[sub[perm]]" in tr and "def shuffle_permutation" in src)

# ---- synthetic generator: real fold sizes and real derangements; low-rank targets like the real ones
rng = np.random.default_rng(20261202)


def synth_targets(n, rng, ntr=600):
    W = rng.normal(size=(3, L.ND)) * np.array([[3.0], [1.5], [1.0]])
    Ztr, Z = rng.normal(size=(ntr, 3)), rng.normal(size=(n, 3))
    Ttr = Ztr @ W + rng.normal(size=(ntr, L.ND))
    T = Z @ W + rng.normal(size=(n, L.ND))
    mu, sd = Ttr.mean(0), Ttr.std(0)
    Ttr, T = (Ttr - mu) / sd, (T - mu) / sd
    V3 = np.linalg.svd(Ttr, full_matrices=False)[2][:3].T
    return T, V3


def synth_world(kind, lam, rng):
    blocks, Ts, V3s = {}, {}, {}
    for k, n in sizes.items():
        Ts[k], V3s[k] = synth_targets(n, rng)
    for (k, s), perm in PERMS.items():
        T, V3, n = Ts[k], V3s[k], sizes[k]
        tbar = T.mean(0)
        noise = rng.normal(size=(n, L.ND))
        if kind == "planted":
            D = lam * (T[perm] - tbar) + noise
        elif kind == "noise":
            D = noise
        elif kind == "shrink":
            D = -lam * (T - tbar) + noise
        elif kind == "ownloss":
            D = -lam * T + noise
        elif kind == "factor":
            D = lam * ((T[perm] - tbar) @ V3 @ V3.T) + noise
        blocks[(k, s)] = L.BlockA(D, T, V3)
    return blocks


def pval(kind, lam, rng, n_perm, fields=("a",)):
    b = synth_world(kind, lam, rng)
    nl = L.null_A(b, n_perm, rng, fields)
    return {f: L.summarise(L.stat_A(b, PERMS, f), nl[f])["p_one_sided"] for f in fields}


# ---- T1: identities (exact algebra)
T, V3 = synth_targets(sizes[0], rng)
Pe, Ps = rng.normal(size=T.shape), rng.normal(size=T.shape)
b = L.BlockA(Ps - Pe, T, V3)
n = T.shape[0]
red = ((Pe[:, None, :] - T[None]) ** 2).sum(2) - ((Ps[:, None, :] - T[None]) ** 2).sum(2)     # closeness gain to t_j
alt = (red.sum(1) - np.diag(red)) / (n - 1)
ident = (red - alt[:, None]) / (2 * L.ND)
record("T1 a[i,j] = 1/2 x (closeness gain to j - mean gain to the other half-A patients) / 178",
       np.allclose(b.a, ident, atol=1e-12, rtol=0), max_abs=float(np.abs(b.a - ident).max()))
record("T1 general + remainder = total", np.allclose(b.a_gen + b.a_rem, b.a, atol=1e-13), max_abs=float(np.abs(b.a_gen + b.a_rem - b.a).max()))
mi = np.array([np.delete(T, i, 0).mean(0) for i in range(n)])
cos_direct = np.array([[(Ps - Pe)[i] @ (T[j] - mi[i]) / np.linalg.norm((Ps - Pe)[i]) / np.linalg.norm(T[j] - mi[i]) for j in range(n)] for i in range(n)])
record("T1 cosine matrix = direct computation", np.allclose(b.cos, cos_direct, atol=1e-12), max_abs=float(np.abs(b.cos - cos_direct).max()))
cnts = {}
r2 = np.random.default_rng(1)
for _ in range(20000):
    p = L.random_derangement(4, r2); cnts[tuple(p)] = cnts.get(tuple(p), 0) + 1
record("T1 derangement sampler is uniform over the 9 derangements of 4 and has no fixed points",
       len(cnts) == 9 and max(cnts.values()) / min(cnts.values()) < 1.15 and all(all(np.array(k) != np.arange(4)) for k in cnts),
       counts=sorted(cnts.values()))

# ---- T8: class-matched sampler (A4): never self, always the actual partner's class, uniform within class
c = np.array(["P", "P", "N", "P", "N", "P", "N", "P"], dtype=object)
ii = np.arange(8); perm8 = np.array([1, 2, 3, 4, 5, 6, 7, 0]); tc = c[perm8[ii]]
mem = {u: np.flatnonzero(c == u) for u in ("P", "N")}
posi = np.array([int(np.searchsorted(mem[u], i)) if c[i] == u else -1 for i, u in zip(ii, tc)])
m_eff = np.array([len(mem[u]) for u in tc]) - (posi >= 0)
r8 = np.random.default_rng(3); draws = np.array([L.draw_classmatched(tc, mem, posi, m_eff, r8) for _ in range(30000)])
ok8 = (draws != ii[None, :]).all() and all((c[draws[:, e]] == tc[e]).all() for e in range(8))
unif = []
for e in range(8):
    vals, cnt = np.unique(draws[:, e], return_counts=True)
    unif.append(len(vals) == m_eff[e] and cnt.max() / cnt.min() < 1.1)
record("T8 class-matched null sampler: never self, same class as the actual partner, uniform", ok8 and all(unif))

# ---- T3/T4/T5: false-positive rate over 500 replicates each (Amendment 1); T2 power over 200
t0 = time.time()
for name, kind, lam in (("T3 pure noise", "noise", 0.0), ("T4 shrinkage towards the mean", "shrink", 0.5),
                        ("T5 loss of own-patient information", "ownloss", 0.5)):
    ps = np.array([pval(kind, lam, rng, 199)["a"] for _ in range(500)])
    rej = int((ps < 0.05).sum()); lo, hi = L.clopper_pearson(rej, 500)
    record(f"{name}: rejection rate at 0.05 over 500 replicates (95% CI must include 0.05 or lie below it)",
           lo <= 0.05, rate=rej / 500, ci=[lo, hi], p_median=float(np.median(ps)))
ps = np.array([pval("planted", 0.05, rng, 199)["a"] for _ in range(200)])
record("T2 planted partner alignment (lambda 0.05): detected at 0.05 in >= 90% of 200 replicates", (ps < 0.05).mean() >= 0.9,
       power=float((ps < 0.05).mean()))
pf = [pval("factor", 0.15, rng, 199, ("a_gen", "a_rem")) for _ in range(200)]
pg, pr = np.array([x["a_gen"] for x in pf]), np.array([x["a_rem"] for x in pf])
rej = int((pr < 0.05).sum()); lo, hi = L.clopper_pearson(rej, 200)
record("T6 factor-only alignment: general part detected (>= 90%), remainder at nominal rate (CI includes 0.05 or below)",
       (pg < 0.05).mean() >= 0.9 and lo <= 0.05, power_general=float((pg < 0.05).mean()), remainder_rate=rej / 200, ci=[lo, hi])
# reversed mapping is a negative control: under planted alignment with the true partner, the inverse mapping must not be favoured
b = synth_world("planted", 0.05, rng)
inv = {key: np.argsort(p) for key, p in PERMS.items()}
s_true, s_inv = L.stat_A(b, PERMS), L.stat_A(b, inv)
record("T2b direction check: planted alignment is found with sub[perm[i]] and not with the reverse mapping", s_true > 5 * abs(s_inv),
       s_true=s_true, s_reverse=s_inv)
print(f"simulations {time.time() - t0:.0f} s", flush=True)

# ---- T7: B1 fixed-effects estimator recovers a planted slope; null false-positive rate
er_syn = {k: rng.choice(["P", "N"], size=n, p=[0.77, 0.23]) for k, n in sizes.items()}


def b1_world(beta, rng):
    rows = []
    for (k, s), perm in PERMS.items():
        e = er_syn[k]
        x = (e != e[perm]).astype(float)
        base = rng.normal(size=sizes[k]) * 0.3
        for i in range(sizes[k]):
            rows.append((k * 1000 + i, k * 10 + L.SEEDS.index(s), x[i], 0.1 * L.SEEDS.index(s) + beta * x[i]))
    a = np.array(rows)
    pid, fs, x = a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2]
    alpha = rng.normal(size=pid.max() + 1)
    D = a[:, 3] + alpha[pid] + rng.normal(size=len(pid)) * 0.2
    return D, x, pid, fs


D, x, pid, fs = b1_world(0.3, rng)
bh, nn = L.fe_beta(D, x, pid, fs)
record("T7 B1 recovers a planted within-patient slope (0.3 +- 0.05)", abs(bh - 0.3) < 0.05, beta_hat=bh, n=nn)
# null: permute partners (as in the real test) on data generated with beta = 0
pn = []
for _ in range(200):
    D, x, pid, fs = b1_world(0.0, rng)
    obs = L.fe_beta(D, x, pid, fs)[0]
    nl = []
    for _ in range(199):
        xs = []
        for (k, s), _p in PERMS.items():
            pp = L.random_derangement(sizes[k], rng); e = er_syn[k]
            xs.append((e != e[pp]).astype(float))
        nl.append(L.fe_beta(D, np.concatenate(xs), pid, fs)[0])
    pn.append((1 + (np.array(nl) >= obs).sum()) / 200)
pn = np.array(pn); rej = int((pn < 0.05).sum()); lo, hi = L.clopper_pearson(rej, 200)
record("T7 B1 permutation test: null rejection rate (CI includes 0.05 or below)", lo <= 0.05, rate=rej / 200, ci=[lo, hi])

R["_meta"] = {"all_pass": all(v["pass"] for k, v in R.items() if not k.startswith("_")), "fold_sizes": sizes}
(OUTD / "test_results.json").write_text(json.dumps(R, indent=1, default=float) + "\n")
print("ALL TESTS PASS" if R["_meta"]["all_pass"] else "TESTS FAILED")
sys.exit(0 if R["_meta"]["all_pass"] else 1)
