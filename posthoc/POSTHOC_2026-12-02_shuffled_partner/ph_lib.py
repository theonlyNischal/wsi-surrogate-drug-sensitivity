"""POST-HOC library for the shuffled-partner diagnostics (PROTOCOL.md + Amendment 1). CPU only; no model fitting here.

Notation follows PROTOCOL.md. For one (fold k, seed s): half-A patients in `sub` order (index 0..n-1), targets T (n x 178,
standardised as in the locked ft_07), prediction change D = P_shuf - P_exp (n x 178), partner index perm[i] (the slide of
sub[i] was pretrained with the RNA of sub[perm[i]]; ft_03_pretrain.py:121-123 at c78452a).
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")            # CPU only (researcher's instruction)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "4"                                      # the locked analysis environment (Amendment 2)
import numpy as np

PROJ = Path(__file__).resolve().parents[2]
WT = Path.home() / "research/wsi_drug_wt/fc38550"            # clean worktree of the locked analysis commit
OUT = PROJ / "outputs/POSTHOC_2026-12-02_shuffled_partner"
ND = 178
SEEDS = (1234, 1235, 1236)


# ---------------------------------------------------------------- derangements
def random_derangement(n, rng):
    """Uniform random derangement by the experiment's rule (ft_common.shuffle_permutation): redraw until no fixed point."""
    while True:
        p = rng.permutation(n)
        if not (p == np.arange(n)).any():
            return p


# ---------------------------------------------------------------- Diagnostic A (one fold x seed block)
class BlockA:
    """Precomputed matrices for one (fold, seed): every statistic for any partner assignment is then index arithmetic.
    a[i, j] = (1/178) D_i . (t_j - tbar_{-i})   (A1 contribution if j were i's partner)."""

    def __init__(self, D, T, V3=None):
        n = T.shape[0]
        self.n = n
        G = D @ T.T / ND                                          # G[i, j] = D_i . t_j / 178
        rs = G.sum(1)
        self.a = G - ((rs - np.diag(G)) / (n - 1))[:, None]       # centred on the mean of the other half-A patients
        if V3 is not None:                                        # general (top-3 training factors) and remainder parts
            Gg = (D @ V3) @ (T @ V3).T / ND
            rsg = Gg.sum(1)
            self.a_gen = Gg - ((rsg - np.diag(Gg)) / (n - 1))[:, None]
            self.a_rem = self.a - self.a_gen
        # A2 cosine: cos(D_i, t_j - m_i), m_i = tbar_{-i}
        K = T @ T.T
        m_dot_t = (K.sum(0)[None, :] - K) / (n - 1)               # [i, j] = m_i . t_j  (m_i excludes i)
        mm = (K.sum() - 2 * K.sum(1) + np.diag(K)) / (n - 1) ** 2  # ||m_i||^2
        w2 = np.diag(K)[None, :] - 2 * m_dot_t + mm[:, None]      # ||t_j - m_i||^2
        dn = np.linalg.norm(D, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            self.cos = ND * self.a / (dn[:, None] * np.sqrt(np.maximum(w2, 0)))
        self.cos[~np.isfinite(self.cos)] = 0.0

    def closeness(self, Pe, Ps, T):
        """A3: C[i, j] = 1 if the shuffled prediction of i is closer to t_j than the exposed prediction was."""
        de = ((Pe[:, None, :] - T[None, :, :]) ** 2).sum(2)
        ds = ((Ps[:, None, :] - T[None, :, :]) ** 2).sum(2)
        self.C = (ds < de).astype(float)


def stat_A(blocks, perms, field="a"):
    """Mean over patients of the seed-mean of field[i, perm[i]]. blocks/perms: dict (k, s) -> BlockA / perm array.
    Every patient has exactly one entry per seed, so the overall mean equals the mean of per-patient seed means."""
    tot, cnt = 0.0, 0
    for key, b in blocks.items():
        M = getattr(b, field)
        p = perms[key]
        tot += M[np.arange(b.n), p].sum()
        cnt += b.n
    return tot / cnt


def per_patient_A(blocks, perms, field="a"):
    """Per-patient seed-mean a(i), keyed by (fold, patient index)."""
    out = {}
    for (k, s), b in blocks.items():
        v = getattr(b, field)[np.arange(b.n), perms[(k, s)]]
        for i, x in enumerate(v):
            out.setdefault((k, i), []).append(x)
    return {key: float(np.mean(v)) for key, v in out.items()}


def null_A(blocks, n_perm, rng, fields=("a",)):
    """Permutation null: an independent uniform random derangement for every (fold, seed); predictions held fixed."""
    res = {f: np.empty(n_perm) for f in fields}
    keys = list(blocks)
    for b_ in range(n_perm):
        perms = {key: random_derangement(blocks[key].n, rng) for key in keys}
        for f in fields:
            res[f][b_] = stat_A(blocks, perms, f)
    return res


def draw_classmatched(tc, mem, posi, m_eff, rng):
    """One null partner per entry: uniform over members of class tc[e], excluding the patient itself (posi >= 0)."""
    r = (rng.random(len(tc)) * m_eff).astype(int)
    r = r + ((posi >= 0) & (r >= posi))
    return np.array([mem[u][q] for u, q in zip(tc, r)])


def null_A_classmatched(blocks, perms_obs, cls, n_perm, rng, field="a"):
    """A4: per patient, a null partner drawn uniformly from the other half-A patients with the SAME class as the actual
    partner (vectorised). cls: dict k -> list of class labels in sub order (None = unknown; patient or partner unknown ->
    entry excluded). Returns (observed statistic on eligible entries, null array, number of eligible patient-seed entries)."""
    prep = []
    for (k, s), b in blocks.items():
        c = np.array([x if x is not None else "__NA__" for x in cls[k]], dtype=object)
        p = perms_obs[(k, s)]
        ok = (c != "__NA__") & (c[p] != "__NA__")
        ii = np.flatnonzero(ok)
        if not len(ii):
            continue
        tc = c[p[ii]]                                            # target class = actual partner's class
        mem = {u: np.flatnonzero(c == u) for u in np.unique(tc)}
        m = np.array([len(mem[u]) for u in tc])
        posi = np.array([int(np.searchsorted(mem[u], i)) if c[i] == u else -1 for i, u in zip(ii, tc)])
        m_eff = m - (posi >= 0)
        prep.append((getattr(b, field), ii, p[ii], tc, mem, posi, m_eff))
    obs_v = np.concatenate([M[ii, pj] for M, ii, pj, *_ in prep])
    null = np.empty(n_perm)
    for b_ in range(n_perm):
        tot = cnt = 0
        for M, ii, pj, tc, mem, posi, m_eff in prep:
            j = draw_classmatched(tc, mem, posi, m_eff, rng)
            tot += M[ii, j].sum(); cnt += len(ii)
        null[b_] = tot / cnt
    return float(obs_v.mean()), null, int(len(obs_v))


def summarise(obs, null, side="greater"):
    """Amendment 1: raw statistic, null mean (theoretical 0 for A1/A2 centred forms), null SD, z, one-sided p."""
    sd = float(null.std(ddof=1))
    p = (1 + int((null >= obs).sum() if side == "greater" else (null <= obs).sum())) / (len(null) + 1)
    return {"stat": float(obs), "null_mean": float(null.mean()), "null_sd": sd,
            "z": float((obs - null.mean()) / sd) if sd > 0 else float("nan"), "p_one_sided": p, "n_perm": len(null)}


# ---------------------------------------------------------------- Diagnostic B (patient fixed effects, within transformation)
def twoway_demean(y, g1, g2, tol=1e-13, max_iter=10_000):
    """Residual of y on two sets of fixed effects (alternating projections; exact FWL for the balanced/unbalanced case)."""
    r = y.astype(float).copy()
    n1, n2 = g1.max() + 1, g2.max() + 1
    c1, c2 = np.bincount(g1, minlength=n1), np.bincount(g2, minlength=n2)
    for _ in range(max_iter):
        old = r.copy()
        r -= (np.bincount(g1, r, n1) / np.maximum(c1, 1))[g1]
        r -= (np.bincount(g2, r, n2) / np.maximum(c2, 1))[g2]
        if np.abs(r - old).max() < tol:
            return r
    raise RuntimeError("fixed-effects demeaning did not converge")


def fe_beta(D, x, patient, foldseed):
    """B1: slope of D on x with patient and fold x seed fixed effects, on rows where x is defined."""
    ok = np.isfinite(x)
    if ok.sum() < 3:
        return np.nan, 0
    pu, pi = np.unique(patient[ok], return_inverse=True)
    fu, fi = np.unique(foldseed[ok], return_inverse=True)
    xr = twoway_demean(x[ok], pi, fi)
    if (xr ** 2).sum() < 1e-12:
        return np.nan, 0
    Dr = twoway_demean(D[ok], pi, fi)
    return float((xr * Dr).sum() / (xr ** 2).sum()), int(ok.sum())


def holm(ps):
    """Holm step-down adjusted p-values (order preserved)."""
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def clopper_pearson(k, n, a=0.05):
    from scipy.stats import beta
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


# ---------------------------------------------------------------- data access (frozen functions, read only)
def frozen_modules():
    """The locked analysis modules from the clean fc38550 worktree (imported, never edited)."""
    sys.path.insert(0, str(WT / "code"))
    import ft_common as C            # noqa: E402
    import ft_07_analysis as F7      # noqa: E402
    import e3_02_benchmark_image_check as E  # noqa: E402
    assert Path(F7.__file__).resolve().parent == (WT / "code").resolve(), F7.__file__
    return C, F7, E


def fold_targets(C, F7, E, k, constructor="ridge"):
    """Exactly ft_07.losses_for's target construction for fold k: returns pools, test mask, half-A mask (over test rows),
    Y (all patients x 178, standardised on training patients), V3 (training-target top-3 directions)."""
    import pandas as pd
    pools = pd.read_csv(C.E4 / f"fold{k}/pools.csv")
    pats, test = pools.patient_id.tolist(), pools.test.to_numpy()
    trn = ~test
    elig = pd.read_csv(F7.ELIG).set_index("DRUG_ID").eligible
    T = pd.read_csv(F7.TARGETS / f"{constructor}_ln_ic50_fold{k}.csv", index_col=0).loc[pats]
    cols = elig.reindex(T.columns.astype(int)).fillna(False).to_numpy().astype(bool)
    assert cols.sum() == ND
    Y = E.standardise(T.to_numpy()[:, cols], trn)
    V3 = np.linalg.svd(Y[trn], full_matrices=False)[2][:3].T
    return pools, test, Y, V3


def targets_for(C, F7, E, k, constructor, train):
    """Y exactly as ft_07.losses_for builds it for (fold, constructor, train): standardised on the training patients
    of that train set ('all': all non-test; 'common': non-test patients in the common set). Returns pools, test, Y."""
    import pandas as pd
    pools = pd.read_csv(C.E4 / f"fold{k}/pools.csv")
    pats, test = pools.patient_id.tolist(), pools.test.to_numpy()
    trn = ~test if train == "all" else (~test & pools.in_common.to_numpy())
    elig = pd.read_csv(F7.ELIG).set_index("DRUG_ID").eligible
    T = pd.read_csv(F7.TARGETS / f"{constructor}_ln_ic50_fold{k}.csv", index_col=0).loc[pats]
    cols = elig.reindex(T.columns.astype(int)).fillna(False).to_numpy().astype(bool)
    assert cols.sum() == ND
    return pools, test, E.standardise(T.to_numpy()[:, cols], trn)
