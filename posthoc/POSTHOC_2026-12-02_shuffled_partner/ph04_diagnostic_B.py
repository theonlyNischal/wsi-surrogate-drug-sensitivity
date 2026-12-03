#!/usr/bin/env python
"""POST-HOC Diagnostic B: mismatch severity (PROTOCOL.md section 4 + Amendment 1). CPU only.
Outcome from the LOCKED per-patient, per-seed losses (ridge LN_IC50, image, train all, selected slide); predictors from
the actual partners; permutation null = independent random derangements per (fold, seed), losses held fixed
(conditional association, not a causal effect of retraining). Outputs: results_B.json, null_B_<enc>.npz.
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ph_lib as L  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

r = json.loads((L.OUT / "assembly_checks.json").read_text()); assert all(v for k, v in r.items() if k.startswith("M") and isinstance(v, bool))
C, F7, E = L.frozen_modules()
B = 10_000
cov = pd.read_csv(L.PROJ / "manifests/patient_covariates.csv").set_index("patient_id")
POOLS = {k: pd.read_csv(C.E4 / f"fold{k}/pools.csv") for k in range(5)}
SUB = {k: np.flatnonzero(POOLS[k].in_exposed_t.to_numpy()) for k in range(5)}
IDS = {k: POOLS[k].patient_id.to_numpy()[SUB[k]] for k in range(5)}
T = {k: L.fold_targets(C, F7, E, k, "ridge")[2][SUB[k]] for k in range(5)}
DIST = {k: np.sqrt(((T[k][:, None, :] - T[k][None, :, :]) ** 2).sum(2) / L.ND) for k in range(5)}   # [i, j]
ERv = {k: np.array([cov.loc[p].er if cov.loc[p].er in ("Positive", "Negative") else None for p in IDS[k]], dtype=object) for k in range(5)}
PAv = {k: np.array([None if cov.loc[p].pam50 == "Unknown" else cov.loc[p].pam50 for p in IDS[k]], dtype=object) for k in range(5)}
PERMS = {(k, s): C.shuffle_permutation(POOLS[k], k, s)[1] for k in range(5) for s in L.SEEDS}
KEYS = [(k, s) for k in range(5) for s in L.SEEDS]
pid = np.concatenate([k * 1000 + np.arange(len(SUB[k])) for k, s in KEYS])
fs = np.concatenate([np.full(len(SUB[k]), k * 10 + L.SEEDS.index(s)) for k, s in KEYS])
fold_of = np.concatenate([np.full(len(SUB[k]), k) for k, s in KEYS])


def mism(v, p):
    out = np.full(len(v), np.nan)
    ok = np.array([a is not None and b is not None for a, b in zip(v, v[p])])
    out[ok] = (v[ok] != v[p][ok]).astype(float)
    return out


def predictors(perms):
    x = {"ER": [], "PAM50": [], "dist": []}
    for k, s in KEYS:
        p = perms[(k, s)]
        x["ER"].append(mism(ERv[k], p)); x["PAM50"].append(mism(PAv[k], p))
        x["dist"].append(DIST[k][np.arange(len(p)), p])
    return {n: np.concatenate(v) for n, v in x.items()}


def outcome(enc, ref):
    lk = pd.read_csv(L.PROJ / f"outputs/ft_server_results/analysis/{enc}_selected/patient_loss.csv")
    lk = lk[(lk.constructor == "ridge") & (lk.model == "image") & (lk.train == "all") & (lk.half == "A")]
    lk = lk.set_index(["arm", "seed", "patient_id"]).loss
    D, base, own = [], [], []
    for k, s in KEYS:
        sh = lk.loc[("exposed_shuffled", s)].loc[IDS[k]].to_numpy(); rf = lk.loc[(ref, s)].loc[IDS[k]].to_numpy()
        D.append(sh - rf); base.append(lk.loc[("exposed", s)].loc[IDS[k]].to_numpy())
    return np.concatenate(D), np.concatenate(base)


def b2_design(base):
    """B2 between-patient covariates (patient level): fold, own ER, own PAM50, exposed loss (seed mean), ||t_i||."""
    u, inv = np.unique(pid, return_inverse=True)
    rows = []
    for q in u:
        k, i = divmod(int(q), 1000)
        rows.append({"fold": k, "er": str(ERv[k][i]), "pam": str(PAv[k][i]), "tn": float(np.linalg.norm(T[k][i]) / np.sqrt(L.ND))})
    Z = pd.get_dummies(pd.DataFrame(rows), columns=["fold", "er", "pam"], drop_first=True, dtype=float)
    bm = np.bincount(inv, base) / np.bincount(inv)
    Z["base"] = bm
    return np.column_stack([np.ones(len(u)), Z.to_numpy()]), inv


def b2_beta(Dm, xm, Zm):
    ok = np.isfinite(xm)
    Xd = np.column_stack([xm[ok], Zm[ok]])
    return float(np.linalg.lstsq(Xd, Dm[ok], rcond=None)[0][0])


def pmean(v, inv):
    s = np.bincount(inv, np.nan_to_num(v)); c = np.bincount(inv, np.isfinite(v).astype(float))
    with np.errstate(invalid="ignore"):
        return np.where(c > 0, s / np.maximum(c, 1), np.nan)


res = {"note": "POST-HOC, exploratory. Conditional permutation tests: losses fixed, partner labels permuted.", "n_perm": B}
xo = predictors(PERMS)
info = {}
for n_, v in xo.items():
    if n_ == "dist":
        continue
    d = pd.DataFrame({"pid": pid, "x": v}).dropna()
    g = d.groupby("pid").x
    info[n_] = {"patients_with_defined_values": int(g.size().gt(0).sum()),
                "patients_with_>=2_defined_seeds": int(g.size().ge(2).sum()),
                "patients_with_within_patient_variation": int(g.nunique().gt(1).sum()),
                "rows_defined": int(len(d)), "share_mismatched": float(d.x.mean())}
info["dist"] = {"patients": int(len(np.unique(pid))), "within_patient_variation": "all (continuous)"}
res["informative_patients"] = info
for enc in ("uni", "uni2h"):
    rng = np.random.default_rng({"uni": 21, "uni2h": 22}[enc])
    D, base = outcome(enc, "exposed")
    Dd, _ = outcome(enc, "disjoint")
    Z, inv = b2_design(base)
    Dm = np.bincount(inv, D) / np.bincount(inv)
    obs = {f"B1_{n_}": L.fe_beta(D, v, pid, fs)[0] for n_, v in xo.items()}
    obs.update({f"B2_{n_}": b2_beta(Dm, pmean(v, inv), Z) for n_, v in xo.items()})
    obs.update({f"B3_{n_}": L.fe_beta(Dd, v, pid, fs)[0] for n_, v in xo.items()})
    null = {k: np.empty(B) for k in obs}
    for b_ in range(B):
        perms = {key: L.random_derangement(len(SUB[key[0]]), rng) for key in KEYS}
        xp = predictors(perms)
        for n_, v in xp.items():
            null[f"B1_{n_}"][b_] = L.fe_beta(D, v, pid, fs)[0]
            null[f"B2_{n_}"][b_] = b2_beta(Dm, pmean(v, inv), Z)
            null[f"B3_{n_}"][b_] = L.fe_beta(Dd, v, pid, fs)[0]
    R = {k: {**L.summarise(obs[k], null[k][np.isfinite(null[k])]), "n_rows": L.fe_beta(D, xo[k.split("_", 1)[1]], pid, fs)[1]
             if k.startswith("B1") else None} for k in obs}
    adj = L.holm([R[f"B1_{n_}"]["p_one_sided"] for n_ in ("ER", "PAM50", "dist")])
    for n_, a in zip(("ER", "PAM50", "dist"), adj):
        R[f"B1_{n_}"]["p_holm"] = float(a)
    R["mean_D_shuffled_minus_exposed"] = float(D.mean())
    res[enc] = R
    np.savez_compressed(L.OUT / f"null_B_{enc}.npz", **null)
    print(enc, json.dumps({k: (v["stat"], v["z"], v["p_one_sided"], v.get("p_holm")) for k, v in R.items() if isinstance(v, dict)}, default=float), flush=True)
rd = {}
for n_ in ("ER", "PAM50", "dist"):
    u, v = res["uni"][f"B1_{n_}"], res["uni2h"][f"B1_{n_}"]
    if u["stat"] > 0 and u["p_holm"] < 0.05 and v["stat"] > 0 and v["p_one_sided"] < 0.05:
        rd[n_] = "SUPPORTED"
    elif u["stat"] <= 0 or u["p_one_sided"] >= 0.05:
        rd[n_] = "NOT SUPPORTED"
    else:
        rd[n_] = "INCONCLUSIVE"
res["reading_B1"] = rd
(L.OUT / "results_B.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
print("informative:", json.dumps(info)); print("READING B1:", rd)
