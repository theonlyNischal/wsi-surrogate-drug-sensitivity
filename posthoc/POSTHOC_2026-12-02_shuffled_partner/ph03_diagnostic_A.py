#!/usr/bin/env python
"""POST-HOC Diagnostic A: partner-target alignment (PROTOCOL.md section 3 + Amendment 1). CPU only.
Runs only after ph01 (parity) and ph02 (assembly) passed. Predictions are held fixed; only partner labels are permuted:
the p-values measure CONDITIONAL partner-specific association, not causal effects of retraining (Amendment 1).
Outputs: results_A.json, null_A_<enc>.npz (all permutation distributions), patient_A_<enc>.csv.
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ph_lib as L  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

for f in ("assembly_checks.json",):
    r = json.loads((L.OUT / f).read_text()); assert all(v for k, v in r.items() if k.startswith("M") and isinstance(v, bool)), "assembly gate"
C, F7, E = L.frozen_modules()
B, NBOOT = 10_000, 2_000
cov = pd.read_csv(L.PROJ / "manifests/patient_covariates.csv").set_index("patient_id")
POOLS = {k: pd.read_csv(C.E4 / f"fold{k}/pools.csv") for k in range(5)}
SUB = {k: np.flatnonzero(POOLS[k].in_exposed_t.to_numpy()) for k in range(5)}
IDS = {k: POOLS[k].patient_id.to_numpy()[SUB[k]] for k in range(5)}
PERMS = {(k, s): C.shuffle_permutation(POOLS[k], k, s)[1] for k in range(5) for s in L.SEEDS}


def assemble(enc, rep, constructor, model):
    idx = pd.read_csv(L.OUT / f"index_{enc}_{rep}.csv")
    Pr = np.load(L.OUT / f"predictions_{enc}_{rep}.npy", mmap_mode="r")
    out = {}
    for k in range(5):
        pools, test, Y, V3 = L.fold_targets(C, F7, E, k, constructor)
        T = Y[SUB[k]]
        P = {}
        for arm in ("disjoint", "exposed", "exposed_shuffled"):
            for s in L.SEEDS:
                sel = ((idx.fold == k) & (idx.constructor == constructor) & (idx.model == model) & (idx.train == "all")
                       & (idx.arm == arm) & (idx.seed == s) & (idx.half == "A")).to_numpy()
                assert (idx.patient_id.to_numpy()[sel] == IDS[k]).all()
                P[(arm, s)] = np.array(Pr[sel])
        out[k] = (T, V3, P)
    return out


def blocks_for(data, ref="exposed", closeness=False):
    bl = {}
    for k, (T, V3, P) in data.items():
        for s in L.SEEDS:
            b = L.BlockA(P[("exposed_shuffled", s)] - P[(ref, s)], T, V3)
            if closeness:
                b.closeness(P[(ref, s)], P[("exposed_shuffled", s)], T)
            bl[(k, s)] = b
    return bl


def bootstrap(blocks, rng):
    pp = L.per_patient_A(blocks, PERMS)
    by_fold = {k: np.array([v for (kk, _), v in pp.items() if kk == k]) for k in range(5)}
    n = sum(len(v) for v in by_fold.values())
    draws = [sum(v[rng.integers(0, len(v), len(v))].sum() for v in by_fold.values()) / n for _ in range(NBOOT)]
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))], pp


def reading(r_uni, r_u2):
    pos = lambda r: r["stat"] > 0 and r["p_one_sided"] < 0.05
    if pos(r_uni) and pos(r_u2):
        return "SUPPORTED (both encoders S_A > 0, p < 0.05)"
    if r_uni["stat"] <= r_uni["null_mean"] and r_u2["stat"] <= r_u2["null_mean"]:
        return "NOT SUPPORTED; partner-alignment prediction FALSIFIED in this setting (both at or below the null centre)"
    if not pos(r_uni) and not pos(r_u2):
        return "NOT SUPPORTED (neither encoder meets S_A > 0 with p < 0.05)"
    return "INCONCLUSIVE (exactly one encoder meets the criterion)"


res = {"note": "POST-HOC, exploratory. Conditional permutation tests: predictions fixed, partner labels permuted.",
       "n_perm": B, "n_boot": NBOOT}
for enc in ("uni", "uni2h"):
    rng = np.random.default_rng({"uni": 11, "uni2h": 12}[enc])
    data = assemble(enc, "selected", "ridge", "image")
    bl = blocks_for(data, closeness=True)
    fields = ("a", "a_gen", "a_rem", "cos", "C")
    null = L.null_A(bl, B, rng, fields)
    R = {f: L.summarise(L.stat_A(bl, PERMS, f), null[f]) for f in fields}
    R["a"]["bootstrap_95_descriptive"], pp = bootstrap(bl, rng)
    R["a"]["parts_sum_check"] = float(R["a_gen"]["stat"] + R["a_rem"]["stat"] - R["a"]["stat"])
    inv = {key: np.argsort(p) for key, p in PERMS.items()}
    R["reverse_mapping_control"] = L.summarise(L.stat_A(bl, inv, "a"), null["a"])
    for cname, getter in (("A4_ER_matched", lambda pid: (lambda v: v if v in ("Positive", "Negative") else None)(cov.loc[pid].er)),
                          ("A4_PAM50_matched", lambda pid: (lambda v: None if v == "Unknown" else v)(cov.loc[pid].pam50))):
        cls = {k: [getter(p) for p in IDS[k]] for k in range(5)}
        obs, nl, ne = L.null_A_classmatched(bl, PERMS, cls, B, rng, "a")
        R[cname] = {**L.summarise(obs, nl), "n_patient_seed_entries": ne}
        null[cname] = nl
    for sname, (rep, cons, mod) in {"A5_combined_model": ("selected", "ridge", "combined"),
                                     "A5_knn_targets": ("selected", "knn", "image"),
                                     "A5_mean_representation": ("mean", "ridge", "image")}.items():
        b2 = blocks_for(assemble(enc, rep, cons, mod))
        nl = L.null_A(b2, B, rng, ("a",))["a"]
        R[sname] = L.summarise(L.stat_A(b2, PERMS, "a"), nl); null[sname] = nl
    b6 = blocks_for(data, ref="disjoint")
    nl = L.null_A(b6, B, rng, ("a",))["a"]
    R["A6_disjoint_reference_descriptive"] = L.summarise(L.stat_A(b6, PERMS, "a"), nl); null["A6"] = nl
    res[enc] = R
    np.savez_compressed(L.OUT / f"null_A_{enc}.npz", **{k: v for k, v in null.items()})
    pd.DataFrame([{"fold": k, "i": i, "patient_id": IDS[k][i], "a_seed_mean": v} for (k, i), v in pp.items()]
                 ).to_csv(L.OUT / f"patient_A_{enc}.csv", index=False)
    print(enc, json.dumps({k: (v["stat"], v["z"], v["p_one_sided"]) if "stat" in v else v for k, v in R.items()}, default=float), flush=True)
res["reading_primary_A1"] = reading(res["uni"]["a"], res["uni2h"]["a"])
res["reading_parts"] = {f: {e: ("aligned" if res[e][f]["p_one_sided"] < 0.05 and res[e][f]["stat"] > 0 else "not aligned")
                            for e in ("uni", "uni2h")} for f in ("a_gen", "a_rem")}
res["reading_A4"] = {c: {e: ("beyond class (p < 0.05)" if res[e][c]["p_one_sided"] < 0.05 and res[e][c]["stat"] > res[e][c]["null_mean"]
                             else "not beyond class") for e in ("uni", "uni2h")} for c in ("A4_ER_matched", "A4_PAM50_matched")}
(L.OUT / "results_A.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
print("READING A1:", res["reading_primary_A1"]); print("parts:", res["reading_parts"]); print("A4:", res["reading_A4"])
