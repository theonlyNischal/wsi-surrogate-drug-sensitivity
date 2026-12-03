#!/usr/bin/env python
"""
E4 Step 8 -- allocation re-draws for the sensitivity check (approved 2026-11-23; plan in PROGRESS.md).

Run:  python code/e4_08_redraw_pools.py --draw 1        (and --draw 2)

For each outer fold k, starting from the ORIGINAL allocation (outputs/e4/fold<k>/pools.csv):
  common     kept exactly as in the original (735 - m training patients)
  exposed_t  re-drawn: m test patients, ER-stratified (largest remainder, as E4 Step 2)
  extra_tr   re-drawn: m training patients from those NOT in the common pool, ER-stratified
So only half A and the substituted training patients change; pool size, test fold, common pool,
RNA preprocessing and downstream labels are identical to the original experiment.
Allocation seed = 50,000 + 1,000 * draw + k (recorded).

Writes to outputs/e4/redraw_<draw>/fold<k>/ (never to the original fold directories):
  pools.csv        same columns and row order as the original
  pools_meta.json  seeds, checks, overlap with the original allocation, composition of the sets
Refuses to overwrite an existing pools.csv unless the new one is byte-identical.
"""

import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e4_02_pools_rna import code_version, draw                                      # noqa: E402

PROJ = Path(__file__).resolve().parents[1]
E4 = PROJ / "outputs/e4"
COVARIATES = PROJ / "manifests/patient_covariates.csv"
POOL_SIZE = 735


def composition(ids, cov):
    return {"n": len(ids),
            "er_positive": round(float((cov.er.loc[ids] == "Positive").mean()), 3),
            "pam50": cov.pam50.loc[ids].value_counts().to_dict(),
            "stage": cov.stage.loc[ids].value_counts().to_dict()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draw", type=int, required=True, choices=[1, 2])
    a = ap.parse_args()
    cov = pd.read_csv(COVARIATES).set_index("patient_id")
    summary = []
    for k in range(5):
        orig = pd.read_csv(E4 / f"fold{k}/pools.csv")
        pats, test = orig.patient_id, orig.test.to_numpy()
        er = orig.set_index("patient_id").er_group
        m = int(orig.in_exposed_t.sum())
        alloc_seed = 50_000 + 1_000 * a.draw + k
        rng = np.random.default_rng(alloc_seed)

        common = pats[orig.in_common.to_numpy()].to_numpy()
        te_ids = pats[test].to_numpy()
        cand_tr = pats[~test & ~orig.in_common.to_numpy()].to_numpy()       # training, outside common
        exposed_t = draw(te_ids, er.loc[te_ids].to_numpy(), m, rng)
        extra_tr = draw(cand_tr, er.loc[cand_tr].to_numpy(), m, rng)

        new = orig.copy()
        new["in_extra_tr"] = pats.isin(extra_tr).to_numpy()
        new["in_exposed_t"] = pats.isin(exposed_t).to_numpy()
        disjoint, exposed = set(common) | set(extra_tr), set(common) | set(exposed_t)
        checks = {"common_unchanged": bool((new.in_common == orig.in_common).all()),
                  "disjoint_has_test": len(disjoint & set(te_ids)),
                  "exposed_test_count": len(exposed & set(te_ids)),
                  "extra_overlaps_common": len(set(extra_tr) & set(common)),
                  "pool_sizes": [len(disjoint), len(exposed)]}
        assert checks["common_unchanged"] and checks["disjoint_has_test"] == 0
        assert checks["exposed_test_count"] == m and checks["extra_overlaps_common"] == 0
        assert len(disjoint) == len(exposed) == POOL_SIZE

        orig_A = set(pats[orig.in_exposed_t.to_numpy()])
        orig_X = set(pats[orig.in_extra_tr.to_numpy()])
        overlap = {"half_A_shared_with_original": len(set(exposed_t) & orig_A),
                   "extra_tr_shared_with_original": len(set(extra_tr) & orig_X),
                   "expected_A_overlap_if_random": round(m * m / len(te_ids), 1)}
        sets = {"extra_tr": extra_tr, "exposed_t (half A)": exposed_t,
                "test_not_exposed (half B)": np.setdiff1d(te_ids, exposed_t)}
        meta = {"code": code_version(), "draw": a.draw, "fold": k, "allocation_seed": alloc_seed,
                "source": f"outputs/e4/fold{k}/pools.csv (common pool kept)", "m_substituted": m,
                "n_test": int(test.sum()), "checks": checks, "overlap_with_original": overlap,
                "composition": {n: composition(ids, cov) for n, ids in sets.items()},
                "half_A_ids": sorted(exposed_t.tolist()), "extra_tr_ids": sorted(extra_tr.tolist())}

        out = E4 / f"redraw_{a.draw}/fold{k}"
        out.mkdir(parents=True, exist_ok=True)
        text = new.to_csv(index=False)
        if (out / "pools.csv").exists() and (out / "pools.csv").read_text() != text:
            raise SystemExit(f"{out / 'pools.csv'} exists and differs; refusing to overwrite")
        (out / "pools.csv").write_text(text)
        (out / "pools_meta.json").write_text(json.dumps(meta, indent=2, default=int) + "\n")
        c = meta["composition"]
        summary.append({"fold": k, "seed": alloc_seed, "m": m, **overlap,
                        "ER+ A": c["exposed_t (half A)"]["er_positive"],
                        "ER+ B": c["test_not_exposed (half B)"]["er_positive"],
                        "ER+ extra": c["extra_tr"]["er_positive"]})
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
