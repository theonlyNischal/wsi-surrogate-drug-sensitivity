#!/usr/bin/env python
"""
E4 Step 11 -- sensitivity of the primary DiD to the reused fold-0 pilot encoders.

Run:  python code/e4_11_pilot_reuse_sensitivity.py

The fold-0 seed-1234 min-max disjoint and exposed encoders were trained in the pilot, before the
full plan was fixed, and reused in the full run (e4_06 driver). The pilot results informed the
choice of min-max scaling as primary. This step recomputes the primary DiD from the saved
patient losses (outputs/e4/full/patient_loss.csv; no refitting) with
  all            every encoder (the primary analysis; check against did.csv)
  drop_pilot     fold-0 seed-1234 encoders removed (fold 0 then averages seeds 1235-1236)
  drop_fold0     fold 0 removed entirely
Same definitions as e4_07: per-patient loss averaged over seeds within arm, paired difference
disjoint - exposed, DiD = mean(A) - mean(B); 95% CI from 1,000 bootstrap draws of patients
within fold x half (seed 42; the draw sequence differs from e4_07, which shares its generator
across contrasts, so CI endpoints differ slightly from did.csv).

Writes outputs/e4/pilot_reuse/did.csv and meta.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e3_02_benchmark_image_check import code_version  # noqa: E402

PROJ = Path(__file__).resolve().parents[1]
FULL = PROJ / "outputs/e4/full"
OUT = PROJ / "outputs/e4/pilot_reuse"
N_BOOT, SEED = 1000, 42


def did(g):
    p = g.groupby(["arm", "fold", "patient_id", "half"]).loss.mean().unstack("arm").reset_index()
    d = (p.disjoint - p.exposed).to_numpy()
    A = (p.half == "A").to_numpy()
    strata = [np.flatnonzero(((p.fold == f) & (p.half == h)).to_numpy()) for f in sorted(p.fold.unique()) for h in "AB"]
    stat = lambda i: d[i][A[i]].mean() - d[i][~A[i]].mean()
    rng = np.random.default_rng(SEED)
    bs = np.array([stat(np.concatenate([s[rng.integers(0, len(s), len(s))] for s in strata])) for _ in range(N_BOOT)])
    return {"n_A": int(A.sum()), "n_B": int((~A).sum()), "dmse_A": float(d[A].mean()), "dmse_B": float(d[~A].mean()),
            "did": float(stat(np.arange(len(d)))), "did_ci_low": float(np.percentile(bs, 2.5)),
            "did_ci_high": float(np.percentile(bs, 97.5))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L = pd.read_csv(FULL / "patient_loss.csv")
    g = L[(L.constructor == "ridge") & (L.rna == "minmax") & (L.model == "image") & L.arm.isin(["disjoint", "exposed"])]
    pilot = (g.fold == 0) & (g.seed == 1234)
    rows = [{"analysis": "all"} | did(g), {"analysis": "drop_pilot"} | did(g[~pilot]),
            {"analysis": "drop_fold0"} | did(g[g.fold != 0])]
    R = pd.DataFrame(rows)
    ref = pd.read_csv(FULL / "did.csv")
    ref = ref[(ref.contrast == "main") & (ref.constructor == "ridge") & (ref.model == "image")].iloc[0]
    assert abs(R.did[0] - ref.did) < 1e-4, (R.did[0], ref.did)
    R.to_csv(OUT / "did.csv", index=False, float_format="%.6f")
    (OUT / "meta.json").write_text(json.dumps({"code": code_version(), "n_boot": N_BOOT, "seed": SEED,
                                               "check": "analysis 'all' equals outputs/e4/full/did.csv main DiD"},
                                              indent=2) + "\n")
    print(R.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
