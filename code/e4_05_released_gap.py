#!/usr/bin/env python
"""
E4 diagnostic -- why is the released TANGLE checkpoint (image Spearman 0.68) stronger than
our retrained aggregators (0.52-0.54) on fold 0?

Run:  python code/e4_05_released_gap.py      (after E4 Steps 1-4 for fold 0)

  1. TANGLE's shipped RNA vectors: share of genes with min 0 and max 1 (min-max scaling).
  2. Image ridge on fold 0 (ridge LN_IC50, 178 eligible drugs; as E4 Step 4) for the released
     checkpoint and our three arms, scored separately on the test patients the released
     checkpoint never saw (not in TANGLE's pretraining set) and on those it saw.
(The tile cache was checked separately: released embeddings from the 4,096-tile cache vs all
tiles, median cosine 0.9996; outputs/e4/fold0/released_cache4096_embeddings.csv.)
Prints only; descriptive.
"""
import glob, sys
import numpy as np, pandas as pd, torch
R = np.stack([torch.load(f).numpy() for f in sorted(glob.glob("data/dstore/03_rna_pt/*.pt"))])
print("per-gene min==0:", np.mean(np.isclose(R.min(0), 0)).round(3), " max==1:", np.mean(np.isclose(R.max(0), 1)).round(3))
sys.path.insert(0, "code")
from rq1_05c_covariates import GROUPS, design_matrix
from e3_02_benchmark_image_check import col_spearman, ridge, standardise
pools = pd.read_csv("outputs/e4/fold0/pools.csv"); pats = pools.patient_id; test = pools.test.to_numpy()
rel = pd.read_csv("outputs/e3/step1/tangle_tcga_embeddings.csv").set_index("patient_id").loc[pats]
unexp = ~rel.in_tangle_rna.to_numpy()
elig = pd.read_csv("manifests/drug_eligibility.csv").set_index("DRUG_ID").eligible
T = pd.read_csv("outputs/rq1/step4/sanger_g5000/targets/ridge_ln_ic50_fold0.csv", index_col=0).loc[pats]
cols = elig.reindex(T.columns.astype(int)).fillna(False).to_numpy().astype(bool)
Y = standardise(T.to_numpy()[:, cols], ~test)
src = {"released": rel.filter(regex=r"^e\d+$")}
for arm in ["disjoint", "exposed", "common"]:
    src[arm] = pd.read_csv(f"outputs/e4/fold0/{arm}_s1234/embeddings.csv").set_index("patient_id").loc[pats]
print("fold-0 test patients never in released TANGLE pool:", int((test & unexp).sum()), "of", int(test.sum()))
for k, E in src.items():
    X = standardise(E.to_numpy(), ~test)
    P, _ = ridge(X[~test], Y[~test], X[test])
    u = unexp[test]
    print(f"{k:9s} test-all {np.nanmean(col_spearman(P, Y[test])):.3f}  released-unexposed {np.nanmean(col_spearman(P[u], Y[test][u])):.3f}  released-exposed {np.nanmean(col_spearman(P[~u], Y[test][~u])):.3f}")
