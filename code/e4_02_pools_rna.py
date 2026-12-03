#!/usr/bin/env python
"""
E4 Step 2 -- pretraining pools and RNA inputs for one outer fold (RQ3, proposal §8.4).

Run:  python code/e4_02_pools_rna.py --fold 0

Pools (1,052 patients with a slide; test = outer fold k; train = the other folds):
  m          = half the test fold (rounded down)
  exposed_t  = m test patients, drawn at random within ER group (the exposed half)
  extra_tr   = m training patients, drawn the same way
  common     = POOL_SIZE - m further training patients (not in extra_tr)
  arm disjoint = common + extra_tr        (no test patient)
  arm exposed  = common + exposed_t       (half of the test fold)
  arm common   = common only              (engine check; no test patient)
Pool sizes are equal across the two arms by construction; overlaps are checked in code.

RNA input (TANGLE uses 4,999 genes): Xena HiSeqV2_PANCAN, tumour sample per patient.
The 4,999 genes with the highest variance and the per-gene mean and SD are computed on the
fold's training patients only, then applied to every patient. Identical across arms.

Writes to outputs/e4/fold<k>/:
  pools.csv        patient_id, fold, er_group, test, in_common, in_extra_tr, in_exposed_t
  rna.npy          (1,052, 4,999) float32 z-scores, rows in the order of outputs/e4/cache/index.csv
  rna_minmax.npy   same genes, TANGLE-style per-gene min-max with training min and max (test
                   values may fall outside [0, 1]; not clipped)
  rna_genes.txt    the 4,999 genes
  pools_meta.json  sizes, overlap checks, composition of the substituted sets
"""

import argparse, json, os, subprocess
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("WSI_DRUG_ROOT", "/mnt/d/WSI_DRUG"))
EXPR = ROOT / "01_raw/tcga_brca/expression/TCGA.BRCA.sampleMap_HiSeqV2_PANCAN/HiSeqV2_PANCAN"
SAMPLES = PROJ / "manifests/expression_samples.csv"
INDEX = PROJ / "outputs/e4/cache/index.csv"
SLIDES = PROJ / "outputs/e3/step1/tangle_tcga_embeddings.csv"
FOLDS = PROJ / "manifests/patient_folds.csv"
COVARIATES = PROJ / "manifests/patient_covariates.csv"
POOL_SIZE, N_GENES, SEED = 735, 4999, 42


def code_version():
    def git(*a):
        return subprocess.run(["git", *a], cwd=PROJ, capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", "code"))}


def draw(ids, groups, n, rng):
    """n of ids at random, allocated across groups in proportion (largest remainder)."""
    g = pd.Series(groups, index=ids)
    share = g.value_counts() / len(g) * n
    k = np.floor(share).astype(int)
    k[(share - k).sort_values(ascending=False).index[: n - k.sum()]] += 1
    out = [rng.choice(g.index[g == lev].to_numpy(), k[lev], replace=False) for lev in k.index]
    return np.sort(np.concatenate(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--rna-only-minmax", action="store_true",
                    help="only write rna_minmax.npy (pools and z-scored RNA left as they are)")
    args = ap.parse_args()
    fold_k = args.fold
    out = PROJ / f"outputs/e4/fold{fold_k}"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED + fold_k)

    pats = pd.read_csv(INDEX if INDEX.exists() else SLIDES, usecols=["patient_id"]).patient_id
    f = pd.read_csv(FOLDS).set_index("patient_id").loc[pats]
    test = (f.fold == fold_k).to_numpy()
    te_ids, tr_ids = pats[test].to_numpy(), pats[~test].to_numpy()
    m = int(test.sum() // 2)
    er = f.er_group
    exposed_t = draw(te_ids, er.loc[te_ids].to_numpy(), m, rng)
    extra_tr = draw(tr_ids, er.loc[tr_ids].to_numpy(), m, rng)
    rest = np.setdiff1d(tr_ids, extra_tr)
    common = draw(rest, er.loc[rest].to_numpy(), POOL_SIZE - m, rng)

    disjoint, exposed = set(common) | set(extra_tr), set(common) | set(exposed_t)
    checks = {"disjoint_has_test": len(disjoint & set(te_ids)),
              "exposed_test_count": len(exposed & set(te_ids)),
              "common_has_test": len(set(common) & set(te_ids)),
              "extra_overlaps_common": len(set(extra_tr) & set(common)),
              "pool_sizes": [len(disjoint), len(exposed)]}
    assert checks["disjoint_has_test"] == 0 and checks["common_has_test"] == 0
    assert checks["exposed_test_count"] == m and checks["extra_overlaps_common"] == 0
    assert len(disjoint) == len(exposed) == POOL_SIZE

    pools = pd.DataFrame({"patient_id": pats, "fold": f.fold.to_numpy(), "er_group": er.to_numpy(),
                          "test": test, "in_common": pats.isin(common).to_numpy(),
                          "in_extra_tr": pats.isin(extra_tr).to_numpy(),
                          "in_exposed_t": pats.isin(exposed_t).to_numpy()})
    pools.to_csv(out / "pools.csv", index=False)

    # composition of the substituted sets and of the two test halves
    cov = pd.read_csv(COVARIATES).set_index("patient_id")
    tangle = pd.read_csv(SLIDES, usecols=["patient_id", "in_tangle_rna"]).set_index("patient_id").in_tangle_rna
    sets = {"extra_tr": extra_tr, "exposed_t": exposed_t,
            "test_not_exposed": np.setdiff1d(te_ids, exposed_t)}
    comp = {name: {"n": len(ids),
                   "er_positive": round(float((cov.er.loc[ids] == "Positive").mean()), 3),
                   "pam50": cov.pam50.loc[ids].value_counts().to_dict(),
                   "stage": cov.stage.loc[ids].value_counts().to_dict(),
                   "in_released_tangle_pool": round(float(tangle.loc[ids].mean()), 3)}
            for name, ids in sets.items()}

    # RNA: tumour sample per patient; genes and scaling from training patients only
    s = pd.read_csv(SAMPLES)
    s = s[s.included & (s.sample_type.astype(str).str.zfill(2) == "01")].set_index("patient_id").sample_id
    x = pd.read_csv(EXPR, sep="\t", index_col=0, usecols=lambda c: c == "sample" or c in set(s.loc[pats]))
    x = x[s.loc[pats].to_numpy()].T.set_axis(pats, axis=0)
    if x.isna().any().any():
        raise SystemExit("missing expression values")
    xtr = x.loc[tr_ids]
    genes = xtr.var(ddof=1).sort_values(ascending=False).index[:N_GENES]
    mu, sd = xtr[genes].mean(), xtr[genes].std(ddof=1)
    rna = ((x[genes] - mu) / sd).to_numpy(np.float32)
    lo, hi = xtr[genes].min(), xtr[genes].max()
    rna_mm = ((x[genes] - lo) / (hi - lo)).to_numpy(np.float32)     # TANGLE-style, training min/max
    np.save(out / "rna_minmax.npy", rna_mm)
    if args.rna_only_minmax:
        assert (pd.read_csv(out / "rna_genes.txt", header=None)[0].to_numpy() == genes.to_numpy()).all()
        print("rna_minmax.npy written; test-patient values outside [0, 1]:",
              round(float(((rna_mm[test] < 0) | (rna_mm[test] > 1)).mean()), 4))
        return
    np.save(out / "rna.npy", rna)
    (out / "rna_genes.txt").write_text("\n".join(genes) + "\n")

    meta = {"code": code_version(), "fold": fold_k, "seed": SEED + fold_k, "pool_size": POOL_SIZE,
            "m_substituted": m, "n_test": int(test.sum()), "n_train": int((~test).sum()),
            "n_common": len(common), "checks": checks, "composition": comp,
            "rna": {"source": "Xena HiSeqV2_PANCAN, tumour sample (-01)", "n_genes": N_GENES,
                    "selection": "top variance on fold training patients", "scaling": "z-score, training stats"}}
    (out / "pools_meta.json").write_text(json.dumps(meta, indent=2, default=int) + "\n")
    print(json.dumps(meta, indent=2, default=int))


if __name__ == "__main__":
    main()
