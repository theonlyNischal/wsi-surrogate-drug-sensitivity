#!/usr/bin/env python
"""
UNI2-h smoke test, CPU-level validation (senior's step 2, 27 Nov 2026). No training.

Run:  python -I code/uni2h_03_validate.py --fold 1      (after e4_01_cache_tiles.py --features uni2h)

1. Allocation: copies outputs/e4/fold<k>/pools.csv to outputs/e4_uni2h/fold<k>/pools.csv (byte copy;
   refuses to overwrite a different file) so the UNI2-h run uses the ORIGINAL allocation.
2. Checks (any failure -> exit 1, which is a stop condition):
   cache     shape (1052, 4096, 1536) fp16; SHA-256 equals cache_meta.json; every cached row finite;
             rows past n_cached are zero; n_cached = min(n_tiles, 4096)
   mapping   index patient order and slide identical to the original E4 cache index (same slide per
             patient); each slide name begins with its patient ID; n_tiles equals the UNI2-h coverage
   pools     arm sizes (common + extra_tr = common + exposed_t = 735); disjoint arm holds no test
             patient; common arm holds no test patient; exposed arm holds exactly the half-A test patients
   RNA       min-max and z files: shape (1052, 4999), finite; SHA-256 recorded

Writes outputs/e4_uni2h/validation_fold<k>.json
"""
import argparse, hashlib, json, shutil, sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parents[1]
E4, EXP = PROJ / "outputs/e4", PROJ / "outputs/e4_uni2h"
CACHE = EXP / "cache"
POOL_SIZE, DIM, MAX_TILES, N_GENES = 735, 1536, 4096, 4999


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    k = ap.parse_args().fold
    checks, info = {}, {}

    # 1. allocation (original pools, byte copy)
    src, dst = E4 / f"fold{k}/pools.csv", EXP / f"fold{k}/pools.csv"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        checks["pools_copy_identical"] = dst.read_bytes() == src.read_bytes()
    else:
        shutil.copyfile(src, dst)
        checks["pools_copy_identical"] = dst.read_bytes() == src.read_bytes()
    info["pools_sha256"] = sha256(dst)

    # 2a. cache
    meta = json.loads((CACHE / "cache_meta.json").read_text())
    tiles = np.load(CACHE / "tiles_fp16.npy", mmap_mode="r")
    checks["cache_shape"] = tiles.shape == (1052, MAX_TILES, DIM) and tiles.dtype == np.float16
    info["cache_sha256"] = sha256(CACHE / "tiles_fp16.npy")
    checks["cache_sha256_matches_meta"] = info["cache_sha256"] == meta["tiles_sha256"]
    idx = pd.read_csv(CACHE / "index.csv")
    checks["n_cached_rule"] = bool((idx.n_cached == np.minimum(idx.n_tiles, MAX_TILES)).all())
    finite, pad_zero = True, True
    for i, n in enumerate(idx.n_cached):
        x = np.asarray(tiles[i])
        finite &= bool(np.isfinite(x[:n]).all())
        pad_zero &= bool((x[n:] == 0).all())
    checks["cached_rows_finite"], checks["padding_zero"] = finite, pad_zero

    # 2b. slide-to-patient mapping
    orig = pd.read_csv(E4 / "cache/index.csv")
    cov = pd.read_csv(PROJ / "outputs/uni2h/coverage.csv").set_index("patient_id")
    checks["patient_order_matches_uni_cache"] = bool((idx.patient_id == orig.patient_id).all())
    checks["slide_matches_uni_cache"] = bool((idx.slide == orig.slide).all())
    checks["slide_belongs_to_patient"] = bool(all(s.startswith(p + "-") for p, s in zip(idx.patient_id, idx.slide)))
    checks["n_tiles_matches_coverage"] = bool((idx.n_tiles.to_numpy() == cov.uni2h_patches.loc[idx.patient_id].to_numpy()).all())
    info["uni2h_over_uni_tiles"] = {q: round(float(v), 3) for q, v in
                                    (idx.n_tiles / orig.n_tiles).quantile([0, .25, .5, .75, 1]).items()}

    # 2c. pools
    pools = pd.read_csv(dst)
    checks["pools_patient_order_matches_cache"] = bool((pools.patient_id == idx.patient_id).all())
    test = pools.test.to_numpy()
    arms = {"common": pools.in_common, "disjoint": pools.in_common | pools.in_extra_tr,
            "exposed": pools.in_common | pools.in_exposed_t}
    arms = {a: m.to_numpy() for a, m in arms.items()}
    info["arm_sizes"] = {a: int(m.sum()) for a, m in arms.items()}
    info["n_test"], info["n_half_A"] = int(test.sum()), int(pools.in_exposed_t.sum())
    checks["disjoint_and_exposed_size_735"] = info["arm_sizes"]["disjoint"] == POOL_SIZE == info["arm_sizes"]["exposed"]
    checks["disjoint_has_no_test_patient"] = not (arms["disjoint"] & test).any()
    checks["common_has_no_test_patient"] = not (arms["common"] & test).any()
    checks["exposed_test_is_half_A"] = bool(((arms["exposed"] & test) == pools.in_exposed_t.to_numpy()).all())

    # 2d. RNA (original preprocessing)
    for name in ["rna_minmax.npy", "rna.npy"]:
        r = np.load(E4 / f"fold{k}/{name}", mmap_mode="r")
        checks[f"{name}_shape_finite"] = r.shape == (1052, N_GENES) and bool(np.isfinite(r).all())
        info[f"{name}_sha256"] = sha256(E4 / f"fold{k}/{name}")

    res = {"fold": k, "pass": all(checks.values()), "checks": checks, "info": info, "cache_meta": meta}
    (EXP / f"validation_fold{k}.json").write_text(json.dumps(res, indent=2, default=bool) + "\n")
    print(json.dumps(res, indent=2, default=bool))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
