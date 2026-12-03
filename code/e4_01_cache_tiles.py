#!/usr/bin/env python
"""
E4 Step 1 -- tile cache for aggregator pretraining (RQ3).

Run:  python code/e4_01_cache_tiles.py                      (UNI, original)
      python -I code/e4_01_cache_tiles.py --features uni2h  (UNI2-h smoke test, 27 Nov 2026)

For each of the 1,052 analysis slides (one per patient, the slide used in E3 Step 1), store
a fixed random sample of up to 4,096 UNI tile features (all tiles if the slide has fewer)
in one fp16 memmap. Pretraining then draws 2,048 tiles per slide per epoch from this cache
instead of reading 50 GB of features every epoch.

Departure from TANGLE (recorded): TANGLE samples from all tiles of a slide; here sampling is
from a fixed 4,096-tile subset (median slide has about 11,000 tiles). The cache is identical
for every arm, so it cannot create a difference between arms. Slide embeddings for
downstream use are computed from the same cached tiles.

Writes to outputs/e4/cache/ (large, never committed):
  tiles_fp16.npy   memmap (1,052, 4,096, 1,024) float16; rows past n_cached are zero
  index.csv        row, patient_id, slide, n_tiles, n_cached
  cache_meta.json  settings, seed, code version

--features uni2h (second-encoder adapter; senior's approval of 26-27 Nov 2026): reads the official
precomputed UNI2-h features (MahmoodLab/UNI2-h-features, TRIDENT 20x 256 px, CC-BY-NC-ND 4.0; never
redistributed) from data/fast/uni2h_tcga/<slide>.h5 for the SAME slide of each patient, in the same
row order, and writes a separate cache to outputs/e4_uni2h/cache/ (DIM 1536). Same 4,096-tile cap
and sampling seed. Tile counts come from the UNI2-h files (checked against outputs/uni2h/coverage.csv),
so they differ from the UNI counts: the tissue masks differ. Additional checks: finite features,
slide name begins with the patient ID. cache_meta.json also records the SHA-256 of the cache and index.
The default (--features uni) path is unchanged.
"""

import argparse, hashlib, json, subprocess, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJ = Path(__file__).resolve().parents[1]
UNI = PROJ / "data/fast/uni_tcga"
SLIDES = PROJ / "outputs/e3/step1/tangle_tcga_embeddings.csv"
OUT = PROJ / "outputs/e4/cache"
MAX_TILES, DIM, SEED = 4096, 1024, 42
UNI2H = PROJ / "data/fast/uni2h_tcga"
UNI2H_COVERAGE = PROJ / "outputs/uni2h/coverage.csv"
UNI2H_OUT, UNI2H_DIM = PROJ / "outputs/e4_uni2h/cache", 1536


def code_version():
    def git(*a):
        return subprocess.run(["git", *a], cwd=PROJ, capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", "code"))}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main_uni2h():
    import h5py
    t0 = time.time()
    out = UNI2H_OUT
    if (out / "tiles_fp16.npy").exists():
        raise SystemExit(f"{out}/tiles_fp16.npy exists; refusing to overwrite")
    out.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(SLIDES, usecols=["patient_id", "slide"])
    cov = pd.read_csv(UNI2H_COVERAGE).set_index("patient_id").loc[s.patient_id]
    if not (cov.slide_used.to_numpy() == s.slide.to_numpy()).all():
        raise SystemExit("UNI2-h slide differs from the E3 selected slide for some patient")
    mm = np.lib.format.open_memmap(out / "tiles_fp16.npy", mode="w+", dtype=np.float16,
                                   shape=(len(s), MAX_TILES, UNI2H_DIM))
    rng = np.random.default_rng(SEED)
    n_tiles, n_cached = [], []
    for i, r in s.iterrows():
        if not r.slide.startswith(r.patient_id + "-"):
            raise SystemExit(f"slide {r.slide} does not belong to {r.patient_id}")
        with h5py.File(UNI2H / f"{r.slide}.h5", "r") as h:
            x = h["features"][0]
        if x.ndim != 2 or x.shape[1] != UNI2H_DIM or len(x) != cov.uni2h_patches.iloc[i]:
            raise SystemExit(f"{r.slide}: features {x.shape}, coverage recorded {cov.uni2h_patches.iloc[i]}")
        if not np.isfinite(x).all() or np.abs(x).max() > 6e4:
            raise SystemExit(f"{r.slide}: non-finite or fp16-overflowing features")
        keep = np.sort(rng.choice(len(x), MAX_TILES, replace=False)) if len(x) > MAX_TILES else np.arange(len(x))
        mm[i, :len(keep)] = x[keep].astype(np.float16)
        n_tiles.append(len(x)); n_cached.append(len(keep))
        if i % 100 == 0:
            print(f"{i}/{len(s)} ({time.time() - t0:.0f}s)", flush=True)
    mm.flush(); del mm
    s.assign(n_tiles=n_tiles, n_cached=n_cached).rename_axis("row").to_csv(out / "index.csv")
    meta = {"code": code_version(), "features": "uni2h", "source": "MahmoodLab/UNI2-h-features (TRIDENT 20x 256px)",
            "dim": UNI2H_DIM, "max_tiles": MAX_TILES, "dtype": "float16", "seed": SEED,
            "n_slides": len(s), "n_slides_below_max": int((np.array(n_cached) < MAX_TILES).sum()),
            "tiles_sha256": sha256(out / "tiles_fp16.npy"), "index_sha256": sha256(out / "index.csv"),
            "runtime_s": round(time.time() - t0)}
    (out / "cache_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", choices=["uni", "uni2h"], default="uni")
    if ap.parse_args().features == "uni2h":
        return main_uni2h()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(SLIDES, usecols=["patient_id", "slide", "n_tiles"])
    mm = np.lib.format.open_memmap(OUT / "tiles_fp16.npy", mode="w+", dtype=np.float16,
                                   shape=(len(s), MAX_TILES, DIM))
    rng = np.random.default_rng(SEED)
    n_cached = []
    for i, r in s.iterrows():
        x = torch.load(UNI / f"{r.slide}.pt", map_location="cpu").numpy()
        if len(x) != r.n_tiles:
            raise SystemExit(f"{r.slide}: {len(x)} tiles, E3 Step 1 recorded {r.n_tiles}")
        keep = np.sort(rng.choice(len(x), MAX_TILES, replace=False)) if len(x) > MAX_TILES else np.arange(len(x))
        mm[i, :len(keep)] = x[keep].astype(np.float16)
        n_cached.append(len(keep))
        if i % 100 == 0:
            print(f"{i}/{len(s)} ({time.time() - t0:.0f}s)", flush=True)
    mm.flush()
    s.assign(n_cached=n_cached).rename_axis("row").to_csv(OUT / "index.csv")
    meta = {"code": code_version(), "max_tiles": MAX_TILES, "dtype": "float16", "seed": SEED,
            "n_slides": len(s), "n_slides_below_max": int((np.array(n_cached) < MAX_TILES).sum()),
            "runtime_s": round(time.time() - t0)}
    (OUT / "cache_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
