#!/usr/bin/env python
"""
Full-tile protocol (FT), step 1 -- exact float32 feature store for all eligible slides.

Run:  python -I code/ft_01_features.py --encoder uni|uni2h

Converts each eligible slide's ORIGINAL float32 tile features into one .npy file (memory-mappable,
so the trainer can read any 2,048 rows without loading the whole slide):
  uni    data/fast/uni_tcga/<slide>.pt          (torch float32, shape N x 1024)
  uni2h  data/fast/uni2h_tcga/<slide>.h5         (h5 'features' float32, shape 1 x N x 1536)
-> data/fast/ft_features/<encoder>/<slide>.npy

Eligible slides: manifests/slides.csv minus the "not primary tumour" slide (1,123). Every .npy is
read back and compared BITWISE (uint32 view) with the source array; a mismatch, a non-float32
source, a non-finite value or a missing source file is a hard error. Nothing is ever read from the
fp16 caches of the original (capped) protocol. Source files are never modified or deleted.

Writes data/fast/ft_features/<encoder>/manifest.csv (slide, patient_id, selected, n_tiles, dim,
npy_sha256, src_bytes, bitwise_equal) and manifest_meta.json (code version, counts, sha256 of
the manifest itself).
"""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

PROJ = Path(__file__).resolve().parents[1]
SRC = {"uni": PROJ / "data/fast/uni_tcga", "uni2h": PROJ / "data/fast/uni2h_tcga"}
DIM = {"uni": 1024, "uni2h": 1536}
DST = PROJ / "data/fast/ft_features"


def code_version():
    git = lambda *a: subprocess.run(["git", *a], cwd=PROJ, capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "--short", "HEAD"), "dirty": bool(git("status", "--porcelain", "--", "code"))}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def eligible_slides():
    s = pd.read_csv(PROJ / "manifests/slides.csv")
    s = s[s.exclusion_reason.fillna("") != "not primary tumour"].copy()
    s["slide"] = s.slide_file.str.replace(r"\.pt$", "", regex=True)
    return s[["slide", "patient_id", "selected", "n_tiles"]].reset_index(drop=True)


def load_source(enc, slide):
    if enc == "uni":
        x = torch.load(SRC[enc] / f"{slide}.pt", map_location="cpu")
        if x.dtype != torch.float32:
            raise SystemExit(f"{slide}: source dtype {x.dtype}, not float32")
        return x.numpy()
    with h5py.File(SRC[enc] / f"{slide}.h5", "r") as h:
        d = h["features"]
        if d.dtype != np.float32:
            raise SystemExit(f"{slide}: source dtype {d.dtype}, not float32")
        x = d[...]
    if x.ndim == 3:
        assert x.shape[0] == 1, x.shape
        x = x[0]
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=["uni", "uni2h"], required=True)
    a = ap.parse_args()
    t0 = time.time()
    out = DST / a.encoder
    out.mkdir(parents=True, exist_ok=True)
    sl = eligible_slides()
    assert len(sl) == 1123 and sl.patient_id.nunique() == 1052, (len(sl), sl.patient_id.nunique())
    rows = []
    for i, r in sl.iterrows():
        src_file = SRC[a.encoder] / (f"{r.slide}.pt" if a.encoder == "uni" else f"{r.slide}.h5")
        if not src_file.exists():
            raise SystemExit(f"missing source {src_file}")
        x = np.ascontiguousarray(load_source(a.encoder, r.slide))
        if x.ndim != 2 or x.shape[1] != DIM[a.encoder]:
            raise SystemExit(f"{r.slide}: shape {x.shape}")
        if not np.isfinite(x).all():
            raise SystemExit(f"{r.slide}: non-finite source values")
        if a.encoder == "uni" and x.shape[0] != r.n_tiles:
            raise SystemExit(f"{r.slide}: {x.shape[0]} tiles vs manifest {r.n_tiles}")
        f = out / f"{r.slide}.npy"
        tmp = out / f"{r.slide}.npy.tmp"
        with open(tmp, "wb") as fh:
            np.save(fh, x)
        back = np.load(tmp, mmap_mode="r")
        eq = back.dtype == np.float32 and back.shape == x.shape and np.array_equal(back.view(np.uint32), x.view(np.uint32))
        if not eq:
            raise SystemExit(f"{r.slide}: bitwise mismatch after write")
        del back
        tmp.replace(f)
        rows.append({"slide": r.slide, "patient_id": r.patient_id, "selected": bool(r.selected), "n_tiles": int(x.shape[0]),
                     "dim": int(x.shape[1]), "npy_sha256": sha256(f), "src_bytes": src_file.stat().st_size, "bitwise_equal": True})
        if i % 50 == 0:
            print(f"{a.encoder}: {i + 1}/{len(sl)} slides, {time.time() - t0:.0f} s", flush=True)
    m = pd.DataFrame(rows)
    m.to_csv(out / "manifest.csv", index=False)
    meta = {"code": code_version(), "encoder": a.encoder, "source_dir": str(SRC[a.encoder].relative_to(PROJ)),
            "n_slides": len(m), "n_patients": int(m.patient_id.nunique()), "n_tiles_total": int(m.n_tiles.sum()),
            "n_tiles_median": float(m.n_tiles.median()), "n_tiles_max": int(m.n_tiles.max()), "dtype": "float32",
            "all_bitwise_equal": bool(m.bitwise_equal.all()), "manifest_sha256": sha256(out / "manifest.csv"),
            "runtime_s": round(time.time() - t0)}
    (out / "manifest_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
