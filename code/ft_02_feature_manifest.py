#!/usr/bin/env python
"""
FT step 2 -- verified manifest of the ORIGINAL fp32 tile features (Phase 0 check 1-3).

Run (server, from the project root):  python -I code/ft_02_feature_manifest.py --encoder uni|uni2h

Replaces the conversion approach of ft_01_features.py (kept, superseded, not used): the trainer
reads the original files directly through exact memory maps (ft_common.open_features), so no
second copy of the features is written. For every one of the 1,123 eligible slides this script:
  - checks the source file exists, is float32, 2-D after squeezing, has the expected width
    (1024 / 1536) and only finite values;
  - checks the memory-mapped view used by the trainer is BITWISE equal (uint32 view) to an
    independent full read (torch.load / h5py);
  - for uni, checks n_tiles equals manifests/slides.csv; for uni2h, records n_tiles (different
    tiling provider; never compared with uni);
  - for uni2h, records the 'annots' value counts (no tile is filtered; every tile in the file is
    eligible, as in the original protocol and the reference);
  - records SHA-256 and size of the source file.
Writes outputs/ft_server/features/<encoder>/manifest.csv and manifest_meta.json. Any failure is a
hard error (exit 1) and no manifest is written. Source files are opened read-only.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ft_common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=["uni", "uni2h"], required=True)
    ap.add_argument("--limit", type=int, default=0, help="TEST ONLY: first N slides, writes to a test path")
    a = ap.parse_args()
    t0 = time.time()
    C.assert_server_tmpdir(C.code_version())
    sl = C.eligible_slides()
    if len(sl) != 1123 or sl.patient_id.nunique() != 1052:
        raise SystemExit(f"eligible slides {len(sl)} / patients {sl.patient_id.nunique()} != 1123 / 1052")
    if not C.FEATURE_DIR[a.encoder].is_dir():
        raise SystemExit(f"missing feature directory {C.FEATURE_DIR[a.encoder]}")
    if a.limit:
        sl = sl.head(a.limit)
    rows = []
    for i, r in sl.iterrows():
        src = C.FEATURE_DIR[a.encoder] / f"{r.slide}{C.FEATURE_EXT[a.encoder]}"
        if not src.exists():
            raise SystemExit(f"missing source {src}")
        mm = C.open_features(a.encoder, r.slide)
        ref = np.ascontiguousarray(C.load_features_reference(a.encoder, r.slide))
        if ref.dtype != np.float32 or ref.ndim != 2 or ref.shape[1] != C.INPUT_DIM[a.encoder]:
            raise SystemExit(f"{r.slide}: {ref.dtype} {ref.shape}")
        if mm.shape != ref.shape or not np.array_equal(np.asarray(mm).view(np.uint32), ref.view(np.uint32)):
            raise SystemExit(f"{r.slide}: memory map differs from full read")
        if not np.isfinite(ref).all():
            raise SystemExit(f"{r.slide}: non-finite values")
        if a.encoder == "uni" and ref.shape[0] != r.n_tiles:
            raise SystemExit(f"{r.slide}: {ref.shape[0]} tiles vs manifest {r.n_tiles}")
        rec = {"slide": r.slide, "patient_id": r.patient_id, "selected": bool(r.selected),
               "n_tiles": int(ref.shape[0]), "dim": int(ref.shape[1]), "dtype": "float32",
               "src_sha256": C.sha256(src), "src_bytes": src.stat().st_size, "bitwise_equal": True}
        if a.encoder == "uni2h":
            import h5py
            with h5py.File(src, "r") as h:
                if "annots" in h:
                    u, c = np.unique(h["annots"][...], return_counts=True)
                    rec["annots"] = json.dumps({str(int(k)): int(v) for k, v in zip(u, c)})
        rows.append(rec)
        del mm, ref
        if i % 50 == 0:
            print(f"{a.encoder}: {i + 1}/{len(sl)} slides verified, {time.time() - t0:.0f} s", flush=True)
    m = pd.DataFrame(rows)
    out = C.feature_manifest_path(a.encoder).parent
    if a.limit:
        out = C.PROJ / f"outputs/ft_localtest/features_limit{a.limit}/{a.encoder}"
    out.mkdir(parents=True, exist_ok=True)
    m.to_csv(out / "manifest.csv", index=False)
    per_patient = m.groupby("patient_id").size()
    meta = {"code": C.code_version(), "encoder": a.encoder, "test_only": bool(a.limit),
            "source_dir": str(C.FEATURE_DIR[a.encoder].relative_to(C.PROJ)),
            "slides_csv_sha256": C.sha256(C.PROJ / "manifests/slides.csv"),
            "n_slides": len(m), "n_patients": int(m.patient_id.nunique()),
            "slides_per_patient": {str(k): int(v) for k, v in per_patient.value_counts().sort_index().items()},
            "n_tiles_total": int(m.n_tiles.sum()), "n_tiles_median": float(m.n_tiles.median()),
            "n_tiles_min": int(m.n_tiles.min()), "n_tiles_max": int(m.n_tiles.max()),
            "dtype": "float32", "all_bitwise_equal": bool(m.bitwise_equal.all()),
            "manifest_sha256": C.sha256(out / "manifest.csv"), "runtime_s": round(time.time() - t0)}
    (out / "manifest_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
