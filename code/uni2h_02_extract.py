#!/usr/bin/env python
"""
Extract the UNI2-h slide files we need from the downloaded TCGA-BRCA archives, and report coverage.

Run:  python -I code/uni2h_02_extract.py      (after code/uni2h_01_download.sh)

Streams each archive in data/fast/uni2h_archives/ once (no full unpacking). Extracts to
data/fast/uni2h_tcga/ every .h5 whose slide name (file stem) belongs to a patient in
manifests/slides.csv (all DX slides of our patients, so another DX slide can replace a missing
selected one). Archive members are written by basename only; paths are never taken from the archive.

Coverage rule (fixed in PROGRESS.md before any result): use the selected slide; if absent, another DX
slide of the same patient; otherwise drop the patient from UNI2-h analyses. If more than 5% of the
1,052 patients are lost, stop before any training.

Writes outputs/uni2h/coverage.csv (per patient: selected slide found, slide used, UNI2-h patch count,
UNI tile count), outputs/uni2h/archive_members.csv (every member name and size), outputs/uni2h/meta.json.
"""
import json, tarfile, time
from pathlib import Path

import h5py
import pandas as pd

PROJ = Path(__file__).resolve().parents[1]
ARCH = PROJ / "data/fast/uni2h_archives"
DEST = PROJ / "data/fast/uni2h_tcga"
OUT = PROJ / "outputs/uni2h"
ARCHIVES = ["TCGA-BRCA_IDC.tar.gz", "TCGA-BRCA_OTHERS.tar.gz"]


def main():
    t0 = time.time()
    DEST.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(PROJ / "manifests/slides.csv")
    s["stem"] = s.slide_file.str.replace(r"\.pt$", "", regex=True)
    pats = set(s[s.selected].patient_id)
    wanted = set(s[s.patient_id.isin(pats) & (s.slide_type == "DX")].stem)
    members = []
    for a in ARCHIVES:
        with tarfile.open(ARCH / a, "r|gz") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                stem = Path(m.name).name.removesuffix(".h5")
                members.append({"archive": a, "member": m.name, "size": m.size})
                if m.name.endswith(".h5") and stem in wanted:
                    data = tf.extractfile(m).read()
                    (DEST / f"{stem}.h5").write_bytes(data)
        print(f"{a} done ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(members).to_csv(OUT / "archive_members.csv", index=False)
    have = {p.stem for p in DEST.glob("*.h5")}
    rows = []
    for p, g in s[s.patient_id.isin(pats)].groupby("patient_id"):
        sel = g[g.selected].iloc[0]
        alt = g[(g.slide_type == "DX") & g.stem.isin(have)]
        use = sel.stem if sel.stem in have else (alt.sort_values("n_tiles", ascending=False).stem.iloc[0] if len(alt) else None)
        n2 = None
        if use:
            with h5py.File(DEST / f"{use}.h5", "r") as f:
                n2 = int(f["features"].shape[1]); assert f["features"].shape[2] == 1536
        rows.append({"patient_id": p, "selected_slide": sel.stem, "selected_found": sel.stem in have,
                     "slide_used": use, "uni2h_patches": n2, "uni_tiles_selected": int(sel.n_tiles)})
    cov = pd.DataFrame(rows)
    cov.to_csv(OUT / "coverage.csv", index=False)
    lost = int(cov.slide_used.isna().sum())
    meta = {"n_patients": len(cov), "selected_found": int(cov.selected_found.sum()),
            "replaced_by_other_dx": int((~cov.selected_found & cov.slide_used.notna()).sum()),
            "lost": lost, "lost_share": round(lost / len(cov), 4), "stop_rule_triggered": lost / len(cov) > 0.05,
            "n_archive_members": len(members), "runtime_s": round(time.time() - t0)}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
