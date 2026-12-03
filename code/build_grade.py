#!/usr/bin/env python
"""
Histological (Nottingham) grade for the TCGA-BRCA cohort from Kim et al. 2025, Breast Cancer
Research 27:58, Supplementary Table S1 (proposal §6.4).

Run:  python code/build_grade.py

Table S1 gives, per patient (ID without the "TCGA-" prefix), the three Nottingham component
scores, each 1-3: M (mitotic count), N (nuclear pleomorphism), T (tubule formation).
Grade follows the standard Nottingham (Elston-Ellis) rule on the total score:
3-5 -> G1, 6-7 -> G2, 8-9 -> G3. Patients not in the table, or with any missing component,
are "Unknown" (kept as its own category, never merged with a grade).

Writes manifests/patient_grade.csv (tracked) for all 1,097 manifest patients and prints
coverage. The script refuses to overwrite an existing file with different content.
"""

import hashlib, json, os, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("WSI_DRUG_ROOT", "/mnt/d/WSI_DRUG"))
PROJ = Path(__file__).resolve().parents[1]
SRC = ROOT / "01_raw/tcga_brca/grade_kim2025/13058_2025_2019_MOESM2_ESM.docx"
MANIFEST = PROJ / "manifests/patient_manifest.csv"
OUT = PROJ / "manifests/patient_grade.csv"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def read_table():
    x = ET.fromstring(zipfile.ZipFile(SRC).read("word/document.xml"))
    rows = [[''.join(t.text or '' for t in tc.iter(W + 't')).strip() for tc in tr.iter(W + 'tc')]
            for tbl in x.iter(W + 'tbl') for tr in tbl.iter(W + 'tr')]
    header, body = rows[0], rows[1:]
    assert header[0] == "Patient ID" and header[1].split() == ["M", "N", "T"], header
    recs = []
    for r in body:
        vals = [v for v in r[1:] if v != ""]           # the table has empty spacer cells
        assert len(vals) == 3, r
        recs.append({"patient_id": "TCGA-" + r[0], "m": int(vals[0]), "n": int(vals[1]), "t": int(vals[2])})
    t = pd.DataFrame(recs)
    assert t.patient_id.is_unique and t[["m", "n", "t"]].isin([1, 2, 3]).all().all()
    return t


def main():
    t = read_table()
    t["total"] = t.m + t.n + t.t
    t["grade"] = pd.cut(t.total, [2, 5, 7, 9], labels=["G1", "G2", "G3"]).astype(str)
    man = pd.read_csv(MANIFEST).set_index("patient_id")
    g = t.set_index("patient_id").reindex(man.index)
    g["grade"] = g.grade.fillna("Unknown")
    g["source"] = g.total.notna().map({True: "Kim2025_TableS1", False: ""})
    g = g[["m", "n", "t", "total", "grade", "source"]].astype({"m": "Int64", "n": "Int64", "t": "Int64", "total": "Int64"})

    text = g.to_csv()
    if OUT.exists() and OUT.read_text() != text:
        raise SystemExit(f"{OUT} differs from the grade table rebuilt now; refusing to overwrite")
    OUT.write_text(text)

    graded = g[g.grade != "Unknown"]
    info = {
        "source_sha256": hashlib.sha256(SRC.read_bytes()).hexdigest(),
        "table_patients": len(t),
        "table_patients_not_in_manifest": int((~t.patient_id.isin(man.index)).sum()),
        "manifest_patients_graded": len(graded),
        "graded_with_slide": int(man.loc[graded.index, "has_slide"].sum()),
        "grade_counts": graded.grade.value_counts().sort_index().to_dict(),
        "grade_shares": graded.grade.value_counts(normalize=True).sort_index().round(3).to_dict(),
    }
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
