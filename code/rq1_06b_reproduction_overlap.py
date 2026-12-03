#!/usr/bin/env python
"""
RQ1 Step 6b -- agreement between the reproduced benchmark labels and our primary targets, saved.

Run:  python code/rq1_06b_reproduction_overlap.py

Step 6 stored only the median per-drug Spearman of this comparison in step6_meta.json; the
top-10% overlap was printed but not saved. This script recomputes both from the saved
target files (no refitting) with the same definitions as RQ1 Step 5a (per-drug Spearman of
ranks; share of the 10% lowest-valued patients shared, `top_overlap`). Patients with a missing
benchmark target for a drug are dropped for that drug (variant "complete"); the Step 5a
definition, which keeps them in the denominator, is reported too (variant "as_5a").

Writes outputs/rq1/step6_reproduction/agreement_vs_primary.csv (per drug) and
agreement_vs_primary_summary.csv (medians).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rq1_05a_audit import top_overlap  # noqa: E402

PROJ = Path(__file__).resolve().parents[1]
REP = PROJ / "outputs/rq1/step6_reproduction"
PRIM = PROJ / "outputs/rq1/step4/sanger_g5000/targets"


def main():
    rows = []
    for variant in ["none", "hk_eisenberg"]:
        for m in ["ln_ic50", "auc"]:
            T = pd.read_csv(REP / variant / f"targets_{m}.csv", index_col=0)
            for c in ["knn", "ridge"]:
                P = pd.read_csv(PRIM / f"{c}_{m}_transductive.csv", index_col=0).loc[T.index]
                drugs = T.columns.intersection(P.columns)
                for d in drugs:
                    a, b = T[d], P[d]
                    ok = a.notna() & b.notna()
                    rows.append({"variant": variant, "measure": m, "constructor": c, "DRUG_ID": d,
                                 "n": int(ok.sum()), "spearman": a[ok].rank().corr(b[ok].rank()),
                                 "top10_complete": float(top_overlap(a[ok], b[ok])),
                                 "top10_as_5a": float(top_overlap(a, b))})
    R = pd.DataFrame(rows)
    R.to_csv(REP / "agreement_vs_primary.csv", index=False, float_format="%.5g")
    S = R.groupby(["variant", "measure", "constructor"])[["spearman", "top10_complete", "top10_as_5a"]].median()
    S.to_csv(REP / "agreement_vs_primary_summary.csv", float_format="%.4f")
    print(S.round(3))


if __name__ == "__main__":
    main()
