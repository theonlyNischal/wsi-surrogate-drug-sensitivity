#!/usr/bin/env python
"""Read-only check that Fig. S1 (figures/figS_posthoc_partner.pdf) shows the saved post-hoc outputs.
  python3 -I reports/manuscript/CMIG_artwork_compliance_review/check_figS1_values.py
1. The post-hoc output files are unchanged since the figure was made (SHA-256 recorded in figS_posthoc_values.json).
2. Every value in figS_posthoc_values.json is recomputed from results_A.json, results_B.json and the null .npz files.
3. The numbers printed in the PDF (z labels, A3 percentages) equal the recomputed values.
Positions of plotted markers are not re-measured from the PDF; they come from the same values in make_figS_posthoc.py."""
import hashlib, json, re, subprocess
from pathlib import Path
import numpy as np
H = Path(__file__).parent; M = H.parent; P = M.parents[1] / "outputs/POSTHOC_2026-12-02_shuffled_partner"
V = json.loads((M / "figures/figS_posthoc_values.json").read_text())
A = json.loads((P / "results_A.json").read_text()); B = json.loads((P / "results_B.json").read_text())
R = []
chk = lambda n, ok, d="": R.append((n, bool(ok), d))
for f, s in V["sources_sha256"].items():
    chk(f"source unchanged: {f}", hashlib.sha256((P / f).read_bytes()).hexdigest() == s)
txt = subprocess.run(["mutool", "draw", "-F", "txt", "-o", "-", str(M / "figures/figS_posthoc_partner.pdf")], capture_output=True, text=True).stdout
txt = re.sub(r"\s+", " ", txt)
for e, el in (("uni", "UNI"), ("uni2h", "UNI2-h")):
    a = A[e]["a"]; rv = A[e]["reverse_mapping_control"]
    chk(f"A1 {el} stat/z/reverse", V[f"A1_{e}"] == {"stat": round(a["stat"], 4), "z": round(a["z"], 1), "reverse_stat": round(rv["stat"], 4), "reverse_p": round(rv["p_one_sided"], 3)})
    chk(f"A1 {el} label in PDF", f"{el}: z = {a['z']:.0f}" in txt, f"{el}: z = {a['z']:.0f}")
    nl = np.load(P / f"null_A_{e}.npz")["C"]; lo, hi = np.quantile(nl, [0.025, 0.975])
    chk(f"A3 {el} observed / null mean / null 95%", V[f"A3_{e}"] == {"observed_pct": round(100 * A[e]["C"]["stat"], 1), "null_mean_pct": round(100 * nl.mean(), 1), "null_95": [round(100 * lo, 1), round(100 * hi, 1)]})
    chk(f"A3 {el} label in PDF", f"{100 * A[e]['C']['stat']:.1f}%" in txt)
    for p_ in ("ER", "PAM50", "dist"):
        r = B[e][f"B1_{p_}"]
        chk(f"B1 {el} {p_}", V[f"B1_{e}_{p_}"] == {"beta": round(r["stat"], 3), "z": round(r["z"], 1), "p_holm": round(r["p_holm"], 4)})
for n, ok, d in R: print("PASS" if ok else "FAIL", n, d)
print(f"{sum(o for _, o, _ in R)}/{len(R)} Fig. S1 checks pass")
(H / "figS1_value_checks.json").write_text(json.dumps([{"check": n, "pass": o, "detail": d} for n, o, d in R], indent=1) + "\n")
