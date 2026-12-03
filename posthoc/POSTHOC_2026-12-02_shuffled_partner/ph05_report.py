#!/usr/bin/env python
"""POST-HOC step 5: tables, permutation-distribution figures and hashes from results_A.json / results_B.json.
Writes tables_A.csv, tables_B.csv, fig_null_A.pdf/.png, fig_null_B.pdf/.png, SHA256SUMS (code, inputs, outputs).
The narrative REPORT.md is written separately and quotes these files only."""
import hashlib, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ph_lib as L  # noqa: E402
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

A = json.loads((L.OUT / "results_A.json").read_text()); Bres = json.loads((L.OUT / "results_B.json").read_text())
INK2, BLUE, ORANGE = "#52514e", "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
ENC = {"uni": "UNI", "uni2h": "UNI2-h"}
LAB_A = {"a": "A1 primary: partner-centred projection", "a_gen": "A1 general part (top-3 factors)", "a_rem": "A1 remainder",
         "cos": "A2 cosine", "C": "A3 closeness share", "A4_ER_matched": "A4 ER-matched null", "A4_PAM50_matched": "A4 PAM50-matched null",
         "A5_combined_model": "A5 combined model", "A5_knn_targets": "A5 k-NN targets", "A5_mean_representation": "A5 mean representation",
         "A6_disjoint_reference_descriptive": "A6 shuffled vs disjoint (descriptive)", "reverse_mapping_control": "reverse mapping (negative control)"}
rows = []
for e in ENC:
    for k, lab in LAB_A.items():
        r = A[e][k]
        rows.append({"encoder": ENC[e], "metric": lab, "statistic": r["stat"], "null_mean": r["null_mean"], "null_sd": r["null_sd"],
                     "z": r["z"], "p_one_sided": r["p_one_sided"], "bootstrap_95_descriptive": r.get("bootstrap_95_descriptive", ""),
                     "n_entries": r.get("n_patient_seed_entries", "")})
pd.DataFrame(rows).to_csv(L.OUT / "tables_A.csv", index=False)
LAB_B = {"B1": "B1 within-patient (patient + fold x seed FE): shuffled - exposed",
         "B2": "B2 between-patient (descriptive covariates)", "B3": "B3 within-patient: shuffled - disjoint (descriptive)"}
rows = []
for e in ENC:
    for m, lab in LAB_B.items():
        for n_ in ("ER", "PAM50", "dist"):
            r = Bres[e][f"{m}_{n_}"]
            rows.append({"encoder": ENC[e], "analysis": lab, "predictor": n_, "beta": r["stat"], "null_mean": r["null_mean"],
                         "null_sd": r["null_sd"], "z": r["z"], "p_one_sided": r["p_one_sided"], "p_holm": r.get("p_holm", ""),
                         "n_rows": r.get("n_rows", "")})
pd.DataFrame(rows).to_csv(L.OUT / "tables_B.csv", index=False)


def hist_panel(ax, null, obs, title, col):
    ax.hist(null, bins=60, color="#c9c8c4", edgecolor="none")
    ax.axvline(obs, color=col, lw=1.6)
    ax.axvline(0, color=INK2, lw=0.6, ls=":")
    ax.set_title(title, fontsize=7.5); ax.set_yticks([])


SHORT = {"a": "A1 primary", "a_gen": "A1 general part", "a_rem": "A1 remainder", "A4_ER_matched": "A4 ER-matched null",
         "A4_PAM50_matched": "A4 PAM50-matched null", "reverse_mapping_control": "reverse mapping (neg. control)",
         "B1_ER": "B1 ER mismatch", "B1_PAM50": "B1 PAM50 mismatch", "B1_dist": "B1 target distance"}
for tag, keys, res, nullfile in (("A", ["a", "a_gen", "a_rem", "A4_ER_matched", "A4_PAM50_matched", "reverse_mapping_control"], A, "null_A_{}.npz"),
                                  ("B", ["B1_ER", "B1_PAM50", "B1_dist"], Bres, "null_B_{}.npz")):
    fig, axs = plt.subplots(2, len(keys), figsize=(2.1 * len(keys), 4.0))
    for r_, e in enumerate(ENC):
        nz = np.load(L.OUT / nullfile.format(e))
        for c_, k in enumerate(keys):
            nk = "a" if k == "reverse_mapping_control" else k
            res_k = res[e][k]
            nl = nz[nk]; nl = nl[np.isfinite(nl)]
            pstr = "p ≤ 1e-4 (floor)" if res_k["p_one_sided"] <= 1 / (res_k["n_perm"] + 1) + 1e-12 else f"p = {res_k['p_one_sided']:.2g}"
            hist_panel(axs[r_, c_], nl, res_k["stat"], f"{ENC[e]}\n{SHORT.get(k, k)}\nz = {res_k['z']:.1f}, {pstr}",
                       BLUE if e == "uni" else ORANGE)
    fig.suptitle(f"POST-HOC, exploratory. Diagnostic {tag}: conditional permutation distributions (grey) and observed (line)", fontsize=8)
    fig.tight_layout()
    fig.savefig(L.OUT / f"fig_null_{tag}.pdf"); fig.savefig(L.OUT / f"fig_null_{tag}.png", dpi=170); plt.close(fig)

H = Path(__file__).resolve().parent
lines = []
for p in sorted(list(H.glob("*.py")) + list(H.glob("tests/*.py")) + list(H.glob("*.md"))):
    lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  code/{p.relative_to(H)}")
inp = [L.PROJ / f"outputs/ft_server_results/analysis/{e}_{r}/patient_loss.csv" for e in ENC for r in ("selected", "mean")]
inp += [L.PROJ / "manifests/patient_covariates.csv", L.PROJ / "manifests/drug_eligibility.csv",
        L.PROJ / "recovery_20261201/final/ANALYSIS_SHA256SUMS_20261202.txt", L.PROJ / "recovery_20261201/final/FINAL_SHA256SUMS_20261202.txt"]
inp += sorted((L.PROJ / "outputs/rq1/step4/sanger_g5000/targets").glob("*_ln_ic50_fold*.csv"))
inp += [L.PROJ / f"outputs/e4/fold{k}/pools.csv" for k in range(5)]
for p in inp:
    lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  input/{p.relative_to(L.PROJ)}")
for p in sorted(L.OUT.rglob("*")):
    if p.is_file() and p.name != "SHA256SUMS":
        lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  output/{p.relative_to(L.OUT)}")
(L.OUT / "SHA256SUMS").write_text("\n".join(lines) + "\n")
print("wrote tables, figures and", len(lines), "hashes")
