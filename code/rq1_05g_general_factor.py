#!/usr/bin/env python
"""
RQ1 Step 5g -- is the dominant factor of the patient targets aligned with ER status and PAM50?

Run:  python code/rq1_05g_general_factor.py

Replaces the ad hoc check of 2026-10-15 (PROGRESS.md), which had no saved code.

For each panel (sanger, merged) x constructor (k-NN, ridge) x measure (LN_IC50, AUC) x drug set
(all 295, the 178 eligible), on the transductive patient targets of Step 4:

  1. z-score each drug across the 1,097 patients (ddof = 1)
  2. PC1 of that patients x drugs matrix (SVD); its share of the total variance, which equals
     the top eigenvalue share of the drug x drug correlation matrix
  3. orient PC1 so that most drug loadings are positive, i.e. a high score = higher target
     values = predicted less sensitive; report the share of drugs loading with that sign
  4. ER: ROC AUC of the PC1 score for ER Positive vs ER Negative (Unknown / Indeterminate
     left out), with a 95% bootstrap interval over patients (PC1 held fixed)
  5. PAM50: mean PC1 score and count per subtype, and eta^2 (share of PC1 variance between
     subtypes, Unknown left out)

Descriptive only. Transductive targets are used because this is a property of the full
target matrix, not a model evaluation. PAM50 is itself called from expression, so its link
with expression-derived targets is partly circular; ER is a clinical (IHC) call.

Writes to outputs/rq1/step5g/:
  general_factor.csv   one row per panel x constructor x measure x drug set
  pam50_means.csv      PC1 mean and n per subtype for the same rows
  pc1_scores.csv       patients x (panel, constructor, measure, drug set) PC1 scores
  step5g_meta.json     settings, row counts, code version
"""

import json, subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

PROJ = Path(__file__).resolve().parents[1]
STEP4 = PROJ / "outputs/rq1/step4"
COVARIATES = PROJ / "manifests/patient_covariates.csv"
ELIG = PROJ / "manifests/drug_eligibility.csv"
OUT = PROJ / "outputs/rq1/step5g"

PANELS = ["sanger", "merged"]
CONSTRUCTORS = ["knn", "ridge"]
MEASURES = ["LN_IC50", "AUC"]
SUBTYPES = ["Basal", "Her2", "LumA", "LumB", "Normal"]
N_BOOT, SEED = 1000, 42


def code_version():
    def git(*a):
        return subprocess.run(["git", *a], cwd=PROJ, capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", "code"))}


def auc(score, positive):
    """ROC AUC = P(score of a positive > score of a negative), ties counted half."""
    r = rankdata(score)
    n1, n0 = positive.sum(), (~positive).sum()
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pc1(t):
    """PC1 of the per-drug z-scored targets: patient scores, loadings, variance share."""
    z = (t - t.mean()) / t.std(ddof=1)
    u, s, vt = np.linalg.svd(z.to_numpy(), full_matrices=False)
    load = vt[0]
    if (load > 0).mean() < 0.5:                       # orient: high score = less sensitive
        load = -load
    score = z.to_numpy() @ load
    return pd.Series(score, index=t.index), load, float(s[0] ** 2 / (s ** 2).sum())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cov = pd.read_csv(COVARIATES, index_col=0)
    elig = pd.read_csv(ELIG).set_index("DRUG_ID").eligible
    rng = np.random.default_rng(SEED)

    rows, pam_rows, scores = [], [], {}
    for panel in PANELS:
        for c in CONSTRUCTORS:
            for m in MEASURES:
                t = pd.read_csv(STEP4 / f"{panel}_g5000/targets/{c}_{m.lower()}_transductive.csv",
                                index_col=0)
                if t.isna().any().any():
                    raise SystemExit(f"missing values in {panel} {c} {m}; PC1 needs a full matrix")
                drug_ids = t.columns.astype(int)
                sets = {"all": t, "eligible": t.loc[:, elig.reindex(drug_ids).fillna(False).to_numpy()]}
                for dset, tt in sets.items():
                    score, load, share = pc1(tt)
                    key = f"{panel}|{c}|{m}|{dset}"
                    scores[key] = score

                    er = cov.er.reindex(score.index)
                    ok = er.isin(["Positive", "Negative"]).to_numpy()
                    s_er, pos = score.to_numpy()[ok], (er[ok] == "Positive").to_numpy()
                    a = auc(s_er, pos)
                    boot = [auc(s_er[i], pos[i]) for i in
                            (rng.integers(0, len(s_er), len(s_er)) for _ in range(N_BOOT))]

                    pam = cov.pam50.reindex(score.index)
                    known = pam.isin(SUBTYPES)
                    sk, gk = score[known], pam[known]
                    eta2 = float(((sk.groupby(gk).transform("mean") - sk.mean()) ** 2).sum()
                                 / ((sk - sk.mean()) ** 2).sum())

                    rows.append({"panel": panel, "constructor": c, "measure": m, "drugs": dset,
                                 "n_drugs": tt.shape[1], "n_patients": tt.shape[0],
                                 "pc1_share": round(share, 4),
                                 "share_drugs_same_sign": round(float((load > 0).mean()), 4),
                                 "er_auc_pos_vs_neg": round(a, 4),
                                 "er_auc_ci_low": round(float(np.quantile(boot, 0.025)), 4),
                                 "er_auc_ci_high": round(float(np.quantile(boot, 0.975)), 4),
                                 "n_er_pos": int(pos.sum()), "n_er_neg": int((~pos).sum()),
                                 "pam50_eta2": round(eta2, 4), "n_pam50_known": int(known.sum())})
                    for g in SUBTYPES:
                        pam_rows.append({"panel": panel, "constructor": c, "measure": m, "drugs": dset,
                                         "pam50": g, "n": int((gk == g).sum()),
                                         "pc1_mean": round(float(sk[gk == g].mean()), 3)})

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "general_factor.csv", index=False)
    pd.DataFrame(pam_rows).to_csv(OUT / "pam50_means.csv", index=False)
    pd.DataFrame(scores).to_csv(OUT / "pc1_scores.csv", float_format="%.6g")
    meta = {"code": code_version(), "targets": "Step 4 transductive", "n_boot": N_BOOT, "seed": SEED,
            "orientation": "most loadings positive; high PC1 = higher target = less sensitive",
            "er_classes": "Positive vs Negative; Unknown and Indeterminate excluded",
            "pam50_note": "PAM50 is expression-derived, so its association is partly circular",
            "rows": len(res)}
    (OUT / "step5g_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    show = res[res.panel == "sanger"].drop(columns=["panel", "n_patients"])
    print(show.to_string(index=False))
    pm = pd.DataFrame(pam_rows)
    print(pm[(pm.panel == "sanger") & (pm.drugs == "all")]
          .pivot_table(index=["constructor", "measure"], columns="pam50", values="pc1_mean").round(1))


if __name__ == "__main__":
    main()
