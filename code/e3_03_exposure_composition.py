#!/usr/bin/env python
"""
E3 Step 3 -- is the exposed vs unexposed gap of Step 2 explained by who the patients are?

Run:  python code/e3_03_exposure_composition.py

Step 2 found image models score lower on the 184 patients outside TANGLE's pretraining set
than on the 868 inside it. The groups were not randomised, so this step checks composition
(descriptive; the controlled exposure test is E4, proposal §8.4).

  composition   distribution of histology, ER, PAM50, stage, site, age by exposure group
  restriction   pooled out-of-fold Spearman (178 eligible drugs) within ductal + lobular
                carcinoma, and within ductal only
  matched null  among ductal + lobular patients: draw exposed patients with the same
                histology x ER x stage counts (ER positive or not; stage III-IV or not) as the unexposed group (without replacement),
                1,000 times; where does the unexposed score fall in that distribution?

Uses the Step 2 out-of-fold predictions; targets are re-standardised per fold exactly as in
Step 2.

Writes to outputs/e3/step3/:
  composition.csv        covariate level x group: count and column fraction
  step3_meta.json        restriction and matched-null results, code version
"""

import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e3_02_benchmark_image_check import (  # noqa: E402
    COVARIATES, ELIG, EMB, FOLDS, TARGETS, code_version, col_spearman, standardise)

PROJ = Path(__file__).resolve().parents[1]
MANIFEST = PROJ / "manifests/patient_manifest.csv"
STEP2 = PROJ / "outputs/e3/step2"
OUT = PROJ / "outputs/e3/step3"
MODELS = ["covariates", "image_ridge_cv", "image_ensemble", "combined"]
N_DRAW, SEED = 1000, 42
HIST = {"Infiltrating Ductal Carcinoma": "ductal", "Infiltrating Lobular Carcinoma": "lobular"}


def score(oof, Y, rows, e_cols):
    """Mean over eligible drugs of the pooled Spearman on the given rows."""
    return {m: float(np.nanmean(col_spearman(oof[m][rows], Y[rows])[e_cols])) for m in MODELS}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pats = pd.read_csv(EMB, usecols=["patient_id"]).patient_id
    man = pd.read_csv(MANIFEST).set_index("patient_id").loc[pats]
    cov = pd.read_csv(COVARIATES).set_index("patient_id").loc[pats]
    fold = pd.read_csv(FOLDS).set_index("patient_id").fold.loc[pats].to_numpy()
    T = pd.read_csv(TARGETS, index_col=0).loc[pats]
    elig = pd.read_csv(ELIG).set_index("DRUG_ID").eligible
    e_cols = np.flatnonzero(elig.reindex(T.columns.astype(int)).fillna(False).to_numpy())
    Y_raw, Y = T.to_numpy(), np.full(T.shape, np.nan)
    for k in range(5):
        Y[fold == k] = standardise(Y_raw, fold != k)[fold == k]
    oof = {m: pd.read_csv(STEP2 / f"oof_{m}.csv", index_col=0).loc[pats].to_numpy() for m in MODELS}

    d = pd.DataFrame({
        "exposed": man.in_tangle_rna.astype(bool).to_numpy(),
        "histology": man.histological_type.map(HIST).fillna("other").to_numpy(),
        "er": cov.er.where(cov.er.isin(["Positive", "Negative"]), "other").to_numpy(),
        "stage": cov.stage.map({"I": "I-II", "II": "I-II", "III": "III-IV", "IV": "III-IV"})
                    .fillna("unknown").to_numpy(),
        "pam50": cov.pam50.to_numpy(), "site": cov.tss_code.to_numpy(), "age": cov.age.to_numpy()},
        index=pats)
    exp = d.exposed.to_numpy()

    comp = []
    for c in ["histology", "er", "pam50", "stage"]:
        t = pd.crosstab(d[c], d.exposed)
        for lvl, r in t.iterrows():
            for g in [True, False]:
                comp.append({"covariate": c, "level": lvl, "group": "exposed" if g else "unexposed",
                             "n": int(r[g]), "fraction": round(r[g] / t[g].sum(), 4)})
    pd.DataFrame(comp).to_csv(OUT / "composition.csv", index=False)
    sites = pd.crosstab(d.site, d.exposed)
    meta = {"code": code_version(), "n": {"exposed": int(exp.sum()), "unexposed": int((~exp).sum())},
            "age_median": {"exposed": float(d.age[exp].median()), "unexposed": float(d.age[~exp].median())},
            "sites": {"n": len(sites), "only_unexposed": int((sites[True] == 0).sum()),
                      "only_exposed": int((sites[False] == 0).sum())}}

    res = {"all": None, "ductal_lobular": d.histology.isin(["ductal", "lobular"]).to_numpy(),
           "ductal": (d.histology == "ductal").to_numpy(), "other_histology": (d.histology == "other").to_numpy()}
    restriction = {}
    for name, sel in res.items():
        sel = np.ones(len(d), bool) if sel is None else sel
        restriction[name] = {g: {"n": int(rows.sum()), **{m: round(v, 4) for m, v in
                                 score(oof, Y, rows, e_cols).items()}}
                             for g, rows in [("exposed", sel & exp), ("unexposed", sel & ~exp)]
                             if rows.sum() > 2}
    meta["restriction"] = restriction
    print(json.dumps(restriction, indent=2))

    # matched null within ductal + lobular
    dl = res["ductal_lobular"]
    stratum = (d.histology + "|" + (d.er == "Positive").map({True: "ER+", False: "ER-/other"})
               + "|" + (d.stage == "III-IV").map({True: "III-IV", False: "I-II/unknown"})).to_numpy()
    need = pd.Series(stratum[dl & ~exp]).value_counts()
    pool = {s: np.flatnonzero(dl & exp & (stratum == s)) for s in need.index}
    short = {s: (int(n), len(pool[s])) for s, n in need.items() if len(pool[s]) < n}
    if short:
        sys.exit(f"Not enough exposed patients in strata (need, have): {short}")
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(N_DRAW):
        rows = np.concatenate([rng.choice(pool[s], n, replace=False) for s, n in need.items()])
        draws.append(score(oof, Y, rows, e_cols))
    draws = pd.DataFrame(draws)
    obs = score(oof, Y, dl & ~exp, e_cols)
    matched = {}
    for m in MODELS:
        matched[m] = {"unexposed": round(obs[m], 4), "matched_exposed_mean": round(draws[m].mean(), 4),
                      "matched_exposed_2.5_97.5": [round(draws[m].quantile(q), 4) for q in (.025, .975)],
                      "frac_draws_at_or_below_unexposed": round(float((draws[m] <= obs[m]).mean()), 4)}
    for m in MODELS[1:]:
        gap = draws[m] - draws["covariates"]
        matched[f"{m}_minus_covariates"] = {
            "unexposed": round(obs[m] - obs["covariates"], 4), "matched_exposed_mean": round(gap.mean(), 4),
            "matched_exposed_2.5_97.5": [round(gap.quantile(q), 4) for q in (.025, .975)],
            "frac_draws_at_or_below_unexposed": round(float((gap <= obs[m] - obs["covariates"]).mean()), 4)}
    meta["matched_null"] = {"n_draws": N_DRAW, "n_matched": int(need.sum()),
                            "strata": "histology (ductal, lobular) x ER (positive, other) x stage "
                                      "(III-IV, other)", "results": matched}
    print(json.dumps(meta["matched_null"], indent=2))
    (OUT / "step3_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
