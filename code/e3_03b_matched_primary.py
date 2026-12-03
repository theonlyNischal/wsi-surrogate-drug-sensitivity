#!/usr/bin/env python
"""
E3 Step 3b -- the Step 3 composition-matched comparison, applied to the primary targets.

Run:  python code/e3_03b_matched_primary.py

E3 Step 3 matched exposed and unexposed patients (released TANGLE checkpoint) using the Step 2
predictions, i.e. the benchmark's reproduced labels. The manuscript reports the exposure gap on
our primary targets (E3 Step 4), so this step applies the identical procedure to Step 4's
out-of-fold predictions. No refitting. Procedure unchanged from Step 3: restriction to ductal +
lobular and to ductal carcinoma; matched null within ductal + lobular, drawing exposed patients
with the unexposed group's histology x ER (positive or not) x stage (III-IV or not) counts,
1,000 draws, seed 42; score = mean over the 178 eligible drugs of the pooled Spearman.
Targets are standardised per fold with training-patient statistics exactly as in Step 4.

Check: the unrestricted exposed / unexposed scores must equal Step 4's spearman.csv.

Writes outputs/e3/step3b/matched_primary.json and matched_primary.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e3_02_benchmark_image_check import code_version, col_spearman, standardise  # noqa: E402
from e3_03_exposure_composition import HIST, N_DRAW, SEED  # noqa: E402
from e3_04_clinical_vs_image import COVARIATES, ELIG, EMB, FOLDS, STEP4  # noqa: E402

PROJ = Path(__file__).resolve().parents[1]
MANIFEST = PROJ / "manifests/patient_manifest.csv"
OOF = PROJ / "outputs/e3/step4"
OUT = PROJ / "outputs/e3/step3b"
MODELS = ["covariates", "image", "combined"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pats = pd.read_csv(EMB, usecols=["patient_id"]).patient_id
    man = pd.read_csv(MANIFEST).set_index("patient_id").loc[pats]
    cov = pd.read_csv(COVARIATES).set_index("patient_id").loc[pats]
    fold = pd.read_csv(FOLDS).set_index("patient_id").fold.loc[pats].to_numpy()
    elig = pd.read_csv(ELIG).set_index("DRUG_ID").eligible
    d = pd.DataFrame({
        "exposed": man.in_tangle_rna.astype(bool).to_numpy(),
        "histology": man.histological_type.map(HIST).fillna("other").to_numpy(),
        "er": cov.er.where(cov.er.isin(["Positive", "Negative"]), "other").to_numpy(),
        "stage": cov.stage.map({"I": "I-II", "II": "I-II", "III": "III-IV", "IV": "III-IV"})
                    .fillna("unknown").to_numpy()}, index=pats)
    exp = d.exposed.to_numpy()
    dl = d.histology.isin(["ductal", "lobular"]).to_numpy()
    stratum = (d.histology + "|" + (d.er == "Positive").map({True: "ER+", False: "ER-/other"})
               + "|" + (d.stage == "III-IV").map({True: "III-IV", False: "I-II/unknown"})).to_numpy()
    need = pd.Series(stratum[dl & ~exp]).value_counts()
    pool = {s: np.flatnonzero(dl & exp & (stratum == s)) for s in need.index}
    short = {s: (int(n), len(pool[s])) for s, n in need.items() if len(pool[s]) < n}
    if short:
        sys.exit(f"Not enough exposed patients in strata (need, have): {short}")

    meta, rows = {"code": code_version(), "n_draws": N_DRAW, "seed": SEED, "n_matched": int(need.sum()),
                  "strata": "histology (ductal, lobular) x ER (positive, other) x stage (III-IV, other)"}, []
    sp4 = pd.read_csv(OOF / "spearman.csv")
    for c, m in [("ridge", "LN_IC50"), ("knn", "LN_IC50")]:
        files = {k: pd.read_csv(STEP4 / f"{c}_{m.lower()}_fold{k}.csv", index_col=0).loc[pats] for k in range(5)}
        drugs = files[0].columns
        Y = np.full((len(pats), len(drugs)), np.nan)
        for k in range(5):
            Y[fold == k] = standardise(files[k].to_numpy(), fold != k)[fold == k]
        oof = {mo: pd.read_csv(OOF / f"oof_{c}_{m.lower()}_{mo}.csv", index_col=0).loc[pats, drugs].to_numpy()
               for mo in MODELS}
        e_cols = np.flatnonzero(elig.reindex(drugs.astype(int)).fillna(False).to_numpy())
        score = lambda r: {mo: float(np.nanmean(col_spearman(oof[mo][r], Y[r])[e_cols])) for mo in MODELS}

        # consistency check against Step 4
        for g, r in [("exposed", exp), ("unexposed", ~exp)]:
            s = score(r)
            ref = sp4[(sp4.constructor == c) & (sp4.measure == m) & (sp4.drugs == "eligible")
                      & (sp4.patients == g)].set_index("model").pooled_spearman
            for mo in MODELS:
                assert abs(s[mo] - ref[mo]) < 1e-3, (c, g, mo, s[mo], ref[mo])

        res = {"all": np.ones(len(d), bool), "ductal_lobular": dl, "ductal": (d.histology == "ductal").to_numpy()}
        for name, sel in res.items():
            for g, r in [("exposed", sel & exp), ("unexposed", sel & ~exp)]:
                rows.append({"constructor": c, "measure": m, "analysis": f"restriction_{name}", "group": g,
                             "n": int(r.sum())} | {mo: round(v, 6) for mo, v in score(r).items()})
        rng = np.random.default_rng(SEED)
        draws = pd.DataFrame([score(np.concatenate([rng.choice(pool[s], n, replace=False)
                                                    for s, n in need.items()])) for _ in range(N_DRAW)])
        obs = score(dl & ~exp)
        draws["image_minus_covariates"] = draws.image - draws.covariates
        obs["image_minus_covariates"] = obs["image"] - obs["covariates"]
        for mo in MODELS + ["image_minus_covariates"]:
            rows.append({"constructor": c, "measure": m, "analysis": "matched_null", "group": mo,
                         "n": int(need.sum()), "unexposed": round(obs[mo], 6),
                         "matched_exposed_mean": round(float(draws[mo].mean()), 6),
                         "q025": round(float(draws[mo].quantile(.025)), 6),
                         "q975": round(float(draws[mo].quantile(.975)), 6),
                         "frac_draws_at_or_below_unexposed": round(float((draws[mo] <= obs[mo]).mean()), 4)})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "matched_primary.csv", index=False)
    meta["note"] = "Unrestricted exposed/unexposed scores verified against outputs/e3/step4/spearman.csv"
    (OUT / "matched_primary.json").write_text(json.dumps(meta, indent=2) + "\n")
    pd.set_option("display.width", 220)
    print(R.to_string(index=False))


if __name__ == "__main__":
    main()
