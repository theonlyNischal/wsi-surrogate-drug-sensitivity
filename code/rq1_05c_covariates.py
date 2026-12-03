#!/usr/bin/env python
"""
RQ1 Step 5c -- how much of each transferred target is predictable from recorded clinical
covariates (proposal §6.4, §8.2)?

Run:  python code/rq1_05c_covariates.py

Covariates (rules fixed 2026-10-13, see PROGRESS.md Decisions); written to
manifests/patient_covariates.csv:
  ER, PR       Positive / Negative / Indeterminate / Unknown (missing)
  HER2         IHC status; if IHC Equivocal/Indeterminate/missing -> ISH status; if still
               unresolved -> HER2_Final_Status_nature2012; otherwise Unknown. Source recorded.
  PAM50        RNA-seq call / Unknown           (expression-derived: partly circular)
  stage        I / II / III / IV / Unknown      (Stage X, [Discrepancy], missing -> Unknown)
  age          years; missing -> training median + indicator
  TMB          log(1 + non-synonymous coding variants / 38 Mb) from WXS; no WXS -> training
               median + indicator
Site is never a predictor; it is the grouping of the site-grouped sensitivity design.

Model: one ridge regression per (constructor, measure, target kind), all 295 drugs at once,
penalty per drug by efficient leave-one-out CV inside the training patients (RidgeCV), on
one-hot categories + standardised numerics.

Designs
  patient_cv  primary, inductive: outer fold k uses the fold-k targets (patients scaled with
              fold-k training statistics); trained on the other folds, scored on fold k.
  site_cv     sensitivity: whole tissue-source sites per fold (GroupKFold, 5), on the
              transductive targets (no site-grouped patient scaling exists), labelled as such.

Per drug: out-of-fold R^2 relative to the training-fold mean. Models: full, no_pam50, and
leave-one-covariate-out (LOCO). Descriptive effect sizes per drug on transductive targets:
ER and HER2 standardised mean difference (Positive - Negative), PAM50 and stage eta^2,
with group sizes.

Secondary grade analysis (proposal §6.4), on the patients graded in Kim et al. 2025
(manifests/patient_grade.csv, ~495 patients): graded vs ungraded patients are compared on ER,
PAM50, stage, age and site; then, on the graded patients only (same folds, inductive targets),
the full model is compared with full + grade and with grade alone. The primary analysis above
is unchanged and never uses grade.

Writes to outputs/rq1/step5c/: r2.csv, effects.csv, r2_grade.csv, grade_selection.csv,
step5c_meta.json
"""

import json, os, subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from rq1_config import BREAST, GDSC_FILE, MSUFFIX, OUTROOT, SCREEN  # noqa: E402,F401

ROOT = Path(os.environ.get("WSI_DRUG_ROOT", "/mnt/d/WSI_DRUG"))
PROJ = Path(__file__).resolve().parents[1]
STEP4 = OUTROOT / "step4"
OUT = OUTROOT / "step5c"
MANIFEST = PROJ / "manifests/patient_manifest.csv"
FOLDS = PROJ / "manifests/patient_folds.csv"
COVARIATES = PROJ / "manifests/patient_covariates.csv"
GRADE = PROJ / "manifests/patient_grade.csv"
MUT = ROOT / "01_raw/tcga_brca/clinical/TCGA-BRCA.somaticmutation_wxs.tsv"

PANELS = ["sanger", "merged"]
CONSTRUCTORS = ["knn", "ridge"]
MEASURES = ["LN_IC50", "AUC"]
ALPHAS = np.logspace(-2, 5, 29)
CATEGORICAL = ["er", "pr", "her2", "pam50", "stage", "grade"]
NUMERIC = ["age", "tmb"]
GROUPS = [g for g in CATEGORICAL if g != "grade"] + NUMERIC   # primary set: no grade
CODING = {"missense_variant", "stop_gained", "frameshift_variant", "splice_acceptor_variant",
          "splice_donor_variant", "inframe_deletion", "inframe_insertion", "start_lost",
          "stop_lost", "protein_altering_variant"}      # same classes as audit_data.py


def code_version():
    def git(*a):
        return subprocess.run(["git", *a], cwd=PROJ, capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", "code"))}


# ── covariates ──────────────────────────────────────────────────────────────

def receptor(s):
    return s.where(s.isin(["Positive", "Negative", "Indeterminate"]), "Unknown")


def her2(m):
    resolved = {"Positive", "Negative"}
    val = pd.Series("Unknown", index=m.index)
    src = pd.Series("unresolved", index=m.index)
    for col, name in [("her2_ihc_status", "IHC"), ("her2_ish_status", "ISH"),
                      ("her2_nature2012", "nature2012")]:
        take = (src == "unresolved") & m[col].isin(resolved)
        val[take], src[take] = m.loc[take, col], name
    return val, src


def stage(s):
    roman = s.str.extract(r"^Stage (IV|III|II|I)", expand=False)
    return roman.fillna("Unknown")


def tmb(patients):
    m = pd.read_csv(MUT, sep="\t", usecols=["sample", "effect"], low_memory=False)
    m = m[m["sample"].str[13:15] == "01"]
    coding = m.effect.fillna("").map(lambda e: bool(CODING & set(e.split(";"))))
    n = m[coding].groupby(m["sample"].str[:12]).size()
    has = set(m["sample"].str[:12])
    out = pd.Series(np.nan, index=patients)
    out[out.index.isin(has)] = 0.0
    out.loc[n.index.intersection(patients)] = n.loc[n.index.intersection(patients)]
    return np.log1p(out / 38.0)


def build_covariates():
    m = pd.read_csv(MANIFEST).set_index("patient_id")
    c = pd.DataFrame(index=m.index)
    c["er"], c["pr"] = receptor(m.er_status), receptor(m.pr_status)
    c["her2"], c["her2_source"] = her2(m)
    c["pam50"] = m.pam50_rnaseq.fillna("Unknown")
    c["stage"] = stage(m.ajcc_stage.fillna(""))
    c["age"] = m.age_at_diagnosis
    c["tmb"] = tmb(m.index)
    c["tss_code"] = m.tss_code
    # compare as written text: an in-memory .equals() can differ on float bits / dtypes
    if COVARIATES.exists() and COVARIATES.read_text() != c.to_csv():
        raise SystemExit(f"{COVARIATES} differs from the covariates rebuilt now; refusing to overwrite")
    c.to_csv(COVARIATES)
    return c


def design_matrix(cov, groups, train):
    """One-hot categories + standardised numerics with missing indicators, fitted on train."""
    parts = []
    for g in groups:
        if g in CATEGORICAL:
            parts.append(pd.get_dummies(cov[g], prefix=g, dtype=float))
        else:
            x = cov[g]
            miss = x.isna().astype(float)
            x = x.fillna(x[train].median())
            x = (x - x[train].mean()) / x[train].std(ddof=0)
            parts.append(pd.DataFrame({g: x, f"{g}_missing": miss}))
    X = pd.concat(parts, axis=1)
    return X.loc[:, X[train].std(ddof=0) > 0].values


# ── models ──────────────────────────────────────────────────────────────────

def oof_r2(cov, groups, Y_by_fold, folds):
    """Out-of-fold R^2 per drug. Y_by_fold[k]: targets used for fold k (patients x drugs)."""
    sse = sst = 0.0
    for k in sorted(set(folds)):
        tr, te = folds != k, folds == k
        X = design_matrix(cov, groups, tr)
        Y = Y_by_fold[k]
        model = RidgeCV(alphas=ALPHAS, alpha_per_target=True).fit(X[tr], Y[tr])
        P = model.predict(X[te])
        sse = sse + ((Y[te] - P) ** 2).sum(axis=0)
        sst = sst + ((Y[te] - Y[tr].mean(axis=0)) ** 2).sum(axis=0)
    return 1 - sse / sst


def residual(t, train=None):
    """Per-drug z-score (mean/SD from `train` patients if given) minus the patient's mean."""
    ref = t if train is None else t[train]
    z = (t - ref.mean()) / ref.std(ddof=1)
    return z.sub(z.mean(axis=1), axis=0)


def effects(cov, T):
    """Descriptive per-drug effect sizes on transductive targets."""
    rows = []
    for name, col in [("ER", "er"), ("HER2", "her2")]:
        pos, neg = (cov[col] == "Positive").values, (cov[col] == "Negative").values
        sd = np.sqrt(((pos.sum() - 1) * T[pos].var(axis=0, ddof=1) + (neg.sum() - 1) * T[neg].var(axis=0, ddof=1))
                     / (pos.sum() + neg.sum() - 2))
        rows.append(pd.DataFrame({"covariate": name, "effect": "SMD (Positive - Negative)",
                                  "value": (T[pos].mean(axis=0) - T[neg].mean(axis=0)) / sd,
                                  "n_groups": f"{pos.sum()} / {neg.sum()}"}))
    for name, col in [("PAM50", "pam50"), ("stage", "stage"), ("grade", "grade")]:
        g = cov[col].values
        known = g != "Unknown"
        Tk, gk = T[known], g[known]
        grand = Tk.mean(axis=0)
        ssb = sum((gk == v).sum() * (Tk[gk == v].mean(axis=0) - grand) ** 2 for v in np.unique(gk))
        sst = ((Tk - grand) ** 2).sum(axis=0)
        rows.append(pd.DataFrame({"covariate": name, "effect": "eta^2 (known only)", "value": ssb / sst,
                                  "n_groups": " / ".join(f"{v}={(gk == v).sum()}" for v in np.unique(gk))}))
    return rows


def grade_selection(cov):
    """Graded vs ungraded patients on ER, PAM50, stage (chi-square), age and site."""
    graded = cov.grade != "Unknown"
    rows = []
    for col in ["er", "pam50", "stage", "tss_code"]:
        tab = pd.crosstab(cov[col], graded)
        p = chi2_contingency(tab).pvalue
        for lvl in tab.index:
            rows.append({"covariate": col, "level": lvl, "graded_n": int(tab.loc[lvl, True]),
                         "ungraded_n": int(tab.loc[lvl, False]),
                         "graded_share": tab.loc[lvl, True] / tab[True].sum(),
                         "ungraded_share": tab.loc[lvl, False] / tab[False].sum(), "p_chi2": p})
    a, b = cov.age[graded].dropna(), cov.age[~graded].dropna()
    rows.append({"covariate": "age", "level": "median", "graded_n": len(a), "ungraded_n": len(b),
                 "graded_share": a.median(), "ungraded_share": b.median(), "p_chi2": mannwhitneyu(a, b).pvalue})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cov = build_covariates()
    cov["grade"] = pd.read_csv(GRADE, index_col=0).grade.reindex(cov.index).fillna("Unknown")
    folds_df = pd.read_csv(FOLDS).set_index("patient_id").loc[cov.index]
    pfolds = folds_df.fold.values
    sfolds = np.empty(len(cov), dtype=int)
    for k, (_, te) in enumerate(GroupKFold(n_splits=5).split(cov, groups=cov.tss_code)):
        sfolds[te] = k

    models = {"full": GROUPS, "no_pam50": [g for g in GROUPS if g != "pam50"]}
    models.update({f"loco_{g}": [x for x in GROUPS if x != g] for g in GROUPS})

    rows, eff = [], []
    for panel in PANELS:
        for c in CONSTRUCTORS:
            for m in MEASURES:
                load = lambda v: pd.read_csv(STEP4 / f"{panel}_g5000/targets/{c}_{m.lower()}_{v}.csv",
                                             index_col=0).loc[cov.index]
                tf = {k: load(f"fold{k}") for k in range(5)}
                tt = load("transductive")
                drugs = tt.columns.astype(int)
                for kind in ["raw", "residual"]:
                    if kind == "raw":
                        Yp = {k: tf[k].values for k in range(5)}
                        Yt = tt.values
                    else:   # z-scoring of fold k's targets uses fold k's training patients only
                        Yp = {k: residual(tf[k], pfolds != k).values for k in range(5)}
                        Yt = residual(tt).values
                    Ys = {k: Yt for k in range(5)}
                    for design, folds, Y in [("patient_cv", pfolds, Yp), ("site_cv", sfolds, Ys)]:
                        for model, groups in models.items():
                            if design == "site_cv" and model.startswith("loco"):
                                continue
                            rows.append(pd.DataFrame({
                                "panel": panel, "constructor": c, "measure": m, "target": kind,
                                "design": design, "model": model, "DRUG_ID": drugs,
                                "r2": oof_r2(cov, groups, Y, folds)}))
                    for e in effects(cov, Yt):
                        e.insert(0, "DRUG_ID", drugs)
                        for col, val in [("target", kind), ("measure", m), ("constructor", c), ("panel", panel)]:
                            e.insert(0, col, val)
                        eff.append(e)
                print(f"{panel} {c} {m} done", flush=True)

    # ── secondary: grade on the graded patients only (identical patients for every model) ──
    gm = (cov.grade != "Unknown").values
    sel = grade_selection(cov)
    sel.to_csv(OUT / "grade_selection.csv", index=False, float_format="%.4f")
    gmodels = {"full": GROUPS, "full_plus_grade": GROUPS + ["grade"], "grade_only": ["grade"]}
    grows = []
    covg = cov[gm]
    for panel in PANELS:
        for c in CONSTRUCTORS:
            for m in MEASURES:
                load = lambda v: pd.read_csv(STEP4 / f"{panel}_g5000/targets/{c}_{m.lower()}_{v}.csv",
                                             index_col=0).loc[cov.index]
                tf = {k: load(f"fold{k}") for k in range(5)}
                drugs = tf[0].columns.astype(int)
                for kind in ["raw", "residual"]:
                    if kind == "raw":
                        Yp = {k: tf[k].values[gm] for k in range(5)}
                    else:
                        Yp = {k: residual(tf[k], pfolds != k).values[gm] for k in range(5)}
                    for model, groups in gmodels.items():
                        grows.append(pd.DataFrame({
                            "panel": panel, "constructor": c, "measure": m, "target": kind,
                            "model": model, "DRUG_ID": drugs, "r2": oof_r2(covg, groups, Yp, pfolds[gm])}))
    r2g = pd.concat(grows, ignore_index=True)
    r2g.to_csv(OUT / "r2_grade.csv", index=False, float_format="%.5f")
    gsum = {}
    for k, g in r2g.pivot_table(index=["panel", "constructor", "measure", "target", "DRUG_ID"],
                                columns="model", values="r2").groupby(level=[0, 1, 2, 3]):
        gsum[" | ".join(k)] = {"median_r2_full": round(float(g["full"].median()), 3),
                               "median_r2_full_plus_grade": round(float(g["full_plus_grade"].median()), 3),
                               "median_gain_from_grade": round(float((g["full_plus_grade"] - g["full"]).median()), 4),
                               "drugs_gain_gt_0.02": int(((g["full_plus_grade"] - g["full"]) > .02).sum()),
                               "median_r2_grade_only": round(float(g["grade_only"].median()), 3)}
    sel_p = sel.groupby("covariate").p_chi2.first().round(4).to_dict()

    r2 = pd.concat(rows, ignore_index=True)
    r2.to_csv(OUT / "r2.csv", index=False, float_format="%.5f")
    pd.concat(eff, ignore_index=True).to_csv(OUT / "effects.csv", index=False, float_format="%.5f")

    key = ["panel", "constructor", "measure", "target", "design"]
    med = r2.pivot_table(index=key + ["DRUG_ID"], columns="model", values="r2")
    summary = {}
    for k, g in med.groupby(level=key):
        s = {"median_r2_full": round(float(g["full"].median()), 3),
             "iqr_r2_full": [round(float(g["full"].quantile(q)), 3) for q in (.25, .75)],
             "drugs_r2_full_gt_0.1": int((g["full"] > .1).sum()),
             "median_r2_no_pam50": round(float(g["no_pam50"].median()), 3)}
        for grp in GROUPS:
            if f"loco_{grp}" in g:
                s[f"median_drop_without_{grp}"] = round(float((g["full"] - g[f"loco_{grp}"]).median()), 4)
        summary[" | ".join(k)] = s
    cov_summary = {g: cov[g].value_counts().to_dict() for g in CATEGORICAL + ["her2_source"]}
    cov_summary.update({"age_missing": int(cov.age.isna().sum()), "tmb_missing": int(cov.tmb.isna().sum()),
                        "site_fold_sizes": np.bincount(sfolds).tolist(),
                        "site_fold_sites": [int(cov.tss_code[sfolds == k].nunique()) for k in range(5)]})
    meta = {"code": code_version(), "alphas": [float(ALPHAS[0]), float(ALPHAS[-1]), len(ALPHAS)],
            "covariates": cov_summary, "summary": summary,
            "grade_secondary": {"graded_patients": int(gm.sum()),
                                "grade_counts": cov.grade[gm].value_counts().sort_index().to_dict(),
                                "graded_vs_ungraded_p": sel_p, "summary": gsum}}
    (OUT / "step5c_meta.json").write_text(json.dumps(meta, indent=2, default=int) + "\n")
    print(json.dumps(meta["covariates"], indent=1, default=int))
    for k, v in summary.items():
        if k.startswith("sanger"):
            print(k, v)


if __name__ == "__main__":
    main()
