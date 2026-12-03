#!/usr/bin/env python
"""Reconcile the numbers in main.tex with the analysis outputs (no refitting).

Run from the project root:  .venv/bin/python reports/manuscript/audit_numbers.py
For each reported number: recompute it from outputs/, format it as the manuscript does, and check
that the formatted string occurs in main.tex. Writes audit_numbers.csv next to this file and prints
a summary. A FAIL means either the manuscript or the recomputation is wrong and must be looked at.
"""
import json
import re
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parents[2]
O = PROJ / "outputs"
HERE = Path(__file__).parent
import os
TEX_PATH = Path(os.environ.get("AUDIT_TEX", HERE / "main.tex"))
OUT_CSV = Path(os.environ.get("AUDIT_OUT", HERE / "audit_numbers.csv"))
TEX = re.sub(r"\s+", " ", TEX_PATH.read_text())
rows = []


# Draft 0.12 (review S6): every searched string is tied to its sentence. AT maps a claim to a template in which
# "@" is replaced by the recomputed string; a match must not be part of a longer number (digit boundaries); and
# every searched string must occur exactly once in main.tex unless the claim is listed in MULTI_OK.
AT = {
    "cell-line CV LN_IC50 tissue": r"median per-drug Spearman correlation of @ for LN\_IC$_{50}$, against",
    "cell-line CV LN_IC50 knn": r"against @ for $k$-NN and",
    "cell-line CV LN_IC50 ridge": r"for $k$-NN and @ for ridge",
    "cell-line CV AUC ridge": r"left AUC unchanged (@ to",
    "residual ridge LN_IC50": r"to @) but left AUC unchanged",
    "residual ridge AUC": r"to @). Predicting breast",
    "breast held out ridge LN_IC50": r"breast tumours, gave @ (ridge)",
    "breast held out knn LN_IC50": r"(ridge) and @ ($k$-NN) for LN",
    "breast held out ridge AUC": r"LN\_IC$_{50}$, and @ and",
    "breast held out knn AUC": r"and @ for AUC. \paragraph",
    "constructor agreement LN_IC50": r"between $k$-NN and ridge targets was @ for LN",
    "constructor agreement AUC": r"for LN\_IC$_{50}$ and @ for AUC, and only",
    "top-10% overlap LN_IC50": r"and only @ and",
    "top-10% overlap AUC": r"and @ of each constructor",
    "participation ratio LN_IC50 patients (knn)": r"the participation ratio was @ ($k$-NN)",
    "participation ratio LN_IC50 patients (ridge)": r"($k$-NN) and @ (ridge) for LN",
    "participation ratio LN_IC50 cell lines (measured)": r"over all 295 compounds (@ and",
    "participation ratio AUC patients (knn)": r"(ridge) for LN\_IC$_{50}$ and @ and",
    "participation ratio AUC patients (ridge)": r"and @ for AUC. Measured cell-line",
    "participation ratio AUC cell lines (measured)": r"and @) uses a matrix",
    "PAM50 eta2 ridge": r"PAM50 nevertheless explained only @ (ridge)",
    "PAM50 eta2 k-NN": r"(ridge) and @ ($k$-NN) of its",
    "patients with PAM50": r"among the @ patients with a sub",
    "covariate R2 ridge LN_IC50 full": r"median out-of-fold $R^2$ was @ for LN",
    "covariate R2 ridge AUC full": r"for LN\_IC$_{50}$ and @ for AUC (",
    "covariate R2 ridge LN_IC50 no_pam50": r"for AUC (@ and",
    "covariate R2 ridge AUC no_pam50": r"and @ without PAM50)",
    "covariate R2 knn LN_IC50 full": r"without PAM50), against @ and",
    "covariate R2 knn AUC full": r"and @ for $k$-NN targets.",
    "80% lines knn": r"primary build was @ ($k$-NN)",
    "80% lines ridge": r"($k$-NN) and @ (ridge) for LN\_IC$_{50}$; after removing",
    "ESTIMATE filter knn": r"immune genes it fell to @ and",
    "ESTIMATE filter ridge": r"and @. Pan-cancer",
    "Celligner agreement ridge": r"(agreement @ for ridge",
    "Celligner agreement knn": r"for ridge and @ for $k$-NN)",
    "reproduction shared genes": r"reported checks (@ versus",
    "reproduction rank-1 rho": r"rank-1 correlation @ versus",
    "reproduction missing": r"0.2525; @ versus",
    "reproduction vs ours, range": r"median Spearman correlation of @, with",
    "primary dMSE": r"$\dmse$ = @, from a covariate",
    "dMSE knn LN_IC50": r"$\dmse$ was @ for $k$-NN LN",
    "dMSE ridge AUC": r"@ for ridge AUC",
    "dMSE knn AUC": r"@ for $k$-NN AUC",
    "pooled Spearman all covariates": r"Spearman correlation was @ for covariates",
    "pooled Spearman all image": r"for covariates, @ for the image model",
    "pooled Spearman all combined": r"image model and @ for the combined",
    "pooled Spearman all covariates_nopam50": r"covariate model (Spearman @)",
    "pooled Spearman exposed image": r"correlation was @ in the 868",
    "pooled Spearman unexposed image": r"and @ in the 184 outside",
    "pooled Spearman exposed covariates": r"covariates gave @ and",
    "pooled Spearman unexposed covariates": r"and @, and $\dmse$ was",
    "covariate MSE": r"covariate-only MSE of @ to",
    "combined MSE": r"to about @ in standardised",
    "drugs improved": r"The combined model had lower observed MSE for @ compounds (Fig",
    "share general ridge K1": r"For ridge targets, @ of $\dmse$",
    "share general ridge K3": r"and @ on the top three; the",
    "share general knn K1": r"shares were @ and",
    "share general knn K3": r"and @, with a remainder",
    "primary DiD": r"The primary difference-in-differences was @ (image ridge",
    "dMSE A": r"with $\dmse$ = @ on half A",
    "dMSE B": r"@ on half B (Table~\ref{tab:alloc})",
    "factor share": r"this share @ is similar",
    "Spearman disjoint A": r"rose from @ (disjoint) to",
    "Spearman disjoint B": r"while on half B it was @ and",
    "Spearman exposed A": r"(disjoint) to @ (exposed), while",
    "Spearman exposed B": r"and @. The effect was",
    "Spearman exposed_shuffled A": r"half A (Spearman @ versus",
    "Spearman exposed_shuffled B": r"small on half B (@ versus",
    "original DiD": r"compared with @ for the original allocation",
    "redraw_1 DiD": r"gave DiDs of @ and",
    "redraw_2 DiD": r"and @, compared with",
    "disjoint dMSE": r"retrained encoders, $\dmse$ was @ (per seed",
    "disjoint top-3 share": r"exposure: @ (disjoint encoders)",
    "meanpool dMSE": r"pretraining, @. In both cases",
    "meanpool top-3 share": r"@ (mean pooling) of $\dmse$",
}
MULTI_OK = set()   # claims whose exact string may legitimately appear more than once


def _occ(target):
    pat = ("(?<![0-9])" if target[:1].isdigit() else "") + re.escape(target) + ("(?![0-9])" if target[-1:].isdigit() else "")
    return len(re.findall(pat, TEX))


def _add(section, claim, recomputed, target, source):
    n = _occ(target)
    rows.append({"section": section, "claim": claim, "recomputed": recomputed, "searched_for": target,
                 "n_occurrences": n, "in_manuscript": n == 1 or (n > 1 and claim in MULTI_OK), "source": source})


def ctx(section, claim, phrase, source):
    _add(section, claim + " (in context)", phrase, AT[claim].replace("@", phrase) if claim in AT else phrase, source)


def check(section, claim, value, fmt, source, expect=None):
    """value: recomputed number (or tuple); fmt: format producing the manuscript string."""
    s = fmt.format(*value) if isinstance(value, tuple) else fmt.format(value)
    if expect is not None:          # only for expectations built from the recomputed values (signs written out)
        _add(section, claim, s, expect, source); return
    _add(section, claim, s, AT[claim].replace("@", s) if claim in AT else s, source)


def med(x):
    return float(pd.Series(x).median())


# ---------------- RQ1 ----------------
m3 = pd.read_csv(O / "rq1/step3/metrics_sanger_cv.csv")
for meas, c, exp in [("LN_IC50", "tissue", "0.39"), ("LN_IC50", "knn", "0.47"), ("LN_IC50", "ridge", "0.51"),
                     ("AUC", "ridge", "0.35")]:
    check("3.1", f"cell-line CV {meas} {c}", med(m3[m3.measure == meas][f"{c}_spearman"]), "{:.2f}",
          "rq1/step3/metrics_sanger_cv.csv")
m3r = pd.read_csv(O / "rq1/step3/metrics_sanger_cv_residual.csv")
for meas in ["LN_IC50", "AUC"]:
    check("3.1", f"residual ridge {meas}", med(m3r[m3r.measure == meas].ridge_spearman), "{:.2f}",
          "rq1/step3/metrics_sanger_cv_residual.csv")
mb = pd.read_csv(O / "rq1/step3/metrics_merged_breast.csv")
for meas in ["LN_IC50", "AUC"]:
    for c in ["ridge", "knn"]:
        check("3.1", f"breast held out {c} {meas}", med(mb[mb.measure == meas][f"{c}_spearman"]), "{:.2f}",
              "rq1/step3/metrics_merged_breast.csv")
ag = pd.read_csv(O / "rq1/step5a/agreement.csv")
ag = ag[(ag.panel == "sanger") & (ag.version == "transductive") & (ag.target == "raw")]
for meas in ["LN_IC50", "AUC"]:
    a = ag[ag.measure == meas]
    check("3.1", f"constructor agreement {meas}", med(a.spearman), "{:.2f}", "rq1/step5a/agreement.csv")
    check("3.1", f"top-10% overlap {meas}", 100 * med(a.top10_overlap), "{:.0f}\\%", "rq1/step5a/agreement.csv")
hy = pd.read_csv(O / "rq1/step5a/hypotheses.csv")
h = hy[(hy.target == "raw") & (hy.measure == "LN_IC50") & (hy.drug_feature == "lines screened")].iloc[0]
check("3.1", "agreement vs lines screened (GDSC2)", (h.spearman, h.ci_low, h.ci_high),
      "$-{:.2f}$, 95\\% CI $-{:.2f}$ to $-{:.2f}$", "rq1/step5a/hypotheses.csv",
      expect=f"$-{abs(h.spearman):.2f}$, 95\\% CI $-{abs(h.ci_low):.2f}$ to $-{abs(h.ci_high):.2f}$")
hy1 = pd.read_csv(O / "rq1_gdsc1/step5a/hypotheses.csv")
h1 = hy1[(hy1.target == "raw") & (hy1.measure == "LN_IC50") & (hy1.drug_feature == "lines screened")].iloc[0]
check("3.1", "agreement vs lines screened (GDSC1)", h1.spearman, "+{:.2f}", "rq1_gdsc1/step5a/hypotheses.csv",
      expect=f"(${h1.spearman:+.2f}$)")
dm = pd.read_csv(O / "rq1/step5a/dimension.csv")
dm = dm[(dm.panel == "sanger") & (dm.target == "raw")]
for meas in ["LN_IC50", "AUC"]:
    for src in ["patients (knn)", "patients (ridge)", "cell lines (measured)"]:
        v = float(dm[(dm.measure == meas) & (dm.source == src)].participation_ratio.iloc[0])
        check("3.1", f"participation ratio {meas} {src}", v, "{:.1f}", "rq1/step5a/dimension.csv")
gf = pd.read_csv(O / "rq1/step5g/general_factor.csv")
gf = gf[(gf.panel == "sanger") & (gf.measure == "LN_IC50") & (gf.drugs == "all")]
r_, k_ = gf[gf.constructor == "ridge"].iloc[0], gf[gf.constructor == "knn"].iloc[0]
check("3.1", "PC1 share range", (100 * min(r_.pc1_share, k_.pc1_share), 100 * max(r_.pc1_share, k_.pc1_share)),
      "{:.0f}--{:.0f}\\%", "rq1/step5g/general_factor.csv")
check("3.1", "same-sign loadings", (100 * min(r_.share_drugs_same_sign, k_.share_drugs_same_sign),
                                    100 * max(r_.share_drugs_same_sign, k_.share_drugs_same_sign)),
      "{:.0f}--{:.0f}\\%", "rq1/step5g/general_factor.csv")
for nm, g in [("ridge", r_), ("k-NN", k_)]:
    check("3.1", f"ER AUC {nm}", (g.er_auc_pos_vs_neg, g.er_auc_ci_low, g.er_auc_ci_high), "{:.2f} [{:.2f}, {:.2f}]",
          "rq1/step5g/general_factor.csv")
    check("3.1", f"PAM50 eta2 {nm}", 100 * g.pam50_eta2, "{:.0f}\\%", "rq1/step5g/general_factor.csv")
check("3.1", "patients with PAM50", int(r_.n_pam50_known), "{:d}", "rq1/step5g/general_factor.csv")
r2 = pd.read_csv(O / "rq1/step5c/r2.csv")
r2 = r2[(r2.panel == "sanger") & (r2.target == "raw") & (r2.design == "patient_cv")]
for c, meas, model in [("ridge", "LN_IC50", "full"), ("ridge", "AUC", "full"), ("ridge", "LN_IC50", "no_pam50"),
                       ("ridge", "AUC", "no_pam50"), ("knn", "LN_IC50", "full"), ("knn", "AUC", "full")]:
    v = med(r2[(r2.constructor == c) & (r2.measure == meas) & (r2.model == model)].r2)
    check("3.1", f"covariate R2 {c} {meas} {model}", v, "{:.2f}", "rq1/step5c/r2.csv")
st = pd.read_csv(O / "rq1/step5b/stability.csv")
st = st[(st.target == "raw") & (st.measure == "LN_IC50")]
sub = st[st.variant.str.startswith("sub80")].groupby(["constructor", "variant"]).spearman_vs_primary.median()
for c in ["knn", "ridge"]:
    check("3.1", f"80% lines {c}", float(sub[c].median()), "{:.2f}", "rq1/step5b/stability.csv")
    check("3.1", f"ESTIMATE filter {c}", med(st[(st.variant == "estimate") & (st.constructor == c)].spearman_vs_primary),
          "{:.2f}", "rq1/step5b/stability.csv")
ce = pd.read_csv(O / "rq1/step5e/sanger_pancan/comparison.csv")
for c in ["ridge", "knn"]:
    check("3.1", f"Celligner agreement {c}",
          med(ce[(ce.constructor == c) & (ce.measure == "LN_IC50") & (ce.target == "raw")].spearman_vs_primary),
          "{:.2f}", "rq1/step5e/sanger_pancan/comparison.csv")
rp = json.loads((O / "rq1/step6_reproduction/step6_meta.json").read_text())["variants"]["none"]
check("3.1", "reproduction shared genes", rp["shared_genes"], "{:,}", "rq1/step6_reproduction/step6_meta.json")
check("3.1", "reproduction rank-1 rho", rp["rank1_rho_mean"], "{:.3f}", "rq1/step6_reproduction/step6_meta.json")
check("3.1", "reproduction missing", 100 * rp["missing_share_ln_ic50"], "{:.1f}\\%",
      "rq1/step6_reproduction/step6_meta.json")
vals = [rp[k] for k in rp if k.startswith("spearman_vs_primary")]
check("3.1", "reproduction vs ours, range", (min(vals), max(vals)), "{:.2f}--{:.2f}",
      "rq1/step6_reproduction/step6_meta.json")

# ---------------- RQ2 ----------------
d4 = pd.read_csv(O / "e3/step4/dmse.csv")
sel = d4[(d4.drugs == "eligible") & (d4.patients == "all") & (d4.comparison == "covariates_minus_combined")]
p = sel[(sel.constructor == "ridge") & (sel.measure == "LN_IC50")].iloc[0]
check("3.2", "primary dMSE", (p.dmse, p.ci_low, p.ci_high), "+{:.3f} [{:.3f}, {:.3f}]", "e3/step4/dmse.csv")
for c, meas in [("knn", "LN_IC50"), ("ridge", "AUC"), ("knn", "AUC")]:
    check("3.2", f"dMSE {c} {meas}", float(sel[(sel.constructor == c) & (sel.measure == meas)].dmse.iloc[0]),
          "+{:.2f}", "e3/step4/dmse.csv")
al = d4[(d4.drugs == "all") & (d4.patients == "all") & (d4.comparison == "covariates_minus_combined")]
check("3.2", "dMSE all 295, range", (al.dmse.min(), al.dmse.max()), "+{:.2f} to +{:.2f}", "e3/step4/dmse.csv")
for grp in ["exposed", "unexposed"]:
    g = d4[(d4.constructor == "ridge") & (d4.measure == "LN_IC50") & (d4.drugs == "eligible") & (d4.patients == grp)
           & (d4.comparison == "covariates_minus_combined")].iloc[0]
    check("3.2", f"dMSE {grp}", (g.dmse, g.ci_low, g.ci_high), "+{:.2f} [{:.2f}, {:.2f}]", "e3/step4/dmse.csv")
sp = pd.read_csv(O / "e3/step4/spearman.csv")
spe = sp[(sp.constructor == "ridge") & (sp.measure == "LN_IC50") & (sp.drugs == "eligible")]
for grp, model in [("all", "covariates"), ("all", "image"), ("all", "combined"), ("all", "covariates_nopam50"),
                   ("exposed", "image"), ("unexposed", "image"), ("exposed", "covariates"),
                   ("unexposed", "covariates")]:
    v = float(spe[(spe.patients == grp) & (spe.model == model)].pooled_spearman.iloc[0])
    check("3.2", f"pooled Spearman {grp} {model}", v, "{:.2f}", "e3/step4/spearman.csv")
pdg = pd.read_csv(O / "e3/step4/per_drug.csv")
pdg = pdg[(pdg.constructor == "ridge") & (pdg.measure == "LN_IC50") & pdg.eligible]
check("3.2", "covariate MSE", pdg.covariates_mse.mean(), "{:.2f}", "e3/step4/per_drug.csv")
check("3.2", "combined MSE", pdg.combined_mse.mean(), "{:.2f}", "e3/step4/per_drug.csv")
check("3.2", "drugs improved", (int((pdg.combined_mse < pdg.covariates_mse).sum()),), "all {:d} eligible",
      "e3/step4/per_drug.csv")
ds = pd.read_csv(O / "e3/step4b/dmse_split.csv")
ds = ds[(ds.patients == "all") & (ds.comparison == "covariates_minus_combined") & (ds.measure == "LN_IC50")]
r1 = ds[(ds.constructor == "ridge") & (ds.K == 1)].iloc[0]
r3 = ds[(ds.constructor == "ridge") & (ds.K == 3)].iloc[0]
k1 = ds[(ds.constructor == "knn") & (ds.K == 1)].iloc[0]
k3 = ds[(ds.constructor == "knn") & (ds.K == 3)].iloc[0]
check("3.2", "PC1 part ridge", (r1.dmse_general, r1.general_ci_low, r1.general_ci_high), "+{:.3f} [{:.3f}, {:.3f}]",
      "e3/step4b/dmse_split.csv")
check("3.2", "remainder top3 ridge", (r3.dmse_specific, r3.specific_ci_low, r3.specific_ci_high),
      "+{:.3f} [{:.3f}, {:.3f}]", "e3/step4b/dmse_split.csv")
check("3.2", "remainder top3 knn", (k3.dmse_specific, k3.specific_ci_low, k3.specific_ci_high),
      "+{:.3f} [{:.3f}, {:.3f}]", "e3/step4b/dmse_split.csv")
for nm, g in [("ridge K1", r1), ("ridge K3", r3), ("knn K1", k1), ("knn K3", k3)]:
    check("3.2", f"share general {nm}", 100 * g.share_general, "{:.0f}\\%", "e3/step4b/dmse_split.csv")

# ---------------- RQ3 ----------------
did = pd.read_csv(O / "e4/full/did.csv")


def drow(con, c="ridge", m="image"):
    return did[(did.contrast == con) & (did.constructor == c) & (did.model == m)].iloc[0]


pr = drow("main")
check("3.3", "primary DiD", (pr.did, pr.did_ci_low, pr.did_ci_high), "+{:.3f} [{:.3f}, {:.3f}]", "e4/full/did.csv")
check("3.3", "dMSE A", pr.dmse_A, "+{:.3f}", "e4/full/did.csv")
check("3.3", "dMSE B", pr.dmse_B, "+{:.3f}", "e4/full/did.csv")
check("3.3", "n_A, n_B", (int(pr.n_A), int(pr.n_B)), "{:d} patients in A, {:d} in B", "e4/full/did.csv")
ctx("3.3", "bootstrap draws <= 0", "no bootstrap draw was at or below zero" if pr.share_boot_did_le_0 == 0 else f"SHARE {pr.share_boot_did_le_0}", "e4/full/did.csv")
for nm, r in [("combined", drow("main", m="combined")), ("knn", drow("main", "knn")), ("zscore", drow("zscore")),
              ("shuffled-exposed", drow("control_shuffled_vs_exposed"))]:
    check("3.3", f"DiD {nm}", (r.did, r.did_ci_low, r.did_ci_high), "+{:.3f} [{:.3f}, {:.3f}]", "e4/full/did.csv")
ds_ = drow("control_disjoint_vs_shuffled")
check("3.3", "DiD disjoint-shuffled", (abs(ds_.did), abs(ds_.did_ci_low), abs(ds_.did_ci_high)),
      "$-{:.3f}$ [$-{:.3f}$, $-{:.3f}$]", "e4/full/did.csv")
check("3.3", "factor split top3 / remainder", (pr.did_general3, pr.did_rest3, pr.did_rest3_ci_low, pr.did_rest3_ci_high),
      "+{:.3f}), with a smaller remainder (+{:.3f} [{:.3f}, {:.3f}]", "e4/full/did.csv")
check("3.3", "factor share", 100 * pr.did_general3 / pr.did, "({:.0f}\\%)", "e4/full/did.csv")
bs = pd.read_csv(O / "e4/full/did_by_seed.csv")
bs = bs[(bs.contrast == "main") & (bs.constructor == "ridge") & (bs.model == "image")].sort_values("seed").did
check("3.3", "per seed", tuple(bs), "({:.3f}, {:.3f}, {:.3f})", "e4/full/did_by_seed.csv")
bf = pd.read_csv(O / "e4/full/did_by_fold.csv")
f = bf[(bf.contrast == "main") & (bf.constructor == "ridge") & (bf.model == "image")].did
check("3.3", "fold range", (f.min(), f.max()), "folds ({:.3f}--{:.3f})", "e4/full/did_by_fold.csv")
fz = bf[(bf.contrast == "zscore") & (bf.constructor == "ridge") & (bf.model == "image")].did
check("3.3", "z-score fold range", (fz.min(), fz.max()), "between {:.3f} and {:.3f}", "e4/full/did_by_fold.csv")
fs = bf[(bf.contrast == "control_shuffled_vs_exposed") & (bf.constructor == "ridge") & (bf.model == "image")].did
ctx("3.3", "shuffled every fold >= 0.19", "every fold $\\geq 0.19$" if fs.min() >= 0.19 else f"MIN {fs.min():.3f}", "e4/full/did_by_fold.csv")
spm = pd.read_csv(O / "e4/full/spearman.csv")
spm = spm[(spm.constructor == "ridge") & (spm.rna == "minmax") & (spm.model == "image")]
for arm in ["disjoint", "exposed", "exposed_shuffled"]:
    for h_ in ["A", "B"]:
        v = spm[(spm.arm == arm) & (spm.half == h_)].groupby("fold").spearman.mean().mean()
        check("3.3", f"Spearman {arm} {h_}", v, "{:.3f}", "e4/full/spearman.csv")

# ---------------- Allocation ----------------
sm = pd.read_csv(O / "e4/redraw_analysis/summary.csv").set_index("allocation")
for a in ["original", "redraw_1", "redraw_2"]:
    r = sm.loc[a]
    check("3.4", f"{a} DiD", (r.did, r.ci_low, r.ci_high), "+{:.3f} [{:.3f}, {:.3f}]",
          "e4/redraw_analysis/summary.csv")
sf = pd.read_csv(O / "e4/redraw_analysis/summary_by_fold.csv")
check("3.4", "fold DiD range", (sf.did.min(), sf.did.max()), "({:.3f}--{:.3f})", "e4/redraw_analysis/summary_by_fold.csv")
check("3.4", "dMSE A range", (sf.dmse_A.min(), sf.dmse_A.max()), "{:.3f}--{:.3f}",
      "e4/redraw_analysis/summary_by_fold.csv")
check("3.4", "dMSE B range", (abs(sf.dmse_B.min()), sf.dmse_B.max()), "$-{:.3f}$ to $+{:.3f}$",
      "e4/redraw_analysis/summary_by_fold.csv")

# ---- Context checks: short numbers verified inside their sentence, not anywhere in the text ----


g = lambda df, c, meas, col: med(df[(df.measure == meas)][f"{c}_spearman"]) if col is None else None
ln = r"LN\_IC$_{50}$"
ctx("3.1", "cell-line CV", f"reached a median per-drug Spearman correlation of {med(m3[m3.measure == 'LN_IC50'].tissue_spearman):.2f} for {ln}, against {med(m3[m3.measure == 'LN_IC50'].knn_spearman):.2f} for $k$-NN and {med(m3[m3.measure == 'LN_IC50'].ridge_spearman):.2f} for ridge", "rq1/step3/metrics_sanger_cv.csv")
ctx("3.1", "residual", f"({med(m3[m3.measure == 'LN_IC50'].ridge_spearman):.2f} to {med(m3r[m3r.measure == 'LN_IC50'].ridge_spearman):.2f}) but left AUC unchanged ({med(m3[m3.measure == 'AUC'].ridge_spearman):.2f} to {med(m3r[m3r.measure == 'AUC'].ridge_spearman):.2f})", "rq1/step3/")
bl = lambda c, meas: med(mb[mb.measure == meas][f"{c}_spearman"])
ctx("3.1", "breast held out", f"gave {bl('ridge','LN_IC50'):.2f} (ridge) and {bl('knn','LN_IC50'):.2f} ($k$-NN) for {ln}, and {bl('ridge','AUC'):.2f} and {bl('knn','AUC'):.2f} for AUC", "rq1/step3/metrics_merged_breast.csv")
ctx("3.1", "agreement", f"was {med(ag[ag.measure == 'LN_IC50'].spearman):.2f} for {ln} and {med(ag[ag.measure == 'AUC'].spearman):.2f} for AUC", "rq1/step5a/agreement.csv")
prv = lambda meas, src: float(dm[(dm.measure == meas) & (dm.source == src)].participation_ratio.iloc[0])
ctx("3.1", "participation ratio", f"was {prv('LN_IC50','patients (knn)'):.1f} ($k$-NN) and {prv('LN_IC50','patients (ridge)'):.1f} (ridge) for {ln} and {prv('AUC','patients (knn)'):.1f} and {prv('AUC','patients (ridge)'):.1f} for AUC", "rq1/step5a/dimension.csv")
ctx("3.1", "pairwise cell-line PR (dimension.csv)", f"over all 295 compounds ({prv('LN_IC50','cell lines (measured)'):.1f} and {prv('AUC','cell lines (measured)'):.1f}) uses a matrix that is not positive semidefinite", "rq1/step5a/dimension.csv")
ctx("3.1", "PAM50 eta2", f"explained only {100 * r_.pam50_eta2:.0f}\\% (ridge) and {100 * k_.pam50_eta2:.0f}\\% ($k$-NN)", "rq1/step5g/general_factor.csv")
rr = lambda c, meas, model: med(r2[(r2.constructor == c) & (r2.measure == meas) & (r2.model == model)].r2)
ctx("3.1", "covariate R2", f"was {rr('ridge','LN_IC50','full'):.2f} for {ln} and {rr('ridge','AUC','full'):.2f} for AUC ({rr('ridge','LN_IC50','no_pam50'):.2f} and {rr('ridge','AUC','no_pam50'):.2f} without PAM50), against {rr('knn','LN_IC50','full'):.2f} and {rr('knn','AUC','full'):.2f}", "rq1/step5c/r2.csv")
est = lambda c: med(st[(st.variant == "estimate") & (st.constructor == c)].spearman_vs_primary)
ctx("3.1", "stability", f"was {float(sub['knn'].median()):.2f} ($k$-NN) and {float(sub['ridge'].median()):.2f} (ridge) for {ln}; after removing ESTIMATE stromal and immune genes it fell to {est('knn'):.2f} and {est('ridge'):.2f}", "rq1/step5b/stability.csv")
cg = lambda c: med(ce[(ce.constructor == c) & (ce.measure == "LN_IC50") & (ce.target == "raw")].spearman_vs_primary)
ctx("3.1", "Celligner", f"(agreement {cg('ridge'):.2f} for ridge and {cg('knn'):.2f} for $k$-NN)", "rq1/step5e/sanger_pancan/comparison.csv")
sv = lambda grp, model: float(spe[(spe.patients == grp) & (spe.model == model)].pooled_spearman.iloc[0])
ctx("3.2", "pooled Spearman", f"Pooled Spearman correlation was {sv('all','covariates'):.2f} for covariates, {sv('all','image'):.2f} for the image model and {sv('all','combined'):.2f} for the combined model", "e3/step4/spearman.csv")
ctx("3.2", "no PAM50", f"lowered the covariate model (Spearman {sv('all','covariates_nopam50'):.2f}) but left the combined model unchanged ({float(spe[(spe.patients == 'all') & (spe.model == 'combined_nopam50')].pooled_spearman.iloc[0]):.2f})", "e3/step4/spearman.csv")
ctx("3.2", "exposed vs unexposed", f"was {sv('exposed','image'):.2f} in the 868 patients in the checkpoint's pretraining set and {sv('unexposed','image'):.2f} in the 184 outside it, while covariates gave {sv('exposed','covariates'):.2f} and {sv('unexposed','covariates'):.2f}", "e3/step4/spearman.csv")
ctx("3.2", "MSE levels", f"from a covariate-only MSE of {pdg.covariates_mse.mean():.2f} to about {pdg.combined_mse.mean():.2f}", "e3/step4/per_drug.csv")
dv = lambda c, meas: float(sel[(sel.constructor == c) & (sel.measure == meas)].dmse.iloc[0])
ctx("3.2", "other target sets", f"$\\dmse$ was +{dv('knn','LN_IC50'):.2f} for $k$-NN {ln}, +{dv('ridge','AUC'):.2f} for ridge AUC and +{dv('knn','AUC'):.2f} for $k$-NN AUC", "e3/step4/dmse.csv")
ctx("3.2", "factor shares", f"{100 * r1.share_general:.0f}\\% of $\\dmse$ lay on the first label factor", "e3/step4b/dmse_split.csv")
ctx("3.2", "factor shares knn", f"the corresponding shares were {100 * k1.share_general:.0f}\\% and {100 * k3.share_general:.0f}\\%", "e3/step4b/dmse_split.csv")
ctx("3.3", "Spearman arms A", f"rose from {spm[(spm.arm == 'disjoint') & (spm.half == 'A')].groupby('fold').spearman.mean().mean():.3f} (disjoint) to {spm[(spm.arm == 'exposed') & (spm.half == 'A')].groupby('fold').spearman.mean().mean():.3f} (exposed)", "e4/full/spearman.csv")

ctx("Abstract", "agreement", f"(median per-drug Spearman {med(ag[ag.measure == 'LN_IC50'].spearman):.2f})", "rq1/step5a/agreement.csv")
ctx("Abstract", "RQ2", f"($\\Delta$MSE {p.dmse:.3f}, 95\\% CI {p.ci_low:.3f}--{p.ci_high:.3f})", "e3/step4/dmse.csv")
ctx("Abstract", "abstract factor share", f"about {100 * r3.share_general:.0f}\\% of this gain lay on the top three label factors", "e3/step4b/dmse_split.csv")
ctx("Abstract", "RQ3", f"(difference-in-differences {pr.did:.3f}, 95\\% CI {pr.did_ci_low:.3f}--{pr.did_ci_high:.3f}", "e4/full/did.csv")

# ---- Draft 0.9 (2026-11-25): recipe dependence promoted to the main text ----
zr = drow("zscore")
o1234 = sm.loc["original"]
ctx("3.3", "z-score components", f"($\\dmse$ +{zr.dmse_A:.3f} on half A and +{abs(zr.dmse_B):.3f} on half B", "e4/full/did.csv")
ctx("3.3", "seed-matched min-max", f"about a third of the min-max estimate with the same seed (+{o1234.did:.3f} [{o1234.ci_low:.3f}, {o1234.ci_high:.3f}])", "e4/redraw_analysis/summary.csv")
ctx("3.3", "ratio about a third", "about a third of the min-max estimate" if 0.28 <= zr.did / o1234.did <= 0.40 else f"RATIO {zr.did / o1234.did:.2f}", "e4/full/did.csv; e4/redraw_analysis/summary.csv")
sp_all = pd.read_csv(O / "e4/full/spearman.csv")
sp_all = sp_all[(sp_all.constructor == "ridge") & (sp_all.model == "image") & (sp_all.seed == 1234) & (sp_all.half == "A")]
spv = lambda rna, arm: sp_all[(sp_all.rna == rna) & (sp_all.arm == arm)].groupby("fold").spearman.mean().mean()
ctx("3.3", "Spearman disjoint A by scaling", f"(mean per-drug Spearman on half A {spv('minmax', 'disjoint'):.3f} with min-max, {spv('z', 'disjoint'):.3f} with z-scoring), whereas the exposed encoders differed ({spv('minmax', 'exposed'):.3f} and {spv('z', 'exposed'):.3f})", "e4/full/spearman.csv")
ctx("Abstract", "recipe", f"it was {o1234.did:.3f} with min-max-scaled RNA and {zr.did:.3f} with z-scored RNA", "e4/redraw_analysis/summary.csv; e4/full/did.csv")
ctx("4.2", "recipe", f"({zr.did:.3f} versus {o1234.did:.3f} with the same seed)", "e4/full/did.csv; e4/redraw_analysis/summary.csv")
ctx("4.1", "RQ3 remainder", f"also lay in the remainder (+{pr.did_rest3:.3f}), so", "e4/full/did.csv")

# ---- Formerly log-only numbers, now regenerated into files (2026-11-24) ----
ov = pd.read_csv(O / "rq1/step6_reproduction/agreement_vs_primary_summary.csv")
ov = ov[ov.variant == "none"]
ctx("3.1", "benchmark top-decile overlap", f"with {100 * ov.top10_complete.min():.0f}--{100 * ov.top10_complete.max():.0f}\\% of its top-decile patients in ours", "rq1/step6_reproduction/agreement_vs_primary_summary.csv")
mp = pd.read_csv(O / "e3/step3b/matched_primary.csv")
mpr = mp[(mp.constructor == "ridge") & (mp.analysis == "matched_null")].set_index("group")
ctx("3.2", "matched comparison image", f"scored {mpr.loc['image','unexposed']:.2f} in the {int(mpr.loc['image','n'])} unexposed patients against a mean of {mpr.loc['image','matched_exposed_mean']:.2f} (2.5--97.5\\% range of 1,000 draws {mpr.loc['image','q025']:.2f}--{mpr.loc['image','q975']:.2f})", "e3/step3b/matched_primary.csv")
ctx("3.2", "matched no draw as low", "with no draw as low" if mpr.loc["image", "frac_draws_at_or_below_unexposed"] == 0 else "DRAWS>0", "e3/step3b/matched_primary.csv")
ctx("3.2", "matched comparison covariates", f"the covariate model scored {mpr.loc['covariates','unexposed']:.2f} against {mpr.loc['covariates','matched_exposed_mean']:.2f}", "e3/step3b/matched_primary.csv")
# (Draft 0.10: the pilot retrained-vs-released sentence was replaced by the exposure-stratum comparison; see below.)

co = pd.read_csv(O / "e3/step3/composition.csv").set_index(["covariate", "level", "group"]).fraction
check("3.2", "ductal share exposed vs unexposed", (100 * co["histology", "ductal", "exposed"],
      100 * co["histology", "ductal", "unexposed"]), "{:.0f}\\% versus {:.0f}\\% ductal", "e3/step3/composition.csv")

# ---- Audit follow-up (2026-11-24): pilot-informed recipe choice and reused pilot encoders ----
pd0 = {e: pd.read_csv(O / f"e4/fold0/{e}/dmse.csv") for e in ["eval_s1234", "eval_s1234_minmax"]}
pdid = {e: x[(x.constructor == "ridge") & (x.measure == "LN_IC50") & (x.model == "image")
             & (x.comparison == "disjoint_minus_exposed")].did.iloc[0] for e, x in pd0.items()}
ctx("2.x", "pilot DiD minmax vs z", f"(DiD +{pdid['eval_s1234_minmax']:.3f} versus +{pdid['eval_s1234']:.3f})", "e4/fold0/eval_s1234[_minmax]/dmse.csv")
pr_ = pd.read_csv(O / "e4/pilot_reuse/did.csv").set_index("analysis")
ctx("3.3", "without reused pilot encoders", f"Excluding the two reused pilot encoders gave +{pr_.loc['drop_pilot','did']:.3f} [{pr_.loc['drop_pilot','did_ci_low']:.3f}, {pr_.loc['drop_pilot','did_ci_high']:.3f}], and excluding fold~0 altogether +{pr_.loc['drop_fold0','did']:.3f} [{pr_.loc['drop_fold0','did_ci_low']:.3f}, {pr_.loc['drop_fold0','did_ci_high']:.3f}]", "e4/pilot_reuse/did.csv")


# ---- Draft 0.10 (technical review, 26 Nov 2026) ----
V = O / "verify"
v2 = pd.read_csv(V / "v02_cellline_corr/audit.csv")
v2 = v2[(v2.panel == "sanger") & (v2.target == "raw")]
blk = v2[v2.method == "c_dense_complete_block"].set_index("measure")
pw = v2[v2.method == "a_pairwise_pearson (reported)"].set_index("measure")
ln, au = blk.loc["LN_IC50"], blk.loc["AUC"]
ctx("2.3", "missing share", f"({100 * pw.loc['LN_IC50'].missing_share:.1f}\\% of line--compound pairs unscreened", "verify/v02")
ctx("2.3", "complete block size", f"({int(ln.block_lines)} lines, {int(ln.block_compounds)} compounds)", "verify/v02")
ctx("3.1", "PR complete block", f"participation ratio of {ln.participation_ratio:.1f} for LN\\_IC$_{{50}}$ and {au.participation_ratio:.1f} for AUC, against {ln.patient_knn_pr_same_compounds:.1f} and {ln.patient_ridge_pr_same_compounds:.1f} (LN\\_IC$_{{50}}$) and {au.patient_knn_pr_same_compounds:.1f} and {au.patient_ridge_pr_same_compounds:.1f} (AUC)", "verify/v02")
ctx("3.1", "ratio LN", f"about {ln.participation_ratio / ln.patient_ridge_pr_same_compounds:.1f}--{ln.participation_ratio / ln.patient_knn_pr_same_compounds:.1f} times higher", "verify/v02")
q = v2[v2.measure == "LN_IC50"].set_index("method")
# Draft 0.13 readability: the non-PSD diagnostics (54 negative eigenvalues, 6% of trace, Spearman and nearest-matrix PR)
# moved from the main text to Table S17; this check is retired, and S17 is generated directly from verify/v02.
_retired_nonpsd = (f"{int(pw.loc['LN_IC50'].n_neg_eig)} negative eigenvalues carrying {100 * pw.loc['LN_IC50'].neg_mass_over_trace:.0f}\\% of the trace); pairwise Spearman correlation ({q.loc['b_pairwise_spearman'].participation_ratio:.1f}) and the nearest valid correlation matrix ({q.loc['d_nearest_correlation'].participation_ratio:.1f})", "verify/v02")
ctx("3.1", "pairwise 295", f"compounds ({pw.loc['LN_IC50'].participation_ratio:.1f} and {pw.loc['AUC'].participation_ratio:.1f}) uses a matrix", "verify/v02")
import json as _j
m1 = _j.loads((V / "v01_exact_ridge/meta.json").read_text())
pen = max(c["max_covariate_penalty"] for c in m1["conditioning"])
ctx("2.4", "max covariate penalty", f"at most {pen:.2f} here", "verify/v01_exact_ridge/meta.json")
v1 = pd.read_csv(V / "v01_exact_ridge/comparison.csv")
dd = v1[(v1.quantity == "dmse") & v1.comparison.str.startswith("reported") & (v1.drugs == "eligible")]
ctx("2.4", "exact vs reported |dMSE diff| < 1e-4", "to within $10^{-4}$ for every target set" if dd.dmse.abs().max() < 1e-4 else f"MAXDIFF {dd.dmse.abs().max():.2e}", "verify/v01")
for rep, name in [("disjoint", "disjoint"), ("meanpool_uni", "meanpool")]:
    d = pd.read_csv(O / f"e3/step5_alt/{rep}/dmse.csv")
    d = d[(d.constructor == "ridge") & (d.measure == "LN_IC50") & (d.drugs == "eligible") & (d.comparison == "covariates_minus_combined")].set_index("patients")
    a = d.loc["all"]
    ctx("3.2", f"{name} dMSE", f"+{a.dmse:.3f} [{a.ci_low:.3f}, {a.ci_high:.3f}]", f"e3/step5_alt/{rep}/dmse.csv")
    ctx("3.2", f"{name} in/not in", f"+{d.loc['in_released_ckpt'].dmse:.3f} versus +{d.loc['not_in_released_ckpt'].dmse:.3f}", f"e3/step5_alt/{rep}/dmse.csv")
    s = pd.read_csv(O / f"e3/step5_alt/{rep}/dmse_split.csv")
    s = s[(s.constructor == "ridge") & (s.measure == "LN_IC50") & (s.K == 3) & (s.patients == "all") & (s.comparison == "covariates_minus_combined")].iloc[0]
    ctx("3.2", f"{name} remainder", f"+{s.dmse_specific:.3f} [{s.specific_ci_low:.3f}, {s.specific_ci_high:.3f}]", f"e3/step5_alt/{rep}/dmse_split.csv")
    ctx("3.2", f"{name} top-3 share", f"{100 * s.share_general:.0f}\\%", f"e3/step5_alt/{rep}/dmse_split.csv")
ds = pd.read_csv(O / "e3/step5_alt/disjoint/dmse_by_seed.csv")
ds = ds[(ds.constructor == "ridge") & (ds.measure == "LN_IC50") & (ds.drugs == "eligible") & (ds.comparison == "covariates_minus_combined")].sort_values("seed")
ctx("3.2", "disjoint per seed", "(per seed " + ", ".join(f"{x:.3f}" for x in ds.dmse.iloc[:2]) + f" and {ds.dmse.iloc[2]:.3f})", "e3/step5_alt/disjoint/dmse_by_seed.csv")
x1 = pd.read_csv(V / "x1_common_pool/did.csv")
r = x1[(x1.contrast == "main") & (x1.constructor == "ridge") & (x1.model == "image")].iloc[0]
ctx("3.3", "common-set DiD", f"+{r.did:.3f} [{r.did_ci_low:.3f}, {r.did_ci_high:.3f}] ($\\dmse$ +{r.dmse_A:.3f} on half A and +{r.dmse_B:.3f} on half B", "verify/x1_common_pool/did.csv")
ntr = _j.loads((V / "x1_common_pool/analysis_meta.json").read_text())["n_train"]
ctx("2.5", "common-set n", f"({min(x['n_train'] for x in ntr)}--{max(x['n_train'] for x in ntr)} per fold)", "verify/x1_common_pool/analysis_meta.json")
x2 = pd.read_csv(V / "x2_folds1to4/did.csv")
r = x2[(x2.contrast == "zscore") & (x2.constructor == "ridge") & (x2.model == "image")].iloc[0]
ctx("3.3", "z-score folds 1-4", f"folds 1--4 only, +{r.did:.3f} [{r.did_ci_low:.3f}, {r.did_ci_high:.3f}]", "verify/x2_folds1to4/did.csv")
x3 = pd.read_csv(V / "v04_e4_descriptives/x3_fold0_strata.csv").set_index("representation")
ctx("4.4", "X3 strata", f"On the {int(x3.loc['released checkpoint', 'n: not in released set'])} fold-0 test patients outside the checkpoint's pretraining set they performed similarly to it (mean per-drug Spearman {x3.loc['disjoint_s1234_minmax', 'spearman: not in released set']:.3f} for the disjoint encoder against {x3.loc['released checkpoint', 'spearman: not in released set']:.3f}", "verify/v04/x3_fold0_strata.csv")
ctx("4.4", "X3 in set", f"on the {int(x3.loc['released checkpoint', 'n: in released set'])} inside it the checkpoint scored {x3.loc['released checkpoint', 'spearman: in released set']:.3f}", "verify/v04/x3_fold0_strata.csv")
ctx("2.5", "pilot disjoint minmax vs z", f"(fold-0 mean per-drug Spearman {x3.loc['disjoint_s1234_minmax', 'spearman: all fold-0 test']:.3f} versus {x3.loc['disjoint_s1234', 'spearman: all fold-0 test']:.3f})", "verify/v04/x3_fold0_strata.csv")
x4 = pd.read_csv(V / "v04_e4_descriptives/x4_shuffle_mismatch.csv").mean(numeric_only=True)
ctx("3.3", "X4 mismatch", f"{100 * x4.er_mismatch_share:.0f}\\% of half-A slides were paired with RNA of a patient in another ER group ({100 * x4.pos_vs_neg_mismatch_share:.0f}\\% ER-positive with ER-negative or the reverse), and {100 * x4.pam50_mismatch_share:.0f}\\% of pairs", "verify/v04/x4_shuffle_mismatch.csv")
m3 = pd.read_csv(O / "rq1/step3/metrics_sanger_cv.csv"); m3 = m3[m3.measure == "LN_IC50"]
ctx("3.1", "R2 vs drug mean", f"(median $R^2$ relative to it {med(m3.ridge_r2_vs_mean):.2f} for ridge and {med(m3.knn_r2_vs_mean):.2f} for $k$-NN on LN\\_IC$_{{50}}$)", "rq1/step3/metrics_sanger_cv.csv")
hy2 = pd.read_csv(O / "rq1/step5a/hypotheses.csv")
h2 = hy2[(hy2.target == "raw") & (hy2.measure == "LN_IC50") & (hy2.drug_feature == "response SD")].iloc[0]
ctx("3.1", "response SD hypothesis", f"($-{abs(h2.spearman):.2f}$, $-{abs(h2.ci_low):.2f}$ to $-{abs(h2.ci_high):.2f}$, LN\\_IC$_{{50}}$)", "rq1/step5a/hypotheses.csv")
cv_ = pd.read_csv(PROJ / "manifests/patient_covariates.csv").set_index("patient_id")
emb_ = pd.read_csv(O / "e3/step1/tangle_tcga_embeddings.csv").patient_id
ctx("2.1", "PAM50 unknown among 1,052", f"including the {(cv_.loc[emb_].pam50 == 'Unknown').sum()} of 1,052 patients without a PAM50 call", "manifests/patient_covariates.csv")

# ---- Draft 0.11 (27 Nov 2026): site-held-out RQ2 and UNI2-h replication ----
neg_ = lambda x: f"$-{abs(x):.3f}$" if x < 0 else f"+{x:.3f}"
V5 = V / "v05_site_heldout"
s5, l5, p5 = pd.read_csv(V5 / "dmse.csv"), pd.read_csv(V5 / "dmse_site_level.csv"), pd.read_csv(V5 / "dmse_split.csv")
m5 = _j.loads((V5 / "meta.json").read_text())
sel5 = lambda rep, c="ridge", meas="LN_IC50", comp="covariates_minus_combined", pat="all": s5[(s5.representation == rep) & (s5.constructor == c) & (s5.measure == meas) & (s5.drugs == "eligible") & (s5.patients == pat) & (s5.comparison == comp)].iloc[0]
erf = {"released": pd.read_csv(O / "e3/step4/dmse.csv"), "meanpool_uni": pd.read_csv(O / "e3/step5_alt/meanpool_uni/dmse.csv")}
sel_er = lambda rep, comp="covariates_minus_combined": erf[rep][(erf[rep].constructor == "ridge") & (erf[rep].measure == "LN_IC50") & (erf[rep].drugs == "eligible") & (erf[rep].patients == "all") & (erf[rep].comparison == comp)].iloc[0]
rl, mp_ = sel5("released"), sel5("meanpool_uni")
ctx("3.2", "site released", f"$\\dmse$ was +{rl.dmse:.3f} [{rl.ci_low:.3f}, {rl.ci_high:.3f}] (ER-stratified folds +{sel_er('released').dmse:.3f})", "verify/v05_site_heldout/dmse.csv; e3/step4/dmse.csv")
red = 1 - mp_.dmse / sel_er("meanpool_uni").dmse
ctx("3.2", "site meanpool", f"+{mp_.dmse:.3f} [{mp_.ci_low:.3f}, {mp_.ci_high:.3f}], {100 * red:.0f}\\% lower than with ER-stratified folds (+{sel_er('meanpool_uni').dmse:.3f})", "verify/v05; e3/step5_alt/meanpool_uni")
ctx("3.2/4", "about a third", "reduced the mean-pooled gain by about a third" if 0.28 <= red <= 0.40 else f"RATIO {red:.2f}", "verify/v05")
ctx("3.2", "site meanpool better", f"for {int(mp_.n_drugs_b_better)} of 178 eligible compounds. The gain stayed", "verify/v05")
rng_ = lambda rep: [sel5(rep, c, m).dmse for c, m in [("ridge", "LN_IC50"), ("knn", "LN_IC50"), ("ridge", "AUC"), ("knn", "AUC")]]
r_r = [x for x in rng_("released")]; r_m = rng_("meanpool_uni")
ctx("3.2", "site all target sets", f"(released checkpoint +{min(r_r):.3f} to +{max(r_r):.3f}; mean pooling +{min(r_m):.3f} to +{max(r_m):.3f})", "verify/v05")
q5 = l5[(l5.drugs == "eligible")]
ctx("3.2", "every site fold positive", "in every site fold" if (q5[q5.level == "site_fold"].dmse > 0).all() else "SITE FOLD <= 0", "verify/v05/dmse_site_level.csv")
cb = q5[(q5.level == "site_cluster_bootstrap") & (q5.constructor == "ridge") & (q5.measure == "LN_IC50")].set_index("representation")
ctx("3.2", "site cluster", f"bootstrap over the {m5['site_folds']['n_sites_slide_patients']} sites (+{cb.loc['released'].dmse:.3f} [{cb.loc['released'].ci_low:.3f}, {cb.loc['released'].ci_high:.3f}] and +{cb.loc['meanpool_uni'].dmse:.3f} [{cb.loc['meanpool_uni'].ci_low:.3f}, {cb.loc['meanpool_uni'].ci_high:.3f}])", "verify/v05/dmse_site_level.csv")
st = q5[(q5.level == "site") & (q5.constructor == "ridge") & (q5.measure == "LN_IC50")]
sr, sm = st[st.representation == "released"], st[st.representation == "meanpool_uni"]
mn = sm.loc[sm.dmse.idxmin()]
ok_ = (sr.dmse > 0).all() and (sm.dmse <= 0).sum() == 1
ctx("3.2", "per site", f"among the {len(sr)} sites with at least 20 patients it was positive at every site with the released checkpoint (+{sr.dmse.min():.3f} to +{sr.dmse.max():.3f}), but negative at one site with mean pooling ({mn.unit}, {int(mn.n_patients)} patients, {neg_(mn.dmse)})" if ok_ else "PER-SITE PATTERN CHANGED", "verify/v05/dmse_site_level.csv")
smo = q5[(q5.level == "site") & (q5.representation == "meanpool_uni")]
negs = smo[smo.dmse <= 0].groupby(["constructor", "measure"]).unit.apply(list)
ok2 = len(negs) == 4 and all(len(v) == 1 for v in negs)
ctx("3.2", "one negative site per target set", f"one of the {len(sr)} sites was negative for every target set ({' or '.join(sorted({v[0] for v in negs}))};" if ok2 else "NEG SITES CHANGED", "verify/v05/dmse_site_level.csv")
mi, ei = sel5("meanpool_uni", comp="covariates_minus_image"), sel_er("meanpool_uni", "covariates_minus_image")
ctx("3.2", "site meanpool image", f"(covariates $-$ image +{mi.dmse:.3f} [{mi.ci_low:.3f}, {mi.ci_high:.3f}], against +{ei.dmse:.3f} with ER-stratified folds)", "verify/v05; e3/step5_alt/meanpool_uni")
sh = p5[(p5.constructor == "ridge") & (p5.measure == "LN_IC50") & (p5.K == 3)].set_index("representation").share_general
ctx("3.2", "site top-3 shares", f"{100 * sh['meanpool_uni']:.0f}\\% of the remaining combined gain lay on the top three label factors ({100 * sh['released']:.0f}\\% for the released checkpoint)", "verify/v05/dmse_split.csv")
er_ = m5["site_folds"]["er_positive_share_per_fold"]
ctx("3.2", "site fold ER share", f"(ER-positive share {100 * min(er_):.0f}--{100 * max(er_):.0f}\\%)", "verify/v05/meta.json")
spf = m5["site_folds"]["sites_per_fold"]
ctx("2.4", "site folds", f"the 1,052 patients with a slide come from {m5['site_folds']['n_sites_slide_patients']} sites, {min(spf)}--{max(spf)} per fold", "verify/v05/meta.json")
ctx("2.4", "site code over 1,097", f"site code of the 1,097 label patients" if len(pd.read_csv(V5 / "site_folds.csv")) == 1097 else "N CHANGED", "verify/v05/site_folds.csv")

U2 = O / "e4_uni2h"
ia = _j.loads((U2 / "integrity/summary.json").read_text()); ir = _j.loads((U2 / "integrity/checkpoint_reload_summary.json").read_text())
ctx("3.5", "45 runs pass", "All 45 UNI2-h encoders completed without failure or rerun, passed every integrity check fixed before the sweep, and passed the checkpoint-reload check" if (ia["all_checks_pass"] == 45 and ia["driver_log_events"] == {"start": 45, "done": 45} and ir["all_pass"] and ir["pass"] == 45) else "INTEGRITY CHANGED", "e4_uni2h/integrity/")
du = pd.read_csv(U2 / "full/did.csv"); pk = lambda con, c="ridge", mod="image": du[(du.contrast == con) & (du.constructor == c) & (du.model == mod)].iloc[0]
u = pk("main")
ctx("3.5", "UNI2-h primary", f"+{u.did:.3f} [{u.did_ci_low:.3f}, {u.did_ci_high:.3f}] ($\\dmse$ +{u.dmse_A:.3f} on half A and +{u.dmse_B:.3f} on half B; Table~S20), against +{pr.did:.3f} [{pr.did_ci_low:.3f}, {pr.did_ci_high:.3f}] with UNI", "e4_uni2h/full/did.csv; e4/full/did.csv")
ctx("Abstract", "UNI2-h", f"(UNI2-h: {u.did:.3f})", "e4_uni2h/full/did.csv")
ctx("4.2", "UNI2-h vs UNI", f"({u.did:.3f} against {pr.did:.3f})", "e4_uni2h/full/did.csv; e4/full/did.csv")
bf_ = pd.read_csv(U2 / "full/did_by_fold.csv"); bf_ = bf_[(bf_.contrast == "main") & (bf_.constructor == "ridge") & (bf_.model == "image")].did
bs_ = pd.read_csv(U2 / "full/did_by_seed.csv"); bs_ = bs_[(bs_.contrast == "main") & (bs_.constructor == "ridge") & (bs_.model == "image")].sort_values("seed").did
ctx("3.5", "UNI2-h folds and seeds", f"positive in every fold ({bf_.min():.3f}--{bf_.max():.3f}) and for every seed ({', '.join(f'{x:.3f}' for x in bs_)})" if bf_.min() > 0 else "FOLD <= 0", "e4_uni2h/full/did_by_fold.csv, did_by_seed.csv")
uc, uk = pk("main", mod="combined"), pk("main", c="knn")
ctx("3.5", "UNI2-h secondary", f"(combined model +{uc.did:.3f} [{uc.did_ci_low:.3f}, {uc.did_ci_high:.3f}]; $k$-NN targets +{uk.did:.3f} [{uk.did_ci_low:.3f}, {uk.did_ci_high:.3f}])", "e4_uni2h/full/did.csv")
su = pd.read_csv(U2 / "full/spearman.csv"); su = su[(su.constructor == "ridge") & (su.model == "image")]
sv = lambda arm, h: su[(su.arm == arm) & (su.half == h)].groupby("fold").spearman.mean().mean()
ctx("3.5", "UNI2-h Spearman", f"rose from {sv('disjoint', 'A'):.3f} (disjoint) to {sv('exposed', 'A'):.3f} (exposed), while on half B it was {sv('disjoint', 'B'):.3f} and {sv('exposed', 'B'):.3f}", "e4_uni2h/full/spearman.csv")
ctx("3.5", "UNI2-h factors", f"(+{u.did_general3:.3f}), with a remainder of +{u.did_rest3:.3f} [{u.did_rest3_ci_low:.3f}, {u.did_rest3_ci_high:.3f}]", "e4_uni2h/full/did.csv")
a_, b_ = pk("control_shuffled_vs_exposed"), pk("control_disjoint_vs_shuffled")
ctx("3.5", "UNI2-h shuffled", f"shuffled $-$ exposed +{a_.did:.3f} [{a_.did_ci_low:.3f}, {a_.did_ci_high:.3f}] and disjoint $-$ shuffled $-{abs(b_.did):.3f}$ [$-{abs(b_.did_ci_low):.3f}$, $-{abs(b_.did_ci_high):.3f}$]", "e4_uni2h/full/did.csv")
i2, i1 = pd.read_csv(U2 / "cache/index.csv"), pd.read_csv(O / "e4/cache/index.csv")
assert (i2.slide == i1.slide).all()
rt = i2.n_tiles / i1.n_tiles
ctx("2.5", "tile-count ratio", f"median {rt.median():.2f} (interquartile range {rt.quantile(.25):.2f}--{rt.quantile(.75):.2f}, range {rt.min():.2f}--{rt.max():.2f})", "e4_uni2h/cache/index.csv; e4/cache/index.csv")
ctx("2.5", "45 encoders", "All 45 encoders (three seeds, five folds; disjoint, exposed and shuffled arms; min-max RNA)" if ia["scheduled"] == 45 else "N CHANGED", "e4_uni2h/integrity/summary.json")

# ---- Draft 0.12 wording revision: drug eligibility recomputed from the cell-line tables ----
import itertools as _it
dr_ = pd.read_csv(O / "rq1/step1/sanger/drugs.csv", index_col=0)
el_ = pd.read_csv(PROJ / "manifests/drug_eligibility.csv")
n_rule = int(((el_.n_lines_ic50_in_range >= 10) & (el_.auc_sd >= 0.05)).sum())
ctx("2.1", "eligibility count", f"This gave {n_rule} of {len(dr_)} compounds." if n_rule == int(el_.eligible.sum()) else "RULE MISMATCH", "manifests/drug_eligibility.csv; rq1/step1/sanger/drugs.csv")
sh_ = 1 - dr_.share_extrap_high - dr_.share_extrap_low
alt = [int(((sh_ >= s) & (dr_.auc_sd >= a)).sum()) for s, a in _it.product([.05, .10, .15, .20], [.03, .04, .05, .06, .07, .08])]
ctx("2.1", "eligibility alternatives", f"alternatives that gave {min(alt)} to {max(alt)} eligible compounds", "rq1/step1/sanger/drugs.csv (grid: in-range share 5-20% x AUC SD 0.03-0.08)")
ctx("2.1", "GDSC2 compounds", f"the file contains {len(dr_)} compounds, all of which were retained", "rq1/step1/sanger/drugs.csv")

fo_ = pd.read_csv(PROJ / "manifests/patient_folds.csv"); em_ = pd.read_csv(O / "e3/step1/tangle_tcga_embeddings.csv", usecols=["patient_id"])
fo_ = fo_[fo_.patient_id.isin(em_.patient_id)]
ntr_ = [int((fo_.fold != k).sum()) for k in range(5)]
pool_ = {json.loads((O / f"e4/fold{k}/pools_meta.json").read_text())["pool_size"] for k in range(5)}
ctx("2.5", "pool size below smallest training set", f"All pretraining pools had a fixed size of {pool_.pop()} patients" if len(pool_) == 1 else "POOL SIZES DIFFER", "e4/fold<k>/pools_meta.json")
ctx("2.5", "smallest outer training set", f"below the smallest outer training set ({min(ntr_)} patients)" if 735 < min(ntr_) else "POOL TOO LARGE", "manifests/patient_folds.csv")

# ---- Tables 1 and 2 (review S6d): whole rows rebuilt from the outputs ----
for rep_, lab in [("released", r"Released TANGLE checkpoint & 868 of 1,052"), ("disjoint", r"Patient-disjoint TANGLE-style encoders & none"),
                  ("meanpool_uni", r"Mean-pooled UNI tile features & none (no slide-level pretraining)")]:
    d = pd.read_csv(O / f"e3/step5_alt/{rep_}/dmse.csv")
    d = d[(d.constructor == "ridge") & (d.measure == "LN_IC50") & (d.drugs == "eligible") & (d.comparison == "covariates_minus_combined")].set_index("patients")
    s = pd.read_csv(O / f"e3/step5_alt/{rep_}/dmse_split.csv")
    s = s[(s.constructor == "ridge") & (s.measure == "LN_IC50") & (s.K == 3) & (s.patients == "all") & (s.comparison == "covariates_minus_combined")].iloc[0]
    sp = pd.read_csv(O / f"e3/step5_alt/{rep_}/spearman.csv")
    sp = sp[(sp.constructor == "ridge") & (sp.measure == "LN_IC50") & (sp.drugs == "eligible") & (sp.patients == "all")].set_index("model").pooled_spearman
    a = d.loc["all"]
    ctx("Table 1", f"row {rep_}", f"{lab} & +{a.dmse:.3f} [{a.ci_low:.3f}, {a.ci_high:.3f}] & {100 * s.share_general:.0f}\\% / +{s.dmse_specific:.3f} & "
        f"{sp['image']:.2f} / {sp['combined']:.2f} & +{d.loc['in_released_ckpt'].dmse:.3f} / +{d.loc['not_in_released_ckpt'].dmse:.3f} \\\\", f"e3/step5_alt/{rep_}/")
sgn = lambda x: f"$-{abs(x):.3f}$" if round(x, 3) < 0 else f"+{x:.3f}"
sm_t = pd.read_csv(O / "e4/redraw_analysis/summary.csv").set_index("allocation")
sf_t = pd.read_csv(O / "e4/redraw_analysis/summary_by_fold.csv")
pr_t = pd.read_csv(O / "e4/full/did.csv"); pr_t = pr_t[(pr_t.contrast == "main") & (pr_t.rna == "minmax") & (pr_t.constructor == "ridge") & (pr_t.model == "image")].iloc[0]
for alloc, lab in [("original", "Original"), ("redraw_1", "Re-draw 1"), ("redraw_2", "Re-draw 2")]:
    r = sm_t.loc[alloc]
    fo = sf_t[sf_t.allocation == alloc].sort_values("fold").did
    ctx("Table 2", f"row {alloc}", f"{lab} & +{r.did:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}] & {sgn(r.dmse_A)} & {sgn(r.dmse_B)} & "
        + " / ".join(f"{x:.3f}" for x in fo) + f" & {int(r.half_A_shared_with_original)} \\\\", "e4/redraw_analysis/summary.csv, summary_by_fold.csv")
ctx("Table 2", "footer primary", f"Primary estimate (3 seeds, original allocation): +{pr_t.did:.3f} [{pr_t.did_ci_low:.3f}, {pr_t.did_ci_high:.3f}]; $\\dmse$ A +{pr_t.dmse_A:.3f}, B +{pr_t.dmse_B:.3f}", "e4/full/did.csv")

# Numbers in the manuscript with no output file (logged only); listed for transparency.
LOG_ONLY = []  # all formerly log-only numbers are now regenerated into output files

A = pd.DataFrame(rows)
A.to_csv(OUT_CSV, index=False)
print(f"{A.in_manuscript.sum()} / {len(A)} checks pass (recomputed value found exactly once, in its context, in main.tex)")
amb = A[A.n_occurrences > 1]
print(f"ambiguous searched strings (more than one occurrence): {len(amb)}; not found: {(A.n_occurrences == 0).sum()}")
for _, r in A[~A.in_manuscript].iterrows():
    print(f"  NOT FOUND [{r.section}] {r.claim}: recomputed '{r.recomputed}', searched '{r.searched_for}'")
print("Logged-only numbers (no output file):")
for s_, c_, w_ in LOG_ONLY:
    print(f"  [{s_}] {c_}: {w_}")
