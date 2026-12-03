#!/usr/bin/env python
"""Figure-to-source verification for the v2 review figures. Independent of make_figures_v2.py: every value is re-read
from the source files here and compared with figure_values_v2.json; source hashes are checked against the locked
manifest; plotted values are checked against the canonical manuscript's Tables 1 and 2; design facts written in the
TikZ figures are recomputed from pools.csv and the outputs.

  .venv/bin/python -I reports/manuscript/figures_v2_review/verify_figures_v2.py
Writes verification.json; exit 0 only if every check passes.
"""
import hashlib, json, re, sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
PROJ = H.parents[2]
O = PROJ / "outputs"; AN = O / "ft_server_results/analysis"
FV = json.loads((H / "figure_values_v2.json").read_text())
V, SRC = FV["values"], FV["sources_sha256"]
MAIN = re.sub(r"\s+", " ", (H.parent / "main.tex").read_text())
R = []


def chk(fig, what, ok, detail=""):
    R.append({"figure": fig, "check": what, "pass": bool(ok), "detail": str(detail)[:250]})


sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
# ---- 1. source files unchanged since the figures were drawn, and FT sources equal the locked manifest
man = {("outputs/ft_server_results/analysis/" + l[66:].strip().lstrip("./")): l[:64]
       for l in (PROJ / "recovery_20261201/final/ANALYSIS_SHA256SUMS_20261202.txt").read_text().splitlines() if l.strip()}
for rel, h in SRC.items():
    chk("all", f"source unchanged: {rel}", sha(PROJ / rel) == h)
    if rel in man:
        chk("all", f"source = locked analysis manifest: {rel}", man[rel] == h)
chk("all", "every FT analysis source is in the locked manifest", all(r in man for r in SRC if "ft_server_results/analysis" in r))


def pick(d, **kw):
    for k, v in kw.items():
        d = d[d[k] == v]
    assert len(d) == 1, kw
    return d.iloc[0]


# ---- 2. Fig. 3 (RQ1): recomputed independently
ag = pd.read_csv(O / "rq1/step5a/agreement.csv"); ag = ag[(ag.panel == "sanger") & (ag.version == "transductive") & (ag.target == "raw")]
for m in ("LN_IC50", "AUC"):
    chk("Fig3a", f"median agreement {m}", round(float(ag[ag.measure == m].spearman.median()), 3) == V[f"fig3a_median_agreement_{m}"])
    chk("Fig3a", f"{m}: 295 drugs", ag[ag.measure == m].shape[0] == 295, ag[ag.measure == m].shape[0])
blk = pd.read_csv(O / "verify/v02_cellline_corr/audit.csv"); blk = blk[(blk.panel == "sanger") & (blk.target == "raw") & (blk.method == "c_dense_complete_block")]
for m in ("LN_IC50", "AUC"):
    b = blk[blk.measure == m].iloc[0]
    chk("Fig3b", f"participation ratios {m}", [round(float(x), 2) for x in (b.participation_ratio, b.patient_knn_pr_same_compounds, b.patient_ridge_pr_same_compounds)] == V[f"fig3b_participation_{m}"])
chk("Fig3a/b", "main text: agreement 0.60 / 0.52 and PR 2.7 / 3.0 (LN_IC50)", "median per-drug Spearman correlation between $k$-NN and ridge targets was 0.60 for LN\\_IC$_{50}$ and 0.52 for AUC" in MAIN
    and "participation ratio was 2.7 ($k$-NN) and 3.0 (ridge)" in MAIN)
# ---- 3. Fig. 4 (RQ2)
pdg = pd.read_csv(O / "e3/step4/per_drug.csv"); pdg = pdg[(pdg.constructor == "ridge") & (pdg.measure == "LN_IC50") & pdg.eligible]
chk("Fig4a", "178/178 drugs below the diagonal", f"{int((pdg.combined_mse < pdg.covariates_mse).sum())}/{len(pdg)}" == V["fig4a_drugs_better"] == "178/178")
sp = pd.read_csv(O / "e3/step4b/dmse_split.csv"); sp = sp[(sp.patients == "all") & (sp.comparison == "covariates_minus_combined") & (sp.measure == "LN_IC50")]
for c, K in (("ridge", 1), ("ridge", 3), ("knn", 1), ("knn", 3)):
    r = sp[(sp.constructor == c) & (sp.K == K)].iloc[0]
    chk("Fig4b", f"{c} K={K} parts and share", {"total": round(r.dmse_total, 3), "general": round(r.dmse_general, 3), "remainder": round(r.dmse_specific, 3),
                                                  "share_general": round(r.share_general, 3)} == V[f"fig4b_{c}_K{K}"])
SEL = dict(constructor="ridge", measure="LN_IC50", drugs="eligible", patients="all", comparison="covariates_minus_combined")
T1 = {"Released TANGLE checkpoint": ("+0.307 [0.270, 0.345]", "87\\%"), "Patient-disjoint encoders, UNI tiles": ("+0.168 [0.135, 0.203]", "88\\%"),
      "Patient-disjoint encoders, UNI2-h tiles": ("+0.163 [0.129, 0.199]", "88\\%"), "Mean-pooled UNI tiles (no slide model)": ("+0.151 [0.124, 0.178]", "87\\%")}
paths = {"Released TANGLE checkpoint": O / "e3/step5_alt/released", "Patient-disjoint encoders, UNI tiles": AN / "rq2_uni_selected",
         "Patient-disjoint encoders, UNI2-h tiles": AN / "rq2_uni2h_selected", "Mean-pooled UNI tiles (no slide model)": O / "e3/step5_alt/meanpool_uni"}
for name, p in paths.items():
    r = pick(pd.read_csv(p / "dmse.csv"), **SEL)
    s3 = pd.read_csv(p / "dmse_split.csv")
    s3 = s3[(s3.constructor == "ridge") & (s3.measure == "LN_IC50") & (s3.K == 3) & (s3.patients == "all") & (s3.comparison == "covariates_minus_combined")].iloc[0]
    v = V[f"fig4c_{name}"]
    chk("Fig4c", f"{name}: dMSE and CI", [round(float(r.dmse), 3), round(float(r.ci_low), 3), round(float(r.ci_high), 3)] == [v["dmse"]] + v["ci"])
    chk("Fig4c", f"{name}: top-3 share", round(float(s3.share_general), 3) == v["top3_share"])
    val, share = T1[name]
    chk("Fig4c", f"{name}: equals Table 1 in main.tex ({val}, {share})", f"{v['dmse']:+.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]" == val and val in MAIN
        and f"{float(s3.share_general):.0%}".replace("%", "\\%") == share)       # same formatting as the figure (unrounded share)
    if "seeds" in v:
        bs = pd.read_csv(p / "dmse_by_seed.csv"); bs = bs[(bs.constructor == "ridge") & (bs.measure == "LN_IC50") & (bs.drugs == "eligible") & (bs.comparison == "covariates_minus_combined")].sort_values("seed")
        chk("Fig4c", f"{name}: per-seed values", [round(float(x), 3) for x in bs.dmse] == v["seeds"], v["seeds"])
rel = pick(pd.read_csv(O / "e3/step5_alt/released/dmse.csv"), **{**SEL, "patients": "in_released_ckpt"})
chk("Fig4c/Fig1", "868 evaluation patients in the released checkpoint's pretraining set", int(rel.n_patients) == 868, rel.n_patients)
chk("Fig4c", "n_boot: 10,000 for the disjoint encoders (meta)", all(json.loads((AN / f"rq2_{e}_selected/meta.json").read_text())["n_boot"] == 10000 for e in ("uni", "uni2h")))
# ---- 4. Fig. 5 (RQ3)
T2 = re.findall(r"(UNI2?-?h?) & (?:\\textbf\{)?([a-z]+ \$-\$ [a-z]+)[^&]*& ([^&]+) & ([^&]+) & (?:\\textbf\{)?([^&]+?)\}? & ([0-9.]+) \\\\", MAIN)
for e, el in (("uni", "UNI"), ("uni2h", "UNI2-h")):
    D = pd.read_csv(AN / f"{e}_selected/did.csv"); BF = pd.read_csv(AN / f"{e}_selected/did_by_fold.csv"); BS = pd.read_csv(AN / f"{e}_selected/did_by_seed.csv")
    for c, cl, expect in (("main", "disjoint $-$ exposed", "> 0"), ("control_shuffled_vs_exposed", "shuffled $-$ exposed", "> 0"),
                          ("control_disjoint_vs_shuffled", "disjoint $-$ shuffled", "≈ 0")):
        r = pick(D, contrast=c, constructor="ridge", model="image", train="all"); v = V[f"fig5a_{e}|{c}"]
        chk("Fig5a", f"{el} {c}: DiD and CI", [round(float(r.did), 3), round(float(r.did_ci_low), 3), round(float(r.did_ci_high), 3)] == [v["did"]] + v["ci"])
        fo = BF[(BF.contrast == c) & (BF.constructor == "ridge") & (BF.model == "image") & (BF.train == "all")].sort_values("fold").did
        se = BS[(BS.contrast == c) & (BS.constructor == "ridge") & (BS.model == "image") & (BS.train == "all")].sort_values("seed").did
        chk("Fig5a", f"{el} {c}: folds and seeds", [round(float(x), 3) for x in fo] == v["folds"] and [round(float(x), 3) for x in se] == v["seeds"])
        met = (r.did_ci_low > 0) if expect == "> 0" else (r.did_ci_low <= 0 <= r.did_ci_high)
        chk("Fig5a", f"{el} {c}: reading '{expect}' {'met' if met else 'NOT OBSERVED'} (as plotted)", v["met"] == met and v["expected"] == expect)
        neg = lambda x: f"{x:+.3f}" if x >= 0 else f"$-{abs(x):.3f}$"
        row = [t for t in T2 if t[0] == el and t[1] == cl]
        chk("Fig5a", f"{el} {c}: equals Table 2 row in main.tex", len(row) == 1 and neg(r.did) in row[0][4], row[0][4] if row else "row not found")
    chk("Fig5a", f"{el}: disjoint − shuffled interval excludes 0 (so 'not observed' is correct)", pick(D, contrast="control_disjoint_vs_shuffled", constructor="ridge", model="image", train="all").did_ci_high < 0)
    s = pd.read_csv(AN / f"{e}_selected/spearman_summary.csv")
    for a in ("disjoint", "exposed", "exposed_shuffled"):
        for h in ("A", "B"):
            q = pick(s, constructor="ridge", model="image", train="all", arm=a, half=h)
            v = V[f"fig5b_{e}|{a}|{h}"]
            chk("Fig5b", f"{el} {a} half {h}: mean and fold range = spearman_summary.csv", [round(float(q["mean"]), 3), round(float(q.fold_min), 3), round(float(q.fold_max), 3)] == [v["mean"], v["min"], v["max"]])
# ---- 5. design facts in the TikZ figures
pools = [pd.read_csv(O / f"e4/fold{k}/pools.csv") for k in range(5)]
rng = lambda xs: f"{min(xs)}--{max(xs)}"
facts = {"common": rng([int(p.in_common.sum()) for p in pools]), "extra": rng([int(p.in_extra_tr.sum()) for p in pools]),
         "nopool": rng([int((~p.test & ~p.in_common & ~p.in_extra_tr).sum()) for p in pools]),
         "halfA": rng([int((p.test & p.in_exposed_t).sum()) for p in pools]), "halfB": rng([int((p.test & ~p.in_exposed_t).sum()) for p in pools])}
pool_sizes = {int(p.in_common.sum() + (p.test & p.in_exposed_t).sum()) for p in pools} | {int(p.in_common.sum() + p.in_extra_tr.sum()) for p in pools}
f2 = (H / "fig2_design.tex").read_text()
for k, v in facts.items():
    chk("Fig2", f"design fact {k} = {v} (pools.csv) appears in the figure", v in f2)
chk("Fig2", "pool size 735 in every fold and arm", pool_sizes == {735} and f2.count("{735}") == 1, pool_sizes)   # one row-loop entry draws 735 for all arms
chk("Fig2", "derangement: shuffled half A holds RNA of another half-A patient (ft_common rule)", "RNA of another" in f2)
chk("Fig2", "legend for empty cells", "not in this pool (empty cell)" in f2)
chk("Fig4c", "short in-figure warning (researcher's wording)", "Descriptive comparison; differences between rows\\nare not exposure-effect estimates." in (H / "make_figures_v2.py").read_text())
f1 = re.sub(r"\s+", " ", (H / "fig1_overview.tex").read_text().replace("\\\\", " ").replace("\\enspace", " "))
elig = pd.read_csv(PROJ / "manifests/drug_eligibility.csv")
chk("Fig1", "178 eligible of 295 drugs", int(elig.eligible.sum()) == 178 and len(elig) == 295 and "295 drugs" in f1 and "178 eligible" in f1, (int(elig.eligible.sum()), len(elig)))
chk("Fig1", "1,052 evaluation patients (pools.csv)", all(len(p) == 1052 for p in pools) and "1,052 evaluation patients" in f1)
chk("Fig1", "868 of 1,052 in the released checkpoint", "868 of the 1,052" in f1)
chk("Fig1", "pool of 735 per arm", "pool of 735 per arm" in f1)
for q in ("How stable are RNA-derived surrogate targets, and how concentrated is their variation?",
          "What does histology add beyond clinical and molecular covariates?",
          "How do patient substitution and slide--RNA pairing change evaluation scores?"):
    chk("Fig1", f"researcher's RQ wording: {q[:40]}...", q in f1)
chk("Fig1", "training- and evaluation-patient RNA shown separately", "Training patients' tumour RNA" in f1 and "Evaluation patients' tumour RNA" in f1)
chk("Fig1", "training RNA into all pools; evaluation RNA only exposed (own) and shuffled (another patient's)",
    "all three pools" in f1 and "exposed (own RNA) and shuffled (another patient's RNA) pools only" in f1)
chk("Fig1", "released checkpoint is UNI-based; retrained branch UNI or UNI2-h; mean pooling UNI",
    "Released TANGLE checkpoint} (UNI tiles)" in f1 and "(UNI or UNI2-h tiles)" in f1 and "Mean of UNI tile features" in f1)
chk("Fig1", "downstream fitted on the four training folds, scored on the held-out fold",
    "fit on targets of the four training folds" in f1 and "held-out fold" in f1)
# ---- 6. colour system: the three arm hues appear only for arms
sty = (H / "style.py").read_text()
chk("all", "arm hues defined once in style.py", all(h in sty for h in ("#eb6834", "#2a78d6", "#1baf7a")))
mk = (H / "make_figures_v2.py").read_text()
chk("all", "no arm hue hard-coded in data-figure code (only via S.ARM)", not any(h in mk for h in ("#eb6834", "#2a78d6", "#1baf7a")))

(H / "verification.json").write_text(json.dumps(R, indent=1) + "\n")
fails = [r for r in R if not r["pass"]]
print(f"{len(R) - len(fails)}/{len(R)} checks pass")
for f in fails:
    print("FAIL", f["figure"], f["check"], "|", f["detail"])
sys.exit(1 if fails else 0)
