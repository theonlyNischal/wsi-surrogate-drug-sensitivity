#!/usr/bin/env python
"""
Interactive explorer for the RQ1 pipeline outputs. One tab per completed step.

Run:  .venv/bin/streamlit run code/explorer.py

Reads only files under outputs/rq1/; regenerate them with the step scripts.
"""

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

PROJ = Path(__file__).resolve().parents[1]
STEP1 = PROJ / "outputs/rq1/step1"
STEP2 = PROJ / "outputs/rq1/step2"
STEP3 = PROJ / "outputs/rq1/step3"
STEP4 = PROJ / "outputs/rq1/step4"
STEP5A = PROJ / "outputs/rq1/step5a"
STEP5C = PROJ / "outputs/rq1/step5c"
STEP5B = PROJ / "outputs/rq1/step5b"
CONSTRUCTORS_UI = ["knn", "ridge"]
MEASURES_UI = ["LN_IC50", "AUC"]

# validated categorical slots 1-3 (dataviz reference palette, all-pairs safe)
MEASURED, EXTRAP_HIGH, EXTRAP_LOW = "#2a78d6", "#eb6834", "#1baf7a"
STATUS_ORDER = ["measured", "above tested range", "below tested range"]
STATUS_COLOR = alt.Scale(domain=STATUS_ORDER, range=[MEASURED, EXTRAP_HIGH, EXTRAP_LOW])

st.set_page_config(page_title="WSI-Drug RQ1 explorer", layout="wide")


@st.cache_data
def load_step1(panel):
    p = STEP1 / panel
    drugs = pd.read_csv(p / "drugs.csv", index_col="DRUG_ID")
    lines = pd.read_csv(p / "lines.csv", index_col="SANGER_MODEL_ID")
    resp = pd.read_csv(p / "response_long.csv")
    resp["status"] = np.select([resp.extrap_high, resp.extrap_low],
                               STATUS_ORDER[1:], default=STATUS_ORDER[0])
    resp["breast"] = np.where(resp.CANCER_TYPE == "Breast Carcinoma", "breast", "other")
    return drugs, lines, resp


def drug_label(drugs, i):
    return f"{drugs.at[i, 'DRUG_NAME']}  (ID {i})"


def tab_step1(panel):
    if not (STEP1 / panel / "drugs.csv").exists():
        st.warning("Step 1 outputs not found. Run `python code/rq1_01_celllines.py`.")
        return
    drugs, lines, resp = load_step1(panel)

    st.subheader("All drugs")
    c = st.columns(4)
    c[0].metric("Cell lines", f"{len(lines)}")
    c[1].metric("Breast lines", f"{int(lines.is_breast.sum())}")
    c[2].metric("Drugs", f"{len(drugs)}")
    c[3].metric("Drugs > 50% extrapolated", f"{int((drugs.share_extrap_high > .5).sum())}")

    ov = drugs.reset_index().assign(label=lambda t: t.DRUG_NAME + " (" + t.DRUG_ID.astype(str) + ")")
    st.caption("Each dot is a drug. Drugs at the bottom right barely vary within the tested "
               "doses: most values are extrapolated and AUC hardly moves.")
    st.altair_chart(
        alt.Chart(ov).mark_circle(size=70, opacity=.75, color=MEASURED,
                                  stroke="white", strokeWidth=1)
        .encode(x=alt.X("share_extrap_high:Q", title="Share of LN_IC50 above tested range",
                        axis=alt.Axis(format="%")),
                y=alt.Y("auc_sd:Q", title="AUC standard deviation across lines"),
                tooltip=["label", "PATHWAY_NAME", "n_lines",
                         alt.Tooltip("share_extrap_high:Q", format=".0%", title="extrapolated"),
                         alt.Tooltip("auc_sd:Q", format=".3f"),
                         alt.Tooltip("ln_ic50_sd:Q", format=".2f")])
        .properties(height=320).interactive(),
        width="stretch")

    with st.expander("Drug table"):
        cols = ["DRUG_NAME", "PUTATIVE_TARGET", "PATHWAY_NAME", "n_lines", "n_breast_lines",
                "share_extrap_high", "share_extrap_low", "ln_ic50_sd", "ln_ic50_sd_measured_only",
                "auc_sd", "n_conc_ranges", "median_fit_rmse", "name_shared_with_other_id"]
        st.dataframe(drugs[cols], width="stretch")

    st.divider()
    st.subheader("One drug")
    ids = drugs.sort_values("DRUG_NAME").index.tolist()
    did = st.selectbox("Drug", ids, format_func=lambda i: drug_label(drugs, i))
    dr = drugs.loc[did]
    r = resp[resp.DRUG_ID == did]

    c = st.columns(6)
    c[0].metric("Lines screened", f"{int(dr.n_lines)}")
    c[1].metric("Breast lines", f"{int(dr.n_breast_lines)}")
    c[2].metric("Above range", f"{dr.share_extrap_high:.0%}")
    c[3].metric("LN_IC50 SD", f"{dr.ln_ic50_sd:.2f}")
    c[4].metric("AUC SD", f"{dr.auc_sd:.3f}")
    c[5].metric("Conc. ranges", f"{int(dr.n_conc_ranges)}")
    st.caption(f"Target: {dr.PUTATIVE_TARGET} · Pathway: {dr.PATHWAY_NAME}"
               + (" · Another DRUG_ID shares this name." if dr.name_shared_with_other_id else ""))

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**LN_IC50 vs AUC per cell line**  \nDashed lines: ln(highest tested "
                    "concentration). Points right of a line are extrapolated.")
        pts = (alt.Chart(r).mark_point(size=70, filled=True, opacity=.8,
                                       stroke="white", strokeWidth=1)
               .encode(x=alt.X("LN_IC50:Q", title="LN_IC50 (ln µM)"),
                       y=alt.Y("AUC:Q", title="AUC (tested range)"),
                       color=alt.Color("status:N", scale=STATUS_COLOR, title=None,
                                       legend=alt.Legend(orient="top")),
                       shape=alt.Shape("breast:N", title=None,
                                       scale=alt.Scale(domain=["other", "breast"],
                                                       range=["circle", "diamond"]),
                                       legend=alt.Legend(orient="top")),
                       tooltip=["CELL_LINE_NAME", "CANCER_TYPE",
                                alt.Tooltip("LN_IC50:Q", format=".2f"),
                                alt.Tooltip("AUC:Q", format=".3f"),
                                alt.Tooltip("MAX_CONC:Q", title="max conc (µM)"), "status"]))
        conc = pd.DataFrame({"x": np.log(r.MAX_CONC.unique())})
        rule = alt.Chart(conc).mark_rule(strokeDash=[4, 4], color="#52514e").encode(x="x:Q")
        st.altair_chart((rule + pts).properties(height=380).interactive(),
                        width="stretch")
    with right:
        st.markdown("**Screened lines by cancer type** (top 15)")
        tis = (r.groupby("CANCER_TYPE")
                .agg(lines=("SANGER_MODEL_ID", "size"),
                     extrapolated=("extrap_high", "mean"),
                     median_ln_ic50=("LN_IC50", "median"))
                .sort_values("lines", ascending=False).reset_index())
        st.altair_chart(
            alt.Chart(tis.head(15)).mark_bar(color=MEASURED, cornerRadiusEnd=4, size=14)
            .encode(y=alt.Y("CANCER_TYPE:N", sort="-x", title=None),
                    x=alt.X("lines:Q", title="Lines screened"),
                    tooltip=["CANCER_TYPE", "lines",
                             alt.Tooltip("extrapolated:Q", format=".0%"),
                             alt.Tooltip("median_ln_ic50:Q", format=".2f")])
            .properties(height=380),
            width="stretch")

    with st.expander("Cell-line table for this drug"):
        st.dataframe(r[["CELL_LINE_NAME", "CANCER_TYPE", "LN_IC50", "AUC", "MIN_CONC",
                        "MAX_CONC", "RMSE", "status"]].sort_values("LN_IC50"),
                     width="stretch", hide_index=True)


@st.cache_data
def load_step2(tag):
    p = STEP2 / tag
    pca = pd.read_csv(p / "pca.csv", index_col="id")
    var = pd.read_csv(p / "pca_variance.csv")
    genes = pd.read_csv(p / "genes.csv")
    return pca, var, genes


def tab_step2(panel):
    tag = f"{panel}_g5000"
    if not (STEP2 / tag / "pca.csv").exists():
        st.warning("Step 2 outputs not found. Run `python code/rq1_02_preprocess.py`.")
        return
    pca, var, genes = load_step2(tag)
    pcs = var.pc.tolist()

    st.subheader("Cell lines and tumours in the same gene space")
    st.caption("Joint PCA of z-scored cell lines and z-scored patients (transductive scaling), "
               f"on the {int(genes.selected.sum()):,} genes with the highest cell-line variance. "
               "Both sources are centred at 0 by construction, so the question is not where "
               "each cloud sits but along which axes each one varies.")

    c = st.columns([1, 1, 2])
    x = c[0].selectbox("x axis", pcs, index=0)
    y = c[1].selectbox("y axis", pcs, index=1)
    shown = c[2].radio("Show", ["All", "Breast lines + patients"], horizontal=True)
    d = pca.reset_index()
    d["shape"] = np.where(d.group == "Breast Carcinoma", "breast line",
                          np.where(d.source == "cell line", "other line", "patient"))
    if shown != "All":
        d = d[d["shape"] != "other line"]
    ev = dict(zip(var.pc, var.explained_variance_ratio))

    left, right = st.columns([3, 2])
    with left:
        st.altair_chart(
            alt.Chart(d).mark_point(size=40, filled=True, opacity=.6, stroke="white", strokeWidth=.5)
            .encode(x=alt.X(f"{x}:Q", title=f"{x} ({ev[x]:.1%})"),
                    y=alt.Y(f"{y}:Q", title=f"{y} ({ev[y]:.1%})"),
                    color=alt.Color("source:N", title=None, legend=alt.Legend(orient="top"),
                                    scale=alt.Scale(domain=["TCGA patient", "cell line"],
                                                    range=[MEASURED, EXTRAP_HIGH])),
                    shape=alt.Shape("shape:N", title=None, legend=alt.Legend(orient="top"),
                                    scale=alt.Scale(domain=["patient", "other line", "breast line"],
                                                    range=["circle", "circle", "diamond"])),
                    tooltip=["label", "source", "group", "er_status", "pam50",
                             alt.Tooltip(f"{x}:Q", format=".1f"), alt.Tooltip(f"{y}:Q", format=".1f")])
            .properties(height=440).interactive(),
            width="stretch")
    with right:
        st.markdown("**Spread of each source along each PC**  \nA bar much taller for one "
                    "source means that axis is variation the other source barely has.")
        sd = (pca.groupby("source")[pcs].std().reset_index()
                 .melt(id_vars="source", var_name="pc", value_name="sd"))
        st.altair_chart(
            alt.Chart(sd).mark_bar(cornerRadiusEnd=4, size=10)
            .encode(y=alt.Y("pc:N", sort=pcs, title=None),
                    yOffset=alt.YOffset("source:N", sort=["TCGA patient", "cell line"]),
                    x=alt.X("sd:Q", title="SD of scores"),
                    color=alt.Color("source:N", title=None, legend=alt.Legend(orient="top"),
                                    scale=alt.Scale(domain=["TCGA patient", "cell line"],
                                                    range=[MEASURED, EXTRAP_HIGH])),
                    tooltip=["pc", "source", alt.Tooltip("sd:Q", format=".1f")])
            .properties(height=440),
            width="stretch")

    st.markdown("**Patients: mean PC score by PAM50 subtype**")
    pt = pca[pca.source == "TCGA patient"]
    st.dataframe(pt.groupby("pam50")[pcs[:5]].mean().round(1)
                   .join(pt.pam50.value_counts().rename("n")), width="stretch")
    with st.expander("Gene ranking (cell-line variance)"):
        st.dataframe(genes, width="stretch", hide_index=True)


@st.cache_data
def load_step3(design):
    met = pd.read_csv(STEP3 / f"metrics_{design}.csv")
    pred = pd.read_csv(STEP3 / f"predictions_{design}.csv")
    return met, pred


def tab_step3(panel):
    designs = {"sanger": ["sanger_cv"], "merged": ["merged_cv", "merged_breast"]}[panel]
    if not (STEP3 / f"metrics_{designs[0]}.csv").exists():
        st.warning("Step 3 outputs not found. Run `python code/rq1_03_validate_celllines.py`.")
        return
    c = st.columns(2)
    design = c[0].radio("Validation design", designs, horizontal=True,
                        captions=None if len(designs) == 1 else
                        ["5-fold CV over lines", "train non-breast, predict breast"])
    measure = c[1].radio("Response", MEASURES_UI, horizontal=True)
    met, pred = load_step3(design)
    drugs, _, _ = load_step1(panel)
    m = met[met.measure == measure].join(drugs[["DRUG_NAME", "PATHWAY_NAME"]], on="DRUG_ID")
    m["label"] = m.DRUG_NAME + " (" + m.DRUG_ID.astype(str) + ")"

    st.subheader("Held-out cell lines: does each recipe beat the drug mean?")
    k = st.columns(4)
    k[0].metric("k-NN median Spearman", f"{m.knn_spearman.median():.2f}")
    k[1].metric("Ridge median Spearman", f"{m.ridge_spearman.median():.2f}")
    k[2].metric("Drugs where k-NN beats mean", f"{int((m.knn_r2_vs_mean > 0).sum())} / {len(m)}")
    k[3].metric("Drugs where ridge beats mean", f"{int((m.ridge_r2_vs_mean > 0).sum())} / {len(m)}")
    st.caption("Spearman: how well a recipe ranks held-out lines within one drug. "
               "R² vs mean > 0: smaller error than always predicting the drug's training mean.")

    left, right = st.columns(2)
    with left:
        st.markdown("**Per drug: k-NN vs ridge Spearman** (diagonal = equal)")
        lim = [min(m.knn_spearman.min(), m.ridge_spearman.min(), 0) - .05,
               max(m.knn_spearman.max(), m.ridge_spearman.max()) + .05]
        diag = alt.Chart(pd.DataFrame({"v": lim})).mark_line(strokeDash=[4, 4], color="#52514e") \
            .encode(x="v:Q", y="v:Q")
        pts = (alt.Chart(m).mark_circle(size=60, opacity=.75, color=MEASURED, stroke="white", strokeWidth=1)
               .encode(x=alt.X("knn_spearman:Q", title="k-NN Spearman", scale=alt.Scale(domain=lim)),
                       y=alt.Y("ridge_spearman:Q", title="Ridge Spearman", scale=alt.Scale(domain=lim)),
                       tooltip=["label", "PATHWAY_NAME", "n_heldout",
                                alt.Tooltip("knn_spearman:Q", format=".2f"),
                                alt.Tooltip("ridge_spearman:Q", format=".2f"),
                                alt.Tooltip("true_sd:Q", format=".2f", title="response SD")]))
        st.altair_chart((diag + pts).properties(height=380).interactive(), width="stretch")
    with right:
        st.markdown("**Distribution of R² vs drug mean** (right of 0 = beats the baseline)")
        long = m.melt(id_vars="label", value_vars=["knn_r2_vs_mean", "ridge_r2_vs_mean"],
                      var_name="method", value_name="r2")
        long["method"] = long.method.map({"knn_r2_vs_mean": "k-NN", "ridge_r2_vs_mean": "ridge"})
        long["r2"] = long.r2.clip(lower=-1)
        st.altair_chart(
            alt.Chart(long).mark_bar(opacity=.85, cornerRadiusEnd=2)
            .encode(x=alt.X("r2:Q", bin=alt.Bin(step=.05), title="R² vs mean (clipped at -1)"),
                    y=alt.Y("count():Q", title="Drugs", stack=None),
                    color=alt.Color("method:N", title=None, legend=alt.Legend(orient="top"),
                                    scale=alt.Scale(domain=["k-NN", "ridge"], range=[MEASURED, EXTRAP_HIGH])),
                    yOffset=alt.YOffset("method:N"),
                    tooltip=["method", alt.Tooltip("count():Q", title="drugs")])
            .properties(height=380),
            width="stretch")

    st.divider()
    ids = m.sort_values("DRUG_NAME").DRUG_ID.tolist()
    did = st.selectbox("Drug", ids, key="s3drug",
                       format_func=lambda i: m.set_index("DRUG_ID").at[i, "label"])
    g = pred[(pred.DRUG_ID == did) & (pred.measure == measure)]
    row = m.set_index("DRUG_ID").loc[did]
    k = st.columns(4)
    k[0].metric("Held-out lines", f"{int(row.n_heldout)}")
    k[1].metric("k-NN Spearman / R²", f"{row.knn_spearman:.2f} / {row.knn_r2_vs_mean:.2f}")
    k[2].metric("Ridge Spearman / R²", f"{row.ridge_spearman:.2f} / {row.ridge_r2_vs_mean:.2f}")
    k[3].metric("k-NN coverage", f"{row.knn_coverage:.0%}")
    gl = g.melt(id_vars=["SANGER_MODEL_ID", "true"], value_vars=["pred_knn", "pred_ridge"],
                var_name="method", value_name="pred").dropna()
    gl["method"] = gl.method.map({"pred_knn": "k-NN", "pred_ridge": "ridge"})
    _, lines, _ = load_step1(panel)
    gl = gl.join(lines[["CELL_LINE_NAME", "CANCER_TYPE"]], on="SANGER_MODEL_ID")
    lo, hi = float(min(gl.true.min(), gl.pred.min())), float(max(gl.true.max(), gl.pred.max()))
    diag = alt.Chart(pd.DataFrame({"v": [lo, hi]})).mark_line(strokeDash=[4, 4], color="#52514e") \
        .encode(x="v:Q", y="v:Q")
    pts = (alt.Chart(gl).mark_circle(size=50, opacity=.7, stroke="white", strokeWidth=1)
           .encode(x=alt.X("true:Q", title=f"Measured {measure}"),
                   y=alt.Y("pred:Q", title=f"Predicted {measure}"),
                   color=alt.Color("method:N", title=None, legend=alt.Legend(orient="top"),
                                   scale=alt.Scale(domain=["k-NN", "ridge"], range=[MEASURED, EXTRAP_HIGH])),
                   tooltip=["CELL_LINE_NAME", "CANCER_TYPE", "method",
                            alt.Tooltip("true:Q", format=".2f"), alt.Tooltip("pred:Q", format=".2f")]))
    st.caption("Predictions bunched in a flat band mean the recipe barely moves away from the drug mean.")
    st.altair_chart((diag + pts).properties(height=380).interactive(), width="stretch")
    with st.expander("Per-drug metrics table"):
        st.dataframe(m.drop(columns=["label"]), width="stretch", hide_index=True)


@st.cache_data
def load_step4_targets(tag, version, measure):
    t = {c: pd.read_csv(STEP4 / tag / "targets" / f"{c}_{measure.lower()}_{version}.csv",
                        index_col="patient_id") for c in ["knn", "ridge"]}
    return t


@st.cache_data
def load_step4_support(tag, version):
    ps = pd.read_csv(STEP4 / tag / "support" / f"patient_support_{version}.csv", index_col="patient_id")
    nb = pd.read_csv(STEP4 / tag / "support" / f"patient_neighbours_{version}.csv")
    return ps, nb


def tab_step4(panel):
    tag = f"{panel}_g5000"
    if not (STEP4 / tag / "step4_meta.json").exists():
        st.warning(f"Step 4 outputs for {panel} not found. Run `python code/rq1_04_targets.py --panel {panel}`.")
        return
    c = st.columns(2)
    version = c[0].selectbox("Patient scaling version", ["transductive"] + [f"fold{k}" for k in range(5)],
                             help="transductive: descriptive audit only. foldk: targets for outer fold k.")
    measure = c[1].radio("Response", MEASURES_UI, horizontal=True, key="s4measure")
    T = load_step4_targets(tag, version, measure)
    ps, nb = load_step4_support(tag, version)
    drugs, _, _ = load_step1(panel)
    man = pd.read_csv(PROJ / "manifests/patient_manifest.csv", index_col="patient_id")

    st.subheader("Patient support: how close is each tumour to any cell line?")
    k = st.columns(4)
    k[0].metric("Median best-match Spearman", f"{ps.best_match_sim.median():.2f}")
    k[1].metric("Best match is a breast line", f"{int((ps.best_match_tissue == 'Breast Carcinoma').sum())} / {len(ps)}")
    k[2].metric("Beyond 99th pct of line distances", f"{int(ps.distance_above_line_p99.sum())}")
    k[3].metric("Ridge out-of-range share", f"{ps[f'ridge_out_of_range_share_{measure.lower()}'].mean():.2%}")
    left, right = st.columns(2)
    with left:
        st.markdown("**Best-match similarity per patient**")
        st.altair_chart(
            alt.Chart(ps.reset_index()).mark_bar(color=MEASURED, cornerRadiusEnd=2)
            .encode(x=alt.X("best_match_sim:Q", bin=alt.Bin(step=.02), title="Highest Spearman to any cell line"),
                    y=alt.Y("count():Q", title="Patients"),
                    tooltip=[alt.Tooltip("count():Q", title="patients")])
            .properties(height=300), width="stretch")
    with right:
        st.markdown("**Cancer type of each patient's best-matching line** (top 10)")
        bt = ps.best_match_tissue.value_counts().head(10).rename_axis("tissue").reset_index(name="patients")
        st.altair_chart(
            alt.Chart(bt).mark_bar(color=MEASURED, cornerRadiusEnd=4, size=14)
            .encode(y=alt.Y("tissue:N", sort="-x", title=None), x=alt.X("patients:Q", title="Patients"),
                    tooltip=["tissue", "patients"])
            .properties(height=300), width="stretch")

    st.divider()
    st.subheader("One drug: k-NN vs ridge target for every patient")
    ids = drugs.sort_values("DRUG_NAME").index.tolist()
    did = st.selectbox("Drug", ids, key="s4drug", format_func=lambda i: drug_label(drugs, i))
    colour_by = st.radio("Colour patients by", ["ER status", "HER2 (IHC)", "PAM50"], horizontal=True)
    col = {"ER status": "er_status", "HER2 (IHC)": "her2_ihc_status", "PAM50": "pam50_rnaseq"}[colour_by]
    d = pd.DataFrame({"knn": T["knn"][str(did)], "ridge": T["ridge"][str(did)]})
    d = d.join(man[[col]]).join(ps[["best_match_sim"]]).reset_index()
    d[col] = d[col].fillna("missing")
    rho = d[["knn", "ridge"]].corr(method="spearman").iloc[0, 1]
    st.caption(f"Spearman between the two constructors across patients: **{rho:.2f}**. "
               "Lower values = more sensitive. Ridge targets span a narrower range than k-NN.")
    # categorical colours: first 3 slots validated for scatter; extra groups fold to grey
    groups = d[col].value_counts().index.tolist()
    main = [g for g in groups if g != "missing"][:3]
    d["group"] = np.where(d[col].isin(main), d[col], "other / missing")
    dom = main + ["other / missing"]
    st.altair_chart(
        alt.Chart(d).mark_circle(size=35, opacity=.7, stroke="white", strokeWidth=.5)
        .encode(x=alt.X("knn:Q", title=f"k-NN target ({measure})", scale=alt.Scale(zero=False)),
                y=alt.Y("ridge:Q", title=f"Ridge target ({measure})", scale=alt.Scale(zero=False)),
                color=alt.Color("group:N", title=None, legend=alt.Legend(orient="top"),
                                scale=alt.Scale(domain=dom, range=[MEASURED, EXTRAP_HIGH, EXTRAP_LOW, "#a3a29c"][:len(dom) - 1] + ["#a3a29c"])),
                tooltip=["patient_id", col, alt.Tooltip("knn:Q", format=".2f"),
                         alt.Tooltip("ridge:Q", format=".2f"), alt.Tooltip("best_match_sim:Q", format=".2f")])
        .properties(height=420).interactive(), width="stretch")

    st.divider()
    st.subheader("One patient: the 10 most similar cell lines")
    pid = st.selectbox("Patient", ps.index.tolist(), key="s4patient")
    p = ps.loc[pid]
    st.caption(f"ER {man.at[pid, 'er_status']} · PAM50 {man.at[pid, 'pam50_rnaseq']} · "
               f"best match {p.best_match_line} ({p.best_match_tissue}, {p.best_match_sim:.2f}) · "
               f"distance to lines {p.distance_to_lines:.1f}")
    st.dataframe(nb[nb.patient_id == pid].drop(columns="patient_id"), width="stretch", hide_index=True)


@st.cache_data
def load_step5a():
    f = {n: pd.read_csv(STEP5A / f"{n}.csv") for n in ["agreement", "hypotheses", "dimension", "panels"]}
    f["patient_support"] = pd.read_csv(STEP5A / "patient_support.csv", index_col=0)
    f["meta"] = json.loads((STEP5A / "step5a_meta.json").read_text())
    return f


def tab_step5a(panel):
    if not (STEP5A / "step5a_meta.json").exists():
        st.warning("Step 5a outputs not found. Run `python code/rq1_05a_audit.py`.")
        return
    f = load_step5a()
    drugs, _, _ = load_step1("sanger")
    c = st.columns(2)
    measure = c[0].radio("Response", MEASURES_UI, horizontal=True, key="s5measure")
    target = c[1].radio("Targets", ["raw", "residual"], horizontal=True, key="s5target",
                        captions=["as built", "general sensitivity removed"])

    st.subheader("1 · Do k-NN and ridge rank patients the same way?")
    a = f["agreement"].query("panel == @panel and measure == @measure and target == @target "
                             "and version == 'transductive'").join(drugs.DRUG_NAME, on="DRUG_ID")
    k = st.columns(3)
    k[0].metric("Median per-drug Spearman", f"{a.spearman.median():.2f}")
    k[1].metric("Median top-10% overlap", f"{a.top10_overlap.median():.0%}")
    k[2].metric("Max fold-vs-transductive shift", f"{f['meta']['agreement_max_abs_diff_fold_vs_transductive']:.3f}")
    left, right = st.columns(2)
    with left:
        st.altair_chart(
            alt.Chart(a).mark_bar(color=MEASURED, cornerRadiusEnd=2)
            .encode(x=alt.X("spearman:Q", bin=alt.Bin(step=.05), title="Spearman, k-NN vs ridge, across patients"),
                    y=alt.Y("count():Q", title="Drugs"), tooltip=[alt.Tooltip("count():Q", title="drugs")])
            .properties(height=280), width="stretch")
    with right:
        st.altair_chart(
            alt.Chart(a).mark_circle(size=40, opacity=.7, color=MEASURED, stroke="white", strokeWidth=.5)
            .encode(x=alt.X("spearman:Q", title="Spearman"), y=alt.Y("top10_overlap:Q", title="Top-10% overlap",
                                                                     axis=alt.Axis(format="%")),
                    tooltip=["DRUG_NAME", "DRUG_ID", alt.Tooltip("spearman:Q", format=".2f"),
                             alt.Tooltip("top10_overlap:Q", format=".0%")])
            .properties(height=280).interactive(), width="stretch")

    st.subheader("2 · Working hypothesis: which drugs do the constructors agree on?")
    st.caption("Spearman across drugs between per-drug agreement and a drug property, with a "
               "bootstrap 95% interval over drugs (drugs are not independent, so read as descriptive).")
    h = f["hypotheses"].query("measure == @measure and target == @target")
    base = alt.Chart(h).encode(y=alt.Y("drug_feature:N", title=None, sort=None))
    st.altair_chart(
        (alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#a3a29c").encode(x="x:Q")
         + base.mark_rule(color=MEASURED, strokeWidth=2).encode(x=alt.X("ci_low:Q", title="Spearman with agreement"), x2="ci_high:Q")
         + base.mark_circle(size=90, color=MEASURED, opacity=1).encode(
             x="spearman:Q", tooltip=["drug_feature", alt.Tooltip("spearman:Q", format=".2f"),
                                      alt.Tooltip("ci_low:Q", format=".2f"), alt.Tooltip("ci_high:Q", format=".2f"), "n_drugs"]))
        .properties(height=34 * len(h)), width="stretch")

    st.subheader("3 · How many independent drugs are there really?")
    st.caption("Participation ratio of the drug-by-drug correlation spectrum: 295 would mean fully "
               "independent drugs, 1 would mean one shared factor.")
    d = f["dimension"].query("panel == @panel and measure == @measure")
    st.altair_chart(
        alt.Chart(d).mark_bar(cornerRadiusEnd=4, size=12)
        .encode(y=alt.Y("source:N", title=None), yOffset=alt.YOffset("target:N", sort=["raw", "residual"]),
                x=alt.X("participation_ratio:Q", title="Effective number of independent drugs"),
                color=alt.Color("target:N", title=None, legend=alt.Legend(orient="top"),
                                scale=alt.Scale(domain=["raw", "residual"], range=[MEASURED, EXTRAP_HIGH])),
                tooltip=["source", "target", alt.Tooltip("participation_ratio:Q", format=".1f"),
                         alt.Tooltip("pc1_share:Q", format=".0%", title="first component")])
        .properties(height=220), width="stretch")

    st.subheader("4 · Support: how much of each tumour lies outside the cell-line space?")
    ps = f["patient_support"].reset_index()
    sup = f["meta"]["support"]
    p95 = sup["cellline_offspace_fraction_out_of_fold"][2]
    k = st.columns(3)
    k[0].metric("Patients: median off-space share", f"{sup['patient_offspace_fraction'][1]:.0%}")
    k[1].metric("Held-out cell lines: median", f"{sup['cellline_offspace_fraction_out_of_fold'][1]:.0%}")
    k[2].metric("Patients beyond line 95th pct", f"{sup['patients_above_cellline_p95']} / {len(ps)}")
    dis = f"disagreement_{measure.lower()}"
    st.altair_chart(
        (alt.Chart(ps).mark_circle(size=30, opacity=.6, color=MEASURED, stroke="white", strokeWidth=.5)
         .encode(x=alt.X("offspace_fraction:Q", title="Share of profile outside the cell lines' 50 PCs",
                         scale=alt.Scale(zero=False)),
                 y=alt.Y(f"{dis}:Q", title="Mean rank disagreement, k-NN vs ridge"),
                 tooltip=["patient_id", "best_match_line", alt.Tooltip("best_match_sim:Q", format=".2f"),
                          alt.Tooltip("offspace_fraction:Q", format=".2f"), alt.Tooltip(f"{dis}:Q", format=".3f")])
         + alt.Chart(pd.DataFrame({"x": [p95]})).mark_rule(strokeDash=[4, 4], color="#52514e").encode(x="x:Q"))
        .properties(height=320).interactive(), width="stretch")
    st.caption("Dashed line: 95th percentile for held-out cell lines (sanger panel). Support "
               "is computed on the sanger panel.")

    st.subheader("5 · Sanger vs merged panel: same patient ranking?")
    p = f["panels"].query("measure == @measure and target == @target")
    st.altair_chart(
        alt.Chart(p).mark_bar(opacity=.85, cornerRadiusEnd=2)
        .encode(x=alt.X("spearman_sanger_vs_merged:Q", bin=alt.Bin(step=.05), title="Spearman, sanger vs merged targets"),
                y=alt.Y("count():Q", title="Drugs", stack=None),
                color=alt.Color("constructor:N", title=None, legend=alt.Legend(orient="top"),
                                scale=alt.Scale(domain=["knn", "ridge"], range=[MEASURED, EXTRAP_HIGH])),
                yOffset=alt.YOffset("constructor:N"),
                tooltip=["constructor", alt.Tooltip("count():Q", title="drugs")])
        .properties(height=260), width="stretch")


@st.cache_data
def load_step5c():
    return (pd.read_csv(STEP5C / "r2.csv"), pd.read_csv(STEP5C / "effects.csv"),
            json.loads((STEP5C / "step5c_meta.json").read_text()))


def tab_step5c(panel):
    if not (STEP5C / "step5c_meta.json").exists():
        st.warning("Step 5c outputs not found. Run `python code/rq1_05c_covariates.py`.")
        return
    r2, eff, meta = load_step5c()
    drugs, _, _ = load_step1("sanger")
    c = st.columns(3)
    measure = c[0].radio("Response", MEASURES_UI, horizontal=True, key="s5cmeasure")
    target = c[1].radio("Targets", ["raw", "residual"], horizontal=True, key="s5ctarget")
    design = c[2].radio("Folds", ["patient_cv", "site_cv"], horizontal=True, key="s5cdesign",
                        captions=["primary, inductive", "whole sites held out (transductive targets)"])
    q = "panel == @panel and measure == @measure and target == @target and design == @design"
    r = r2.query(q)

    st.subheader("How much of each target do clinical covariates predict?")
    st.caption("Out-of-fold R² of a regularised model on ER, PR, HER2, PAM50, stage, age and TMB. "
               "PAM50 is computed from the same RNA as the targets, so 'no PAM50' is the cleaner "
               "clinical-only number.")
    full = r[r.model.isin(["full", "no_pam50"])].join(drugs.DRUG_NAME, on="DRUG_ID")
    k = st.columns(4)
    for i, cons in enumerate(CONSTRUCTORS_UI):
        g = full[full.constructor == cons].pivot(index="DRUG_ID", columns="model", values="r2")
        k[2 * i].metric(f"{cons}: median R², all covariates", f"{g['full'].median():.3f}")
        k[2 * i + 1].metric(f"{cons}: median R², no PAM50", f"{g['no_pam50'].median():.3f}")
    full["series"] = full.constructor + " · " + full.model.str.replace("_", " ")
    order = ["knn · full", "knn · no pam50", "ridge · full", "ridge · no pam50"]
    st.altair_chart(
        alt.Chart(full).mark_bar(opacity=.85, cornerRadiusEnd=2)
        .encode(x=alt.X("r2:Q", bin=alt.Bin(step=.025), title="Out-of-fold R²"),
                y=alt.Y("count():Q", title="Drugs", stack=None),
                color=alt.Color("series:N", title=None, sort=order, legend=alt.Legend(orient="top"),
                                scale=alt.Scale(domain=order, range=[MEASURED, "#86b6ef", EXTRAP_HIGH, "#f2a581"])),
                yOffset=alt.YOffset("series:N", sort=order),
                tooltip=["series", alt.Tooltip("count():Q", title="drugs")])
        .properties(height=300), width="stretch")

    if design == "patient_cv":
        st.markdown("**Leave one covariate out: median drop in R²** (larger = that covariate "
                    "carries information the others do not)")
        piv = r.pivot_table(index=["constructor", "DRUG_ID"], columns="model", values="r2")
        drop = pd.concat([(piv["full"] - piv[f"loco_{g}"]).groupby(level=0).median().rename(g)
                          for g in ["er", "pr", "her2", "pam50", "stage", "age", "tmb"]], axis=1)
        dl = drop.reset_index().melt(id_vars="constructor", var_name="covariate", value_name="drop")
        st.altair_chart(
            alt.Chart(dl).mark_bar(cornerRadiusEnd=4, size=10)
            .encode(y=alt.Y("covariate:N", title=None, sort="-x"), yOffset="constructor:N",
                    x=alt.X("drop:Q", title="Median R² drop"),
                    color=alt.Color("constructor:N", title=None, legend=alt.Legend(orient="top"),
                                    scale=alt.Scale(domain=CONSTRUCTORS_UI, range=[MEASURED, EXTRAP_HIGH])),
                    tooltip=["constructor", "covariate", alt.Tooltip("drop:Q", format=".4f")])
            .properties(height=260), width="stretch")

    st.markdown("**Per-drug effect sizes** (transductive targets, descriptive)")
    cv = st.radio("Covariate", ["ER", "HER2", "PAM50", "stage"], horizontal=True, key="s5ccov")
    e = eff.query("panel == @panel and measure == @measure and target == @target and covariate == @cv") \
           .join(drugs.DRUG_NAME, on="DRUG_ID")
    st.caption(f"{e.effect.iloc[0]} · groups: {e.n_groups.iloc[0]}")
    st.altair_chart(
        alt.Chart(e).mark_bar(opacity=.85, cornerRadiusEnd=2)
        .encode(x=alt.X("value:Q", bin=alt.Bin(maxbins=40), title=e.effect.iloc[0]),
                y=alt.Y("count():Q", title="Drugs", stack=None),
                color=alt.Color("constructor:N", title=None, legend=alt.Legend(orient="top"),
                                scale=alt.Scale(domain=CONSTRUCTORS_UI, range=[MEASURED, EXTRAP_HIGH])),
                yOffset="constructor:N", tooltip=["constructor", alt.Tooltip("count():Q", title="drugs")])
        .properties(height=260), width="stretch")
    with st.expander("Per-drug table"):
        t = r[r.model.isin(["full", "no_pam50"])].pivot_table(index=["DRUG_ID"], columns=["constructor", "model"], values="r2")
        t.columns = [" ".join(x) for x in t.columns]
        st.dataframe(t.join(drugs[["DRUG_NAME", "share_extrap_high", "auc_sd"]]).round(3), width="stretch")


@st.cache_data
def load_step5b():
    st_ = pd.read_csv(STEP5B / "stability.csv")
    st_["family"] = st_.variant.str.replace(r"_r\d+$", "", regex=True)
    return st_, json.loads((STEP5B / "step5b_meta.json").read_text())


def tab_step5b(panel):
    if not (STEP5B / "step5b_meta.json").exists():
        st.warning("Step 5b outputs not found. Run `python code/rq1_05b_stability.py`.")
        return
    stab, meta = load_step5b()
    drugs, _, _ = load_step1("sanger")
    st.caption("Sanger panel, transductive targets. Each variant is compared with the primary build "
               "(k = 10, top 5,000 genes, all 397 lines, no ESTIMATE filter), drug by drug.")
    c = st.columns(3)
    measure = c[0].radio("Response", MEASURES_UI, horizontal=True, key="s5bmeasure")
    target = c[1].radio("Targets", ["raw", "residual"], horizontal=True, key="s5btarget")
    subset = c[2].radio("Drugs", ["all", "eligible (provisional)"], horizontal=True, key="s5bsubset")
    s = stab.query("measure == @measure and target == @target")
    if subset != "all":
        s = s[s.eligible]
    per = (s.groupby(["family", "constructor", "DRUG_ID"])[["spearman_vs_primary", "top10_overlap_vs_primary"]]
             .median().reset_index())
    order = ["sub80", "k20", "k5", "g2000", "gall", "estimate"]
    labels = {"sub80": "80% of lines (median of 20)", "k20": "k = 20", "k5": "k = 5", "g2000": "2,000 genes",
              "gall": "all genes", "estimate": "ESTIMATE filter"}
    per["variant"] = per.family.map(labels)

    st.subheader("How much do the targets change under each setting?")
    k = st.columns(3)
    k[0].metric("Drugs", f"{per.DRUG_ID.nunique()}")
    k[1].metric("Genes removed by ESTIMATE filter", f"{meta['estimate']['genes_removed']:,}")
    k[2].metric("Eligible drugs (provisional)", f"{meta['eligibility']['eligible']} / {meta['eligibility']['of']}")
    med = per.groupby(["variant", "constructor"]).spearman_vs_primary.median().reset_index()
    st.altair_chart(
        alt.Chart(med).mark_bar(cornerRadiusEnd=4, size=11)
        .encode(y=alt.Y("variant:N", sort=[labels[o] for o in order], title=None),
                yOffset=alt.YOffset("constructor:N"),
                x=alt.X("spearman_vs_primary:Q", title="Median per-drug Spearman vs primary",
                        scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("constructor:N", title=None, legend=alt.Legend(orient="top"),
                                scale=alt.Scale(domain=CONSTRUCTORS_UI, range=[MEASURED, EXTRAP_HIGH])),
                tooltip=["variant", "constructor", alt.Tooltip("spearman_vs_primary:Q", format=".3f")])
        .properties(height=300), width="stretch")

    st.markdown("**Distribution across drugs** for one setting")
    v = st.selectbox("Setting", [labels[o] for o in order], index=5, key="s5bvariant")
    pv = per[per.variant == v].join(drugs.DRUG_NAME, on="DRUG_ID")
    st.altair_chart(
        alt.Chart(pv).mark_bar(opacity=.85, cornerRadiusEnd=2)
        .encode(x=alt.X("spearman_vs_primary:Q", bin=alt.Bin(step=.05), title="Per-drug Spearman vs primary"),
                y=alt.Y("count():Q", title="Drugs", stack=None),
                color=alt.Color("constructor:N", title=None, legend=alt.Legend(orient="top"),
                                scale=alt.Scale(domain=CONSTRUCTORS_UI, range=[MEASURED, EXTRAP_HIGH])),
                yOffset="constructor:N", tooltip=["constructor", alt.Tooltip("count():Q", title="drugs")])
        .properties(height=260), width="stretch")
    with st.expander("Per-drug table for this setting"):
        st.dataframe(pv.pivot_table(index=["DRUG_ID", "DRUG_NAME"], columns="constructor",
                                    values=["spearman_vs_primary", "top10_overlap_vs_primary"]).round(3),
                     width="stretch")


def main():
    st.title("RQ1 explorer")
    panel = st.sidebar.radio("Cell-line panel", ["sanger", "merged"],
                             captions=["Primary: Sanger RNA only", "Sensitivity: Sanger + Broad"])
    t1, t2, t3, t4, t5, t6, t7 = st.tabs(["Step 1 · Cell-line drugs", "Step 2 · Expression map",
                                  "Step 3 · Cell-line validation", "Step 4 · Patient targets",
                                  "Step 5a · Target audit", "Step 5c · Covariates",
                                  "Step 5b · Stability"])
    with t1:
        tab_step1(panel)
    with t2:
        tab_step2(panel)
    with t3:
        tab_step3(panel)
    with t4:
        tab_step4(panel)
    with t5:
        tab_step5a(panel)
    with t6:
        tab_step5c(panel)
    with t7:
        tab_step5b(panel)


main()
