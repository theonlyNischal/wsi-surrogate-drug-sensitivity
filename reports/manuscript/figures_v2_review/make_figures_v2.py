#!/usr/bin/env python
"""v2 review data figures (Figs 3-5 in the proposed numbering). Reads LOCKED outputs only; no analysis is recomputed.

  .venv/bin/python -I reports/manuscript/figures_v2_review/make_figures_v2.py
Fig. 3 (RQ1)  = current Fig. 2 content (same files and selections as figures/make_figures.py), neutral colours.
Fig. 4 (RQ2)  = current Fig. 3 panels a-b (same files) + NEW panel c: dMSE by slide representation (dot + 95% CI).
Fig. 5 (RQ3)  = current Fig. 4 content (same files and selections as review_FT_20261202/make_fig3_FT.py), contrasts in
                ink, arm colours only for arms, pre-specified readings shown.
Writes fig3_labels_v2.pdf, fig4_covariates_v2.pdf, fig5_exposure_v2.pdf (+ .png previews) and figure_values_v2.json
(every plotted value, with the source file and its SHA-256).
Artwork-compliance revision (researcher approval, 2 Dec 2026; formatting/labelling only, no value or coordinate change):
Fig. 3 writes LN_IC50 as in the manuscript; Fig. 5b gives each arm a marker shape (disjoint circle, exposed square,
shuffled triangle) on pooled points, fold points and legend, so arms are not identified by colour alone.
"""
import hashlib, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJ = Path(__file__).resolve().parents[3]
O = PROJ / "outputs"
AN = O / "ft_server_results/analysis"
OUT = Path(__file__).parent
S.setup()
V, SRC = {}, {}


def src(p):
    SRC[str(p.relative_to(PROJ))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf"); fig.savefig(OUT / f"{name}.png", dpi=220); plt.close(fig)


DARK, LIGHT = "#3b3a37", "#a9a8a4"          # neutral pair for unrelated two-level variables

# =============================== Fig. 3: transferred labels (RQ1) ===============================
ag = pd.read_csv(src(O / "rq1/step5a/agreement.csv"))
ag = ag[(ag.panel == "sanger") & (ag.version == "transductive") & (ag.target == "raw")]
blk = pd.read_csv(src(O / "verify/v02_cellline_corr/audit.csv"))
blk = blk[(blk.panel == "sanger") & (blk.target == "raw") & (blk.method == "c_dense_complete_block")]
pc = pd.read_csv(src(O / "rq1/step5g/pc1_scores.csv")).set_index("patient_id")["sanger|ridge|LN_IC50|all"]
cov = pd.read_csv(src(PROJ / "manifests/patient_covariates.csv")).set_index("patient_id")
fig, axs = plt.subplots(1, 3, figsize=(S.FULL_W, 62 * S.MM), gridspec_kw={"width_ratios": [1.1, 1, 1.35]})
ax = axs[0]
bins = np.linspace(-0.2, 1.0, 25)
for m, c, ls in [("LN_IC50", DARK, "-"), ("AUC", LIGHT, "--")]:
    x = ag[ag.measure == m].spearman
    ax.hist(x, bins=bins, color=c, histtype="step", linewidth=1.5, linestyle=ls, label=f"{m} (median {x.median():.2f})")
    V[f"fig3a_median_agreement_{m}"] = round(float(x.median()), 3)
ax.set_xlabel("k-NN vs ridge, per-drug Spearman"); ax.set_ylabel("Drugs"); ax.set_ylim(0, 95)
ax.legend(loc="upper left", handlelength=1.6); S.panel(ax, "a")
ax = axs[1]
lab = ["Cell lines\n(measured)", "Patients\nk-NN", "Patients\nridge"]
w = 0.38
for i, (m, c) in enumerate([("LN_IC50", DARK), ("AUC", LIGHT)]):
    b = blk[(blk.measure == m)].iloc[0]
    vals = [float(b.participation_ratio), float(b.patient_knn_pr_same_compounds), float(b.patient_ridge_pr_same_compounds)]
    xs = np.arange(3) + (i - 0.5) * w
    ax.bar(xs, vals, w * 0.92, color=c, label=m)
    for x_, v in zip(xs, vals):
        ax.text(x_, v + 0.4, f"{v:.1f}", ha="center", fontsize=S.FS_SMALL, color=S.INK2)
    V[f"fig3b_participation_{m}"] = [round(v, 2) for v in vals]
ax.set_xticks(range(3)); ax.set_xticklabels(lab)
ax.set_ylabel("Effective dimensionality\n(participation ratio)"); ax.legend(loc="upper right"); S.panel(ax, "b")
ax = axs[2]
order = ["Basal", "Her2", "Normal", "LumB", "LumA"]
d = pd.DataFrame({"pc1": pc, "pam50": cov.reindex(pc.index).pam50})
data = [d[d.pam50 == g].pc1.values for g in order]
bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False, medianprops={"color": S.INK, "linewidth": 1})
for b_ in bp["boxes"]:
    b_.set_facecolor("#e9e8e5"); b_.set_edgecolor(DARK)
for k in ("whiskers", "caps"):
    for l_ in bp[k]:
        l_.set_color(DARK)
ax.set_xticklabels([f"{g}\n{len(x)}" for g, x in zip(order, data)])
ax.set_xlabel("PAM50 subtype (n patients)"); ax.axhline(0, color=S.GRID, lw=0.8, zorder=0)
ax.set_ylabel("General factor score\n(ridge LN_IC50; high = less sensitive)"); S.panel(ax, "c")
V["fig3c_pc1_median_by_pam50"] = {g: round(float(np.median(x)), 2) for g, x in zip(order, data)}
fig.tight_layout(w_pad=1.5); save(fig, "fig3_labels_v2")

# =============================== Fig. 4: covariates vs slide (RQ2) + panel c ===============================
pdg = pd.read_csv(src(O / "e3/step4/per_drug.csv"))
pdg = pdg[(pdg.constructor == "ridge") & (pdg.measure == "LN_IC50") & pdg.eligible]
sp = pd.read_csv(src(O / "e3/step4b/dmse_split.csv"))
sp = sp[(sp.patients == "all") & (sp.comparison == "covariates_minus_combined") & (sp.measure == "LN_IC50")]
fig = plt.figure(figsize=(S.FULL_W, 118 * S.MM))
ax = fig.add_axes([0.075, 0.60, 0.24, 0.355])
ax.scatter(pdg.covariates_mse, pdg.combined_mse, s=7, color=DARK, alpha=0.7, edgecolor="white", linewidth=0.25)
lo, hi = 0.2, 1.1
ax.plot([lo, hi], [lo, hi], color=S.INK2, lw=0.7, ls="--"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_xlabel("MSE, covariates only"); ax.set_ylabel("MSE, covariates + slide")
n_better = int((pdg.combined_mse < pdg.covariates_mse).sum())
ax.text(0.04, 0.97, f"{n_better}/{len(pdg)} drugs\nbelow the diagonal\n(released checkpoint)", transform=ax.transAxes, va="top", ha="left", fontsize=S.FS_SMALL, color=S.INK2)
S.panel(ax, "a"); V["fig4a_drugs_better"] = f"{n_better}/{len(pdg)}"
ax = fig.add_axes([0.575, 0.60, 0.24, 0.355])
rows = [("ridge", 1), ("ridge", 3), ("knn", 1), ("knn", 3)]
labels, gen, rest = [], [], []
for c, K in rows:
    r = sp[(sp.constructor == c) & (sp.K == K)].iloc[0]
    labels.append(f"{'Ridge' if c == 'ridge' else 'k-NN'} targets, top {K} factor{'s' if K > 1 else ''}")
    gen.append(r.dmse_general); rest.append(r.dmse_specific)
    V[f"fig4b_{c}_K{K}"] = {"total": round(r.dmse_total, 3), "general": round(r.dmse_general, 3),
                            "remainder": round(r.dmse_specific, 3), "share_general": round(r.share_general, 3)}
y = np.arange(len(rows))[::-1]
ax.barh(y, gen, color=DARK, height=0.6, label="Top-K label factors")
ax.barh(y, rest, left=gen, color=LIGHT, height=0.6, label="Remainder")
for yy, g, r_ in zip(y, gen, rest):
    ax.text(g + r_ + 0.006, yy, f"{g / (g + r_):.0%}", va="center", fontsize=S.FS_SMALL, color=S.INK2)
ax.set_yticks(y); ax.set_yticklabels(labels); ax.set_xlim(0, 0.36); ax.set_xticks([0, 0.1, 0.2, 0.3])
ax.set_xlabel("ΔMSE, covariates − combined\n(released checkpoint, 178 drugs)")
ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), handlelength=1.2); S.panel(ax, "b")
# ---- panel c: dMSE by slide representation (descriptive; rows are unlike representations), full width
ax = fig.add_axes([0.30, 0.10, 0.23, 0.345]); tx = fig.add_axes([0.555, 0.10, 0.44, 0.345]); tx.axis("off")
SEL = dict(constructor="ridge", measure="LN_IC50", drugs="eligible", patients="all", comparison="covariates_minus_combined")


def pick(d, **kw):
    for k, v in kw.items():
        d = d[d[k] == v]
    assert len(d) == 1, kw
    return d.iloc[0]


reps = [("Released TANGLE checkpoint", O / "e3/step5_alt/released", None, "868 of 1,052"),
        ("Patient-disjoint encoders, UNI tiles", AN / "rq2_uni_selected", AN / "rq2_uni_selected", "none"),
        ("Patient-disjoint encoders, UNI2-h tiles", AN / "rq2_uni2h_selected", AN / "rq2_uni2h_selected", "none"),
        ("Mean-pooled UNI tiles (no slide model)", O / "e3/step5_alt/meanpool_uni", None, "none")]
ypos = [3.3, 2, 1, 0]
XV, XS, XE = 0.0, 0.38, 0.58                        # table columns (fraction of the table axes)
for (name, p, seedp, expo), yy in zip(reps, ypos):
    r = pick(pd.read_csv(src(p / "dmse.csv")), **SEL)
    spl = pd.read_csv(src(p / "dmse_split.csv"))
    spl = spl[(spl.constructor == "ridge") & (spl.measure == "LN_IC50") & (spl.K == 3) & (spl.patients == "all") & (spl.comparison == "covariates_minus_combined")].iloc[0]
    released = name.startswith("Released")
    ax.plot([r.ci_low, r.ci_high], [yy, yy], color=S.INK, lw=1.7, solid_capstyle="round", zorder=3)
    ax.scatter([r.dmse], [yy], s=32, zorder=4, color=S.INK if released else "white", edgecolor=S.INK, linewidth=1.3)
    entry = {"dmse": round(float(r.dmse), 3), "ci": [round(float(r.ci_low), 3), round(float(r.ci_high), 3)],
             "top3_share": round(float(spl.share_general), 3), "exposure": expo}
    if seedp is not None:
        bs = pd.read_csv(src(seedp / "dmse_by_seed.csv"))
        bs = bs[(bs.constructor == "ridge") & (bs.measure == "LN_IC50") & (bs.drugs == "eligible") & (bs.comparison == "covariates_minus_combined")].sort_values("seed")
        ax.scatter(bs.dmse, np.full(len(bs), yy - 0.26), s=10, facecolor="white", edgecolor=S.GREY_D, linewidth=0.8, zorder=2)
        entry["seeds"] = [round(float(x), 3) for x in bs.dmse]
    tx.text(XV, yy, f"{r.dmse:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]", va="center", fontsize=S.FS_SMALL, color=S.INK)
    tx.text(XS, yy, f"{spl.share_general:.0%}", va="center", fontsize=S.FS_SMALL, color=S.INK)
    tx.text(XE, yy, expo, va="center", fontsize=S.FS_SMALL, color=S.INK)
    V[f"fig4c_{name}"] = entry
for x_, h in ((XV, "ΔMSE [95% CI]"), (XS, "top-3\nshare"), (XE, "evaluation patients in\nslide-level pretraining")):
    tx.text(x_, 3.85, h, va="bottom", fontsize=S.FS_SMALL, color=S.INK2, linespacing=1.1)
tx.set_xlim(0, 1); tx.set_ylim(-1.4, 4.0)
for a_ in (ax, tx):
    a_.axhline(2.65, color=S.GREY_L, lw=0.6, ls=(0, (2, 2)))
ax.set_yticks(ypos); ax.set_yticklabels([n for n, *_ in reps])
ax.set_ylim(-1.4, 4.0); ax.set_xlim(0, 0.4); ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
ax.set_xlabel("ΔMSE, covariates − combined (178 drugs)")
tx.text(0.0, -1.35, "Descriptive comparison; differences between rows\nare not exposure-effect estimates.",
        fontsize=S.FS_SMALL, color=S.INK, va="bottom", style="italic")
S.panel(ax, "c")
save(fig, "fig4_covariates_v2")

# =============================== Fig. 5: controlled exposure (RQ3) ===============================
SELD = dict(constructor="ridge", model="image", train="all")
ENC = [("uni", "UNI"), ("uni2h", "UNI2-h")]
CON = [("main", "disjoint − exposed", "> 0"), ("control_shuffled_vs_exposed", "shuffled − exposed", "> 0"),
       ("control_disjoint_vs_shuffled", "disjoint − shuffled", "≈ 0")]
fig = plt.figure(figsize=(S.FULL_W, 122 * S.MM))
ax = fig.add_axes([0.305, 0.50, 0.215, 0.42]); ta = fig.add_axes([0.535, 0.50, 0.46, 0.42]); ta.axis("off")
rowsY, ylab = [], []
i = 0
for e, el in ENC:
    D = pd.read_csv(src(AN / f"{e}_selected/did.csv")); BF = pd.read_csv(src(AN / f"{e}_selected/did_by_fold.csv"))
    BS = pd.read_csv(src(AN / f"{e}_selected/did_by_seed.csv"))
    for c, cl, expect in CON:
        r = pick(D, contrast=c, **SELD)
        fo = BF[(BF.contrast == c) & (BF.constructor == "ridge") & (BF.model == "image") & (BF.train == "all")].sort_values("fold").did.to_numpy()
        se = BS[(BS.contrast == c) & (BS.constructor == "ridge") & (BS.model == "image") & (BS.train == "all")].sort_values("seed").did.to_numpy()
        yy = 6 - i - (0.6 if i >= 3 else 0)
        hollow = "shuffled" in c
        ax.scatter(fo, np.full(len(fo), yy + 0.24), s=7, color=S.GREY_D, alpha=0.6, linewidths=0, zorder=2)
        ax.scatter(se, np.full(len(se), yy - 0.24), s=11, facecolor="white", edgecolor=S.GREY_D, linewidth=0.8, zorder=2)
        ax.plot([r.did_ci_low, r.did_ci_high], [yy, yy], color=S.INK, lw=1.7, solid_capstyle="round", zorder=3)
        ax.scatter([r.did], [yy], s=30, zorder=4, color="white" if hollow else S.INK, edgecolor=S.INK, linewidth=1.3)
        met = (r.did_ci_low > 0) if expect == "> 0" else (r.did_ci_low <= 0 <= r.did_ci_high)
        ta.text(0.0, yy, f"{r.did:+.3f} [{r.did_ci_low:.3f}, {r.did_ci_high:.3f}]".replace("-", "−"), va="center", fontsize=S.FS_SMALL, color=S.INK)
        ta.text(0.43, yy, f"expected {expect}: " + ("met" if met else "NOT OBSERVED"), va="center", fontsize=S.FS_SMALL,
                color=S.INK if not met else S.INK2, fontweight="bold" if not met else None)
        tag = " (primary)" if (e, c) == ("uni", "main") else (" (replication)" if c == "main" else "")
        ylab.append((yy, f"{el}: {cl}{tag}", c == "main"))
        V[f"fig5a_{e}|{c}"] = {"did": round(float(r.did), 3), "ci": [round(float(r.did_ci_low), 3), round(float(r.did_ci_high), 3)],
                               "folds": [round(float(x), 3) for x in fo], "seeds": [round(float(x), 3) for x in se],
                               "expected": expect, "met": bool(met), "n_boot": int(r.n_boot)}
        i += 1
ta.set_xlim(0, 1); ta.set_ylim(-0.6, 6.6); ax.set_ylim(-0.6, 6.6)
ta.text(0.0, 6.55, "DiD [95% CI]", va="bottom", fontsize=S.FS_SMALL, color=S.INK2)
ta.text(0.43, 6.55, "reading fixed in advance", va="bottom", fontsize=S.FS_SMALL, color=S.INK2)
ax.axvline(0, color=S.INK2, lw=0.7)
ax.set_yticks([y for y, *_ in ylab]); ax.set_yticklabels([l for _, l, _ in ylab])
for t, (_, _, b) in zip(ax.get_yticklabels(), ylab):
    if b:
        t.set_fontweight("bold")
ax.set_xlim(-0.26, 0.40); ax.set_xticks([-0.2, 0, 0.2, 0.4])
ax.set_xlabel("Difference-in-differences of MSE\n(half A relative to half B)")
ax.scatter([], [], s=30, color=S.INK, label="pooled, 95% CI"); ax.scatter([], [], s=30, color="white", edgecolor=S.INK, label="pooled (shuffled arm involved)")
ax.scatter([], [], s=7, color=S.GREY_D, alpha=0.6, label="folds"); ax.scatter([], [], s=11, facecolor="white", edgecolor=S.GREY_D, label="seeds")
ax.legend(loc="lower left", bbox_to_anchor=(-1.35, 1.01), ncol=4, handletextpad=0.2, columnspacing=1.0)
S.panel(ax, "a", x=-1.3, y=1.09)
ax = fig.add_axes([0.10, 0.075, 0.62, 0.29])
arms = ["disjoint", "exposed", "exposed_shuffled"]
MK = {"disjoint": "o", "exposed": "s", "exposed_shuffled": "^"}   # marker shape per arm (secondary encoding to colour)
xt, xl = [], []
for k, (e, el) in enumerate(ENC):
    s_ = pd.read_csv(src(AN / f"{e}_selected/spearman.csv"))
    s_ = s_[(s_.constructor == "ridge") & (s_.model == "image") & (s_.train == "all")]
    for j, h in enumerate(["A", "B"]):
        xc = k * 2.6 + j * 1.1
        xt.append(xc); xl.append(f"{el}, half {h}")
        for i_, a in enumerate(arms):
            x0 = xc + (i_ - 1) * 0.27
            fm = s_[(s_.arm == a) & (s_.half == h)].groupby("fold").spearman.mean()
            ax.scatter(np.full(len(fm), x0 + 0.08), fm.values, s=9, marker=MK[a], color=S.ARM[a], alpha=0.5, linewidths=0, zorder=2)
            ax.plot([x0, x0], [fm.min(), fm.max()], color=S.ARM[a], lw=1.4, zorder=3)
            ax.scatter([x0], [fm.mean()], s=26, marker=MK[a], color=S.ARM[a], edgecolor="white", linewidth=0.6, zorder=4,
                       label=S.ARM_LABEL[a] if (k, j) == (0, 0) else None)
            V[f"fig5b_{e}|{a}|{h}"] = {"mean": round(float(fm.mean()), 3), "min": round(float(fm.min()), 3), "max": round(float(fm.max()), 3)}
ax.set_xticks(xt); ax.set_xticklabels(xl); ax.set_xlim(-0.6, 4.3)
ax.set_ylabel("Mean per-drug Spearman\n(image model)")
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), title="Pretraining arm", title_fontsize=S.FS_SMALL, handletextpad=0.2)
ax.text(1.03, 0.0, "half A: in the exposed and shuffled\npools; half B: in no pool. Large\npoints: mean over folds; lines:\nrange over folds", transform=ax.transAxes, fontsize=S.FS_SMALL, color=S.INK2, va="bottom")
S.panel(ax, "b", x=-0.09, y=1.03)
save(fig, "fig5_exposure_v2")

(OUT / "figure_values_v2.json").write_text(json.dumps({"values": V, "sources_sha256": SRC}, indent=1) + "\n")
print("wrote 3 figures and", len(V), "value entries from", len(SRC), "source files")
