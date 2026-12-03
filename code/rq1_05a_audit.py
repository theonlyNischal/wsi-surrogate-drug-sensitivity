#!/usr/bin/env python
"""
RQ1 Step 5a -- audit of the existing targets (proposal §5.1, §8.1, §8.2; no new data).

Run:  python code/rq1_05a_audit.py
Needs: Step 1 drug table, Step 2 z-scores, Step 3 metrics (raw, and residual if present),
       Step 4 targets for the sanger and merged panels.

Parts
  1. agreement    per drug: Spearman between k-NN and ridge targets across patients, and
                  overlap of their 10% most-sensitive patients (lowest values)
  2. hypotheses   §5.1 working hypothesis, across drugs: does agreement rise with screening
                  density and response spread, and with held-out cell-line accuracy?
  3. dimension    effective number of independent drugs (participation ratio of the
                  drug x drug correlation spectrum), for targets and measured responses
  4. drug-specific  parts 1 and 3 repeated on residual targets: per-drug z-score across
                  patients minus the patient's mean over drugs ("general sensitivity")
  5. support      off-subspace distance (share of a patient's profile the cell-line PCA
                  cannot reconstruct) and whether poorly supported patients get more
                  constructor disagreement
  6. panels       per-drug agreement between sanger- and merged-panel targets

All patient-level analyses use the transductive targets (descriptive audit, §7.2); part 1
is also computed on each fold version to show the numbers do not depend on the version.

Writes to outputs/rq1/step5a/: agreement.csv, hypotheses.csv, dimension.csv,
patient_support.csv, panels.csv, step5a_meta.json
"""

import json, subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from rq1_config import BREAST, GDSC_FILE, MSUFFIX, OUTROOT, SCREEN  # noqa: E402,F401

PROJ = Path(__file__).resolve().parents[1]
STEP = {i: OUTROOT / f"step{i}" for i in (1, 2, 3, 4)}
OUT = OUTROOT / "step5a"
LINE_FOLDS = PROJ / f"manifests/cellline_folds{MSUFFIX}.csv"

PANELS = ["sanger", "merged"]
CONSTRUCTORS = ["knn", "ridge"]
MEASURES = ["LN_IC50", "AUC"]
VERSIONS = [f"fold{k}" for k in range(5)] + ["transductive"]
TOP = 0.10
N_PCS, N_BOOT, SEED = 50, 1000, 42


def code_version():
    def git(*a):
        return subprocess.run(["git", *a], cwd=PROJ, capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", "code"))}


def targets(panel, c, m, v="transductive"):
    return pd.read_csv(STEP[4] / f"{panel}_g5000/targets/{c}_{m.lower()}_{v}.csv", index_col=0)


def residual(t):
    """Per-drug z-score across patients minus each patient's mean over drugs."""
    z = (t - t.mean()) / t.std(ddof=1)
    return z.sub(z.mean(axis=1), axis=0)


def colwise_spearman(a, b):
    return a.rank().corrwith(b.rank())


def top_overlap(a, b):
    """Share of a's most-sensitive TOP fraction (lowest values) also in b's, per drug."""
    n = int(round(TOP * len(a)))
    ra, rb = a.rank(method="first"), b.rank(method="first")
    return ((ra <= n) & (rb <= n)).sum() / n


def participation_ratio(corr):
    lam = np.clip(np.linalg.eigvalsh(corr), 0, None)
    return float(lam.sum() ** 2 / (lam ** 2).sum()), float(lam.max() / lam.sum())


def boot_spearman(x, y, rng):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    est = spearmanr(x, y).statistic
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    bs = [spearmanr(x[i], y[i]).statistic for i in idx]
    return est, *np.percentile(bs, [2.5, 97.5]), len(x)


# ── parts ───────────────────────────────────────────────────────────────────

def part_agreement():
    rows = []
    for panel in PANELS:
        for m in MEASURES:
            for v in VERSIONS:
                k, r = targets(panel, "knn", m, v), targets(panel, "ridge", m, v)
                for kind, (a, b) in {"raw": (k, r), "residual": (residual(k), residual(r))}.items():
                    rows.append(pd.DataFrame({
                        "panel": panel, "measure": m, "version": v, "target": kind,
                        "DRUG_ID": a.columns.astype(int),
                        "spearman": colwise_spearman(a, b).values,
                        "top10_overlap": top_overlap(a, b).values}))
    return pd.concat(rows, ignore_index=True)


def part_hypotheses(agree):
    drugs = pd.read_csv(STEP[1] / "sanger/drugs.csv", index_col=0)
    rng = np.random.default_rng(SEED)
    rows = []
    for kind in ["raw", "residual"]:
        sfx = "" if kind == "raw" else "_residual"
        val = {}
        for design in ["sanger_cv", "merged_breast"]:
            f = STEP[3] / f"metrics_{design}{sfx}.csv"
            if f.exists():
                val[design] = pd.read_csv(f)
        for m in MEASURES:
            a = agree.query("panel == 'sanger' and version == 'transductive' and target == @kind and measure == @m")
            a = a.set_index("DRUG_ID").spearman
            feats = {"lines screened": drugs.n_lines,
                     "response SD": drugs[f"{m.lower()}_sd"],
                     "share extrapolated (LN_IC50 > max conc)": drugs.share_extrap_high}
            if m == "LN_IC50":
                feats["LN_IC50 SD, measured values only"] = drugs.ln_ic50_sd_measured_only
            for design, met in val.items():
                mm = met[met.measure == m].set_index("DRUG_ID")
                for c in CONSTRUCTORS:
                    feats[f"{c} accuracy, {design}"] = mm[f"{c}_spearman"]
            for name, f in feats.items():
                f = f.reindex(a.index)
                est, lo, hi, n = boot_spearman(a.values, f.values.astype(float), rng)
                rows.append({"target": kind, "measure": m, "drug_feature": name, "spearman": est,
                             "ci_low": lo, "ci_high": hi, "n_drugs": n})
    return pd.DataFrame(rows)


def part_dimension():
    rows = []
    for panel in PANELS:
        for m in MEASURES:
            y = pd.read_csv(STEP[1] / f"{panel}/{m.lower()}.csv", index_col=0)
            for kind, yy in {"raw": y, "residual": residual(y)}.items():
                pr, top = participation_ratio(yy.corr(min_periods=30).fillna(0).values)
                rows.append({"panel": panel, "measure": m, "source": "cell lines (measured)",
                             "target": kind, "participation_ratio": pr, "pc1_share": top})
            for c in CONSTRUCTORS:
                t = targets(panel, c, m)
                for kind, tt in {"raw": t, "residual": residual(t)}.items():
                    pr, top = participation_ratio(np.corrcoef(tt.dropna().values, rowvar=False))
                    rows.append({"panel": panel, "measure": m, "source": f"patients ({c})",
                                 "target": kind, "participation_ratio": pr, "pc1_share": top})
    return pd.DataFrame(rows)


def offspace_fraction(pca, z):
    rec = pca.inverse_transform(pca.transform(z))
    return ((z - rec) ** 2).sum(axis=1) / ((z - pca.mean_) ** 2).sum(axis=1)


def part_support():
    cl = pd.read_csv(STEP[2] / "sanger_g5000/celllines_z.csv", index_col=0)
    pz = pd.read_csv(STEP[2] / "sanger_g5000/patients_z_transductive.csv", index_col=0)
    pca = PCA(n_components=N_PCS, random_state=SEED).fit(cl.values)
    ps = pd.read_csv(STEP[4] / "sanger_g5000/support/patient_support_transductive.csv", index_col=0)
    ps["offspace_fraction"] = offspace_fraction(pca, pz.loc[ps.index].values)

    # reference: the same quantity for cell lines, each scored by a PCA fit without its fold
    f = pd.read_csv(LINE_FOLDS).query("panel == 'sanger'").set_index("SANGER_MODEL_ID").fold.loc[cl.index]
    ref = np.empty(len(cl))
    for k in range(5):
        tr, te = f.values != k, f.values == k
        ref[te] = offspace_fraction(PCA(n_components=N_PCS, random_state=SEED).fit(cl.values[tr]),
                                    cl.values[te])

    out = {"cellline_offspace_fraction_out_of_fold": [round(float(q), 3) for q in np.quantile(ref, [.05, .5, .95])],
           "patient_offspace_fraction": [round(float(q), 3) for q in np.quantile(ps.offspace_fraction, [.05, .5, .95])],
           "patients_above_cellline_p95": int((ps.offspace_fraction > np.quantile(ref, .95)).sum())}

    # per-patient disagreement: mean |rank difference| between constructors, as a share of n
    for m in MEASURES:
        k, r = targets("sanger", "knn", m), targets("sanger", "ridge", m)
        ps[f"disagreement_{m.lower()}"] = ((k.rank() - r.rank()).abs() / len(k)).mean(axis=1)
        for s in ["best_match_sim", "distance_to_lines", "offspace_fraction"]:
            out[f"spearman(disagreement_{m.lower()}, {s})"] = round(
                float(spearmanr(ps[f"disagreement_{m.lower()}"], ps[s]).statistic), 3)
    return ps, out


def part_panels():
    rows = []
    for m in MEASURES:
        for c in CONSTRUCTORS:
            a, b = targets("sanger", c, m), targets("merged", c, m)
            for kind, (x, y) in {"raw": (a, b), "residual": (residual(a), residual(b))}.items():
                rows.append(pd.DataFrame({"measure": m, "constructor": c, "target": kind,
                                          "DRUG_ID": x.columns.astype(int),
                                          "spearman_sanger_vs_merged": colwise_spearman(x, y).values}))
    return pd.concat(rows, ignore_index=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"code": code_version(), "settings": {"top_fraction": TOP, "pca_components": N_PCS,
                                                 "bootstrap": N_BOOT, "seed": SEED}}

    agree = part_agreement()
    agree.to_csv(OUT / "agreement.csv", index=False, float_format="%.5f")
    s = agree.groupby(["panel", "measure", "target", "version"])[["spearman", "top10_overlap"]].median()
    meta["agreement_median"] = {" | ".join(k): {c: round(float(x), 3) for c, x in v.items()}
                                for k, v in s.to_dict(orient="index").items()
                                if k[3] == "transductive"}
    tr = s.xs("transductive", level="version")
    meta["agreement_max_abs_diff_fold_vs_transductive"] = round(float(
        (s.spearman.unstack("version").drop(columns="transductive")
         .sub(tr.spearman, axis=0)).abs().max().max()), 4)

    hyp = part_hypotheses(agree)
    hyp.to_csv(OUT / "hypotheses.csv", index=False, float_format="%.4f")

    dim = part_dimension()
    dim.to_csv(OUT / "dimension.csv", index=False, float_format="%.4f")

    ps, sup = part_support()
    ps.to_csv(OUT / "patient_support.csv", float_format="%.5f")
    meta["support"] = sup

    pan = part_panels()
    pan.to_csv(OUT / "panels.csv", index=False, float_format="%.5f")
    meta["panels_median"] = {f"{m} | {c} | {t}": round(float(x), 3) for (m, c, t), x in
                             pan.groupby(["measure", "constructor", "target"]).spearman_sanger_vs_merged.median().items()}

    (OUT / "step5a_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    print(hyp.round(3).to_string(index=False))
    print(dim.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
