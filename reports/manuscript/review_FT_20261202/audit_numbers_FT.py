#!/usr/bin/env python
"""Consistency audit of the full-tile (FT) review draft. Recomputes every FT number from the LOCKED outputs (no refitting)
and checks main_FT.tex, the supplement, Figure 3 and cross-references.

Run from the project root:  .venv/bin/python -I reports/manuscript/review_FT_20261202/audit_numbers_FT.py
Writes audit_numbers_FT.csv next to this file; exit 0 only if every check passes.
Sections: N (number in main text, recomputed), T (table rows), G (figure values), S (supplement spot checks),
X (strings that must NOT appear: earlier-implementation results and superseded wording), R (references, numbering, builds),
P (provenance: output hashes, plan hash, derangement identity).
"""
import hashlib, json, re, sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parents[3]
import os
HERE = Path(os.environ.get("AUDIT_FT_DIR", Path(__file__).parent))   # optional: audit another isolated build
AN = PROJ / "outputs/ft_server_results/analysis"
MAIN, SUPN = os.environ.get("AUDIT_FT_MAIN", "main_FT"), os.environ.get("AUDIT_FT_SUP", "supplement_FT")   # document stems (canonical: main / supplement)
TEX = re.sub(r"\s+", " ", (HERE / f"{MAIN}.tex").read_text())
SUP = re.sub(r"\s+", " ", (HERE / "supp_tables_FT.tex").read_text() + (HERE / "supp_run_FT.tex").read_text()
             + (HERE / f"{SUPN}.tex").read_text()
             + ((HERE / "supp_posthoc_FT.tex").read_text() if (HERE / "supp_posthoc_FT.tex").exists() else ""))
rows = []


def chk(sec, claim, ok, detail, source):
    rows.append({"section": sec, "claim": claim, "pass": bool(ok), "detail": str(detail)[:300], "source": source})


MOVED = json.loads(Path(os.environ["AUDIT_FT_MOVED"]).read_text()) if os.environ.get("AUDIT_FT_MOVED") else {}
FIGV = json.loads(Path(os.environ["AUDIT_FT_FIGVALUES"]).read_text())["values"] if os.environ.get("AUDIT_FT_FIGVALUES") else {}


def _nums(x):
    if isinstance(x, dict):
        return [v for y in x.values() for v in _nums(y)]
    if isinstance(x, list):
        return [v for y in x for v in _nums(y)]
    return [float(x)] if isinstance(x, (int, float)) and not isinstance(x, bool) else []


def has(sec, claim, s, source, where=TEX, at_least=1):
    n = where.count(s)
    if n < at_least and claim in MOVED and where is TEX:      # moved from the text to a verified figure (documented list)
        want = [float(v) for v in re.findall(r"-?\d+\.\d+", s.replace("--", " to ").replace("$-$", "-").replace("$-", "-"))]   # LaTeX range dash is not a sign
        have = [v for k in MOVED[claim] for v in _nums(FIGV.get(k, {}))]
        ok = bool(want) and all(any(abs(w - h) <= 5e-4 for h in have) for w in want)
        chk(sec, claim + " [moved to figure]", ok, f"absent from text; numbers {want} in {MOVED[claim]}", source)
        return
    chk(sec, claim, n >= at_least, f"{n}x: {s}", source)


f3 = lambda x: f"{x:.3f}"
s3 = lambda x: (f"+{x:.3f}" if x >= 0 else f"$-{abs(x):.3f}$")
neg = lambda x: f"{x:.3f}" if x >= 0 else f"$-{abs(x):.3f}$"
ci = lambda lo, hi: f"[{neg(lo)}, {neg(hi)}]"
SEL = dict(constructor="ridge", model="image", train="all")


def pick(d, **kw):
    for k, v in kw.items():
        d = d[d[k] == v]
    assert len(d) == 1, (kw, len(d))
    return d.iloc[0]


def sub(d, **kw):
    for k, v in kw.items():
        d = d[d[k] == v]
    return d


# ---------------- N: RQ3 main text ----------------
for enc, name in (("uni", "UNI"), ("uni2h", "UNI2-h")):
    D = pd.read_csv(AN / f"{enc}_selected/did.csv"); DM = pd.read_csv(AN / f"{enc}_mean/did.csv")
    BS = pd.read_csv(AN / f"{enc}_selected/did_by_seed.csv"); BF = pd.read_csv(AN / f"{enc}_selected/did_by_fold.csv")
    SS = pd.read_csv(AN / f"{enc}_selected/spearman_summary.csv")
    src = f"analysis/{enc}_selected/did.csv"
    for con, cname in (("main", "primary"), ("control_shuffled_vs_exposed", "shuffled-exposed"),
                       ("control_disjoint_vs_shuffled", "disjoint-shuffled")):
        r = pick(D, contrast=con, **SEL)
        sd = sub(BS, contrast=con, **SEL).sort_values("seed").did.to_numpy()
        fd = sub(BF, contrast=con, **SEL).sort_values("fold").did.to_numpy()
        tag = f"{name} {cname}"
        # Table 2 row (exact)
        row = (f"{s3(r.dmse_A)} & {s3(r.dmse_B)} & " + ("\\textbf{" if con == "main" else "")
               + f"{s3(r.did)} {ci(r.did_ci_low, r.did_ci_high)}" + ("}" if con == "main" else "")
               + f" & {r.share_boot_did_le_0:.3f} \\\\")
        has("T", f"Table 2 row {tag}", row, src)
        g3_ = lambda x: f"{x:.3f}".replace("-", "$-$")
        has("S", f"S{7 if enc == 'uni' else 8} per-seed/per-fold row {tag}", "\\quad Ridge, image & " + " & ".join(g3_(x) for x in list(sd) + list(fd)), "make_supplement_FT.py", where=SUP)
        chk("N", f"{tag}: n_A/n_B = 525/527, n_boot 10,000", (r.n_A, r.n_B, r.n_boot) == (525, 527, 10000), (r.n_A, r.n_B, r.n_boot), src)
        # in-text values
        has("N", f"{tag} DiD + CI in text", f"{s3(r.did)} {ci(r.did_ci_low, r.did_ci_high)}", src, at_least=2)
        if enc == "uni" or con == "main":           # UNI2-h control components are reported in Table 2 only (T rows)
            has("N", f"{tag} dMSE A in text", f"{s3(r.dmse_A)} on half A", src)
            has("N", f"{tag} dMSE B in text", f"{s3(r.dmse_B)} on half B", src)
        if con == "main":
            if enc == "uni":
                has("N", "UNI seeds in text", "(" + ", ".join(f3(x) for x in sd) + ")", "did_by_seed.csv")
                has("N", "UNI folds in text", f"({fd.min():.3f}--{fd.max():.3f})", "did_by_fold.csv")
                has("N", "UNI seed span (limitations)", f"{sd.min():.3f}--{sd.max():.3f} with UNI", "did_by_seed.csv")
                has("N", "Discussion 0.135", f"difference-in-differences of {r.did:.3f}", src)
                has("N", "Abstract primary", f"difference-in-differences {r.did:.3f}, 95\\% CI {r.did_ci_low:.3f}--{r.did_ci_high:.3f}", src)
            else:
                has("N", "UNI2-h seeds range", f"every seed ({sd.min():.3f}--{sd.max():.3f}) and fold ({fd.min():.3f}--{fd.max():.3f})", "did_by_seed/fold.csv")
                has("N", "UNI2-h seed span (limitations)", f"{sd.min():.3f}--{sd.max():.3f} with UNI2-h", "did_by_seed.csv")
                has("N", "Abstract UNI2-h", f"{r.did:.3f} with UNI2-h features", src)
                has("N", "Discussion UNI2-h", f"different tissue mask ({r.did:.3f})", src)
            chk("N", f"{tag}: draws <= 0 is 0 (text: no draw at or below zero)", r.share_boot_did_le_0 == 0, r.share_boot_did_le_0, src)
            # secondary analyses
            for lab_, rr in (("combined", pick(D, contrast="main", constructor="ridge", model="combined", train="all")),
                             ("k-NN", pick(D, contrast="main", constructor="knn", model="image", train="all")),
                             ("mean", pick(DM, contrast="main", **SEL)),
                             ("common", pick(D, contrast="main", constructor="ridge", model="image", train="common"))):
                has("N", f"{name} secondary {lab_}", f"{s3(rr.did)} {ci(rr.did_ci_low, rr.did_ci_high)}", src)
                chk("N", f"{name} secondary {lab_} interval excludes 0 (text: every secondary positive)", rr.did_ci_low > 0, rr.did_ci_low, src)
            rc = pick(D, contrast="main", constructor="ridge", model="image", train="common")
            has("N", f"{name} common-set components", f"$\\dmse$ {s3(rc.dmse_A)} on half A", src)
            gen = f"{s3(r.did_general3)} {ci(r.did_general3_ci_low, r.did_general3_ci_high)}"
            has("N", f"{name} factor K=3 general", gen, src)
            has("N", f"{name} factor K=3 remainder", f"{s3(r.did_rest3)} {ci(r.did_rest3_ci_low, r.did_rest3_ci_high)}", src)
            has("N", f"{name} factor share", f"{100 * r.did_general3 / r.did:.0f}\\%", src)
            chk("N", f"{name} factor parts sum to total", abs(r.did_general3 + r.did_rest3 - r.did) < 1e-12 and abs(r.did_general1 + r.did_rest1 - r.did) < 1e-12, r.did_general3 + r.did_rest3 - r.did, src)
            # Spearman
            sp = lambda a, h: pick(SS, constructor="ridge", model="image", train="all", arm=a, half=h)["mean"]
            if enc == "uni":
                has("N", "UNI Spearman A/B disjoint/exposed", f"half A was {sp('disjoint','A'):.3f} with the disjoint encoders and {sp('exposed','A'):.3f} with the exposed encoders, and on half B {sp('disjoint','B'):.3f} and {sp('exposed','B'):.3f}", "spearman_summary.csv")
                has("N", "UNI Spearman shuffled vs disjoint", f"(mean per-drug Spearman {sp('exposed_shuffled','A'):.3f} with the shuffled encoders against {sp('disjoint','A'):.3f} with the disjoint encoders) and small on half B ({sp('exposed_shuffled','B'):.3f} against {sp('disjoint','B'):.3f})", "spearman_summary.csv")
            else:
                has("N", "UNI2-h Spearman", f"half A was {sp('disjoint','A'):.3f} (disjoint) and {sp('exposed','A'):.3f} (exposed), and on half B {sp('disjoint','B'):.3f} and {sp('exposed','B'):.3f}", "spearman_summary.csv")
        else:
            if enc == "uni":
                rng = (f"every seed ({sd.min():.3f}--{sd.max():.3f}) and fold ({fd.min():.3f}--{fd.max():.3f})" if con.endswith("exposed")
                       else f"every seed ({neg(sd.min())} to {neg(sd.max())}) and every fold ({neg(fd.min())} to {neg(fd.max())})")
                has("N", f"{tag} seed/fold ranges", rng, "did_by_seed/fold.csv")
            chk("N", f"{tag}: sign consistent over all seeds and folds", (np.sign(sd) == np.sign(r.did)).all() and (np.sign(fd) == np.sign(r.did)).all(), (sd, fd), src)
    # identity of the three contrasts
    m, a_, b_ = (pick(D, contrast=c, **SEL).did for c in ("main", "control_shuffled_vs_exposed", "control_disjoint_vs_shuffled"))
    chk("N", f"{name} identity primary = shuffled-exposed + disjoint-shuffled", abs(m - a_ - b_) < 1e-12, m - a_ - b_, "did.csv")
has("N", "Abstract mispaired", "($-0.084$, $-0.108$ to $-0.060$)", "uni_selected/did.csv")
has("N", "decomposition sentence", "sum of a larger pairing contrast (+0.219) and a negative contrast between mispaired substitution and no substitution ($-0.084$)", "uni_selected/did.csv")
has("N", "pairing contrasts in Discussion", "(+0.219 with UNI, +0.291 with UNI2-h)", "did.csv")

# ---------------- N/T: RQ2 disjoint (ft_09) ----------------
for enc, name in (("uni", "UNI"), ("uni2h", "UNI2-h")):
    d = pd.read_csv(AN / f"rq2_{enc}_selected/dmse.csv"); sp = pd.read_csv(AN / f"rq2_{enc}_selected/spearman.csv")
    sb = pd.read_csv(AN / f"rq2_{enc}_selected/dmse_by_seed.csv"); sx = pd.read_csv(AN / f"rq2_{enc}_selected/dmse_split.csv")
    src = f"analysis/rq2_{enc}_selected/"
    g = lambda pat, drugs="eligible", c="ridge", meas="LN_IC50": pick(d, constructor=c, measure=meas, drugs=drugs, patients=pat, comparison="covariates_minus_combined")
    a = g("all")
    seeds = sub(sb, constructor="ridge", measure="LN_IC50", drugs="eligible", comparison="covariates_minus_combined").sort_values("seed").dmse.to_numpy()
    k3 = pick(sx, constructor="ridge", measure="LN_IC50", K=3, patients="all", comparison="covariates_minus_combined")
    kk = pick(sx, constructor="knn", measure="LN_IC50", K=3, patients="all", comparison="covariates_minus_combined")
    spi = pick(sp, constructor="ridge", measure="LN_IC50", drugs="eligible", patients="all", model="image").pooled_spearman
    spc = pick(sp, constructor="ridge", measure="LN_IC50", drugs="eligible", patients="all", model="combined").pooled_spearman
    inn, out_ = g("in_released_ckpt"), g("not_in_released_ckpt")
    has("T", f"Table 1 row {name}", f"none & {s3(a.dmse)} [{a.ci_low:.3f}, {a.ci_high:.3f}] & {100 * k3.share_general:.0f}\\% / {s3(k3.dmse_specific)} & {spi:.3f} / {spc:.3f} & {s3(inn.dmse)} / {s3(out_.dmse)}", src)
    has("N", f"RQ2 {name} dMSE in text", f"{s3(a.dmse)} [{a.ci_low:.3f}, {a.ci_high:.3f}]", src, at_least=2)
    has("N", f"RQ2 {name} seeds", ", ".join(f3(x) for x in seeds[:-1]) + f" and {seeds[-1]:.3f}", src)
    has("N", f"RQ2 {name} remainder CI", f"{s3(k3.dmse_specific)} [{k3.specific_ci_low:.3f}, {k3.specific_ci_high:.3f}]", src)
    has("N", f"RQ2 {name} in/not in", f"{s3(inn.dmse)} versus {s3(out_.dmse)}", src)
    has("N", f"RQ2 {name} k-NN remainder", neg(kk.dmse_specific) if kk.dmse_specific >= 0 else f"$-{abs(kk.dmse_specific):.3f}$ with {name}", src)
    chk("N", f"RQ2 {name}: 178/178 compounds improved", int(a.n_drugs_b_better) == 178, a.n_drugs_b_better, src)
    chk("N", f"RQ2 {name}: n_boot 10,000 (meta)", json.loads((AN / f"rq2_{enc}_selected/meta.json").read_text())["n_boot"] == 10000, "", src)
    if enc == "uni":
        allv = sub(d, patients="all", comparison="covariates_minus_combined").dmse
        has("N", "RQ2 UNI range over target sets and panels", f"+{allv.min():.3f} to +{allv.max():.3f}", src)
        chk("N", "RQ2 UNI all target sets positive", (allv > 0).all() and (sub(d, patients="all", comparison="covariates_minus_combined").ci_low > 0).all(), allv.min(), src)
        has("N", "Abstract disjoint", f"{a.dmse:.3f} with patient-disjoint encoders", src)
        has("N", "Discussion disjoint pair", f"(+{a.dmse:.3f} and +", src)
        chk("N", "about half of 0.307", 0.45 < a.dmse / 0.307 < 0.6, a.dmse / 0.307, src)

# ---------------- G: Figure 3 values = locked outputs = Table 2 ----------------
FV = json.loads(Path(os.environ.get("AUDIT_FT_FIG3", HERE / "fig3_values_FT.json")).read_text())
for k, v in FV["inputs_sha256"].items():
    chk("G", f"Figure 4 input unchanged: {k}", hashlib.sha256((AN / k).read_bytes()).hexdigest() == v, v[:12], k)
for enc in ("uni", "uni2h"):
    D = pd.read_csv(AN / f"{enc}_selected/did.csv")
    for con in ("main", "control_shuffled_vs_exposed", "control_disjoint_vs_shuffled"):
        r, fv = pick(D, contrast=con, **SEL), FV[f"{enc}|{con}"]
        chk("G", f"Figure 4a {enc} {con} = did.csv", [round(r.did, 3), round(r.did_ci_low, 3), round(r.did_ci_high, 3)] == [fv["did"]] + fv["ci"], fv, "fig3_values_FT.json")

# ---------------- S: supplement spot checks ----------------
r = pick(pd.read_csv(AN / "uni_selected/did.csv"), contrast="main", **SEL)
has("S", "S7 primary row", f"\\quad Ridge, image & {r.did:+.3f} [{r.did_ci_low:+.3f}, {r.did_ci_high:+.3f}] & {r.dmse_A:+.3f} & {r.dmse_B:+.3f}", "make_supplement_FT.py", where=SUP)
r = pick(pd.read_csv(AN / "uni2h_selected/did.csv"), contrast="main", **SEL)
has("S", "S8 replication row", f"\\quad Ridge, image & {r.did:+.3f} [{r.did_ci_low:+.3f}, {r.did_ci_high:+.3f}]", "make_supplement_FT.py", where=SUP)
has("S", "S15 UNI disjoint row", "Disjoint, UNI, selected & +0.168 [0.135, 0.203] & 178/178", "make_supplement_FT.py", where=SUP)
has("S", "S23 runs verified", "15/15", "make_supplement_FT.py", where=SUP, at_least=6)
for lab_ in ("tab:s7", "tab:s8", "tab:s15", "tab:s18", "tab:s20", "tab:s23"):
    has("S", f"supplement contains {lab_}", f"\\label{{{lab_}}}", "supp tables", where=SUP)

# ---------------- X: strings that must not appear in main_FT.tex ----------------
for s, why in [("0.130 [0.112, 0.148]", "earlier primary"), ("0.112--0.148", "earlier primary (abstract)"), ("+0.164 [0.144", "earlier UNI2-h"),
               ("(UNI2-h: 0.164)", "earlier UNI2-h"), ("0.126 with min-max", "z-score recipe"), ("z-scored RNA", "z-score arm"),
               ("re-drawn allocation", "allocation re-draws"), ("Re-draw", "allocation table"), ("tab:alloc", "allocation table"),
               ("sec:res-alloc", "allocation section"), ("+0.169 [0.134, 0.204]", "earlier disjoint RQ2"), ("0.176, 0.163 and 0.169", "earlier disjoint seeds"),
               ("reused pilot encoders", "pilot reuse"), ("34 fold-0 test patients", "deleted fold-0 comparison (decision 3)"),
               ("fixed random cache of up to 4,096", "capped protocol"), ("bf16", "capped protocol"), ("activation checkpointing.", "capped protocol (as departure)"),
               ("never saw", "correction A"), ("without any exposure", "correction A"), ("Saw evaluation patients", "correction A (table header)"),
               ("pin_memory", "correction B"), ("page-locked host memory in the data loader", "correction B (allowed once, in Methods)"),
               ("conservative estimate", "05 review"), ("memoris", "05 review: no mechanism claim"), ("UNCHANGED", "correction C placeholder"),
               ("TODO-R", "open placeholder"), ("figures/fig3_exposure.pdf", "old Figure 3")]:
    n = TEX.count(s)
    ok = n == 0 or (s == "page-locked host memory in the data loader" and n == 1)
    chk("X", f"absent: {s} ({why})", ok, f"{n}x", "main_FT.tex")

# ---------------- R: references, numbering, builds ----------------
for doc in (MAIN, SUPN):
    log = (HERE / f"{doc}.log").read_text(errors="ignore")
    chk("R", f"{doc}.log: no errors, undefined references or overfull boxes",
        not re.search(r"^!|undefined|Overfull", log, re.M), len(re.findall(r"^!|undefined|Overfull", log, re.M)), f"{doc}.log")
aux = (HERE / f"{SUPN}.aux").read_text()
nums = dict(re.findall(r"\\newlabel\{(tab:[a-z0-9]+)\}\{\{(S\d+)", aux))
chk("R", "supplement numbering S1..S23 in order", [nums.get(f"tab:s{i}", nums.get("tab:map") if i == 22 else None) for i in range(1, 24)] == [f"S{i}" for i in range(1, 24)], nums, "supplement_FT.aux")
cited = sorted({int(x) for x in re.findall(r"S(\d+)", " ".join(re.findall(r"Tables?~S[0-9][^.;)]*", TEX)))})
snums = {int(v[1:]) for v in nums.values()}
chk("R", "every Table S cited in main exists in the compiled supplement", set(cited) <= snums, (cited, sorted(snums)), "main_FT.tex")
chk("R", "Table S cited in main: S7, S8, S15, S18, S20, S22, S23 all cited", {7, 8, 15, 18, 20, 22, 23} <= set(cited) | {int(x) for x in re.findall(r"\(S(\d+)\)", TEX)}, cited, "main_FT.tex")
labels = set(re.findall(r"\\label\{([^}]+)\}", TEX)); refs = set(re.findall(r"\\ref\{([^}]+)\}", TEX))
chk("R", "every \\ref has a \\label in main_FT.tex", refs <= labels, refs - labels, "main_FT.tex")
incl = re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", (HERE / f"{MAIN}.tex").read_text())
chk("R", "main_FT.tex includes figures", len(incl) >= 3, incl, "main_FT.tex")
for f in incl:                                             # every figure the build actually includes must exist
    chk("R", f"figure file exists: {f}", (HERE / f).exists(), "", "main_FT.tex")
main_sha = hashlib.sha256((PROJ / "reports/manuscript/main.tex").read_bytes()).hexdigest()
arc = PROJ / "reports/manuscript/archive/pre_FT_2026-12-02/main.tex"
if os.environ.get("AUDIT_FT_DIR"):
    exp_ = os.environ.get("AUDIT_FT_CANON_SHA", "77f2a33ebfa2")
    chk("R", f"canonical main.tex is the expected version ({exp_}...)", main_sha.startswith(exp_), main_sha[:12], "main.tex")
elif main_sha.startswith("869430d7e13a"):
    chk("R", "main.tex is the pre-review version (not yet promoted)", True, main_sha[:12], "main.tex")
else:                                                    # promoted: original archived, canonical = review draft up to paths
    later = PROJ / "reports/manuscript/archive/pre_CMIG_v2_2026-12-02/main.tex"     # superseded by the CMIG v2 promotion (2 Dec 2026)
    canon = (later if later.exists() and not main_sha.startswith("77f2a33ebfa2") else PROJ / "reports/manuscript/main.tex").read_text()
    for a_, b_ in [("{../figures/fig1_labels.pdf}", "{figures/fig1_labels.pdf}"), ("{../figures/fig2_covariates.pdf}", "{figures/fig2_covariates.pdf}"),
                   ("{fig3_exposure_FT.pdf}", "{figures/fig3_exposure_FT.pdf}"), ("\\bibliography{../references}", "\\bibliography{references}")]:
        canon = canon.replace(b_, a_)
    same = canon.split("\n", 3)[3] == (HERE / "main_FT.tex").read_text().split("\n", 1)[1]
    chk("R", "promoted: original main.tex archived (869430d7...) and the FT-promoted main.tex (canonical, or archived after the CMIG v2 promotion) = main_FT.tex up to paths",
        arc.exists() and hashlib.sha256(arc.read_bytes()).hexdigest().startswith("869430d7e13a") and same, main_sha[:12], "main.tex")

# ---------------- P: provenance ----------------
man = {l[66:].strip(): l[:64] for l in (PROJ / "recovery_20261201/final/ANALYSIS_SHA256SUMS_20261202.txt").read_text().splitlines() if l.strip()}
bad = [k for k, h in man.items() if hashlib.sha256((AN / k).read_bytes()).hexdigest() != h]
chk("P", f"all {len(man)} locked analysis outputs match ANALYSIS_SHA256SUMS", not bad, bad[:5], "ANALYSIS_SHA256SUMS_20261202.txt")
plan = PROJ / "reports/review/manuscript_prep_2026-11-28/07_ft_analysis_plan_freeze.md"
chk("P", "analysis plan sha256 998f469b...", hashlib.sha256(plan.read_bytes()).hexdigest().startswith("998f469b27ce"), "", str(plan.name))
for enc in ("uni", "uni2h"):
    for f_ in (f"{enc}_selected/analysis_meta.json",):
        m = json.loads((AN / f_).read_text())
        chk("P", f"{f_}: code fc38550 clean, 45 runs, 10,000 draws", m["code"]["commit"].startswith("fc38550") and m["code"]["clean"] and m["n_runs"] == 45 and m["n_boot"] == 10000, m["code"], f_)
sys.path.insert(0, str(PROJ / "code")); import ft_common as C  # noqa: E402
okd = 0
for k in range(5):
    pools = pd.read_csv(C.E4 / f"fold{k}/pools.csv")
    for s in (1234, 1235, 1236):
        subr = np.flatnonzero(pools.in_exposed_t.to_numpy()); prng = np.random.default_rng(10_000 + 100 * k + s)
        while True:                                     # rule of code/e4_03_pretrain.py (earlier implementation)
            perm = prng.permutation(len(subr))
            if not (perm == np.arange(len(subr))).any():
                break
        h = C.sha256_bytes(perm.astype(np.int64).tobytes())
        for enc in ("uni", "uni2h"):
            okd += h == json.loads((PROJ / f"outputs/ft_server_results/runs/{enc}_exposed_shuffled_f{k}_s{s}/run_meta.json").read_text())["shuffle"]["perm_sha256"]
chk("P", "derangement identical to the earlier analysis in all 30 FT shuffled runs (so 41/32/66% apply)", okd == 30, okd, "run_meta.json shuffle.perm_sha256")
x4 = pd.read_csv(PROJ / "outputs/verify/v04_e4_descriptives/x4_shuffle_mismatch.csv"); w = x4.n_half_A
er, pn, pm = ((x4.er_mismatch_share * w).sum() / w.sum(), (x4.pos_vs_neg_mismatch_share * w).sum() / w.sum(),
              (x4.pam50_mismatch_share * x4.pam50_pairs_known).sum() / x4.pam50_pairs_known.sum())
has("N", "derangement composition", f"{100 * er:.0f}\\% of half-A patients were paired with RNA of a patient in another ER group ({100 * pn:.0f}\\% ER-positive with ER-negative or the reverse), and {100 * pm:.0f}\\% of pairs", "x4_shuffle_mismatch.csv")
fm = {e: pd.read_csv(PROJ / f"outputs/ft_server/features/{e}/manifest.csv") for e in ("uni", "uni2h")}
sl = pd.read_csv(PROJ / "outputs/e4/cache/index.csv").slide                       # the 1,052 selected slides
rt = fm["uni2h"].set_index("slide").loc[sl].n_tiles.to_numpy() / fm["uni"].set_index("slide").loc[sl].n_tiles.to_numpy()
has("N", "UNI2-h/UNI tile-count ratio (from the FT feature manifests)", f"median {np.median(rt):.2f} (interquartile range {np.quantile(rt, .25):.2f}--{np.quantile(rt, .75):.2f}, range {rt.min():.2f}--{rt.max():.2f})", "outputs/ft_server/features/*/manifest.csv")

R = pd.DataFrame(rows)
R.to_csv(Path(os.environ.get("AUDIT_FT_OUT", HERE / "audit_numbers_FT.csv")), index=False)
print(R.groupby("section")["pass"].agg(["sum", "count"]).to_string())
for _, r in R[~R["pass"]].iterrows():
    print("FAIL", r.section, r.claim, "|", r.detail)
print("ALL PASS" if R["pass"].all() else f"{(~R['pass']).sum()} FAIL")
sys.exit(0 if R["pass"].all() else 1)
