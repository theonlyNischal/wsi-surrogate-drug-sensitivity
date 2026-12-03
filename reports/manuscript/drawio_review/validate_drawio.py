#!/usr/bin/env python
"""Validation of the editable draw.io figures (read-only on all inputs; CPU; no analysis is recomputed).

  python3 -I reports/manuscript/drawio_review/validate_drawio.py
Checks: (1) XML structure and editability (native cells only, no images, ids unique, parents exist, edges connected);
(2) text >= 7 pt at 190 mm, both in the XML and in the rendered preview PDFs; (3) every number against the stored files
and main.tex; (4) Fig. 2 grid against the frozen pools.csv allocation and the shuffled-pairing rule of code/ft_common.py
(re-derived here without torch); (5) every Fig. 1 connector's source, target and direction against the intended design,
including that held-out-fold targets never reach the downstream fit; (6) rendered previews: text present, no overlapping
text lines. Writes validation.json.
"""
import json, re, subprocess
import xml.etree.ElementTree as ET
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd

H = Path(__file__).parent; M = H.parent; PROJ = M.parents[1]; O = PROJ / "outputs"
K = 718.11 / 190.0
R = []
def chk(fig, name, ok, detail=""):
    R.append({"figure": fig, "check": name, "pass": bool(ok), "detail": str(detail)[:300]})

def load(fn):
    root = ET.parse(H / fn).getroot()
    cells = {c.get("id"): c for c in root.iter("mxCell")}
    return root, cells

def style(c):
    return dict(kv.split("=", 1) if "=" in kv else (kv, "") for kv in (c.get("style") or "").split(";") if kv)

def plain(v):
    return re.sub(r"\s+", " ", re.sub(r"<br\s*/?>", " ", re.sub(r"<(?!br)[^>]+>", "", v or "")).replace("&nbsp;", " ").replace("&amp;", "&")).strip()

FIGS = {"Fig1": "Figure1_Study_Overview.drawio", "Fig2": "Figure2_RQ3_Experimental_Design.drawio"}
TXT = {}
for fg, fn in FIGS.items():
    raw = (H / fn).read_text()
    root, cells = load(fn)
    chk(fg, "well-formed mxfile > diagram > mxGraphModel > root, uncompressed", root.tag == "mxfile" and root.get("compressed") == "false"
        and root.find("diagram/mxGraphModel/root") is not None)
    ids = [c.get("id") for c in root.iter("mxCell")]
    chk(fg, "cell ids unique", len(ids) == len(set(ids)), len(ids))
    chk(fg, "every parent exists", all((c.get("parent") in cells) for c in cells.values() if c.get("parent")))
    chk(fg, "no images, embedded files or data URIs (native shapes only)",
        not re.search(r"shape=image|image=|data:image|<img|\.png|\.pdf|base64", raw, re.I))
    verts = [c for c in cells.values() if c.get("vertex") == "1"]
    edges = [c for c in cells.values() if c.get("edge") == "1"]
    conn = [e for e in edges if e.get("source") or e.get("target")]
    chk(fg, "connectors attach to existing cells at both ends", all(e.get("source") in cells and e.get("target") in cells for e in conn), len(conn))
    chk(fg, "free lines are legend samples or header rules only", all(e.get("id").startswith(("lg_", "rule_")) for e in edges if e not in conn))
    pw = float(root.find("diagram/mxGraphModel").get("pageWidth"))
    chk(fg, "page width = 718 units = 190 mm", abs(pw - 718) <= 1, pw)
    fs = [float(style(c).get("fontSize", 12)) for c in verts if (c.get("value") or "").strip()]
    chk(fg, "every text >= 9.33 units = 7.0 pt at 190 mm (XML)", min(fs) >= 9.33, f"min fontSize {min(fs)} = {min(fs) * 0.75:.2f} pt")
    TXT[fg] = " | ".join(plain(c.get("value")) for c in verts)
    chk(fg, "no AI wording, logos, watermarks or software credits", not re.search(r"\b(AI|Claude|ChatGPT|GPT|generated|draw\.io|diagrams\.net|watermark)\b", TXT[fg]))
    chk(fg, f"{len(verts)} vertices and {len(edges)} connectors, all editable cells", len(verts) > 0 and len(edges) > 0)

# ---------- numbers
elig = pd.read_csv(PROJ / "manifests/drug_eligibility.csv")
pools = [pd.read_csv(O / f"e4/fold{k}/pools.csv") for k in range(5)]
dm = pd.read_csv(O / "e3/step4/dmse.csv")
npat = {g: int(dm[(dm.patients == g)].n_patients.iloc[0]) for g in ("all", "exposed", "unexposed")}
main = (M / "main.tex").read_text()
chk("Fig1", "295 drugs / 178 eligible = drug_eligibility.csv", len(elig) == 295 and int(elig.eligible.sum()) == 178
    and "295 drugs" in TXT["Fig1"] and "178 eligible" in TXT["Fig1"])
chk("Fig1", "1,052 evaluation patients = pools.csv (each fold file lists all 1,052) and dmse.csv n_patients",
    all(len(p) == 1052 for p in pools) and npat["all"] == 1052 and "1,052 evaluation patients" in TXT["Fig1"], npat)
chk("Fig1", "868 in the released checkpoint's pretraining = dmse.csv n_patients (exposed), 868 + 184 = 1,052",
    npat["exposed"] == 868 and npat["exposed"] + npat["unexposed"] == 1052 and "868 of the 1,052" in TXT["Fig1"], npat)
chk("Fig1", "same facts stated in main.tex (Fig. 1 caption)", "868 of the 1,052 evaluation patients" in main and "295 drugs" in main and "178 eligible" in main)
rng = lambda xs: f"{min(xs)}–{max(xs)}"
facts = {"Common set": rng([int(p.in_common.sum()) for p in pools]), "Extra": rng([int(p.in_extra_tr.sum()) for p in pools]),
         "In no pool": rng([int((~p.test & ~p.in_common & ~p.in_extra_tr).sum()) for p in pools]),
         "Half A": rng([int((p.test & p.in_exposed_t).sum()) for p in pools]), "Half B": rng([int((p.test & ~p.in_exposed_t).sum()) for p in pools])}
for k_, v in facts.items():
    chk("Fig2", f"{k_} {v} = pools.csv (folds 0-4) and appears under its column header", f"{k_} {v}" in TXT["Fig2"], v)
sizes = {(a, k): int(m.sum()) for k, p in enumerate(pools) for a, m in
         (("disjoint", p.in_common | p.in_extra_tr), ("exposed", p.in_common | p.in_exposed_t), ("shuffled", p.in_common | p.in_exposed_t))}
chk("Fig2", "pool size 735 for every arm and fold (pools.csv; ft_common.pool_members rule)", set(sizes.values()) == {735} and TXT["Fig2"].count("735") == 3)
chk("Fig1", "pool of 735 patients per arm", "pool of 735 patients per arm" in TXT["Fig1"])
ok_b = all(not ((p.test & ~p.in_exposed_t) & (p.in_common | p.in_extra_tr | p.in_exposed_t)).any() for p in pools)
chk("Fig2", "half B is in no pool (pools.csv); grid shows half-B cells empty in every row", ok_b)
ok_a = all(((p.in_exposed_t) <= p.test).all() and not (p.in_exposed_t & (p.in_common | p.in_extra_tr)).any() for p in pools)
chk("Fig2", "half A = substituted test patients, disjoint from training groups", ok_a)
ok_ex = all(not (p.in_extra_tr & p.test).any() and not (p.in_common & p.test).any() for p in pools)
chk("Fig2", "common and extra sets are training patients only", ok_ex)
# shuffled pairing: derangement within half A (rule of code/ft_common.shuffle_permutation, re-derived)
der_ok = True
for k, p in enumerate(pools):
    sub = np.flatnonzero(p.in_exposed_t.to_numpy())
    for seed in (1234, 1235, 1236):
        prng = np.random.default_rng(10_000 + 100 * k + seed)
        while True:
            perm = prng.permutation(len(sub))
            if not (perm == np.arange(len(sub))).any():
                break
        der_ok &= set(sub[perm]) == set(sub) and not (sub[perm] == sub).any()
src = (PROJ / "code/ft_common.py").read_text()
chk("Fig2", "shuffled: each half-A slide gets RNA of another half-A patient (derangement, no fixed point; folds 0-4, seeds 1234-1236)",
    der_ok and "derangement of RNA among the substituted" in src and "another half-A patient" in TXT["Fig2"])
grid = {"dis": {0, 1}, "exp": {0, 3}, "shu": {0, 3}}
_, c2 = load(FIGS["Fig2"])
for arm, filled in grid.items():
    got = {i for i in range(5) if plain(c2[f"c_{arm}{i}"].get("value"))}
    chk("Fig2", f"{arm} row: filled columns {sorted(filled)} (pool_members rule)", got == filled, sorted(got))
chk("Fig2", "shuffled half-A cell says another patient's RNA and uses the double-border state; exposed half-A says own RNA",
    "another" in plain(c2["c_shu3"].get("value")) and "double=1" in c2["c_shu3"].get("style") and "own RNA" in plain(c2["c_exp3"].get("value")))
for s in ["disjoint − exposed (primary): the last m places hold extra training patients vs. half A with its own RNA",
          "shuffled − exposed: same patients, same slides, same RNA values; only the slide–RNA pairing of half A differs",
          "disjoint − shuffled: pool composition and mispaired half-A slides both differ (read in advance as close to 0)",
          "DiD(X − Y) = [MSE(X, half A) − MSE(Y, half A)] − [MSE(X, half B) − MSE(Y, half B)]"]:
    chk("Fig2", f"contrast text verbatim from the approved Fig. 2: {s[:45]}...", s in TXT["Fig2"])
tikz2 = re.sub(r"\s+", " ", (M / "figures/fig2_design.tex").read_text())
chk("Fig2", "DiD definition identical to the approved TikZ Fig. 2", "DiD(X $-$ Y) = [MSE(X, half A) $-$ MSE(Y, half A)] $-$ [MSE(X, half B) $-$ MSE(Y, half B)]" in tikz2)

# ---------- Fig. 1 connectors: source -> target, direction and style
_, c1 = load(FIGS["Fig1"])
E = {e.get("id"): (e.get("source"), e.get("target"), style(e)) for e in c1.values() if e.get("edge") == "1" and e.get("source")}
kind = lambda st: "exposure" if st.get("dashPattern") == "1 2" else ("target" if st.get("dashed") == "1" else "data")
EXPECT = {"e_cl_tr": ("cl", "tr", "data"), "e_tr_tg": ("tr", "tg", "data"), "e_rtr_tr": ("rtr", "tr", "data"), "e_rev_tr": ("rev", "tr", "data"),
          "e_he_te": ("he", "te", "data"), "e_te_ret": ("te", "sRet", "data"), "e_te_rel": ("te", "sRel", "data"), "e_te_mean": ("te", "sMean", "data"),
          "e_rtr_ret": ("rtr", "sRet", "data"), "e_rev_ret": ("rev", "sRet", "exposure"), "e_rep_ds": ("rep", "ds", "data"),
          "e_ds_sc": ("ds", "sc", "data"), "e_cov_ds": ("cov", "ds", "data"), "e_tg_j": ("tg", "jT", "target"),
          "e_j_ds": ("jT", "ds", "target"), "e_j_sc": ("jT", "sc", "target")}
chk("Fig1", "connector set equals the intended design (16 connectors)", set(E) == set(EXPECT), sorted(set(E) ^ set(EXPECT)))
for eid, (s, t, kd) in EXPECT.items():
    if eid in E:
        s_, t_, st = E[eid]
        arrow = st.get("endArrow") != "none"
        chk("Fig1", f"{eid}: {s} -> {t}, {kd} style, arrowhead at {t}" + (" (no head: into junction)" if eid == "e_tg_j" else ""),
            (s_, t_) == (s, t) and kind(st) == kd and (arrow == (eid != "e_tg_j")), (s_, t_, kind(st)))
into = lambda t: {s for s, t_, _ in E.values() if t_ == t}
chk("Fig1", "RNA reaches only the retrained encoder (no RNA connector into released, mean or the container)",
    not ({"rtr", "rev"} & (into("sRel") | into("sMean") | into("rep"))) and {"rtr", "rev"} <= into("sRet"))
chk("Fig1", "the three representations are alternatives: no connector between sRet, sRel, sMean",
    not any(s in {"sRet", "sRel", "sMean"} and t in {"sRet", "sRel", "sMean"} for s, t, _ in E.values()))
chk("Fig1", "'Error on the held-out fold' has no outgoing connector (scoring is terminal)", not any(s == "sc" for s, _, _ in E.values()))
geo = lambda cid: c1[cid].find("mxGeometry")
gx = lambda cid: (float(geo(cid).get("x")) / K, float(geo(cid).get("y")) / K, float(geo(cid).get("width")) / K, float(geo(cid).get("height")) / K)
pts = lambda eid: [(float(p.get("x")) / K, float(p.get("y")) / K) for p in c1[eid].find("mxGeometry").iter("mxPoint")]
xtr, xho = pts("e_j_ds")[0][0], pts("e_j_sc")[-1][0]
lt, lh = gx("lTrain"), gx("lHeld")
chk("Fig1", "held-out targets never enter fitting: the held-out branch (x = %.0f mm) ends at the error box; the branch into the downstream ridge (x = %.0f mm) is the one labelled 'training-fold targets'" % (xho, xtr),
    E["e_j_sc"][1] == "sc" and E["e_j_ds"][1] == "ds" and abs(lt[0] - xtr) < 2.5 and abs((lh[0] + lh[2]) - xho) < 2.5
    and "training-fold targets" in plain(c1["lTrain"].get("value")) and "held-out-fold targets" in plain(c1["lHeld"].get("value")))
lab = {"lUNI2": "e_te_ret", "lUNIa": "e_te_rel", "lUNIb": "e_te_mean"}
chk("Fig1", "tile labels: 'UNI or UNI2-h' on the arrow to the retrained encoder; 'UNI' on the arrows to released and mean",
    plain(c1["lUNI2"].get("value")) == "UNI or UNI2-h" and plain(c1["lUNIa"].get("value")) == "UNI" and plain(c1["lUNIb"].get("value")) == "UNI")
for q in ["How stable are RNA-derived surrogate targets, and how concentrated is their variation?",
          "What does histology add beyond clinical and molecular covariates?",
          "How do patient substitution and slide–RNA pairing change evaluation scores?"]:
    chk("Fig1", f"RQ wording verbatim: {q[:40]}...", q in TXT["Fig1"])
for s in ["Training patients' tumour RNA", "Evaluation patients' tumour RNA", "all three pools", "exposed (own RNA) and shuffled (another half-A patient's RNA) pools only",
          "Released TANGLE checkpoint (UNI tiles)", "(UNI or UNI2-h tiles)", "Mean of UNI tile features", "no slide-level pretraining",
          "fit on targets of the four training folds", "held-out fold", "data / features", "target flow", "evaluation-patient RNA (RQ3)"]:
    chk("Fig1", f"text present: {s}", s in TXT["Fig1"])

# ---------- rendered previews (diagrams.net viewer): text >= 7 pt, page 190 mm, no overlapping text lines
for fg, fn in FIGS.items():
    pdf = H / "previews" / (Path(fn).stem + ".pdf")
    info = subprocess.run(["mutool", "info", str(pdf)], capture_output=True, text=True).stdout
    mb = re.search(r"\[ *0 0 ([\d.]+) ([\d.]+) *\]", info)
    chk(fg, "preview PDF: 1 page, 190 mm wide", "Pages: 1" in info and abs(float(mb[1]) / 72 * 25.4 - 190) < 0.3, f"{float(mb[1]) / 72 * 25.4:.1f} x {float(mb[2]) / 72 * 25.4:.1f} mm")
    st = subprocess.run(["mutool", "draw", "-F", "stext", "-o", "-", str(pdf)], capture_output=True, text=True).stdout
    sz = [float(x) for x in re.findall(r'<font name="[^"]*" size="([\d.]+)"', st)]
    chk(fg, "preview PDF: every text span >= 7 pt at 190 mm", min(sz) >= 6.99, f"min {min(sz):.2f} pt, max {max(sz):.2f} pt")
    fonts = subprocess.run(["mutool", "info", "-F", str(pdf)], capture_output=True, text=True).stdout
    chk(fg, "preview PDF: fonts embedded, no Type 3", "Type3" not in fonts and (fn_ := re.findall(r"(?:Type0|Type1|TrueType|Type3|CIDFontType\d)\s+'([^']+)'", fonts)) != [] and all("+" in n for n in fn_), fn_)
    lines = []
    for lm in re.finditer(r'<line bbox="([-\d. ]+)"[^>]*>(.*?)</line>', st, re.S):
        bb = [float(x) for x in lm.group(1).split()]; t = "".join(re.findall(r'c="([^"]*)"', lm.group(2)))
        h = bb[3] - bb[1]
        if t.strip(): lines.append(([bb[0], bb[1] + 0.3 * h, bb[2], bb[3] - 0.3 * h], t.strip()))
    ov = [(a[1][:25], b[1][:25]) for a, b in combinations(lines, 2)
          if min(a[0][2], b[0][2]) - max(a[0][0], b[0][0]) > 0.5 and min(a[0][3], b[0][3]) - max(a[0][1], b[0][1]) > 0.5]
    chk(fg, "preview PDF: no overlapping text lines", not ov, ov[:5])
    rt = re.sub(r"\s+", " ", subprocess.run(["mutool", "draw", "-F", "txt", "-o", "-", str(pdf)], capture_output=True, text=True).stdout)
    key = ["295 drugs", "868 of", "735"] if fg == "Fig1" else ["628–632", "103–107", "102–111", "103–108", "735"]
    chk(fg, "preview PDF: rendered text contains the key numbers", all(k in rt for k in key), key)

(H / "validation.json").write_text(json.dumps(R, indent=1, ensure_ascii=False) + "\n")
bad = [r for r in R if not r["pass"]]
print(f"{len(R) - len(bad)}/{len(R)} checks pass")
for r in bad: print("FAIL", r["figure"], r["check"], r["detail"])
