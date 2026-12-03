#!/usr/bin/env python
"""
E3 Step 1 -- TANGLE slide embeddings for the TCGA-BRCA analysis cohort (proposal §8.3, §7.4).

Run:  python code/e3_01_tangle_embeddings.py

The released TANGLE BRCA checkpoint (Jaume et al. 2024; UNI tile features) holds a slide
encoder (wsi_embedder) and an RNA encoder. Only the slide encoder is used:

  pre_attn   Linear(1024,1024) -> LayerNorm -> GELU -> Dropout
             -> Linear(1024,1024) -> LayerNorm -> GELU -> Dropout
  attn       gated attention (tanh x sigmoid branches, hidden 768) -> one score per tile
  slide      softmax over tiles; attention-weighted sum of pre_attn outputs (1024 values)

All tiles of a slide are used (no sampling), in eval mode.

Reimplementation check: the checkpoint folder ships the authors' own embeddings of 1,058
BCNB slides. The script re-embeds them from the UNI BCNB features and stops unless every
slide matches (max |difference| < 1e-4). With ReLU instead of GELU the match fails
(correlation ~0.985), so the check is sensitive to the architecture.

Exposure: TANGLE BRCA was pretrained on TCGA-BRCA slide-RNA pairs. `in_tangle_rna`
(manifest) marks the 868 of 1,052 patients in that set. The released checkpoint is a
protocol reference only (proposal §8.4); the exposure contrast itself is E4.

Sanity check (descriptive): ER status from the embeddings with logistic regression on the
5 patient folds (out-of-fold AUC), overall and by exposure group.

Writes to outputs/e3/step1/:
  tangle_tcga_embeddings.csv   1,052 rows: patient_id, slide, n_tiles, in_tangle_rna, e0..e1023
  step1_meta.json              checkpoint sha256, reference check, sanity check, code version
"""

import hashlib, json, pickle, subprocess, sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJ = Path(__file__).resolve().parents[1]
CKPT = PROJ / "data/dstore/04_checkpoints/tangle_brca_lr0.0001_epochs100_bs64_tokensize2048_temperature0.01_uni"
UNI_TCGA = PROJ / "data/fast/uni_tcga"
UNI_BCNB = PROJ / "data/dstore/02_features/uni_bcnb"
MANIFEST = PROJ / "manifests/patient_manifest.csv"
FOLDS = PROJ / "manifests/patient_folds.csv"
COVARIATES = PROJ / "manifests/patient_covariates.csv"
OUT = PROJ / "outputs/e3/step1"
DIM, HIDDEN, TOL = 1024, 768, 1e-4


def code_version():
    def git(*a):
        return subprocess.run(["git", *a], cwd=PROJ, capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", "code"))}


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


class GatedAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention_a = nn.Sequential(nn.Linear(DIM, HIDDEN), nn.Tanh())
        self.attention_b = nn.Sequential(nn.Linear(DIM, HIDDEN), nn.Sigmoid())
        self.attention_c = nn.Linear(HIDDEN, 1)

    def forward(self, x):
        return self.attention_c(self.attention_a(x) * self.attention_b(x))


class SlideEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre_attn = nn.Sequential(nn.Linear(DIM, DIM), nn.LayerNorm(DIM), nn.GELU(), nn.Dropout(0),
                                      nn.Linear(DIM, DIM), nn.LayerNorm(DIM), nn.GELU(), nn.Dropout(0))
        self.attn = GatedAttention()

    @torch.no_grad()
    def forward(self, tiles):                      # tiles: (n_tiles, 1024)
        h = self.pre_attn(tiles)
        a = torch.softmax(self.attn(h).squeeze(-1), dim=0)
        return (a[:, None] * h).sum(0)


def load_encoder():
    sd = torch.load(CKPT / "model.pt", map_location="cpu")
    enc = SlideEncoder()
    enc.load_state_dict({k.removeprefix("wsi_embedder."): v for k, v in sd.items()
                         if k.startswith("wsi_embedder.")})
    return enc.eval()


def reference_check(enc):
    ref = pickle.load(open(CKPT / "bcnb_results_dict.pkl", "rb"))
    diffs = []
    for sid, r in zip(ref["slide_ids"], ref["embeds"]):
        with h5py.File(UNI_BCNB / f"{sid}.h5", "r") as f:
            x = torch.from_numpy(np.asarray(f["features"])).float().squeeze(0)
        diffs.append(float(np.abs(enc(x).numpy() - r).max()))
    diffs = np.array(diffs)
    out = {"n_slides": len(diffs), "max_abs_diff": float(diffs.max()),
           "n_over_tol": int((diffs > TOL).sum()), "tol": TOL}
    if out["n_over_tol"]:
        sys.exit(f"Reference check failed: {out}")
    return out


def er_sanity(emb):
    d = emb.merge(pd.read_csv(FOLDS)[["patient_id", "fold"]], on="patient_id") \
           .merge(pd.read_csv(COVARIATES)[["patient_id", "er"]], on="patient_id")
    d = d[d.er.isin(["Positive", "Negative"])].reset_index(drop=True)
    X, y = d.filter(regex=r"^e\d+$").to_numpy(), (d.er == "Positive").to_numpy().astype(int)
    p = np.full(len(d), np.nan)
    for k in sorted(d.fold.unique()):
        tr, te = d.fold != k, d.fold == k
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=5000))
        p[te] = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    res = {"n": len(d), "n_er_pos": int(y.sum()), "auc_all": round(roc_auc_score(y, p), 4)}
    for name, g in [("exposed", d.in_tangle_rna), ("unexposed", ~d.in_tangle_rna)]:
        res[f"auc_{name}"] = round(roc_auc_score(y[g], p[g]), 4)
        res[f"n_{name}"] = int(g.sum())
    return res


def main():
    torch.set_num_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)
    enc = load_encoder()
    meta = {"code": code_version(), "checkpoint": str(CKPT.relative_to(PROJ)),
            "checkpoint_sha256": sha256(CKPT / "model.pt"),
            "architecture": "pre_attn (Linear-LN-GELU x2) + gated attention 768; softmax pooling"}
    meta["reference_check_bcnb"] = reference_check(enc)
    print("reference check:", meta["reference_check_bcnb"])

    m = pd.read_csv(MANIFEST)
    m = m[m.has_slide].reset_index(drop=True)
    rows = []
    for r in m.itertuples():
        x = torch.load(UNI_TCGA / r.chosen_slide, map_location="cpu").float()
        rows.append(enc(x).numpy())
    emb = pd.DataFrame(np.vstack(rows), columns=[f"e{i}" for i in range(DIM)])
    emb.insert(0, "in_tangle_rna", m.in_tangle_rna.astype(bool).to_numpy())
    emb.insert(0, "n_tiles", m.chosen_slide_n_tiles.to_numpy())
    emb.insert(0, "slide", m.chosen_slide.str.removesuffix(".pt").to_numpy())
    emb.insert(0, "patient_id", m.patient_id.to_numpy())
    emb.to_csv(OUT / "tangle_tcga_embeddings.csv", index=False, float_format="%.6g")

    meta["n_patients"] = len(emb)
    meta["n_exposed"] = int(emb.in_tangle_rna.sum())
    meta["er_sanity"] = er_sanity(emb)
    print("ER sanity:", meta["er_sanity"])
    (OUT / "step1_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
