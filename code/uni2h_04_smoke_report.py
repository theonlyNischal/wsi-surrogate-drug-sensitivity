#!/usr/bin/env python
"""
UNI2-h smoke test, report material (senior's step 5, 27 Nov 2026). Technical only.

Run:  python -I code/uni2h_04_smoke_report.py

Reads the single UNI2-h encoder (outputs/e4_uni2h/fold1/disjoint_s1234_minmax/) and, as a technical
reference for the training curves only, the matching UNI encoder (outputs/e4/fold1/disjoint_s1234_minmax/).
Checks that the saved checkpoint reloads and reproduces the stored embeddings for a few slides (CPU).
No downstream drug evaluation is run: one encoder says nothing about whether the exposure effect replicates.

Writes outputs/e4_uni2h/smoke_report/: summary.json, training_curves.png
"""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e4_03_pretrain import ABMIL  # noqa: E402

PROJ = Path(__file__).resolve().parents[1]
RUN = PROJ / "outputs/e4_uni2h/fold1/disjoint_s1234_minmax"
REF = PROJ / "outputs/e4/fold1/disjoint_s1234_minmax"
OUT = PROJ / "outputs/e4_uni2h/smoke_report"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta, ref = json.loads((RUN / "run_meta.json").read_text()), json.loads((REF / "run_meta.json").read_text())
    log, rlog = pd.read_csv(RUN / "train_log.csv"), pd.read_csv(REF / "train_log.csv")

    # checkpoint reload on CPU: re-embed 3 slides in fp32 and compare with the stored (bf16) embeddings
    m = ABMIL(d_in=1536); m.load_state_dict(torch.load(RUN / "model_best_rank.pt", map_location="cpu")); m.eval()
    tiles = np.load(PROJ / "outputs/e4_uni2h/cache/tiles_fp16.npy", mmap_mode="r")
    idx = pd.read_csv(PROJ / "outputs/e4_uni2h/cache/index.csv")
    emb = pd.read_csv(RUN / "embeddings.csv")
    cos = []
    for i in [0, 500, 1051]:
        with torch.no_grad():
            e = m(torch.from_numpy(np.array(tiles[i, : idx.n_cached[i]], np.float32))[None])[0].numpy()
        s = emb.iloc[i, 1:].to_numpy(float)
        cos.append(float(e @ s / np.linalg.norm(e) / np.linalg.norm(s)))
    E = emb.iloc[:, 1:].to_numpy()

    keys = ["pool_size", "n_test_in_pool", "steps_per_epoch", "best_rank_epoch", "best_rank", "final_loss",
            "sec_per_epoch_median", "peak_gpu_gb", "runtime_s", "er_auc"]
    summary = {"uni2h": {k: meta[k] for k in keys} | {"code": meta["code"], "pools_sha256": meta["pools_sha256"],
                                                      "original_pools_sha256": meta["original_pools_sha256"],
                                                      "rna_sha256": meta["rna_sha256"],
                                                      "cache_tiles_sha256": meta["cache_meta"]["tiles_sha256"]},
               "uni_reference": {k: ref[k] for k in keys if k in ref},
               "checks": {"losses_finite": bool(np.isfinite(log.loss).all()),
                          "embeddings_finite": bool(np.isfinite(E).all()),
                          "embedding_sd_min": float(E.std(0).min()),
                          "reload_cpu_fp32_vs_stored_cosine": cos,
                          "pools_identical_to_original": meta["pools_sha256"] == meta["original_pools_sha256"],
                          "no_test_patient_in_pool": meta["n_test_in_pool"] == 0}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), constrained_layout=True)
    for d, lab, c in [(rlog, "UNI (original)", "#7f7f7f"), (log, "UNI2-h (smoke test)", "#1f77b4")]:
        ax[0].plot(d.epoch, d.loss, lw=2, color=c, label=lab)
        ax[1].plot(d.epoch, d.train_rank, lw=2, color=c, label=lab)
    for a, b in [(meta, "#1f77b4"), (ref, "#7f7f7f")]:
        ax[1].axvline(a["best_rank_epoch"], color=b, ls=":", lw=1)
    ax[0].set(xlabel="epoch", ylabel="training loss (symmetric InfoNCE)", yscale="log")
    ax[1].set(xlabel="epoch", ylabel="smooth rank of training embeddings")
    ax[1].legend(frameon=False)
    fig.suptitle("Fold 1, disjoint arm, seed 1234, min-max RNA (dotted: selected checkpoint)", fontsize=9)
    fig.savefig(OUT / "training_curves.png", dpi=150)


if __name__ == "__main__":
    main()
