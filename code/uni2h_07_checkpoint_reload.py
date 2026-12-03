#!/usr/bin/env python
"""
UNI2-h replication: checkpoint reload check for all 45 runs (supervisor's step 1, 27 Nov 2026).
Read-only on the runs; no training, no downstream evaluation. Run after the sweep, before the analysis.

Run:  python -I code/uni2h_07_checkpoint_reload.py

For each scheduled run (5 folds x seeds 1234-1236 x disjoint/exposed/exposed_shuffled, min-max):
load model_best_rank.pt into a fresh ABMIL(d_in=1536) (strict state-dict load), embed a fixed set of
64 slides (every 16th cache row, plus the last) with all their cached tiles, exactly as e4_03 embeds
(eval mode, bf16 autocast, GPU), and compare with the stored embeddings.csv rows (written at 6
significant digits). Also checks that model_last.pt loads.
Pass rule (fixed before running): strict load succeeds for both files, all re-embedded values finite,
and cosine similarity to the stored row >= 0.9999 for every checked slide.

Writes outputs/e4_uni2h/integrity/checkpoint_reload.csv and checkpoint_reload_summary.json
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e4_03_pretrain import ABMIL  # noqa: E402

PROJ = Path(__file__).resolve().parents[1]
EXP = PROJ / "outputs/e4_uni2h"
OUT = EXP / "integrity"
ARMS, SEEDS, FOLDS = ["disjoint", "exposed", "exposed_shuffled"], [1234, 1235, 1236], range(5)
COS_MIN = 0.9999


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    tiles = np.load(EXP / "cache/tiles_fp16.npy", mmap_mode="r")
    index = pd.read_csv(EXP / "cache/index.csv")
    rows_chk = sorted(set(range(0, len(index), 16)) | {len(index) - 1})
    X = {i: torch.from_numpy(np.array(tiles[i, : index.n_cached[i]])) for i in rows_chk}
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=True)
    res = []
    for f in FOLDS:
        for arm in ARMS:
            for s in SEEDS:
                d = EXP / f"fold{f}/{arm}_s{s}_minmax"
                r = {"fold": f, "arm": arm, "seed": s}
                try:
                    m = ABMIL(d_in=1536).to(dev)
                    m.load_state_dict(torch.load(d / "model_best_rank.pt", map_location=dev), strict=True)
                    ABMIL(d_in=1536).load_state_dict(torch.load(d / "model_last.pt", map_location="cpu"), strict=True)
                    m.eval()
                    stored = pd.read_csv(d / "embeddings.csv").iloc[rows_chk, 1:].to_numpy(float)
                    with torch.no_grad(), torch.autocast(**amp):
                        E = np.vstack([m(X[i].to(dev)[None]).float().cpu().numpy() for i in rows_chk])
                    cos = (E * stored).sum(1) / np.linalg.norm(E, axis=1) / np.linalg.norm(stored, axis=1)
                    r |= {"loaded": True, "finite": bool(np.isfinite(E).all()), "n_slides": len(rows_chk),
                          "cos_min": float(cos.min()), "max_abs_diff": float(np.abs(E - stored).max()),
                          "pass": bool(np.isfinite(E).all() and cos.min() >= COS_MIN)}
                except Exception as e:                                   # recorded, never hidden
                    r |= {"loaded": False, "error": repr(e)[:300], "pass": False}
                res.append(r)
                print(r, flush=True)
    df = pd.DataFrame(res)
    df.to_csv(OUT / "checkpoint_reload.csv", index=False)
    summ = {"runs": len(df), "pass": int(df["pass"].sum()), "cos_threshold": COS_MIN,
            "slides_per_run": len(rows_chk), "cos_min_overall": float(df.cos_min.min()) if "cos_min" in df else None,
            "all_pass": bool(df["pass"].all() and len(df) == 45)}
    (OUT / "checkpoint_reload_summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ, indent=2))
    sys.exit(0 if summ["all_pass"] else 1)


if __name__ == "__main__":
    main()
