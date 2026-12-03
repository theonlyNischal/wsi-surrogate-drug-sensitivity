#!/usr/bin/env python
"""
UNI2-h replication: run-integrity accounting for the frozen 45-encoder sweep (senior's requirements
1 and 3, 27 Nov 2026). Reads only; no training, no downstream evaluation.

Run:  python -I code/uni2h_06_integrity.py --frozen <commit>

For each of the 45 scheduled runs (5 folds x seeds 1234-1236 x disjoint/exposed/exposed_shuffled, min-max):
  status        complete / incomplete (directory without run_meta) / missing
  provenance    features uni2h, input_dim 1536, recorded commit == --frozen and not dirty, exp_dir,
                pools SHA-256 == the original outputs/e4/fold<k>/pools.csv, cache SHA-256 == the frozen
                cache, RNA file and its SHA-256 == the original fold file
  allocation    pool size 735; test patients in pool: 0 (disjoint), |half A| (exposed, shuffled);
                shuffled runs: perm_seed 10000 + 100k + seed, no fixed point
  training      100 epochs, all losses finite, selected epoch, final loss, s/epoch, peak GPU, runtime
  embeddings    1,052 rows in cache order, finite, minimum per-dimension SD
Also tallies every attempt in outputs/e4_uni2h/full_driver.log (start / done / FAIL / BLOCKED).

Writes outputs/e4_uni2h/integrity/: runs.csv, summary.json
"""
import argparse, hashlib, json, re
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parents[1]
EXP, E4 = PROJ / "outputs/e4_uni2h", PROJ / "outputs/e4"
OUT = EXP / "integrity"
ARMS, SEEDS, FOLDS = ["disjoint", "exposed", "exposed_shuffled"], [1234, 1235, 1236], range(5)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", required=True, help="frozen code commit (short hash)")
    frozen = ap.parse_args().frozen
    cache_sha = json.loads((EXP / "cache/cache_meta.json").read_text())["tiles_sha256"]
    index = pd.read_csv(EXP / "cache/index.csv")
    rna_sha = {f: sha(E4 / f"fold{f}/rna_minmax.npy") for f in FOLDS}
    rows = []
    for f in FOLDS:
        orig_pools = sha(E4 / f"fold{f}/pools.csv")
        pools = pd.read_csv(EXP / f"fold{f}/pools.csv")
        n_a = int(pools.in_exposed_t.sum())
        for arm in ARMS:
            for s in SEEDS:
                d = EXP / f"fold{f}/{arm}_s{s}_minmax"
                r = {"fold": f, "arm": arm, "seed": s,
                     "status": "complete" if (d / "run_meta.json").exists() else ("incomplete" if d.exists() else "missing")}
                if r["status"] == "complete":
                    m = json.loads((d / "run_meta.json").read_text())
                    log = pd.read_csv(d / "train_log.csv")
                    emb = pd.read_csv(d / "embeddings.csv")
                    E = emb.iloc[:, 1:].to_numpy()
                    want_test = 0 if arm == "disjoint" else n_a
                    shuffle_ok = True
                    if arm == "exposed_shuffled":
                        sh = m["shuffle"] or {}
                        shuffle_ok = sh.get("perm_seed") == 10_000 + 100 * f + s and sh.get("fixed_points") == 0 \
                            and sh.get("n_shuffled") == n_a
                    checks = {
                        "provenance_ok": m.get("features") == "uni2h" and m.get("input_dim") == 1536
                        and m["code"]["commit"] == frozen and not m["code"]["dirty"]
                        and (PROJ / m["exp_dir"]).resolve() == EXP.resolve()
                        and m["pools_sha256"] == orig_pools == m["original_pools_sha256"]
                        and m["cache_meta"]["tiles_sha256"] == cache_sha
                        and m["rna_file"] == f"outputs/e4/fold{f}/rna_minmax.npy" and m["rna_sha256"] == rna_sha[f],
                        "allocation_ok": m["pool_size"] == 735 and m["n_test_in_pool"] == want_test and shuffle_ok,
                        "training_ok": m["epochs"] == 100 and len(log) == 100 and bool(np.isfinite(log.loss).all()),
                        "embeddings_ok": len(emb) == len(index) and bool((emb.patient_id == index.patient_id).all())
                        and bool(np.isfinite(E).all())}
                    r |= checks | {"all_ok": all(checks.values()), "commit": m["code"]["commit"],
                                   "dirty": m["code"]["dirty"], "n_test_in_pool": m["n_test_in_pool"],
                                   "best_rank_epoch": m["best_rank_epoch"], "best_rank": m["best_rank"],
                                   "final_loss": m["final_loss"], "sec_per_epoch": m["sec_per_epoch_median"],
                                   "peak_gpu_gb": m["peak_gpu_gb"], "runtime_s": m["runtime_s"],
                                   "er_auc_test": m["er_auc"]["test"], "emb_sd_min": float(E.std(0).min())}
                rows.append(r)
    runs = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    runs.to_csv(OUT / "runs.csv", index=False)

    events = {}
    log_file = EXP / "full_driver.log"
    if log_file.exists():
        for line in log_file.read_text().splitlines():
            m = re.match(r"\S+ \S+ (start|done|FAIL|BLOCKED|skip)\s", line)
            if m:
                events[m.group(1)] = events.get(m.group(1), 0) + 1
    comp = runs[runs.status == "complete"]
    summary = {"frozen_commit": frozen, "cache_sha256": cache_sha, "scheduled": len(runs),
               "status": runs.status.value_counts().to_dict(), "all_checks_pass": int(comp.all_ok.sum()) if len(comp) else 0,
               "driver_log_events": events,
               "runtime_h_total": round(float(comp.runtime_s.sum()) / 3600, 2) if len(comp) else 0,
               "peak_gpu_gb_max": float(comp.peak_gpu_gb.max()) if len(comp) else None,
               "best_rank_epoch_range": [int(comp.best_rank_epoch.min()), int(comp.best_rank_epoch.max())] if len(comp) else None}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(runs.to_string(index=False)); print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
