#!/usr/bin/env bash
# E4 full run (plan fixed in PROGRESS.md, 2026-11-23). Resumable: a run is skipped when its
# run_meta.json exists, so the script can simply be started again after an interruption.
#
#   bash code/e4_06_full_driver.sh            (from the project root)
#
# Order: main min-max runs (seed by seed, so every completed seed is a full 5-fold set),
# then the shuffled-pair control, then the z-score sensitivity. Prerequisites: E4 Step 1 cache
# and E4 Step 2 for folds 0-4. Fold-0 seed-1234 runs from the pilot are reused (same code
# path; the shuffle option added later does not touch other arms).
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=outputs/e4/full_driver.log
mkdir -p outputs/e4

run() {  # fold arm seed rna
  local f=$1 arm=$2 seed=$3 rna=$4
  local dir="outputs/e4/fold$f/${arm}_s${seed}"
  [ "$rna" = minmax ] && dir="${dir}_minmax"
  if [ -f "$dir/run_meta.json" ]; then
    echo "$(date '+%F %T') skip  fold$f $arm s$seed $rna" >> "$LOG"; return 0
  fi
  echo "$(date '+%F %T') start fold$f $arm s$seed $rna" >> "$LOG"
  mkdir -p "$dir"
  if $PY code/e4_03_pretrain.py --fold "$f" --arm "$arm" --seed "$seed" --rna "$rna" > "$dir.log" 2>&1; then
    echo "$(date '+%F %T') done  fold$f $arm s$seed $rna" >> "$LOG"
  else
    echo "$(date '+%F %T') FAIL  fold$f $arm s$seed $rna (see $dir.log)" >> "$LOG"
  fi
}

for seed in 1234 1235 1236; do
  for f in 0 1 2 3 4; do
    run "$f" disjoint "$seed" minmax
    run "$f" exposed "$seed" minmax
  done
done
for seed in 1234 1235 1236; do
  for f in 0 1 2 3 4; do run "$f" exposed_shuffled "$seed" minmax; done
done
for f in 0 1 2 3 4; do
  run "$f" disjoint 1234 z
  run "$f" exposed 1234 z
done
echo "$(date '+%F %T') ALL DONE" >> "$LOG"
