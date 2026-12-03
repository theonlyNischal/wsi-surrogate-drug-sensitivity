#!/usr/bin/env bash
# E4 Step 9 -- pretraining runs for the allocation re-draws (approved 2026-11-23; plan in PROGRESS.md).
# 2 draws x 5 folds x 2 arms (disjoint, exposed), min-max RNA, pretraining seed 1234 = 20 runs.
# Pools from outputs/e4/redraw_<d>/ (E4 Step 8); RNA from the original fold directories.
# Resumable: a run is skipped when its run_meta.json exists. The original runs are never touched.
#
#   bash code/e4_09_redraw_driver.sh            (from the project root)
#
# Afterwards: e4_07 per draw (--exp-dir outputs/e4/redraw_<d> --runs seed1234
# --out outputs/e4/redraw_analysis/redraw_<d>), then code/e4_10_redraw_summary.py.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=outputs/e4/redraw_driver.log

for d in 1 2; do
  for f in 0 1 2 3 4; do
    [ -f "outputs/e4/redraw_$d/fold$f/pools.csv" ] || { echo "$(date '+%F %T') missing pools redraw_$d fold$f" >> "$LOG"; exit 1; }
    for arm in disjoint exposed; do
      dir="outputs/e4/redraw_$d/fold$f/${arm}_s1234_minmax"
      if [ -f "$dir/run_meta.json" ]; then
        echo "$(date '+%F %T') skip  redraw_$d fold$f $arm" >> "$LOG"; continue
      fi
      echo "$(date '+%F %T') start redraw_$d fold$f $arm" >> "$LOG"
      mkdir -p "$dir"
      if $PY code/e4_03_pretrain.py --fold "$f" --arm "$arm" --seed 1234 --rna minmax \
           --exp-dir "outputs/e4/redraw_$d" > "$dir.log" 2>&1; then
        echo "$(date '+%F %T') done  redraw_$d fold$f $arm" >> "$LOG"
      else
        echo "$(date '+%F %T') FAIL  redraw_$d fold$f $arm (see $dir.log)" >> "$LOG"
      fi
    done
  done
done
OMP_NUM_THREADS=8 $PY code/e4_07_pooled_analysis.py --runs seed1234 --out outputs/e4/redraw_analysis/original \
  > outputs/e4/redraw_analysis/original.log 2>&1 \
  && echo "$(date '+%F %T') analysed original (seed 1234)" >> "$LOG" || echo "$(date '+%F %T') FAIL analysis original" >> "$LOG"
for d in 1 2; do
  OMP_NUM_THREADS=8 $PY code/e4_07_pooled_analysis.py --exp-dir "outputs/e4/redraw_$d" --runs seed1234 \
    --out "outputs/e4/redraw_analysis/redraw_$d" > "outputs/e4/redraw_analysis/redraw_$d.log" 2>&1 \
    && echo "$(date '+%F %T') analysed redraw_$d" >> "$LOG" || echo "$(date '+%F %T') FAIL analysis redraw_$d" >> "$LOG"
done
$PY code/e4_10_redraw_summary.py > outputs/e4/redraw_analysis/summary.txt 2>&1 \
  && echo "$(date '+%F %T') summary written" >> "$LOG" || echo "$(date '+%F %T') FAIL summary" >> "$LOG"
echo "$(date '+%F %T') ALL DONE" >> "$LOG"
