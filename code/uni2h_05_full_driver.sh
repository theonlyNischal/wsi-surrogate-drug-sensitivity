#!/usr/bin/env bash
# UNI2-h replication of E4 (RQ3): the frozen 45-encoder sweep (supervisor approval and senior's
# conditions, 27 Nov 2026; protocol in PROGRESS.md and reports/review/uni2h_replication_protocol.md).
#
#   bash code/uni2h_05_full_driver.sh            (from the project root; run under systemd-run)
#
# 5 folds x 3 seeds (1234-1236) x 3 arms (disjoint, exposed, exposed_shuffled), min-max RNA,
# original allocations (byte copies in outputs/e4_uni2h/fold<k>/pools.csv), original recipe,
# e4_03_pretrain.py --features uni2h. Same order as the original E4 driver: disjoint and exposed
# seed by seed, then the shuffled control. The fold-1 disjoint seed-1234 encoder is retrained here;
# the smoke-test run is kept separately in outputs/e4_uni2h/smoke_test/ and is not used.
#
# Accounting (senior's requirement 3): every attempt is logged in outputs/e4_uni2h/full_driver.log.
# A completed run (run_meta.json present) is skipped. A run whose directory exists WITHOUT
# run_meta.json (failed or interrupted) is NOT retried automatically: it is logged as BLOCKED and
# needs a documented recovery (PROGRESS.md) before its directory is moved aside and the driver restarted.
# No code under code/ may be edited while the sweep runs (each run records the commit and a dirty flag).
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
EXP=outputs/e4_uni2h
LOG=$EXP/full_driver.log
mkdir -p "$EXP"
echo "$(date '+%F %T') driver start, commit $(git rev-parse --short HEAD)" >> "$LOG"

run() {  # fold arm seed
  local f=$1 arm=$2 seed=$3
  local dir="$EXP/fold$f/${arm}_s${seed}_minmax"
  if [ -f "$dir/run_meta.json" ]; then
    echo "$(date '+%F %T') skip    fold$f $arm s$seed (complete)" >> "$LOG"; return 0
  fi
  if [ -e "$dir" ]; then
    echo "$(date '+%F %T') BLOCKED fold$f $arm s$seed (incomplete directory; document recovery first)" >> "$LOG"; return 0
  fi
  echo "$(date '+%F %T') start   fold$f $arm s$seed" >> "$LOG"
  mkdir -p "$EXP/fold$f"
  if $PY -I code/e4_03_pretrain.py --features uni2h --exp-dir "$EXP" --fold "$f" --arm "$arm" \
        --seed "$seed" --rna minmax > "$dir.log" 2>&1; then
    echo "$(date '+%F %T') done    fold$f $arm s$seed" >> "$LOG"
  else
    echo "$(date '+%F %T') FAIL    fold$f $arm s$seed (exit $?; see $dir.log)" >> "$LOG"
  fi
}

for seed in 1234 1235 1236; do
  for f in 0 1 2 3 4; do
    run "$f" disjoint "$seed"
    run "$f" exposed "$seed"
  done
done
for seed in 1234 1235 1236; do
  for f in 0 1 2 3 4; do run "$f" exposed_shuffled "$seed"; done
done
echo "$(date '+%F %T') ALL DONE" >> "$LOG"
