#!/usr/bin/env bash
# Run the RQ1 pipeline end to end for one drug screen, one step after another.
#   RQ1_SCREEN=gdsc1 code/run_rq1.sh        # GDSC1 as a separate screen
#   code/run_rq1.sh                         # GDSC2 (primary)
#   code/run_rq1.sh 3                       # start from step 3 (steps: 1 2 3 3r 4 4m 5a 5b 5c 5d)
# Logs go to work/rq1_<screen>_<step>.log; the script stops at the first failure.
set -euo pipefail
cd "$(dirname "$0")/.."
SCREEN="${RQ1_SCREEN:-gdsc2}"
PY=.venv/bin/python
STEPS=(1 2 3 3r 4 4m 5a 5b 5c 5d)
START="${1:-1}"
started=0
for s in "${STEPS[@]}"; do
  [[ "$s" == "$START" ]] && started=1
  [[ $started == 0 ]] && continue
  case "$s" in
    1)  cmd="$PY code/rq1_01_celllines.py" ;;
    2)  cmd="$PY code/rq1_02_preprocess.py" ;;
    3)  cmd="$PY code/rq1_03_validate_celllines.py" ;;
    3r) cmd="$PY code/rq1_03_validate_celllines.py --response residual" ;;
    4)  cmd="$PY code/rq1_04_targets.py --panel sanger" ;;
    4m) cmd="$PY code/rq1_04_targets.py --panel merged" ;;
    5a) cmd="$PY code/rq1_05a_audit.py" ;;
    5b) cmd="$PY code/rq1_05b_stability.py" ;;
    5c) cmd="$PY code/rq1_05c_covariates.py" ;;
    5d) cmd="$PY code/rq1_05d_sensitivity.py" ;;
  esac
  log="work/rq1_${SCREEN}_${s}.log"
  t0=$(date +%s)
  echo "[$(date +%H:%M:%S)] ${SCREEN} step ${s}: start"
  RQ1_SCREEN="$SCREEN" $cmd > "$log" 2>&1 || { echo "[$(date +%H:%M:%S)] ${SCREEN} step ${s}: FAILED (see $log)"; exit 1; }
  echo "[$(date +%H:%M:%S)] ${SCREEN} step ${s}: done in $(( $(date +%s) - t0 ))s"
done
echo "${SCREEN}: all steps done"
