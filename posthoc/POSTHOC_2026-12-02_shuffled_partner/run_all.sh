#!/usr/bin/env bash
# POST-HOC pipeline (PROTOCOL.md + Amendments 1-2). CPU only, locked thread environment; stops at the first failed gate.
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
D=posthoc/POSTHOC_2026-12-02_shuffled_partner; PY=.venv/bin/python
$PY -I $D/tests/test_posthoc.py     # T0-T8 (synthetic + identities + derangement hashes)
$PY -I $D/ph01_predictions.py | grep -v '^fold [0-4]:'   # parity gate G1-G3
$PY -I $D/ph02_partners.py          # mapping gate M1-M3
$PY -I $D/ph03_diagnostic_A.py
$PY -I $D/ph04_diagnostic_B.py
$PY -I $D/ph05_report.py
echo "POST-HOC PIPELINE COMPLETE"
