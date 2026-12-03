"""
Shared RQ1 settings that depend on the drug screen.

The screen is chosen with the environment variable RQ1_SCREEN (default gdsc2):

  RQ1_SCREEN=gdsc2  primary: GDSC2, outputs in outputs/rq1/, manifests without suffix
  RQ1_SCREEN=gdsc1  GDSC1 as a separate screen (never merged with GDSC2, proposal §6.5):
                    outputs in outputs/rq1_gdsc1/, screen-specific manifests end in _gdsc1

Patient-side manifests (patient_manifest, patient_folds, patient_covariates) are shared.
"""

import os
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("WSI_DRUG_ROOT", "/mnt/d/WSI_DRUG"))

SCREEN = os.environ.get("RQ1_SCREEN", "gdsc2")
if SCREEN not in ("gdsc2", "gdsc1"):
    raise SystemExit(f"RQ1_SCREEN must be gdsc2 or gdsc1, not {SCREEN!r}")

OUTROOT = PROJ / ("outputs/rq1" if SCREEN == "gdsc2" else f"outputs/rq1_{SCREEN}")
MSUFFIX = "" if SCREEN == "gdsc2" else f"_{SCREEN}"

GDSC_FILE = ROOT / {"gdsc2": "01_raw/gdsc/GDSC2_fitted_dose_response_27Oct23.xlsx",
                    "gdsc1": "01_raw/gdsc1/GDSC1_fitted_dose_response_27Oct23.xlsx"}[SCREEN]

# breast label in the cancer-type column (GDSC2 CANCER_TYPE; GDSC1 TCGA_DESC, copied into CANCER_TYPE)
BREAST = {"gdsc2": "Breast Carcinoma", "gdsc1": "BRCA"}[SCREEN]
