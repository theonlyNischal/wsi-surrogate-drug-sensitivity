# Code for: Interpreting Histology-Based Surrogate Drug-Sensitivity Prediction: Label Reliability, Information Beyond Covariates, and Slide–RNA Pretraining Exposure

Analysis code for a study of histology-based surrogate drug-sensitivity prediction in TCGA-BRCA with GDSC2 drug response. The study has three parts:

- **RQ1:** reliability of the transferred labels.
- **RQ2:** what slide embeddings add beyond clinical and molecular covariates.
- **RQ3:** a controlled experiment on evaluation-patient exposure during paired slide–RNA pretraining. It comprised 90 full-tile FP32 pretraining runs with UNI and UNI2-h tile features.

## What is included

| Path | Contents |
|---|---|
| `code/` | All analysis code: cohort manifests; RQ1 (`rq1_*`); RQ2 (`e3_*`, `v01`, `v02`, `v05`); the full-tile RQ3 experiment (`ft_*`); UNI2-h feature handling (`uni2h_*`); descriptive checks (`v04`) |
| `code/ft_tangle_ref_sha256.json` | SHA-256 of the TANGLE reference files (commit `266a756`) that the parity test (`ft_06_phase0.py`) compares against. The reference code itself is **not** included: fetch it from github.com/mahmoodlab/TANGLE at that commit into `third_party/tangle_ref/` |
| `posthoc/` | The post-hoc, exploratory analysis of the shuffled-pairing arm: code, tests and the protocol fixed before computation |
| `docs/analysis_plan_locked.md` | The analysis plan locked before the downstream results of the full-tile experiment were examined (SHA-256 `998f469b…`) |
| `reports/manuscript/…` | Figure, supplementary-table and numerical-audit scripts at their original relative paths. Also the draw.io sources of Figs 1–2 and the plotted values of Figs 3–5 and S1 |
| `results/` | Aggregate analysis outputs behind the tables and figures, at their original paths under `outputs/`. Patient-level and cell-line-level files are omitted, as are files recording local paths |
| `provenance/` | For each of the 90 runs: the training log and a summary of its run record (code commit, configuration, precision settings, software versions, selected epoch, verification status, and SHA-256 of inputs and outputs). Also the shared configuration |
| `manifests/input_checksums.csv`, `manifests/cohort_flow.json` | SHA-256 of the source files; aggregate cohort counts |
| `CHECKSUMS.sha256` | SHA-256 of every file here. Also the hashes of the patient-level manifests used (not distributed), so regenerated files can be checked |

## What is not included

- **Source data:** TCGA, GDSC, Cell Model Passports and the grade table.
- **Model artefacts:** tile features (UNI, UNI2-h), the released TANGLE checkpoint, slide embeddings, and the 90 encoder checkpoints.
- **Patient-level files:** surrogate targets, predictions, and patient-level manifests and allocations. All can be regenerated from the sources with this code.
- **Site-specific files:** the server orchestration scripts.

See `DATA.md` for where to obtain each source and under which terms.

## Setup

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
export WSI_DRUG_ROOT=/path/to/sources            # layout in DATA.md
mkdir -p data && ln -s "$WSI_DRUG_ROOT" data/dstore
```

**Tile features:** UNI and UNI2-h features are expected in `data/fast/uni_tcga/` and `data/fast/uni2h_tcga/` (`code/ft_common.py`).

**Celligner:** runs in a separate conda environment (`code/celligner/environment.yml`).

**Hardware and precision:** the full-tile pretraining runs used one NVIDIA RTX A5000 (24 GB), 32-bit floating point and deterministic algorithms.

## Run order

| Step | Scripts |
|---|---|
| Cohort manifests | `build_manifest.py`, `build_grade.py` |
| RQ1 | `run_rq1.sh` (`rq1_01` … `rq1_05g`), `rq1_06*`; GDSC1: `RQ1_SCREEN=gdsc1 code/run_rq1.sh` |
| RQ2 | `e3_01` … `e3_05`, `v01`, `v02`, `v05` |
| RQ3 (full tile) | `ft_01`/`ft_02` (features and manifest), `ft_06_phase0.py` (validation suite), `ft_04_queue.py` → `ft_03_pretrain.py` (90 runs), `ft_05_verify_run.py`, `ft_07_analysis.py`, `ft_09_rq2.py` |
| Post hoc | `posthoc/POSTHOC_2026-12-02_shuffled_partner/run_all.sh` |
| Paper | `reports/manuscript/figures_v2_review/make_figures_v2.py`, `make_figS_posthoc.py`, `review_FT_20261202/make_supplement_FT.py`, and the audits `audit_numbers*.py`. The audits check numbers against the manuscript's LaTeX source, which is not part of this release |

Each script states its inputs, outputs and run command in its header.

**Released results:** `results/` mirrors the layout of `outputs/`. To rebuild figures and tables from them without rerunning the analyses, link the two (`ln -s results outputs`) in a fresh checkout. Rerunning the analyses writes to `outputs/`, and `CHECKSUMS.sha256` lets you compare.

`e4_*` scripts belong to an earlier exploratory implementation of the RQ3 design. They are kept for transparency; no reported result uses them.

## Licence

- **Original code and documentation:** Apache License 2.0 (`LICENSE`, `NOTICE`).
- **Third-party material:** this licence does not apply to it. None is included.

## Notes

- **Internal references:** some code comments refer to an internal project log and to internal reviews. Those documents are not part of this release.
- **Exploratory tool:** `explorer.py` is not needed for any reported result.
- **Default data root:** `/mnt/d/WSI_DRUG` is the scripts' default; set `WSI_DRUG_ROOT` to override it.

## Version 1.1.0 (archive of the extended supplementary material)

Version 1.1.0 adds documentation only; code, results and provenance are unchanged from v1.0.0.

| Path | Contents |
|---|---|
| `docs/extended_supplement/` | The comprehensive supplementary material of the reference version of the manuscript (PDF): complete secondary tables, implementation and verification details, and the execution record |
| `docs/reproducibility_map.md` | For every reported result: script and output file (Extended Table S22) |
| `docs/verification_and_execution_record.md` | The verification and execution records of the 90-run full-tile experiment |
| `docs/ARCHIVE_MAP.md` | Where each item that is not printed in the submitted article or its supplement is found here |
