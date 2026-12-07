# Reproducibility map (Extended Table S22)

For every result reported in the reference version of the manuscript, the script that produced it and its output file (scripts in `code/`, outputs under `results/` at their original paths below `outputs/`). Patterns: `{a,b}` alternatives, `[x]` optional part, `<run_id>` any run. The last column states, for each pattern or file, what is present in this release and the documented reason for anything that is not. Section numbers refer to the reference version; the concise article keeps the same numbering for Methods (2.1–2.7) and Results (3.1–3.4).

| Result (section) | Script | Output | Availability in this release |
|---|---|---|---|
| Cell-line validation, tissue baseline, residual responses (3.1) | `rq1_03_validate_celllines.py` | `rq1/step3/metrics_{sanger,merged}_{cv,breast}[_residual].csv` | `rq1/step3/metrics_{sanger,merged}_{cv,breast}[_residual].csv` is a pattern: 6 file(s) present; `rq1/step3/metrics_sanger_breast.csv`: combination not produced: the breast-held-out design uses only the merged panel (Methods 2.3); the pattern also generates it; `rq1/step3/metrics_sanger_breast_residual.csv`: combination not produced (as above) |
| Constructor agreement, top-decile overlap; Fig. 3a (3.1) | `rq1_05a_audit.py` | `rq1/step5a/agreement.csv` | present |
| Participation ratio, patients (3.1) | `rq1_05a_audit.py` | `rq1/step5a/dimension.csv` | present |
| Cell-line correlation audit, complete block; Fig. 3b (3.1; S17) | `v02_cellline_corr_audit.py` | `verify/v02_cellline_corr/audit.csv` | present |
| Agreement vs screening density (hypothesis) (3.1) | `rq1_05a_audit.py` | `rq1/step5a/hypotheses.csv` | present |
| General factor, ER AUC, PAM50 \eta^2; Fig. 3c (3.1) | `rq1_05g_general_factor.py` | `rq1/step5g/general_factor.csv`, `pc1_scores.csv` | present |
| Covariate R^2 (3.1) | `rq1_05c_covariates.py` | `rq1/step5c/r2.csv` | present |
| Line subsampling, k, gene sets, ESTIMATE filter, Pearson, breast-only sources (3.1; S3, S13) | `rq1_05b_stability.py`, `rq1_05d_sensitivity.py` | `rq1/step5b/stability.csv`, `rq1/step5d/` | present |
| Celligner targets (3.1) | `rq1_05e_celligner.py` | `rq1/step5e/sanger_pancan/` | present |
| Benchmark label reproduction (3.1) | `rq1_06_reproduction.py` | `rq1/step6_reproduction/{none,hk_eisenberg}/`, `step6_meta.json` | `rq1/step6_reproduction/{none,hk_eisenberg}/` is a pattern: 2 file(s) present |
| Benchmark agreement, top-decile overlap (3.1) | `rq1_06b_reproduction_overlap.py` | `rq1/step6_reproduction/agreement_vs_primary_summary.csv` | present |
| GDSC1 replication (3.1) | `run_rq1.sh` (`RQ1_SCREEN=gdsc1`) | `rq1_gdsc1/` | present |
| \dmse, Spearman, all target sets; Fig. 4a (3.2) | `e3_04_clinical_vs_image.py` | `e3/step4/dmse.csv`, `spearman.csv`, `per_drug.csv` | present |
| Factor split of \dmse; Fig. 4b (3.2) | `e3_04b_factor_split.py` | `e3/step4b/dmse_split.csv` | present |
| Exposed vs unexposed (descriptive) (3.2) | `e3_04_clinical_vs_image.py` | `e3/step4/dmse.csv`, `spearman.csv` (`patients` = exposed / unexposed) | present |
| Exact unpenalised-covariate check (2.4; S16) | `v01_exact_combined_ridge.py` | `verify/v01_exact_ridge/comparison.csv`, `meta.json` | present |
| Released and mean-pooled rows of Table 1 (3.2; S15) | `e3_05_rq2_alternative_embeddings.py` | `e3/step5_alt/{meanpool_uni,released}/` | `e3/step5_alt/{meanpool_uni,released}/` is a pattern: 2 file(s) present |
| Patient-disjoint full-tile encoders, RQ2; Table 1, Fig. 4c (3.2; S15) | `ft_09_rq2.py` (commit `fc38550`) | `ft_server_results/analysis/rq2_{uni,uni2h}_{selected,mean}/` | `ft_server_results/analysis/rq2_{uni,uni2h}_{selected,mean}/` is a pattern: 4 file(s) present |
| Composition (3.2) | `e3_03_exposure_composition.py` | `e3/step3/composition.csv` | present |
| Matched comparison, primary targets (3.2; S9) | `e3_03b_matched_primary.py` | `e3/step3b/matched_primary.csv` | present |
| RQ3 primary, replication, secondary analyses, controls, factor parts; Table 2, Fig. 5a (3.3, 3.4; S7, S8, S18) | `ft_07_analysis.py` (commit `fc38550`) | `ft_server_results/analysis/{uni,uni2h}_{selected,mean}/{did,did_by_seed,did_by_fold}.csv` | `ft_server_results/analysis/{uni,uni2h}_{selected,mean}/{did,did_by_seed,did_by_fold}.csv` is a pattern: 12 file(s) present |
| Spearman by arm and half; Fig. 5b (3.3, 3.4; S20) | `ft_07_analysis.py` | `ft_server_results/analysis/{uni,uni2h}_selected/{spearman,spearman_summary}.csv` | `ft_server_results/analysis/{uni,uni2h}_selected/{spearman,spearman_summary}.csv` is a pattern: 4 file(s) present |
| Shuffled-pair mismatch (3.3, 4.3) | `v04_e4_descriptives.py` (derangements identical in all 30 full-tile shuffled runs) | `verify/v04_e4_descriptives/x4_shuffle_mismatch.csv` | present |
| Encoders, 90 runs; verification (2.5; Supplementary Methods; S23) | `ft_03_pretrain.py` (commits `c78452a`, `d1bb9dc`); `ft_05_verify_run.py` (`c78452a`) | `ft_server_results/runs/<run_id>/{run_meta,verified}.json` | `ft_server_results/runs/<run_id>/{run_meta,verified}.json` is a pattern: 0 file(s) present; `ft_server_results/runs/*/run_meta.json`: not distributed as files (host paths, GPU identifiers): the whitelisted fields of every run are in provenance/runs_summary.csv; `ft_server_results/runs/*/verified.json`: not distributed as files: the verification status of every run is the 'verified' column of provenance/runs_summary.csv |
| Pre-run validation; benchmark reproduction (Supplementary Methods) | Phase 0 suite; `compare_runs.py` | `ft_server/phase0/phase0_result.json`; `post_queue_20261202/S5_benchmark_compare.txt` | `ft_server/phase0/phase0_result.json`: not distributed: the file (outputs/ft_server_results/phase0/phase0_result.json) contains host paths, a GPU identifier and patient barcodes; its result (22 of 22 tests passed) is in verification_and_execution_record.md, 'Pre-run validation'; script `compare_runs.py`: not in the release: retired recovery tool (private repository history, commit a342176); its output S5_benchmark_compare.txt is present |
| Site-held-out RQ2 (2.4, 3.2; S19, S21) | `v05_site_heldout_rq2.py` | `verify/v05_site_heldout/{dmse,dmse_site_level,dmse_split,spearman}.csv`, `meta.json` | `verify/v05_site_heldout/{dmse,dmse_site_level,dmse_split,spearman}.csv` is a pattern: 4 file(s) present |
| Post-hoc analysis of the shuffled arm (exploratory; 3.3; S24, Fig. S1) | `posthoc/POSTHOC_2026-12-02_shuffled_partner/` (`ph01`–`ph05`) | `POSTHOC_2026-12-02_shuffled_partner/results_{A,B}.json`, `null_{A,B}_*.npz` | `POSTHOC_2026-12-02_shuffled_partner/results_{A,B}.json` is a pattern: 2 file(s) present |
| Supplementary Tables S1–S21, S23 | `reports/manuscript/review_FT_20261202/make_supplement_FT.py` | reads the files above | present |
| Supplementary Table S24 | `reports/manuscript/figures_v2_review/make_supp_posthoc.py` | reads the post-hoc outputs above | present |
| Figures 3–5 | `reports/manuscript/figures_v2_review/make_figures_v2.py` | writes `figure_values_v2.json` | present |
| Fig. S1 | `reports/manuscript/figures_v2_review/make_figS_posthoc.py` | writes `figS_posthoc_values.json` | present |
| Figures 1–2 (schematic) | diagrams.net (draw.io) | `Figure1_Study_Overview.drawio`, `Figure2_RQ3_Experimental_Design.drawio` | present |
