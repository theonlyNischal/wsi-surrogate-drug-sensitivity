# Map from the submitted article to this archive

The submitted article (concise version) prints the principal evidence; supporting tables are in its supplement, and complete secondary tables, provenance and verification records are here. Extended numbers refer to `extended_supplement/supplement.pdf`.

## Supplementary tables

| Concise supplement | Extended supplement | Content |
|---|---|---|
| S1 | S1 | Cell-line validation: median over drugs of the per-drug Spearman correlation between predicted and measured re |
| — (archive only) | S2 | Constructor agreement (k-NN vs ridge; median per-drug Spearman and top-10% overlap) and effective dimensionali |
| S2 | S3 | Stability of patient targets: median per-drug Spearman correlation with the primary build (transductive target |
| S4 | S4 | Covariate association: median out-of-fold R^2 over 295 drugs of a ridge model on ER, PR, HER2, PAM50, stage, a |
| S5 | S5 | RQ2 for every target set and drug panel (released TANGLE embeddings; 1,052 patients) |
| S6 | S6 | RQ2 by membership in the released checkpoint's pretraining set (descriptive; groups not randomised) |
| S9 (per-seed and per-fold rows of the primary model only; pooled panel here) | S7 | RQ3 with UNI tile features: every contrast, target set and model (full-tile encoders; selected slide; downstre |
| S9 (per-seed and per-fold rows of the primary model only; pooled panel here) | S8 | RQ3 with UNI2-h tile features: every contrast, target set and model (full-tile encoders; selected slide; downs |
| — (archive only) | S9 | Composition check for the RQ2 exposure gap on the primary targets (released TANGLE checkpoint; 178 drugs; scor |
| S3 | S10 | Reproduction of the benchmark's label transfer (Dashtiahangar & Yuan 2026) and agreement of its LN_IC_{50} tar |
| — (archive only) | S11 | First label factor (general factor) of transductive patient targets: share of variance, share of drugs loading |
| — (archive only) | S12 | Lineage matching before and after pan-cancer Celligner alignment: share of tumours whose most similar cell lin |
| — (archive only) | S13 | Breast-only source lines and Pearson vs Spearman similarity: median per-drug Spearman on held-out lines |
| — (archive only) | S14 | Histological grade (secondary covariate; Kim et al.\ 2025, Table S1; 495 graded patients: G1 66, G2 228, G3 20 |
| S7 (AUC rows of panel (b) here only) | S15 | RQ2 with slide representations whose slide-level pretraining did not include the evaluation patients, every ta |
| — (archive only) | S16 | Combined model: reported implementation (covariates multiplied by 1,000 in one ridge model, so their penalty i |
| — (archive only) | S17 | Measured cell-line compound \times compound correlation matrices behind the participation ratio (PR) |
| S10 | S18 | RQ3 pre-specified sensitivity analyses and factor decomposition (difference-in-differences, 95% patient-bootst |
| S8 | S19 | RQ2 with site-held-out downstream folds (five folds holding out whole tissue-source sites; 1,052 patients from |
| — (archive only) | S20 | Mean per-drug Spearman correlation by arm and test half (ridge LN_IC_{50} targets, selected slide, downstream  |
| — (archive only) | S21 | Site-held-out RQ2 by held-out site fold and by site (sites with at least 20 patients; TCGA tissue-source-site  |
| — | S22 | Reproducibility map (also `docs/reproducibility_map.md`) |
| — (archive only) | S23 | Run provenance of the 90 full-tile encoders, from the archived run records |
| S11 | S24 | Post-hoc analysis of the shuffled-pairing arm (exploratory): every pre-specified statistic |

## Text moved out of the submitted documents

| Item | Where it is here |
|---|---|
| Implementation details and verification (reference parity, numerical settings, pre-run validation, run verification, software versions) | Supplementary Methods, "Implementation details and verification"; also `verification_and_execution_record.md` |
| Execution record of the full-tile experiment (run queue, host-memory failure, amendment, equivalence check, completion and re-verification) | Supplementary Methods, "Execution record of the full-tile experiment"; also `verification_and_execution_record.md` |
| Training configuration, checkpoint selection, patient-level exposure, Celligner, records | Supplementary Methods, paragraphs of these names |
| Penalty grids, combined-model implementation, UNI2-h tile features, residual responses | Supplementary Methods, paragraphs of these names |
| Screening-property hypotheses; post-hoc analysis results text | Supplementary Results, "Constructor agreement and screening properties"; "Post-hoc analysis" |

## Numerical claims of the reference version not printed in the submitted documents

Each is checked by the claim-location audit of the manuscript (every value recomputed from the stored outputs).

| Claim (audit) | Disposition | Location |
|---|---|---|
| FT / N / RQ2 UNI k-NN remainder | value printed in the concise supplement | Table S7(b) |
| FT / N / RQ2 UNI range over target sets and panels | value printed in the concise supplement | Table S7 |
| FT / N / RQ2 UNI2-h k-NN remainder | value printed in the concise supplement | Table S7(b) |
| FT / N / UNI2-h/UNI tile-count ratio (from the FT feature manifests) | archive only | Extended supplement, Supplementary Methods, 'UNI2-h tile features' |
| FT / S / S23 runs verified | archive only | Extended Table S23 (run provenance) |
| FT / S / S7 primary row | value printed in a main-text table | main Table 2, UNI disjoint − exposed row |
| FT / S / S8 replication row | value printed in a main-text table | main Table 2, UNI2-h disjoint − exposed row |
| FT / S / supplement contains tab:s20 | archive only | Extended Table S20 (Spearman by arm and half) |
| FT / S / supplement contains tab:s23 | archive only | Extended Table S23 (run provenance) |
| FT / S / supplement contains tab:s8 | archive only | Extended Table S8 (RQ3 with UNI2-h tile features, every contrast, target set and model) |
| retained / 2.4 / exact vs reported \|dMSE diff\| < 1e-4 (in context) | archive only | Extended supplement, Supplementary Methods, 'Combined model' |
| retained / 2.4 / max covariate penalty (in context) | archive only | Extended supplement, Supplementary Methods, 'Combined model' |
| retained / 2.5 / tile-count ratio (in context) | archive only | Extended supplement, Supplementary Methods, 'UNI2-h tile features' |
| retained / 3.1 / agreement vs lines screened (GDSC1) | archive only | Extended supplement, Supplementary Results, 'Constructor agreement and screening properties' |
| retained / 3.1 / agreement vs lines screened (GDSC2) | archive only | Extended supplement, Supplementary Results, 'Constructor agreement and screening properties' |
| retained / 3.1 / response SD hypothesis (in context) | archive only | Extended supplement, Supplementary Results, 'Constructor agreement and screening properties' |
| retained / 3.2 / dMSE all 295, range | value printed in the concise supplement | Table S5 |
| retained / 3.2 / dMSE knn AUC | value printed in the concise supplement | Table S5 |
| retained / 3.2 / dMSE knn LN_IC50 | value printed in the concise supplement | Table S5 |
| retained / 3.2 / dMSE ridge AUC | value printed in the concise supplement | Table S5 |
| retained / 3.2 / other target sets (in context) | value printed in the concise supplement | Table S5 |
