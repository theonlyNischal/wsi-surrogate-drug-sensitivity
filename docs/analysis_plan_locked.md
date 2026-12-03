# 7. FT analysis plan: locked before examination of the new full-tile downstream results

**What "locked" means here:**
- This plan fixes the analyses, estimands, readings, bootstrap and analysis code for the revised (full-tile FP32) protocol **before any of its downstream results is examined**.
- It was written **after** results of the earlier (capped) implementation of the same design had been examined, and those results informed the choice of analyses.
- It is therefore a pre-result lock for the revised protocol, **not a prospective preregistration** of the study.

**Status at locking (28 Nov 2026):**
- the 90-run queue is running on the server;
- no FT downstream result has been fetched, computed or viewed;
- the only FT artefacts examined are the Phase 0 validation runs (excluded from all analyses) and queue status lines (run counts, durations).

**Timestamp:** `reports/` is not tracked by git. This file's SHA-256 and the analysis-code commit are recorded in a committed `PROGRESS.md` entry, and the file is not edited afterwards. Any later change is appended below as a dated **amendment**, with its reason, and the analyses it affects are labelled accordingly.

**Approved by the researcher, 28 Nov 2026:**
- implement the secondary analyses;
- 10,000 bootstrap draws;
- no seed-level bootstrap interval;
- no historical capped-protocol results in the revised manuscript;
- the interpretation and wording corrections.

## 1. Analysis code

| Script | Role | Locked at |
|---|---|---|
| `code/ft_07_analysis.py` | RQ3 primary and secondary | analysis-code commit in PROGRESS.md |
| `code/ft_09_rq2.py` | RQ2 with FT disjoint encoders | same commit |
| Dependencies (unchanged historical code) | `e3_02` (`standardise`, `ridge`, `combined`, `col_spearman`), `e3_04` (`COMPARISONS`, `SEED`), `e3_05` (`run`, `factor_split`, `RUNS`, `KS`), `rq1_05c` (`design_matrix`, `GROUPS`) | same commit |

**Validation evidence:**
- A1 and A2 (ft_07 reproduces e4_07 on identical embeddings, all modes and secondary analyses);
- A3 (bootstrap parameter);
- ft_09 R1–R4 (byte-identical to e3_05 at 1,000 draws);
- ft_07 synthetic self-test.

## 2. RQ3

**Primary estimand:** the arm × half differential contrast.

> DiD = [MSE_disjoint(A) − MSE_exposed(A)] − [MSE_disjoint(B) − MSE_exposed(B)]

- UNI tile features, selected slide, image ridge, ridge LN_IC50 targets, 178 eligible drugs;
- downstream training on all non-test patients;
- per-patient squared error averaged over drugs, then over seeds 1234–1236; patients pooled over 5 folds.

It is described as the **differential change associated with substituting half-A patients into the fixed-size pretraining pool, for half A relative to half B of the same fold**. It is not described as a direct exposure effect, nor as conservative.

**Interval:** 95% percentile, **10,000** bootstrap draws.
- Patients are resampled with replacement within fold × half.
- Fresh `numpy.random.default_rng(42)` per (contrast, constructor, model, train).
- Each draw concatenates strata in the order fold 0 A, fold 0 B, …, fold 4 B; the same draws serve every loss part of the group.
- The interval is conditional on the fitted encoders and the single allocation per fold.

**Reading:** a positive DiD whose interval excludes 0 means the substitution was associated with lower loss for half A relative to half B. Otherwise the result is reported as null, or as negative if the interval is below 0. Every result is reported, whatever its sign or size.

**Replication:** the same analysis with UNI2-h. It replicates if the DiD is positive with an interval excluding 0. UNI and UNI2-h are not compared formally.

**Controls** (both encoders, same estimator):
- shuffled − exposed: > 0 is read as sensitivity to correct slide–RNA pairing;
- disjoint − shuffled: the reading fixed in the original plan was "close to 0"; a departure is reported as a deviation from that reading.

**Secondary analyses** (each encoder; same estimator and interval):
1. combined model (covariates × 1,000 + embedding);
2. k-NN LN_IC50 targets;
3. common-set downstream training (patients in every arm's pool; **developed post hoc in the earlier analysis**, planned here);
4. factor decomposition K = 1, 3 (general and remainder; parts sum to the total);
5. per-fold ΔMSE A, ΔMSE B and DiD;
6. per-seed DiD, ΔMSE A and ΔMSE B: all three seed-level values and their range are reported; **no seed-level interval**;
7. Spearman by arm × half (per fold, seed and half; mean over seeds, then folds; fold range);
8. mean-over-eligible-slides representation (`--representation mean`), all of the above.

## 3. RQ2

**Primary:** FT disjoint encoders, UNI, selected slide. ΔMSE = MSE(covariates) − MSE(combined), ridge LN_IC50, 178 drugs, 1,052 patients; squared errors averaged over the three seeds.

**Interval:** 95% percentile, **10,000** paired patient draws (not stratified), one shared draw set across comparisons, fresh `default_rng(42)` per call.

**Reading:** the gain persists without exposure if the interval excludes 0.

**Secondary:**
- UNI2-h disjoint;
- mean representation;
- all four target sets and both drug panels;
- factor split (K = 1, 3);
- per-seed ΔMSE (three values reported, no seed interval);
- inside / outside the released-checkpoint pretraining set (descriptive).

The released-checkpoint ΔMSE (+0.307) is cited as an existing reference result, not compared formally, and the difference is never interpreted as an exposure effect.

## 4. Pre-specified checks (not results)

- `runs/uni_exposed_f0_s1234` vs `phase0/benchmark_uni`: bitwise comparison of embeddings, training log and checkpoint. The result is reported either way.
- Every run passes local re-verification (`ft_05`) at the run commit before analysis.

## 5. Excluded from the revised manuscript

- **All historical capped-protocol results:** E4 / UNI2-h capped encoders, z-score, allocation re-draws, pilot-reuse analyses. They are preserved internally and not mixed into any FT analysis or table.
- **Experiments outside the authorisation:** dose–response, extra seeds or allocations, z-score, capped-tile ablations.

The RQ1 results and the released-checkpoint, mean-pooled and site-held-out RQ2 results remain, with their existing qualifications.

## 6. Reporting rules

- Figure captions and table titles are neutral, written before the results, and not edited for direction afterwards.
- No claim of "no effect on half B" (no equivalence test).
- No causal claim beyond the differential contrast.
- No transfer of the estimate to the released checkpoint.
- Any analysis added after the results are examined is labelled post hoc.

## Amendments

(none)
