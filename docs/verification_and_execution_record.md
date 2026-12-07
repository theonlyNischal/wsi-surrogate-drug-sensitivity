# Verification and execution records of the full-tile experiment

From the extended supplementary material (`extended_supplement/supplement.pdf`, Supplementary Methods), converted to Markdown; the PDF is the reference text.

#### Training summary (main text, Section 2.5).

The symmetric InfoNCE objective (van den Oord et al., 2018) used temperature 0.01 with in-batch negatives; our modules reproduced the reference implementation exactly. Each run was trained in 32-bit floating point with deterministic GPU algorithms, using 2,048 tiles per example drawn uniformly with replacement from *all* tiles of the slide. As a departure from the reference, which iterates over slides, each pool patient contributed exactly one example per epoch, a slide drawn uniformly from the patient’s eligible slides. Embeddings of all 1,123 eligible slides were computed from all tiles. The 90 runs were executed on one designated GPU in one frozen software environment; no earlier encoder was reused. For 11 UNI2-h runs, an execution-protocol amendment after a host-memory failure, validated bitwise on a completed run, disabled page-locked host memory in the data loader; it changed no setting of the scientific configuration (execution record below).

#### Encoder architecture (main text, Section 2.5).

The aggregator is a gated-attention multiple-instance aggregator over frozen tile features: two Linear–LayerNorm–GELU–dropout(0.1) blocks to 1,024 dimensions; attention dimension 768 with dropout 0.25; softmax attention; weighted sum. The RNA encoder is a multilayer perceptron, 4,999 $\to$ 4,999 $\to$ 4,999 $\to$ 1,024, with LayerNorm, ReLU and dropout 0.2.

#### Training configuration (main text, Section 2.5).

Optimisation used AdamW (learning rate $10^{-4}$, weight decay 0.01), a linear warm-up (start factor $10^{-5}$) and cosine decay to $10^{-8}$, created and stepped as in the reference (details below), batch size 64 with the last incomplete batch kept (12 steps per epoch) and 100 epochs. Training and inference ran in 32-bit floating point throughout, with no mixed precision and deterministic GPU algorithms.

#### Patient-level exposure (main text, Section 2.5).

Exposure was defined at patient level: when a half-A patient entered the exposed or shuffled pool, all of that patient’s eligible slides could be drawn. The data stream (patient order, slide choice and tile indices) was fixed by the run seed, epoch and patient.

#### Checkpoint selection (main text, Section 2.5).

After each epoch, the smooth rank (RankMe; the exponential of the entropy of the normalised singular values) of the slide embeddings of that epoch’s training batches, computed in evaluation mode after each optimisation step, was rounded to two decimals, and the checkpoint was saved whenever this value strictly exceeded the best so far, as in the reference. Slide embeddings were computed with the selected checkpoint from all tiles of each slide, without sampling or chunking.

#### Runs and verification (main text, Section 2.5).

All runs used one designated GPU (NVIDIA RTX A5000, 24 GB). A validation suite with tolerances fixed in advance passed on the designated GPU before any primary run. A run counted as complete only if an independent verifier confirmed its configuration, inputs, training log, checkpoint selection, pool composition and embeddings; all 90 runs passed, and all were verified again on a second machine before any downstream result was computed (details below).

## Implementation details and verification

These implementation and validation details complement the main-text Methods, which give the scientific configuration.

#### Released-checkpoint reimplementation (RQ2).

Our reimplementation of the released TANGLE breast slide encoder reproduced the authors’ released embeddings for 1,058 slides of an external breast cohort to a maximum absolute difference of $1.4\times10^{-6}$. The released slide encoder consists of two linear–layer-norm–GELU blocks followed by gated attention pooling over all tiles (Ilse et al., 2018).

#### Cell-line residual validation (RQ1).

In the residual-response validation, a perturbation test confirmed that the responses of held-out lines do not affect training.

#### Optimiser and scheduler.

The AdamW weight decay of 0.01 is PyTorch’s default, which the reference uses because it passes only the learning rate. The warm-up scheduler is created and stepped as in the reference, that is, while epoch $\le 5$, so the final learning rate is $3.7\times10^{-8}$. Slide embeddings were computed with the selected checkpoint reloaded from disk, in evaluation mode, in a single exact forward pass over all tiles of each slide.

#### Software.

The full-tile runs used Python 3.12.10 and PyTorch 2.6.0 (CUDA 12.4) on the GPU, and NumPy 2.5.3, pandas 3.0.6, SciPy 1.18.1 and scikit-learn 1.9.1 for the downstream analyses on CPU. Data figures were rendered with Matplotlib 3.11.2.

#### Reference parity.

Our aggregator, RNA encoder, loss and learning-rate schedule were checked against the reference implementation (public code at commit `266a756`) with identical weights: forward passes, gradients (with identical dropout draws), the loss and the learning-rate trajectory agreed exactly (maximum absolute difference 0).

#### Numerical settings and data stream.

Training and inference ran in 32-bit floating point throughout, with TF32 disabled, no mixed precision, no activation checkpointing and deterministic GPU algorithms; tile features were read from the original 32-bit feature files, and the memory-mapped reads used in training were verified bitwise against full reads for all 1,123 slides of each tile encoder. All randomness of the data stream (patient order, slide choice and tile indices) was generated by a counter-based generator keyed by (seed, epoch, patient), so the stream is independent of data-loader workers and process state; model initialisation and dropout used the run seed.

#### Pre-run validation.

Before any primary run, a validation suite with numerical tolerances fixed before execution was run on the designated GPU and software environment and passed (22 of 22 tests). It covered reference parity; 32-bit precision with TF32 disabled; input integrity, including bitwise identity of the transferred features with the source files; cohort and allocation reconciliation; reach of tile sampling to every tile; exactness of all-tile inference against an independent float64 computation (maximum absolute difference $\le 3.1\times10^{-7}$, including the largest slides of 67,268 and 39,227 tiles); bitwise determinism under repetition, changed data-loader worker counts and interrupted-then-resumed training; serialisation and reload; checks that failed runs cannot be recorded as complete; and one full-length benchmark run per tile encoder (fold 0, seed 1234, exposed arm), which is not part of any result. As pre-specified, the corresponding experiment run with UNI features reproduced its benchmark run bit for bit in every training-log value, checkpoint tensor and embedding (see “Completion, archive and re-verification” below).

#### Run verification.

A run counted as complete only if an independent verifier confirmed the frozen configuration, code commit, GPU and input checksums; 100 finite epochs; the selected epoch, recomputed from the log; the smooth ranks, recomputed from the saved training embeddings; the pool composition; embeddings of all 1,123 slides from all tiles; and a CPU re-embedding from the saved checkpoint that agrees with the stored embeddings. After all runs had finished, every run was copied, checked against a server-side checksum manifest, and verified again with the unchanged verifier on a second machine; the analysis code refuses to run unless every required run is present and verified. All 90 runs passed. For 11 UNI2-h runs, an execution-protocol amendment, made after a host-memory failure on the shared server and validated bitwise on a completed run, disabled page-locked host memory in the data loader; it changed no setting of the scientific configuration (execution record below; Table S23).

## Execution record of the full-tile experiment

#### Earlier exploratory implementation.

The design reported here (cohort, folds, allocation of half A, substituted training patients, RNA preprocessing, recipe and downstream analysis) was first run in an earlier implementation that departed from the reference recipe in three ways: pretraining drew tiles from a fixed random cache of at most 4,096 tiles per slide stored at 16-bit precision, used one slide per patient, and trained in bfloat16 mixed precision with activation checkpointing. That implementation also included exploratory pilots on fold 0, a z-scored RNA arm, two re-drawn allocations and a first UNI2-h run. Its results were examined, and they informed the choice of min-max RNA scaling and of the analyses later locked for the present experiment (including common-set downstream training, which was developed post hoc there). The full-tile experiment was then run to remove these departures: all tiles, all eligible slides with patient-balanced sampling, and 32-bit precision throughout. No encoder, embedding or estimate of the earlier implementation is used in any result reported here, and none of its encoders was reused. The analysis plan and analysis code for the present experiment were locked, with a recorded file hash and code commit, before its downstream results were examined. The earlier implementation is therefore an exploratory predecessor; neither it nor the present study was prospectively preregistered.

#### Run queue.

The 90 pretraining runs (Table S23) were executed by a queue on one designated GPU (NVIDIA RTX A5000) of a shared server, with the frozen trainer (commit `c78452a`) and the validated software environment. A run counted as complete only when the independent verifier passed (see “Run verification” above). Seventy-nine runs completed and were verified at their first attempt.

#### Host-memory failure and halt.

One run (UNI2-h, fold 1, exposed arm, seed 1236) failed three times at start-up with a CUDA “invalid argument” error raised in the data loader’s page-locking (pin-memory) thread. The kernel log showed, at each failure, an allocation failure for a physically contiguous 2 MiB block during page-locking of a batch buffer: host memory on the GPU’s processor node was fragmented by other workloads on the shared server. After the maximum number of technical attempts, the queue halted by design with 11 runs outstanding. Diagnostic runs outside the experiment reproduced the failure, and one further attempt of a remaining run with the frozen trainer (UNI2-h, fold 1, shuffled arm, seed 1236) failed in its second epoch; because the data loader is rebuilt every epoch, the failure could occur at any point of a run. Failed attempts were kept, were never resumed and contribute nothing to any result.

#### Execution-protocol amendment.

A dated amendment to the execution protocol (1 December 2026; approved before use; SHA-256 recorded) introduced trainer commit `d1bb9dc`: the frozen trainer plus an opt-in option, recorded in each run’s metadata, that disables page-locked host memory in the data loader. Disabling it removes the operation that failed; CUDA may still use internal page-locked staging buffers. The option changes only how batch bytes are copied from host to GPU: batch contents and order are fixed in the main process by a counter-based generator keyed by seed, epoch and patient, and the configuration, seeds, inputs, precision settings, data-loader workers and GPU were unchanged. The analysis plan and analysis code were not affected. The 11 outstanding runs (UNI2-h, seed 1236: fold 1, exposed and shuffled arms; folds 2–4, all three arms) were trained from scratch with this option on the same GPU.

#### Equivalence check.

Before the amendment was applied, a complete 100-epoch retraining of an already verified run (UNI2-h, fold 1, exposed arm, seed 1235) with page-locking disabled reproduced the verified run bit for bit: all 700 logged training values (100 epochs $\times$ 7 quantities), the selected epoch, all 38 checkpoint tensors and every saved array and file, including the embeddings of all 1,123 slides. No page-allocation failure occurred during this run, although host memory was as fragmented as at the failures. This establishes bitwise equivalence for the tested run, not for every remaining run; each of the 11 runs was therefore verified independently by the unchanged verifier, whose metadata differed from the original only in the recorded code commit. No page-locked reference exists for these 11 runs.

#### Completion, archive and re-verification.

A completion check confirmed 90 of 90 verified runs, a valid two-commit provenance for every run (79 with `c78452a` and page-locking on; 11 with `d1bb9dc` and page-locking recorded as off), and that all 1,214 files present before the recovery were byte-identical afterwards. All run files (1,411) were then copied from the server and checked against a server-side SHA-256 manifest, and every run was verified again on a second machine with the unchanged verifier from a clean checkout of `c78452a` (90 of 90 passed). The pre-specified reproducibility check, the UNI experiment run of fold 0, exposed arm, seed 1234 against its validation benchmark run, was bit-identical in every compared training-log value, checkpoint tensor and embedding; the benchmark folder additionally contains a record written by a validation test that confirmed that a finished run cannot be overwritten. Downstream analyses were run only after all of these checks, once, with the locked analysis code (commit `fc38550`). Re-executing the locked analysis later showed that its per-patient losses depend on the BLAS thread count at the level of float32 rounding (at most $1.7\times10^{-7}$ relative); with the original setting they reproduce byte for byte, and no reported value is affected.
