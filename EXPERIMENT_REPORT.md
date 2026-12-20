# Full BRXN reproduction and legacy comparison

The [follow-up report](FAST_EXPERIMENT_REPORT.md) adds 100 sampling draws and 100 local Ising rounds for accelerated model D, plus a check of the legacy weights.

Updated 2026-12-20 at 17:10:30 JST. Both training runs finished.

**Retraining with fixes fell into case 4.** Valid routes stayed at 12/100 and mean optimized QED moved from 0.59999 to 0.59866. Unique molecules with QED ≥ 0.9 fell from 14 to 3. Fixing inference alone with the same weights fell into case 2. Mean QED rose while validity and the number of high-scoring products fell. This single-seed experiment does not establish a quality gain from retraining.

**Runtime.** The updated optimization loop took 144.93 seconds for 100 rounds. The full optimization command including preparation took about 4 minutes 16 seconds. The 122.3× speedup comes from a separate three-round comparison using the same checkpoint. Full training took over two hours and was timed separately.

**Verification.** Recomputing QED for 1,072 records matched the saved scores after correcting the old sign convention. Local and remote SHA-256 hashes matched for both checkpoints. All 23 tests, compilation and diff checks passed. Keep the corrected objective direction and paired categorical encoding. Prioritize a multi-seed comparison of high-scoring product counts and test learning-rate decay separately.

[Best retrained weights](benchmarks/review-1220/fixed/bvae_best_model_with.pt) · [Vocabulary](benchmarks/review-1220/fixed/fragment_vocab.txt) · [Detailed results](benchmarks/review-1220/fixed/Results/1_qed.txt)

## Controlled comparison

| Metric | With fixes | Original master (93f45b5) |
|---|---:|---:|
| Status | Complete | Complete |
| Validated epochs | 100 | 82 |
| Best validation loss | 36.91557 | 36.14658 |
| Best epoch (zero-based) | 95 | 71 |
| Validation loss after 82 epochs in both runs | 37.15078 | 36.42379 |
| Valid routes / 100 | 12 | 12 |
| Unique valid sampled molecules | 12 | 12 |
| Completed optimization rounds / 100 | 100 | 100 |
| Unique valid optimized molecules | 321 | 436 |
| Mean QED | 0.59866 | 0.59999 |
| Peak QED | 0.92568 | 0.93648 |
| Mean QED of top 10 | 0.88229 | 0.91520 |

Over the first 82 epochs, the best validation loss with fixes was 2.78% higher. Lower loss is better.
Mean QED changed by −0.00134 and peak QED by −0.01081 relative to the original version. Higher QED is better.

## Outcome classification

**Case 4. Neither metric improved. Sampling validity changed by zero percentage points.**

| Case | Valid route rate | Mean optimized QED | Interpretation |
|---|---|---|---|
| 1 | Higher | Higher | Gains in both stages |
| 2 | No increase | Higher | Check whether the product count fell as scores rose |
| 3 | Higher | No increase | More successful draws without a gain in mean score |
| 4 | No increase | No increase | Separate the effects of training and inference changes |

This classification compares the fixed version with the original master. No increase includes ties and declines. A single run cannot establish statistical significance. Validation loss is assessed separately.

## Separating inference and training effects

A and B used byte-identical original weights. B corrected prior sampling and used a positive FM/QUBO objective. C kept B’s inference pipeline and retrained with the fixes. All three used the same accelerated implementation and local Ising solver.

| Metric | A Original master | B Inference fixes only | C Retrained with fixes |
|---|---:|---:|---:|
| Valid sampled routes / 100 | 12 | 9 | 12 |
| Unique sampled molecules | 12 | 9 | 12 |
| Novel sampled molecules | 12 | 9 | 12 |
| Unique optimized molecules | 436 | 315 | 321 |
| Novel optimized molecules | 432 | 290 | 314 |
| Novelty after optimization | 99.08% | 92.06% | 97.82% |
| Mean optimized QED | 0.59999 | 0.61404 | 0.59866 |
| Median optimized QED | 0.64675 | 0.61813 | 0.59180 |
| Highest optimized QED | 0.93648 | 0.94610 | 0.92568 |
| Mean QED of top 10 | 0.91520 | 0.90694 | 0.88229 |
| Molecules with QED ≥ 0.8 | 103 | 42 | 30 |
| Molecules with QED ≥ 0.9 | 14 | 3 | 3 |
| Time for 100 optimization rounds (s) | 169.29 | 124.20 | 144.93 |

Novelty compares each group’s unique valid molecules against 19,074 unique canonical training SMILES. A route counts as valid when the sampler returns a product. Laboratory feasibility was not independently verified. QED thresholds describe the score distribution.

- With weights fixed, changing sampling and optimization reduced validity by 3 percentage points, raised mean optimized QED by 0.01405 and yielded 121 fewer unique valid molecules.
- With inference fixed, switching to retrained weights raised validity by 3 percentage points, lowered mean optimized QED by 0.01538 and yielded 6 more unique valid molecules.

A and B differ in both score direction and interaction coefficients, so their individual effects remain uncertain. C versus B also reflects sulfur and fluorine features, the learning-rate schedule and stochastic training trajectories.

![Validation loss for both runs](validation_plots/review_loss.svg)

[Three-way metrics CSV](experiment_metrics.csv) · [Per-molecule scores](benchmarks/review-1220/scored.csv) · [Inference-only records](benchmarks/review-1220/inference/)

## Can legacy serve as a numerical baseline?

Training on `deeeb1b` failed because `brxngenerator.chemistry.utils` was missing. See the [startup log](benchmarks/review-1220/legacy/legacy.log). In `models.py`, the MPN uses placeholder vectors and the reaction decoder returns zero loss and a placeholder reaction tree. Restoring imports alone would leave generation incomplete.

The [legacy history](benchmarks/review-1220/legacy/loss_record_with_legacy_vocab.txt) contains four separate runs of epochs 0–4. Their minimum validation losses were 103.9879, 101.9081, 84.0768 and 67.8512. The original vocabulary order, dataset scope and commits are unknown, so relative improvements cannot be inferred. The README records a historical full run of the original master with validation loss 35.674 and validity 11/100. We keep these historical results separate from the reruns.

## Implementation differences

- Legacy used 100 hard bits per branch and a vocabulary ordered by set iteration. Master uses 50 two-class bits per branch, saves a sorted vocabulary and implements full reaction decoding. The fixes align sampling with the paired categorical representation used in training.
- The fixes give sulfur and fluorine separate categories. Loading old weights copies the original unknown column. The learning rate halves every 30 epochs. ECC uses straight-through gradients and was disabled in this parameter set.
- Legacy and the original master both trained on negative scores while maximizing the objective. The fixed version maximizes positive QED, halves off-diagonal terms in the symmetric QUBO and keeps the bias as a separate constant. Legacy used Gurobi. Both reruns used the local IsingMachineSolver.
- Novelty compares canonical SMILES with the training set. Expected calibration error (ECE) requires ground-truth labels. We used no proxy labels to estimate ECE.

## Reproduction settings

Each run trained from scratch on one of the two GPUs on double-rtx. Parameter set 0 used hidden and latent widths of 100, depth 2, batch size 1,000, learning rate 0.001, up to 100 epochs, patience 10 and seed 42. Of 21,218 inputs, 20,080 yielded fragment trees. The first 1,000 served as validation and the remaining 19,080 as training. Both datasets and 271-entry vocabularies had matching SHA-256 hashes. The source lacks a final newline, so parsing returned one more record than the README count.

Each best checkpoint generated 100 prior draws on the local CPU with seed 42 and up to 50 decoding attempts per draw. Optimization used seed 1 and 100 rounds, with up to 10,000 FM epochs and patience 300. Both versions shared binary FM gradients, Adam updates, fragment prefix reuse and batched reaction decoding while retaining their own objectives, matrices and decoding logic. RDKit deduplicated canonical SMILES and recomputed positive QED to account for the old negative scores. One seed cannot isolate the contributions of individual changes.

[Fixed run](benchmarks/review-1220/fixed/) · [Original run](benchmarks/review-1220/before/) · [Initial code review](CODE_REVIEW_REPORT.md)

## Optimization speed benchmark

Both versions ran three rounds on the same local machine with the same intermediate checkpoint, full dataset, seed 1 and local Ising solver. The training epoch cap, early-stopping patience and budget of up to 5,000 decoding attempts per round stayed fixed.

| Stage | [Before acceleration](benchmarks/review-1220/timing/pilot.log) | [After acceleration](benchmarks/review-1220/cli/pilot.log) | Speedup |
|---|---:|---:|---:|
| Loading, graph construction and encoding | 101.05 s | 120.40 s | 0.84× |
| Three optimization rounds | 481.98 s | 3.94 s | 122.3× |
| Start of loading through round three | 583.03 s | 124.35 s | 4.69× |
| New distinct SMILES | 11 | 9 | — |

Two additional runs on pre-encoded data took [4.35 seconds](benchmarks/review-1220/finaltiming/early.log) and [4.24 seconds](benchmarks/review-1220/finaltiming/run-27686.log) for the loop. Concurrent training and other work caused load fluctuations. The 122.3× measurement applies only to this three-round loop. It does not establish the same speedup for training or a full 100-round run.

Changes included sharing fragment prefixes for the same latent, stopping at the first feasible assembly, caching reactions, expanding reaction trees in batches and computing binary FM gradients directly. Decoding retains independent draws, but random-number order, floating-point rounding and later optimization trajectories can change. Both formal runs used the accelerated implementation and excluded products from timing tests.

## Interrupted run

The fixed run exhausted GPU memory during its 91st epoch (epoch 90). The first 90 epochs were retained and training resumed from the full state at epoch 89. Recovery limited the batched graph cache and restored the CPU random state on the host. The original checkpoint omitted CUDA random state, mixed-precision scaling state and the current shuffle order, so bitwise agreement with uninterrupted training cannot be assumed. Both runs began with random initialization.
