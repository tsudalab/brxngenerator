# Full accelerated run and legacy compatibility

**Case 3. Sampling validity improved while mean optimized QED declined.** Compared with the original master, the accelerated model returned four more valid products per 100 draws. After 100 optimization rounds, mean QED was about 0.0054 lower. Peak QED rose from 0.93648 to 0.94457, but the number of products scoring at least 0.9 fell from 14 to 2. A produced more high-scoring candidates in this comparison. The original legacy branch failed to start, as detailed below.

## Results across four configurations

| Metric | A Original master | B Inference fixes only | C Retrained with fixes | D Accelerated training |
|---|---:|---:|---:|---:|
| Valid sampled routes / 100 | 12 | 9 | 12 | 16 |
| Unique sampled molecules | 12 | 9 | 12 | 16 |
| Novel sampled molecules | 12 | 9 | 12 | 16 |
| Mean sampled QED | 0.58371 | 0.56436 | 0.55675 | 0.67217 |
| Optimization output records | 436 | 315 | 321 | 302 |
| Unique optimized molecules | 436 | 315 | 321 | 302 |
| Novel optimized molecules | 432 | 290 | 314 | 289 |
| Novelty after optimization | 99.08% | 92.06% | 97.82% | 95.70% |
| Mean optimized QED | 0.59999 | 0.61404 | 0.59866 | 0.59459 |
| Median optimized QED | 0.64675 | 0.61813 | 0.59180 | 0.58264 |
| Highest optimized QED | 0.93648 | 0.94610 | 0.92568 | 0.94457 |
| Mean QED of top 10 | 0.91520 | 0.90694 | 0.88229 | 0.88424 |
| Molecules with QED ≥ 0.8 | 103 | 42 | 30 | 33 |
| Molecules with QED ≥ 0.9 | 14 | 3 | 3 | 2 |
| Time for 100 optimization rounds (s) | 169.29 | 124.20 | 144.93 | 139.46 |

D produced 19 fewer unique molecules than C using the same inference code. Mean QED fell by about 0.0041 and peak QED rose by about 0.0189. Recomputing QED from all 1,374 product records reproduced the saved scores after correcting the sign convention.

![Cumulative products and high-scoring molecules by round across four configurations](validation_plots/fast_ising.svg)

D added products in 94 rounds. The first 50 rounds yielded 160 unique molecules, all below 0.9. The next 50 added 142 unique molecules, two of which reached 0.9.

## Runtime

D took 149.67 seconds for training, 124.95 seconds for sampling and 247.32 seconds for optimization. Together these commands took about **8 minutes 42 seconds**, including repeated data preparation and excluding transfers between machines and manual pauses. Training used one GPU on double-rtx. Sampling and optimization used the local CPU. The optimization times in the table cover only the 100 rounds, excluding loading and initial encoding.

## Configurations and reproducibility

| Version | Weights and inference | Work performed |
|---|---|---|
| Legacy branch `deeeb1b` | Historical snapshot | Checked out separately. Sampling failed at startup. |
| A Original master `93f45b5` | Original weights, prior and objective direction | Rescored previous outputs |
| B Inference fixes only | A’s weights, corrected prior and objective direction | Rescored previous outputs |
| C Retrained with fixes | Best weights from standard retraining, same inference as B | Rescored previous outputs |
| D Accelerated training | Best accelerated checkpoint, same inference as C | Used the new full training and sampling run and added 100 local optimization rounds |

### Why legacy has no scores

The legacy [sampling entry point](benchmarks/vae-speed/legacy-check/check.log) and [training entry point](benchmarks/review-1220/legacy/legacy.log) both require the missing `brxngenerator.chemistry.utils` module. In `brxngenerator/models/models.py`, the MPN uses placeholder vectors and the reaction decoder returns a placeholder tree. Fixing imports alone would leave the experiment incomplete.

Loading only the weights for parameter set 0 in PyTorch revealed 23 fragment, 36 reactant and 33 template embedding rows in legacy. The full model has 271, 9,766 and 5,567 respectively. The vocabularies are incompatible. The legacy loss file contains four five-epoch runs without matching full sampling and optimization results. A is the runnable historical reference. Legacy metrics remain unavailable.

### Evaluation protocol

- Training used parameter set 0, seed 42 and no ECC. The original ordering gave 19,080 training routes and 1,000 validation routes. D used the 98th checkpoint (epoch 97). Both training versions had byte-identical fragment vocabularies.
- Prior sampling used 100 local CPU draws with seed 42, temperature 0.4 and up to 50 decoding attempts per draw. A valid draw returned a product. Laboratory feasibility remains untested.
- Optimization started from the original routes encoded by the model, independently of the 100 prior draws. The local IsingMachine simulated annealing solver ran for 100 rounds with seed 1. FM training allowed up to 10,000 epochs with patience 300. The runs did not use Gurobi.
- RDKit canonicalized product SMILES and recomputed positive QED after deduplication within each group, correcting the historical sign convention. Each molecule counted once. Novelty used the 19,074 unique training molecules as its reference. A single run cannot estimate variation across seeds or establish that training acceleration caused the observed differences.

## Records

[Four-way metrics](fast_experiment_metrics.csv) · [Per-round data](fast_experiment_rounds.csv) · [Molecular scores](benchmarks/vae-speed/scored.csv) · [Optimized routes from D](benchmarks/vae-speed/opt/Results/1_qed.txt) · [Optimization log](benchmarks/vae-speed/opt/opt.log) · [Sampling details](vae_sample_metrics.csv) · [Training and sampling report](VAE_SPEED_REPORT.md) · [Earlier experiment](EXPERIMENT_REPORT.md)
