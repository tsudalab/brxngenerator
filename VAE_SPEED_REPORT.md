# Full VAE training benchmark

We used one RTX 4090 on double-rtx, parameter set 0 and seed 42. The original order of the 20,080 usable routes yielded 19,080 training routes and 1,000 validation routes. Each epoch included 19 full batches and a final batch of 80 routes. We kept mixed precision, temperature and KL schedules, validation, early stopping and per-epoch checkpoints.

## Timing and validation

| Version | Training loop (100 epochs) | Speedup | Full command | Best validation loss ↓ |
|---|---:|---:|---:|---:|
| Baseline with fixes | 8,686 s | 1× | No separate timing | 36.915565 |
| Fast, synchronous checkpoints | 86.681 s | 100.2× | 158.074 s | 36.896152 |
| **Fast, asynchronous checkpoints** | **77.880 s** | **111.5×** | **149.673 s** | **36.921783** |

The last ten epochs averaged 0.7603 seconds each, a 105.7× speedup over the baseline’s 80.39 seconds for the same interval. All 2,000 batches used the fast path. Validation loss reached its minimum at epoch 97, 0.00622 (0.017%) above baseline. Preparation took 68.442 seconds. The training loop exceeded the 100× target. The full command lacks a comparable baseline timing.

The [baseline log](benchmarks/review-1220/fixed/train.log) shows 2 hours 11 minutes 23 seconds for the first 90 epochs and 13 minutes 23 seconds for the final ten after resuming. We excluded downtime and the partial epoch interrupted by a GPU memory error. Hardware load may have differed during the earlier baseline run, group C in the [experiment report](EXPERIMENT_REPORT.md). The historical legacy branch lacks a complete runnable implementation.

Loop timing includes CUDA graph warmup, shuffling each epoch, forward and backward passes, parameter updates, validation and the final wait for checkpoint writes. The full command also includes Python startup, input loading, RDKit fragmentation, vocabulary construction and graph packing. Both fast runs started with random weights on a machine with a warm Triton compilation cache.

## Implementation and reproduction

```bash
OMP_NUM_THREADS=4 PYTHONHASHSEED=42 python trainvae.py -n 0 --fast --epochs 100
```

Use PyTorch with CUDA and Triton. This run used PyTorch 2.16.0+cu132. Runs with the same parameter set share an output directory, so preserve existing weights before repeating the experiment. To resume, add `--resume` and raise the total epoch count.

- [Packed computation](brxngenerator/core/packed_vae.py) preprocesses tree dependencies and molecular topology. Each step recomputes features with current weights. Masking only the additional padding preserves the original attention span within each batch.
- [CUDA graphs](brxngenerator/core/graph_training.py) capture full and short batches separately. Replay updates inputs, random samples, temperature and KL weight. Oversized batches use dynamic shapes. The checkpoint thread waits for the CPU snapshot, writes a temporary file and replaces the checkpoint atomically.
- [Triton attention](brxngenerator/core/cuda_attention.py) reads encoder outputs by route ID and accumulates gradients from repeated reads into a shared buffer. Larger hidden layers use the PyTorch implementation.

## Correctness and limitations

[Unit tests](tests/test_packed_vae.py) compare forward results and parameter gradients with the original tree implementation for standard and ECC models, covering dynamic and padded shapes. All 27 CPU tests passed. The CUDA attention test passed separately on double-rtx. A 500-input subset verified checkpoint saving and resumption.

With the same random batch of 1,000 routes and fixed Gumbel noise, both full-precision GPU losses were 145.126724. Relative L2 gradient error was about 3.0×10⁻⁷. Mixed-precision losses were 145.126740 and 145.126724, with about 2.49% relative gradient error at a scale of 4096. Reduction order, GPU random draws and batch order can all change training trajectories. Similar validation losses alone cannot establish better generation quality. This timing test excluded sampling and Ising optimization.

On two additional batches, we varied temperature and KL weight and compared CUDA graph replay with eager packed execution from the same random states. Both methods matched at the displayed precision for total losses of 142.025238 and 145.476364. Relative gradient errors were 0.083% and 0.096%.

[Per-epoch metrics](vae_speed_metrics.csv) · [Synchronous log](benchmarks/vae-speed/full/sync.log) · [Asynchronous log](benchmarks/vae-speed/full/run.log) · [Best weights](benchmarks/vae-speed/full/bvae_best_model_with.pt) · [Fragment vocabulary](benchmarks/vae-speed/full/fragment_vocab.txt)

## Prior sampling with the best checkpoint

The local CPU run used parameter set 0, seed 42, Gumbel temperature 0.4 and up to 50 decoding attempts per draw. The new model took 124.95 seconds including dataset reconstruction. The baseline used the original samples from group C. Both groups used prior sampling without Ising optimization.

| Metric | C Retrained with fixes | Fast model at epoch 97 |
|---|---:|---:|
| Draws returning a product | 12/100 | 16/100 |
| Unique valid molecules | 12 | 16 |
| Unique molecules absent from training | 12 | 16 |
| Mean QED | 0.55675 | 0.67217 |
| Median QED | 0.59126 | 0.68651 |
| Peak QED | 0.80157 | 0.92995 |
| QED ≥ 0.8 | 1 | 4 |

RDKit parsed all products and computed QED after deduplication by canonical SMILES. Novelty used 19,074 unique training products as a reference. Sampling validity rose by four percentage points. This small single-seed sample cannot establish stability, and returning a product does not establish experimental feasibility.

[Per-molecule comparison](vae_sample_metrics.csv) · [New model routes](benchmarks/vae-speed/sample/generated_reactions.txt) · [Sampling log](benchmarks/vae-speed/sample/sample.log)
