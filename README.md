# brxngenerator

**Binary Variational Autoencoder (B-VAE) for molecular synthesis route generation and
molecular property optimization.**

`brxngenerator` learns to encode retrosynthesis trees (fragment trees + reaction template
trees) into a discrete binary latent space and decode them back, then optimizes molecular
properties (QED, logP) with a Factorization Machine surrogate and a QUBO solver.

- Runs on **macOS (Apple Silicon, MPS or CPU)**, **Linux (CUDA or CPU)** and Windows (CPU).
- **No Gurobi required**: the default QUBO solver is a built-in, device-vectorised
  Ising-machine-style solver (multi-start simulated annealing). Gurobi is optional.
- Modern Python packaging (`pyproject.toml` + `uv.lock`), Python >= 3.12.

---

## Latest results

[Template-constrained QED search](QED_SEARCH_REPORT.md) achieved a mean QED of
**0.9242** across 10 seeds and a best score of **0.9484**. This experiment
selects one-step, two-reactant routes using predicted descriptors before
decoding. The descriptor-only control achieved a similar mean. See the
[free-generation baseline](FAST_EXPERIMENT_REPORT.md) for the original task.

[CUDA training](VAE_SPEED_REPORT.md) completed 100 epochs in 77.88 seconds
on one RTX 4090, with 149.67 seconds elapsed including startup and preprocessing.

## Table of contents

1. [Features](#features)
2. [Installation](#installation)
3. [Quick start](#quick-start)
4. [Device selection and performance](#device-selection-and-performance)
5. [Configuration](#configuration)
6. [Command-line reference](#command-line-reference)
7. [Model architecture](#model-architecture)
8. [Evaluation metrics](#evaluation-metrics)
9. [Repository layout](#repository-layout)
10. [Data and checkpoints](#data-and-checkpoints)
11. [Testing](#testing)
12. [Troubleshooting](#troubleshooting)
13. [Security and reproducibility notes](#security-and-reproducibility-notes)
14. [License](#license)

---

## Features

- **Binary VAE architecture** (`bFTRXNVAE`): discrete latent space split into
  `latent_size // 2` bits for the fragment tree and `latent_size // 2` bits for the reaction
  template tree, trained with Gumbel-Softmax and KL regularisation.
- **Message-passing encoders/decoders** for fragment trees (FTEncoder / FTDecoder) and
  reaction trees (RXNEncoder / RXNDecoder), with an RDKit graph MPN for reactant features.
- **Optional error-correcting codes** (repetition code, `--ecc-type repetition --ecc-R R`)
  on the binary latent vector.
- **Molecular property optimization**: encode a dataset into binary latent vectors →
  train a Factorization Machine surrogate → solve the induced QUBO → decode new molecules →
  add them back to the training set.
- **Built-in QUBO solvers**: `IsingMachineSolver` (default, no licence) and optional
  `GurobiQuboSolver`.
- **Standardised evaluation metrics**: validity, QED, uniqueness, novelty, SAS.
- **Device-agnostic and fast**: single device selection path, fully batched tensor ops on
  CPU / MPS / CUDA (see [performance](#device-selection-and-performance)).

---

## Installation

### Requirements

- Python **3.12+**
- A C/C++ toolchain is not needed (all dependencies ship wheels for CPython 3.12 on macOS
  arm64, Linux x86_64/aarch64 and Windows).

### Option A — uv (recommended, reproducible)

[uv](https://docs.astral.sh/uv/) reads `pyproject.toml` and the pinned `uv.lock`.

```bash
git clone https://github.com/tsudalab/brxngenerator.git
cd brxngenerator

uv sync                    # runtime dependencies only
# optional extras:
uv sync --extra dev        # + pytest
uv sync --extra viz        # + matplotlib, pandas, seaborn (plots / KDE / distributions)
uv sync --extra gurobi     # + gurobipy, gurobi-optimods (needs a Gurobi licence)
```

Run commands inside the environment with `uv run python ...` (or activate
`.venv/bin/python`).

### Option B — pip / venv

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e .                 # or: pip install -e ".[viz,dev]"
```

### Linux server with CUDA

The default PyPI `torch` wheel for Linux already contains CUDA kernels for recent CUDA
versions. If you need a specific CUDA build, install PyTorch first from the official index
(see <https://pytorch.org/get-started/previous-versions/>), e.g.:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e .
```

`get_device()` automatically uses CUDA when `torch.cuda.is_available()` is true.

### Upgrading dependencies

```bash
uv lock --upgrade && uv sync   # refresh uv.lock to the newest compatible versions
```

---

## Quick start

All commands are run from the repository root.

### 1. Train a B-VAE

```bash
# Recommended default (parameter set 1: hidden 200, latent 100, depth 2)
uv run python trainvae.py -n 1

# Quick smoke test on a subset (seconds on CPU)
uv run python trainvae.py -n 0 --subset 500 --patience 3

# With repetition-code ECC (requires latent_size % ecc_R == 0)
uv run python trainvae.py -n 5 --ecc-type repetition --ecc-R 3
```

Training uses full-precision Adam, early stopping (`--patience`, default 10) and a tqdm
progress bar. The best model is written to

```
weights/hidden_size_<H>_latent_size_<L>_depth_<D>_beta_<B>_lr_<LR>/bvae_best_model_with.pt
```

The ordered fragment vocabulary used by the run is written next to the checkpoint as
`fragment_vocab.txt`, and per-epoch losses are appended to `loss_record_with.txt` in the
same directory. `train_state.pt` (resumable state, git-ignored) is refreshed after every
epoch and the best checkpoint is written immediately on each validation improvement, so an
interrupted run can be continued with `trainvae.py -n <same set> --resume`. Training is
seeded from `config.RANDOM_SEED` (Python/NumPy/PyTorch), and validation order is
deterministic.

> Training overwrites `bvae_best_model_with.pt` / `fragment_vocab.txt` and appends to
> `loss_record_with.txt` under `weights/`. Copy the directory first if you want to keep the
> shipped checkpoint (parameter set 0). The original pre-retraining checkpoint is preserved
> as `bvae_best_model_with_legacy_vocab.pt` (see [Data and checkpoints](#data-and-checkpoints)).

### 2. Sample molecules

```bash
uv run python sample.py -n 1 \
  --w_save_path weights/hidden_size_200_latent_size_100_depth_2_beta_1.0_lr_0.00001/bvae_best_model_with.pt
# optional: --subset 500 for a fast run, --ecc-type/--ecc-R to match training
```

`sample.py` decodes 10 (subset mode) or 100 (full mode) samples from the prior, writes
valid reactions to `generated_reactions.txt` and prints the validity ratio. The fragment
vocabulary is derived from the dataset actually loaded, so use the full dataset (no
`--subset`) with a checkpoint trained on the full dataset, and `--subset N` only with a
checkpoint trained on the same subset.

### 3. Optimize molecular properties (no Gurobi needed)

For repeated decoding on CPU, run
`BRXN_DEVICE=cpu OMP_NUM_THREADS=1 BRXN_DECODE_THREADS=4 uv run python mainstream.py --seed 1`.
The optional thread override applies during decoding and is process-wide, so use it in a standalone CLI process.
The CPU optimizer shares fragment-tree prefixes within a single proposal and batches
reaction decoding. It keeps at most six successful draws from 5,000 attempts per proposal,
then removes duplicates. Batching changes the order of random draws and can change sampled
products even with a fixed seed. Set `BRXN_SERIAL_DECODE=1` to use the scalar path.
CUDA and MPS retain scalar decoding.

```bash
# default configuration: QED, Ising-machine solver, 100 iterations
uv run python mainstream.py --seed 1

# quick local smoke run
uv run python mainstream.py --seed 1 --subset 500 --iterations 2 \
  --weights weights/hidden_size_100_latent_size_100_depth_2_beta_1.0_lr_0.001/bvae_best_model_with.pt \
  --fm-epochs 200 --fm-patience 50
```

For each iteration the optimizer trains the FM surrogate, converts it to a QUBO, solves it
with `IsingMachineSolver` (or Gurobi if `CLIENT = "gurobi"` in
`brxngenerator/utils/core.py` and the `gurobi` extra is installed), decodes candidate
latent vectors into molecules, scores them and appends new data points. Results are written
to `Results/<seed>_<metric>.txt` with the unnegated property score in the final column.
Keep older negative-score files separate when rerunning a seed. The trained FM cache goes to
`cache/fm_model-<PROP>-<client>-dim<N>-seed<seed>`.

---

### 4. Template-constrained QED search

For the parameter-set 0 CPU experiment, see [search results and controls](QED_SEARCH_REPORT.md).
This optional mode uses the fitted FM once, then selects batches of one-step
routes with descriptor predictions, the VAE prior and a local Ising solver.
Use the matching sorted fragment vocabulary alongside the weights. The output
directory must be fresh for each mode and seed.

```bash
BRXN_DEVICE=cpu uv run python guided_qed.py \
  --weights benchmarks/vae-speed/full/bvae_best_model_with.pt \
  --fm benchmarks/search/initial.pt \
  --train-reference benchmarks/review-1220/train_reference.txt \
  --seeds 1 2 3 --modes guided proxy random --out Results/qed-repeat
```

## Device selection and performance

Device selection lives in one place: `brxngenerator/utils/core.py::get_device()`.

| Environment | Behaviour |
|---|---|
| default | CUDA if available, else MPS if available, else CPU |
| `BRXN_DEVICE=cpu` / `BRXN_DEVICE=mps` / `BRXN_DEVICE=cuda` | force that device |
| `DISABLE_MPS=1` | force CPU (legacy switch) |

All tensor creation (`create_var`, `long_var`, `zeros_var`, `float_var` in
`brxngenerator/models/networks/nnutils.py`) allocates directly on the active device — no
per-call `torch.mps.synchronize()` and no CPU→device copies. The model must be moved to the
same device returned by `get_device()`.

### Measured performance (Apple Silicon, forward + backward, median of 7 warmed runs)

| batch | hidden | latent | CPU (ms/sample) | MPS (ms/sample) |
|---:|---:|---:|---:|---:|
| 256 | 100 | 100 | **1.57** | 4.33 |
| 256 | 300 | 100 | **3.27** | 5.46 |
| 256 | 500 | 100 | **4.88** | 5.67 |
| 64 | 100 | 100 | **2.84** | 10.63 |

**Guidance**

- At the default width (hidden=100) the tree encoder/decoder has a large number of short
  sequential steps (tree depth / DFS trace length) with small tensors, so per-op dispatch
  dominates on MPS. **On macOS at hidden ≤ 300 use CPU: `BRXN_DEVICE=cpu`** (about 2.8×
  faster than MPS at hidden=100).
- At wider layers (hidden ≈ 500) MPS reaches parity, and on CUDA GPUs the batched kernels
  are the right choice. The implementation is fully device-agnostic; no code changes are
  needed when switching devices.
- These numbers were measured with the dense message-table implementation
  (`index_select` gathers + `cat` row appends; `index_copy` is not available on MPS).

### Reproducing the benchmark

```bash
# quick timing on a subset: 3 warmup + 7 timed forward/backward steps
BRXN_DEVICE=cpu uv run python - <<'PY'
# (see tests/test_smoke.py for dataset/vocab construction helpers)
PY
```

---

## Configuration

All defaults live in `brxngenerator/utils/core.py` (there is no YAML config; the old
`config/config.yaml` was unused and removed):

| Setting | Default | Meaning |
|---|---|---|
| `RANDOM_SEED` | 42 | seed for solver / FM / optimization |
| `HIDDEN_SIZE`, `LATENT_SIZE`, `DEPTH` | 100, 100, 2 | B-VAE defaults (parameter set 0) |
| `WEIGHTS_SAVE_PATH` | `weights/hidden_size_100_.../bvae_best_model_with.pt` | default checkpoint for `mainstream.py` |
| `DATA_FILENAME` | `data/data.txt` | route dataset |
| `LOGP_VALUES_PATH`, `SA_SCORES_PATH`, `CYCLE_SCORES_PATH` | `data/*.txt` | logP metric normalisation statistics |
| `FACTOR_NUM` | 8 | FM factor dimension `k` |
| `PARAM_INIT` | 0.03 | FM initialisation scale |
| `METRIC` | `"qed"` | optimized metric (`"qed"` or `"logp"`) |
| `PROP` | `"QED"` | property name used in cache file names |
| `MAX_EPOCH`, `PATIENCE`, `LR`, `BATCH_SIZE`, `DECAY_WEIGHT` | 10000, 300, 0.001, 3000, 0.01 | FM surrogate training |
| `OPTIMIZE_NUM` | 100 | optimization iterations |
| `CLIENT` | `"ising"` | QUBO solver: `"ising"` (default, no licence) or `"gurobi"` |
| `GUROBI_OPTIONS` | `{}` | passed to `GurobiQuboSolver` when `CLIENT="gurobi"` |

### Model parameter sets (`-n`)

| Set | hidden | latent | depth | beta | lr |
|---:|---:|---:|---:|---:|---:|
| 0 | 100 | 100 | 2 | 1.0 | 1e-3 |
| 1 | 200 | 100 | 2 | 1.0 | 1e-5 |
| 2 | 200 | 100 | 3 | 1.0 | 1e-3 |
| 3 | 200 | 100 | 5 | 1.0 | 1e-3 |
| 4 | 200 | 200 | 2 | 1.0 | 1e-3 |
| 5 | 200 | 300 | 2 | 1.0 | 1e-3 |
| 6 | 300 | 100 | 2 | 1.0 | 1e-3 |
| 7 | 500 | 300 | 5 | 1.0 | 1e-3 |

(`trainvae.py` uses lr 1e-5 for set 1, all others 1e-3.)

---

## Command-line reference

### `trainvae.py`

For CUDA training with Triton, run `uv run python trainvae.py -n 0 --fast --epochs 100`.
This uses the same checkpoint directory as the default path. Use a separate
working copy to preserve an existing run. See [VAE benchmarks](VAE_SPEED_REPORT.md)
for timings, validation results and numerical differences.

| Flag | Default | Description |
|---|---|---|
| `-n` | `0` | parameter set index 0–7 |
| `--ecc-type` | `none` | `none` or `repetition` |
| `--ecc-R` | `3` | repetition factor (must divide `latent_size`) |
| `--subset` | all | limit dataset to first N routes (fast testing) |
| `--patience` | `10` | early-stopping patience (epochs) |
| `--min-delta` | `0.0` | minimum validation improvement |
| `--epochs` | `100` (`5` with `--subset`) | maximum training epochs |
| `--fast` | off | Pack route graphs, replay CUDA graphs and overlap checkpoint writes. Use the same flag when resuming. |
| `--resume` | off | resume from `train_state.pt` in the save directory (saved every epoch; includes model, optimizer, scheduler, epoch/patience counters and RNG state). Pair with a larger `--epochs` to extend a completed run. |

### `sample.py`

| Flag | Default | Description |
|---|---|---|
| `-n` | `4` | parameter set index 0–7 (must match the checkpoint) |
| `--w_save_path` | required | path to a trained checkpoint |
| `--ecc-type` | `none` | `none` or `repetition` |
| `--ecc-R` | `3` | repetition factor |
| `--subset` | all | limit dataset / sample count |

### `mainstream.py`

| Flag | Default | Description |
|---|---|---|
| `--seed` | required | random seed for the experiment |
| `--subset` | all | limit dataset for a quick run |
| `--iterations` | `config.OPTIMIZE_NUM` (100) | optimization iterations |
| `--weights` | `config.WEIGHTS_SAVE_PATH` | B-VAE checkpoint path |
| `--fm-epochs` | `config.MAX_EPOCH` (10000) | FM surrogate max epochs |
| `--fm-patience` | `config.PATIENCE` (300) | FM early-stopping patience |

---

## Model architecture

```
                 fragment tree (fragments, clique graph)
                           │
                       FTEncoder ──► root_vec_ft ──► FT_mean  (2·binary_size logits)
                                                      └► gumbel_softmax ──► ft bits
                       FTDecoder ◄── ft bits (one-hot, 2·binary_size)
 reaction tree (templates, molecules)
                           │
                       RXNEncoder ──► root_vec_rxn ──► RXN_mean (2·binary_size logits)
                 (leaf reactants via MPN on RDKit graphs)  └► gumbel_softmax ──► rxn bits
                       RXNDecoder ◄── rxn bits + attention over FTEncoder node states
```

- `binary_size = latent_size // 2`; the latent representation concatenates the
  `binary_size` fragment bits and `binary_size` reaction bits (`latent_size` bits total,
  `encode()` returns the MAP bit vector).
- Encoders/decoders maintain a dense row table of edge/molecule messages
  (`H`, row 0 = zero padding), build integer gather index tables on CPU once per batch, and
  run propagation steps entirely as batched `index_select` / `cat` / linear ops.
- `mpn.py` implements an RDKit graph message-passing network with a per-SMILES graph cache.
- `bFTRXNVAE.encode()` / `encode_posteriors()` provide deterministic bits / posterior
  probabilities `p(z_i=1|x)` for metrics and the FM surrogate features.
- Surrogate: `TorchFM` (`x @ V`, `lin(x)`), QUBO `Q = V Vᵀ` with diagonal replaced by the
  linear weights (`_build_qubo_tensor`). Solvers share the same objective so
  `IsingMachineSolver` and `GurobiQuboSolver` are interchangeable.
- ECC (`core/ecc.py`): repetition code over groups of `R` bits, majority-vote decoding;
  enabled with `--ecc-type repetition`; when enabled, an extra consistency loss is added
  during training and later decoding expands information bits to code bits.

---

## Evaluation metrics

Implemented in `brxngenerator/metrics/` and `brxngenerator/chemistry/utils/evaluate.py`:

| Metric | Definition | Direction |
|---|---|---|
| Valid reaction rate | fraction of generated reactions passing RDKit parsing/validation | higher better |
| Average QED | RDKit `QED.qed`, drug-likeness | higher better |
| Uniqueness | unique canonical SMILES / valid molecules | higher better |
| Novelty | unique valid molecules not in the training set | higher better |
| Average SAS | RDKit synthetic accessibility score (`sascorer`, uses `fpscores.pkl.gz`) | lower better |

---

## Repository layout

```
brxngenerator/
├── brxngenerator/
│   ├── chemistry/            # RDKit helpers, fragment/reaction trees, evaluate.py
│   ├── core/                 # bFTRXNVAE, binary_vae_utils (FM, QUBO solvers, optimizer), ecc.py
│   ├── metrics/              # molecular & latent metrics
│   ├── models/
│   │   ├── encoders/         # FTEncoder, RXNEncoder
│   │   ├── decoders/         # FTDecoder, RXNDecoder
│   │   └── networks/         # MPN, nnutils (GRU, attention, device helpers)
│   └── utils/core.py         # single config + device selection
├── data/                     # data.txt (routes) + logP/SA/cycle statistics
├── weights/                  # shipped checkpoints + loss records
├── tests/test_smoke.py       # fast pytest suite
├── fm_testing/               # standalone FM experiments
├── fpscores.pkl.gz           # SAS frequency scores
├── trainvae.py               # training CLI
├── sample.py                 # sampling CLI
├── mainstream.py             # property-optimization CLI
├── pyproject.toml / uv.lock  # packaging & lockfile
└── README.md
```

---

## Data and checkpoints

- `data/data.txt`: one multistep reaction route per line (21217 routes). Each line encodes
  molecule–template steps; `ReactionTree` parses it and `FragmentTree` decomposes the target
  molecule into fragments.
- `data/logP_values.txt`, `data/SA_scores.txt`, `data/cycle_scores.txt`: means and standard
  deviations used by the logP score.
- `weights/hidden_size_100_latent_size_100_depth_2_beta_1.0_lr_0.001/`:
  - `bvae_best_model_with.pt` — **canonical checkpoint** (parameter set 0, hidden 100 /
    latent 100 / depth 2), retrained with the modernized code and the sorted deterministic
    fragment vocabulary on the full 21,217-route dataset: `trainvae.py -n 0 --epochs 100`
    on Apple Silicon CPU, best validation loss **35.674** at epoch 99 (~64 s/epoch,
    ~1 h 46 min training wall time; early-stopping patience 10). Default for
    `mainstream.py`. Loadable with `strict=True`. Full-dataset `sample.py` check:
    **validity 0.11** (11/100 sampled routes valid, 3 min 1 s including data loading on
    CPU).
  - `fragment_vocab.txt` — exact ordered fragment vocabulary (embedding row order, 271
    fragments) of the canonical checkpoint.
  - `loss_record_with.txt` — per-epoch training/validation losses of the canonical run
    (epochs 0–99).
  - `bvae_best_model_with_legacy_vocab.pt` and `loss_record_with_legacy_vocab.txt` — the
    original pre-modernization checkpoint and loss record, **kept unchanged** for
    reference. It was trained with the old `list(set(...))` vocabulary order; its exact
    vocabulary ordering was never saved, so it is not usable with the current sorted
    vocabulary. Use it only for weight/architecture comparison.
- `weights/hidden_size_200_latent_size_300_depth_2_beta_1.0_lr_0.001/`,
  `weights/compare_ecc/`, `weights/compare_baseline/`: older auxiliary checkpoints kept as
  shipped; no vocab files were saved with them.

**Fragment vocabulary determinism:** the fragment vocabulary is built from
`sorted(fragment_smiles)` in every script (`trainvae.py`, `sample.py`, `mainstream.py`), so
train/sample/optimize processes always map SMILES to the same embedding rows. Earlier
versions used `list(set(...))`, whose order changed between processes; checkpoints trained
that way cannot be mapped back to the sorted order and are not usable for generation.
`trainvae.py` now also writes the ordered vocabulary to `fragment_vocab.txt` alongside
each checkpoint.

**Old code is kept:** the pre-modernization code, docs, notebooks and config are preserved
on the `legacy` branch of this repository (its tip has `gurobi.lic` removed and credential
strings in the prototype notebooks redacted). `master` holds the modernized code.

---

## Testing

```bash
uv sync --extra dev
uv run --extra dev pytest -q
```

`tests/test_smoke.py` runs in a few seconds and checks: imports and device selection /
`BRXN_DEVICE` override, `IsingMachineSolver` against brute-force QUBO optimum on 8 bits,
a VAE forward/backward pass on a tiny dataset (finite losses and gradients, `encode()`
bits, `encode_posteriors()` range), deterministic vocabulary ordering, and `strict=True`
loading of the shipped checkpoint.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `[Warning] Visualization dependencies not available` | install plotting extras: `uv sync --extra viz` (only plotting functions are unavailable; everything else works) |
| `Placeholder storage has not been allocated on MPS device` / device mismatch | move the model to the device returned by `get_device()`, or force CPU (`BRXN_DEVICE=cpu`) before creating tensors |
| MPS is slower than CPU | expected at hidden ≤ 300 on Apple Silicon: run with `BRXN_DEVICE=cpu` |
| `No module named 'gurobipy'` with `CLIENT="gurobi"` | Gurobi is optional; keep `CLIENT="ising"` or `uv sync --extra gurobi` and provide a licence |
| `No module named 'fpscores'` while computing SAS | run from the repository root (or install the package) so `fpscores.pkl.gz` is found |
| Out of memory during training | reduce `BATCH_SIZE` in `brxngenerator/utils/core.py` / use `--subset` |
| RDKit `Chem` warnings | cosmetic; caused by deprecated RDKit stereo-module import |

---

## Security and reproducibility notes

- **No credentials are tracked on `master`.** `gurobi.lic` and the obsolete prototype
  notebooks (`mainstream.ipynb`, `notebooks/mainstream.ipynb`) that contained Gurobi WLS
  credentials were removed, and `*.lic`, `.env` are git-ignored. The `legacy` branch keeps
  the old code with a sanitized tip (licence file removed, credential strings redacted).
- **Action required by maintainers:** the old Gurobi WLS credentials are still present in
  the git history of earlier commits. Revoke/rotate them in the Gurobi license manager if
  that has not been done already (history rewrite is a separate decision).
- Training is deterministic given the data order and seeds (`RANDOM_SEED`, `--seed`); the
  fragment vocabulary is sorted so mapping is stable across processes.
- Large data/weights are still tracked in git (96 MB `data/`, 23 MB `weights/`) for
  out-of-the-box usability; move them to releases or Git LFS if the repository size becomes
  a problem.

---

## License

MIT — see [LICENSE](LICENSE) (Copyright (c) 2022 Dai Hai Nguyen).
