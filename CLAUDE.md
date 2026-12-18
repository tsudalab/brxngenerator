# CLAUDE.md

Guidance for coding agents working on this repository.

## Project Overview

**brxngenerator** is a binary Variational Autoencoder (B-VAE) for molecular synthesis
route generation and molecular property optimization.

- **B-VAE model**: `brxngenerator/core/vae.py` (`bFTRXNVAE`, plus legacy `FTRXNVAE`).
  Binary latent space: `binary_size = latent_size // 2` bits for the fragment tree and
  `binary_size` bits for the reaction tree; optional repetition-code ECC
  (`brxngenerator/core/ecc.py`, `--ecc-type repetition --ecc-R R`).
- **Optimization pipeline** (`mainstream.py`): Factorization Machine surrogate
  (`TorchFM` in `brxngenerator/core/binary_vae_utils.py`) + QUBO solver. Default solver is
  the local `IsingMachineSolver` (vectorised multi-start simulated annealing, no licence
  required). `GurobiQuboSolver` is optional and lazily imported; the project must run
  without Gurobi.
- **Training / sampling entry points**: `trainvae.py`, `sample.py`.

## Environment

- Python >= 3.12, dependencies managed with `uv` (`pyproject.toml`, `uv.lock`).
  `uv sync --extra dev` installs runtime + pytest; `--extra viz` adds plotting deps;
  `--extra gurobi` adds Gurobi (optional).
- Device selection is centralised in `brxngenerator/utils/core.py` (`get_device()`):
  `BRXN_DEVICE=cpu|mps|cuda` overrides; otherwise CUDA > MPS > CPU. `DISABLE_MPS=1` also
  forces CPU. All tensor creation goes through `create_var` / `long_var` / `zeros_var` /
  `float_var` in `brxngenerator/models/networks/nnutils.py` so tensors land on the active
  device directly (no per-call `torch.mps.synchronize()`).
- **Performance**: measured on Apple Silicon at default width (hidden=100, latent=100) the
  CPU is ~2.8x faster than MPS because the tree encoder/decoder is dispatch-bound.
  Use `BRXN_DEVICE=cpu` on macOS for that width; MPS reaches parity around hidden=500.
  Keep tensor ops batched: never build neighbour lists from Python lists of tensors and
  stack them (that was the original MPS bottleneck). The encoders/decoders use dense row
  message tables with CPU-built integer index tables (`index_select` gathers, `cat` to
  append rows; `index_copy` is not supported on MPS).

## Common Commands

```bash
uv sync --extra dev                       # install env
uv run python trainvae.py -n 1            # full training (set 1: hidden 200, latent 100)
uv run python trainvae.py -n 0 --subset 500 --patience 3   # quick smoke test
uv run python sample.py -n 1 --w_save_path <checkpoint> --subset 500
uv run python mainstream.py --seed 1      # property optimization (Ising solver, no Gurobi)
uv run --extra dev pytest -q              # fast smoke tests
```

- Tracked weights live in `weights/`; training runs overwrite
  `weights/.../bvae_best_model_with.pt` and append to `loss_record_with.txt`, so back them
  up before smoke tests.
- Deterministic fragment vocabulary: always build `FragmentVocab(sorted(cset))`;
  `trainvae.py` saves the ordered vocab as `fragment_vocab.txt` next to each checkpoint.
  The canonical checkpoint `weights/hidden_size_100_.../bvae_best_model_with.pt` was
  retrained with this sorted vocab on the full dataset (`-n 0 --epochs 100`, best val loss
  35.674 at epoch 99); the original checkpoint is preserved as
  `bvae_best_model_with_legacy_vocab.pt` (old random vocab order, cannot be mapped back).
  `trainvae.py` saves resumable `train_state.pt` (git-ignored) every epoch and supports
  `--resume` / `--epochs`.
- Original pre-modernization code/formats live on the `legacy` branch (sanitized tip);
  `master` is the modernized main line.
- Data: `data/data.txt` (21217 routes), plus `data/logP_values.txt`, `data/SA_scores.txt`,
  `data/cycle_scores.txt` for logP metric normalization.
- Do not commit `gurobi.lic`, `*.lic`, `.env`, `cache/`, `Results/`,
  `generated_reactions.txt` (ignored by `.gitignore`).
- Legacy notebooks and stale docs were removed; `README.md` is the authoritative guide.
