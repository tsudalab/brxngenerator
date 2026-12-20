# Code review findings

This report documents the original review, before the fixes. File and line references correspond to the reviewed revision. The [experiment report](EXPERIMENT_REPORT.md) covers the subsequent fixes and reruns.

The review covered the core package, training, sampling and optimization entry points, tests and supporting scripts. It included code inspection, numerical and tensor checks, smoke tests and compilation. The smoke tests passed but missed several important behaviors in property optimization, error-correcting code (ECC) training and prior sampling.

## Confirmed issues

### High priority

1. **The QUBO objective differed from the factorization machine prediction.**

   The pairwise term in `TorchFM.forward()` is `0.5 * ((xV)^2 - x^2(V^2))`. Each pair contributes once. The conversion placed the full `V @ V.T` in a symmetric matrix (`brxngenerator/core/binary_vae_utils.py`, lines 59–60 and 70), so `xᵀQx` counted off-diagonal interactions twice. Across all eight three-bit inputs, halving those entries reduced maximum absolute error from `2.7605042` to `4.7683716e-07`.

2. **Property optimization ran in the wrong direction.**

   In `brxngenerator/core/binary_vae_utils.py`, both `prepare_dataset()` (line 429) and the update path (line 295) negated property scores. The default `IsingMachineSolver` maximized `xᵀQx` (lines 78–80). Maximizing the negative score favored lower values of the desired property. Correcting the QUBO coefficients alone would leave this problem in place.

3. **ECC training blocked reconstruction gradients to the latent logits.**

   The ECC branch applied `argmax` to Gumbel-Softmax outputs, followed by ECC decoding, encoding and `one_hot` (`brxngenerator/core/vae.py`, lines 261–269). These discrete operations blocked reconstruction gradients. The consistency loss also depended on `argmax`, so it could not restore that path. The KL term still trained the encoder.

### Medium priority

4. **Prior sampling used a different latent representation from training.**

   Training supplied two class probabilities per binary bit (`brxngenerator/core/vae.py`, lines 251–256, and `brxngenerator/models/decoders/ftdecoder.py`, lines 25–26). The sampler returned raw binary values (`Evaluator.generate_discrete_latent()` in `brxngenerator/chemistry/utils/evaluate.py`, lines 199–231). The vector width matched, but adjacent values did not follow the trained categorical representation. With ECC enabled, the sampler initialized information bits from the full `latent_size` while the VAE used each branch’s `binary_size` (`vae.py`, lines 128–137, and `evaluate.py`, lines 203–229).

5. **VAE training produced an empty validation split for fewer than ten samples.**

   At line 69, `trainvae.py` computed the validation size as `len(data_pairs) // 10`, yielding zero for 0–9 inputs. Training still called `validate()` at line 195, which tried to aggregate an empty DataLoader at line 311. The optimization dataset used a separate split with different behavior.

6. **Sulfur and fluorine shared the unknown feature.**

   A missing comma in `'S' 'F'` at `brxngenerator/models/networks/mpn.py`, line 13, caused Python to concatenate the literals into `'SF'`. Neither element matched its own category, so both fell into `unknown`.

7. **One molecule evaluation path reported uniqueness as novelty.**

   `Evaluator._compute_molecule_metrics()` copied `uniqueness` into `novelty` without comparing against training data (`brxngenerator/chemistry/utils/evaluate.py`, lines 436–437). Collection had already excluded duplicate SMILES, so uniqueness was usually 1 when the sampler reached its target. The separate `novelty_and_uniqueness()` method did compare against training data.

8. **Expected calibration error used predictions as labels.**

   `brxngenerator/metrics/latent/latent_metrics.py`, lines 312–315, set `ground_truth = predictions`. This counted every prediction as correct and prevented ECE from measuring calibration against actual labels.

## Supporting scripts and conditional risks

- `fm_testing/test_fm_hyperparams.py` (lines 25, 66–72 and 91) referenced missing modules `rxnft_vae` and `brxngenerator.core.data_loader`. Its constructor arguments also differed from the `bFTRXNVAE` interface, preventing direct execution.
- `data/filter_dataset.py` imported obsolete modules and wrote filtered data at import time (line 218). These side effects and old paths made the module difficult to reuse.
- `sample.py` (line 156), `mainstream.py` (line 73) and `evaluate.py` (line 531) loaded checkpoints with `torch.load()` without explicitly restricting deserialization. The repository supported PyTorch versions starting at 2.3. Older supported versions exposed a pickle risk with untrusted checkpoints. Trusted weights were unaffected in ordinary use.
- `trainvae.py` created `StepLR` at line 81 but never called `scheduler.step()`. The configured learning-rate decay therefore had no effect. Whether this was a defect depended on the intended training schedule.

## Initial findings withdrawn after verification

- **Dataset encoding retained the autograd graph.** The discrete bits that `bFTRXNVAE.encode()` produced with `argmax` (`brxngenerator/core/vae.py`, lines 182–205) retained no encoder graph in `latent_list`.
- **Every optimization subset below ten rows had an empty test split.** For 1–9 rows the 90/10 split left a nonempty test set. A single row left the training set empty. The empty validation split described above affected VAE training.
- **Prior sampling necessarily crashed with a shape mismatch.** Standard sampling matched decoder input width. The confirmed problem concerned representation and distribution.
- **Every novelty calculation used uniqueness.** Only `_compute_molecule_metrics()` had this issue. The separate `novelty_and_uniqueness()` compared against the training set.

## Original verification record

- `uv run --extra dev pytest -q` passed six tests with one RDKit deprecation warning.
- `uv run python -m compileall -q brxngenerator trainvae.py sample.py mainstream.py` passed.
- Exhaustive FM/QUBO comparison gave a maximum error of `2.7605042` before halving the off-diagonal entries and `4.7683716e-07` afterward.
- The discrete result in the ECC `argmax` gradient check had `requires_grad=False`.
- The original review excluded full training, sampling and property optimization. Passing smoke tests left those paths unverified.
