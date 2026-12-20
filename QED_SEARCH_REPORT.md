# Local Ising search budgets and QED benchmarks

**All 10 seeds exceeded the previous best mean and peak QED.** The new method predicts properties before decoding and restricts the search to one-step reactions with two reactants. This changes the search space. The results do not establish a benefit from longer annealing or an equivalent gain in unconstrained multistep generation.

## Comparison at seed 1

| Metric | B (previous best mean) | D (accelerated training) | Guided search |
|---|---:|---:|---:|
| Optimization rounds | 100 | 100 | 100 |
| Unique products | 315 | 302 | 595 |
| Mean QED | 0.61404 | 0.59459 | **0.92573** |
| Peak QED | 0.94610 | 0.94457 | **0.94839** |
| Mean QED of top 10 | 0.90694 | 0.88424 | 0.94801 |
| Unique products with QED ≥ 0.9 | 3 | 2 | **470** |

B and D come from the [previous comparison](FAST_EXPERIMENT_REPORT.md). Guided search logged all 600 products at seed 1. Including duplicates, mean QED was 0.92588. After deduplication, mean QED exceeded B by 0.31169 and peak QED by about 0.00229. There is little room to raise the peak. Maximizing the eight descriptor contributions independently with RDKit’s default weights gives an idealized reference of about 0.94845, ignoring dependencies between descriptors.

## Stability and controls

Each seed from 1 to 10 ran for 100 rounds with six actual decodes per round. RDKit parsed all 6,000 products. After deduplication within each seed, mean QED ranged from 0.92152 to 0.92657 and peak QED from 0.94812 to 0.94839. The average of the seed means was 0.92416. An average of 464.9 unique products per run reached 0.9. None of the 4,690 unique products across runs appeared among the 19,074 canonical training products. Novelty here refers only to absence from that training set.

Each entry below averages the same three seeds (1–3), with 600 decodes per mode per seed.

| Selection method | Mean QED | Mean of run maxima | Unique products | QED ≥ 0.9 |
|---|---:|---:|---:|---:|
| Random compatible combinations | 0.62638 | 0.93723 | 600.0 | 8.3 |
| Predicted descriptors alone | **0.92416** | 0.94836 | 589.3 | 446.3 |
| Descriptors, VAE prior and Ising batch selection | 0.92368 | 0.94836 | **594.0** | **460.0** |

Property prediction accounted for most of the gain. Adding the VAE prior and Ising selection produced about 14 more high-scoring molecules per run, a slightly lower mean and the same peak. Three seeds are insufficient to establish statistical significance. This comparison did not isolate the individual effects of the VAE prior and the Ising diversity penalty.

## Search procedure and limitations

1. Use D’s best VAE weights and the factorization machine (FM) checkpoint from before the first solve. This avoids reusing feedback from the previous 100 rounds. The FM supplies the initial fragment latent and stays fixed. The formal results exclude a pilot with the final-round FM.
2. Index reactant roles for 52 two-reactant templates from 19,080 training routes. Candidates draw from 9,163 training reactants. For each template, estimate the median change in descriptors from historical examples and add it to the sum of reactant descriptors to predict product properties.
3. Propose 5,000 combinations per round. Keep the 32 highest predicted QED combinations that have yet to enter a shortlist. The VAE decoder scores the joint log probability of each template and reactant pair. A local Ising solver selects six using predicted scores, the prior, repetition penalties and a cardinality constraint. Compute actual QED after constructing each product and retain every result. The original method allowed up to 5,000 free decodes per round and stopped after six successes. Both methods share the round count and success cap, but candidate costs and generation distributions differ.
4. The [audit script](benchmarks/search/audit.py) replayed 9,600 records across the three modes, recomputed canonical SMILES and QED, and verified the deduplicated output. These structural scores cannot establish laboratory feasibility, efficacy or safety.

## Historical API and local search budgets

Lines 149–160 of `5e753f3:bvae_im.py` used FixstarsClient with `timeout=1000`. The [Amplify v0 parameter reference](https://amplify.fixstars.com/en/docs/amplify/v0/reference/generated/amplify.client.FixstarsClientParameters.html) specifies milliseconds and assumes one GPU by default. The old code iterated over returned solutions, then flattened them for decoding. The number of independently explored solutions is unknown. The later `legacy:mainstream.py` used Gurobi at line 96.

The [execution guide](https://amplify.fixstars.com/en/docs/amplify/v1/amplify_ae/advanced.html) distinguishes GPU execution time, attempted flips and samples. Historical server responses were unavailable. This study made no paid API calls. One second alone cannot tell us the historical flip count or establish a local-to-cloud search ratio.

| Local restarts × steps per restart | Flip attempts per solve | Median time over 12 tests |
|---|---:|---:|
| 64 × 2,000 | 128,000 | 0.065 s |
| 512 × 8,000 | 4,096,000 | 0.526 s |
| 1,024 × 16,000 | 16,384,000 | 1.824 s |

For each of four fixed FMs (A–D) and three seeds, all three budgets returned the same 50-bit solution. These 12 comparisons showed no benefit from extra search within the tested range. They do not prove global optimality.

A separate 100-round replay of D solved each round’s FM twice. The default and 32× budgets averaged 0.06535 and 0.53237 seconds per solve. The larger budget supplied the solution for decoding and feedback. Both budgets agreed in all 100 rounds, with 60 distinct bit strings across rounds. The 302-product file matched D byte for byte, with mean QED 0.59459 and peak 0.94457. Local and cloud equivalence remains untested.

## Reproduction and data

[Commands](README.md#4-template-constrained-qed-search) · [Ten seeds and controls](guided_metrics.csv) · [All 600 attempts at seed 1](benchmarks/search/official/guided/1/attempts.csv) · [Unique products at seed 1](benchmarks/search/official/guided/1/1_qed.txt) · [Initial FM](benchmarks/search/initial.pt) · [Budget tests](benchmarks/search/solver.csv) · [Paired solves by round](benchmarks/search/paired/paired.csv) · [Extended search products](benchmarks/search/paired/Results/1_qed.txt)

With a trained VAE and initial FM, indexing took about 10 seconds. Selection and decoding took about 7.2–7.6 seconds per seed for 100 rounds. The original loop also refitted the FM repeatedly, so these timings measure different workloads.
