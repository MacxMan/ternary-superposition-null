# Results and methods

## Overlap

**R01 · Proved.** For two independently sampled feature rows in this model, the expected squared inner product is $1/D$, where $D$ is the dimension.

The [generator](src/ternarySuperposition.ts) divides each row by its length. An all-zero draw becomes a uniformly positioned unit vector with a random sign. Both operations preserve sign symmetry and coordinate permutation symmetry.

For a row $y$, independent sign flips give zero mean and zero expected products between different coordinates. All coordinates have the same expected square and the squares sum to one, so each has expected square $1/D$. For an independent unit row $x$, expanding the square gives

$$
E[(x^T y)^2 \mid x] = \sum_i x_i^2 / D = 1/D.
$$

This is a statement about pairwise linear interference. It does not determine nonlinear performance or guarantee a particular sample SNR.

## Information budget

**R02 · Proved.** With zero probability $p$ and equally likely signs otherwise, the three probabilities are $p$, $(1-p)/2$ and $(1-p)/2$. Their Shannon entropy in bits is

$$
H(p) = -p \log_2 p - (1-p) \log_2((1-p)/2).
$$

Use the limiting value zero for a zero-probability term. The simulation rounds $192/H(p)$ to the nearest dimension. This models ideal average coding cost before normalization, without storage overhead. At $p=1/3$, entropy is about 1.585 bits. The nonzero solution of $H(p)=1$ is approximately 0.772908. At $p=0.9$, entropy is about 0.569 bits.

## Performance

**R03 · Observed.** None of the 32 combinations of eight positive zero probabilities and four readouts met the 10% criterion in the default run.

The [simulation](src/ternarySuperposition.ts) uses seed 20261206, 384 features, three dictionaries and four trials per dictionary. It varies the number of active features across seven loads. The zero probabilities are 0 (binary check), 0.1, 0.2, ⅓, 0.5, 0.65, 0.773, 0.85 and 0.9.

SNR divides squared mean signal gain by mean noise variance on inactive features. The comparison uses the geometric mean of SNR ratios across loads. The second metric interpolates the load (active features divided by 192) at which SNR falls to 6 dB. All three curves must cross for that comparison to qualify.

A setting qualifies if either metric reaches at least 1.10 times **each** baseline on that same metric. This cutoff is a comparison rule. It provides no statistical significance test or general phase-transition criterion.

### Results at 90% zeros

| Readout | SNR vs. binary | SNR vs. Gaussian | 6 dB load vs. binary | 6 dB load vs. Gaussian |
| --- | ---: | ---: | ---: | ---: |
| Linear | 1.719× | 0.974× | 1.699× | 0.970× |
| tanh | 1.738× | 0.976× | 1.687× | 0.974× |
| GELU | 1.842× | 0.980× | 1.772× | 0.995× |
| Cubic | 1.751× | 0.968× | 1.708× | 0.962× |

### Linear and cubic measurements

**R04 · Observed.** Linear SNR ratios relative to binary differed from the rounded dimension ratios by 1.40% on average and 3.55% at most across the grid. At zero sparsity, the paired binary and ternary measurements agreed exactly.

**R05 · Observed.** At equal dimension and 90% zeros, cubic terms with one repeated feature index (2+1) had 1.188 times the binary root mean square (RMS). Terms with three distinct indices had 0.961 times the binary RMS. Before normalization, the fourth moment divided by squared variance is $1/(1-p)$ for these ternary draws, since both raw moments equal $1-p$.

Equal dimension means 192 coordinates for both distributions. Matched bits means the ternary dimension varies with entropy. Gaussian rows use the corresponding ternary dimension.

| $p_0$ | $H(p_0)$ bits | $D_t$ | Equal-$D$ Linear SNR | Matched-Bit SNR vs. 1-Bit | Ternary / Gaussian Null ($D_t$) | Equal-$D$ Cubic `2+1` RMS | Equal-$D$ Cubic Triple RMS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.000` | `1.000` | `192` | `1.000x` | `1.000x` | `1.020x` | `1.000x` | `1.000x` |
| `0.333` | `1.585` | `121` | `1.009x` | `0.626x` | `1.012x` | `1.019x` | `1.007x` |
| `0.773` | `1.000` | `192` | `0.981x` | `0.981x` | `1.000x` | `1.066x` | `0.957x` |
| `0.900` | `0.569` | `337` | `0.990x` | `1.719x` | `0.974x` | `1.188x` | `0.961x` |

The highest minimum SNR ratio across the two baselines occurred with GELU at zero probability 0.773 (0.991× binary and 1.010× Gaussian). The ratios are point estimates from a seeded simulation. No confidence intervals were estimated.

## Report fields

The [CLI](src/reproduce.ts) retains the original JSON keys for compatibility. Use `matchedBudgetComparisons` for individual settings. The legacy `phaseTransitionDetected` flag means at least one setting met the comparison rule. The two `verdict` values `VERIFIED_EFFECT` and `FALSIFIED_BIT_SCALING_ONLY` mean threshold met and threshold missed respectively. Fields containing `Cliff` describe threshold crossings. The `honestTraps` list contains interpretation notes.

## Verification

For v1, the default results were reproduced from revision `22b1a5e` with Node.js 26.13.1. Separate arithmetic checks covered the entropy crossover, dimensions and exact pairwise overlap for dimensions 1–4 at zero probabilities 0, ⅓ and 0.9. The nonlinear comparisons use the repository implementation. The [tests](tests/ternarySuperposition.test.ts) also compare the cubic expansion with direct enumeration.

## References

- D. Achlioptas (2003), *Database-friendly random projections: Johnson-Lindenstrauss with binary coins*
- P. Li, T. J. Hastie, & K. W. Church (2006), *Very sparse random projections*
- D. M. Kane & J. Nelson (2014), *Sparser Johnson-Lindenstrauss transforms*
- S. Ma et al. (2024), *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits* (`BitNet b1.58`)
