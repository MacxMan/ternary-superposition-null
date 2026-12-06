# Exact Null Boundary for Random 1.58-Bit Ternary Superposition

**Verdict:** `FALSIFIED_BIT_SCALING_ONLY` — unstructured i.i.d. ternary weights ($\{-1, 0, +1\}$) exhibit **zero** super-linear interference reduction or phase transition over 1-bit binary weights ($\{-1, +1\}$) across linear, `tanh`, `GELU`, and cubic readouts once Shannon bit budgets ($D_t \cdot H(p_0) = D_1 \cdot 1$) are matched.

## Reproduce in < 5 Seconds (Zero Dependencies)

Requires Node.js `>= 22.6` (`npm install` not needed):

```bash
node src/reproduce.ts
node --test tests/ternarySuperposition.test.ts
```

## Empirical Results (`B = 192` bits, `N = 384`, `seed = 20261206`)

- **`p0 -> 0` binary collapse:** `collapsedToBinary = true`, `maxAbsDiff = 0`
- **Linear entropy scaling vs. $D_t / D_1 = 1 / H(p_0)$:** `meanRelErr = 1.40%`, `maxRelErr = 3.55%`
- **Best joint matched-budget excess** (over both 1-bit binary and matched-dimension continuous Gaussian): `0.991x` vs. binary, `1.010x` vs. Gaussian at `p0 = 0.773`, `gelu` (well below `1.10x`).

| $p_0$ | $H(p_0)$ bits | $D_t$ | Equal-$D$ Linear SNR | Matched-Bit SNR vs. 1-Bit | Ternary / Gaussian Null ($D_t$) | Equal-$D$ Cubic `2+1` RMS | Equal-$D$ Cubic Triple RMS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.000` | `1.000` | `192` | `1.000x` | `1.000x` | `1.020x` | `1.000x` | `1.000x` |
| `0.333` | `1.585` | `121` | `1.009x` | `0.626x` | `1.012x` | `1.019x` | `1.007x` |
| `0.773` | `1.000` | `192` | `0.981x` | `0.981x` | `1.000x` | `1.066x` | `0.957x` |
| `0.900` | `0.569` | `337` | `0.990x` | `1.719x` | `0.974x` | `1.188x` | `0.961x` |

Across all four nonlinearities at $p_0 = 0.90$ ($D_t = 337$), matched-bit ternary SNR (`1.719x`–`1.842x` over 1-bit) and 6 dB breakdown cliffs (`1.687x`–`1.772x`) track the matched-dimension continuous Gaussian null (`0.968x`–`0.980x` SNR ratio; `0.962x`–`0.995x` cliff ratio).

## Why Random Zeros Don't Cancel Interference

1. **Exact $1/D$ cancellation at equal dimension:** Setting $p_0$ weights to `0` reduces coordinate collisions by $(1-p_0)^2$, but unit-norm scaling boosts surviving spikes by $(1-p_0)^{-1/2}$, multiplying squared collision amplitude by $(1-p_0)^{-2}$. Any zero-mean i.i.d. unit-norm dictionary has linear interference variance $1/D$.
2. **Matched bit-budget accounting ($D_t = B / H(p_0)$):** At $p_0 = 1/3$ ($H \approx 1.585$ bits), ternary buys $63\%$ as many coordinates (`0.626x` SNR). Above $p_0^* \approx 0.772908$ ($H(p_0^*) = 1$), entropy-coded zeros buy more coordinates (`1.76x` at $p_0 = 0.90$)—and a plain Gaussian dictionary at the same $D_t = 337$ gets the identical gain.
3. **Kurtosis penalty under cubic nonlinearities:** Binary ($\pm 1$) achieves the global minimum kurtosis ($\kappa = 1$). Sparse ternary raises kurtosis as $\kappa = 1/(1-p_0)$ (`~10` at $p_0 = 0.90$), inflating `2+1` cubic cross-terms (`1.188x` RMS) while distinct-triple cross-terms remain near `1.0x`.

## Scope Boundary (Where Ternary Legitimately Wins)

- **Learned / structured zero placement:** Assigning conflicting features to *disjoint* coordinates via training or coherence minimization (not i.i.d. random draws).
- **Hardware arithmetic & memory:** Replacing FP MACs with conditional add/skip operations and entropy-coded weight compression.

## References

- D. Achlioptas (2003), *Database-friendly random projections: Johnson-Lindenstrauss with binary coins*
- P. Li, T. J. Hastie, & K. W. Church (2006), *Very sparse random projections*
- D. M. Kane & J. Nelson (2014), *Sparser Johnson-Lindenstrauss transforms*
- S. Ma et al. (2024), *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits* (`BitNet b1.58`)
