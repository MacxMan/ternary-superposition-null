# Random ternary weights and interference in superposed features

Does adding random zeros help recover features stored together in a vector? **At a fixed dimension, random zeros leave the expected squared overlap between two features unchanged.** At a fixed information budget, they can change how many dimensions fit.

The distinction matters when comparing ternary weights (−1, 0, +1) with binary weights (−1, +1). In the 192-bit simulation, the binary baseline used 192 dimensions. The table shows how the linear signal-to-noise ratio (SNR) changed as the probability of a zero increased.

| Zero probability | Ternary dimensions | SNR vs. binary | SNR vs. Gaussian at the same dimension |
| ---: | ---: | ---: | ---: |
| ⅓ | 121 | 0.626× | 1.012× |
| 90% | 337 | 1.719× | 0.974× |

At 90% zeros, the apparent gain over binary disappears when compared with random Gaussian vectors of the same size. The Gaussian comparison controls for dimension. It makes no assumption about the storage cost of Gaussian weights.

Across [four readouts](RESULTS.md#performance), no tested setting beat both baselines by at least 10% on either SNR or the load sustained at 6 dB. Smaller effects remain possible. The experiment covers random weights and leaves learned sparsity and hardware performance open.

## Reproduce the comparison

Run from the repository root with Node.js 24 or later. No package installation is needed.

```sh
node src/reproduce.ts
node --test tests/ternarySuperposition.test.ts
```

Check the linear row for 90% zeros against the two ratios above. The tests check implementation details and repeatability. The [linear derivation](RESULTS.md#overlap) explains why the expected overlap is independent of sparsity.

- [Results and methods](RESULTS.md) covers the budget calculation, full comparison and limits.
- [Simulation](src/ternarySuperposition.ts) defines the sampling and measurements. Use `node src/reproduce.ts --json` for the [full report](RESULTS.md#report-fields).
- [Tests](tests/ternarySuperposition.test.ts) cover entropy, normalization, cubic terms and the comparison rule.

[MIT license](LICENSE)
