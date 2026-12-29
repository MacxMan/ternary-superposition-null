/**
 * Zero-dependency CLI runner reproducing the matched-budget comparison.
 * Usage:
 *   node src/reproduce.ts
 *   node src/reproduce.ts --json
 */

import { runTernarySuperpositionFalsificationSuite } from './ternarySuperposition.ts';

const asJson = process.argv.includes('--json');
const startedAt = performance.now();
const report = runTernarySuperpositionFalsificationSuite();
const elapsedMs = performance.now() - startedAt;

if (asJson) {
  console.log(JSON.stringify({ elapsedMs: Number(elapsedMs.toFixed(2)), report }, null, 2));
} else {
  printTables();
}

function printTables() {
  const fmt = (n: number, digits = 3): string => n.toFixed(digits);
  const keyP0s = [0, 1 / 3, 0.773, 0.9];

  console.log(`${report.summary} (elapsed=${elapsedMs.toFixed(1)} ms)`);
  console.log(
    `Config: B=${report.config.bitBudgetBits} bits, N=${report.config.numFeaturesN}, ` +
      `seed=${report.config.seed}, equal-entropy p0*=${fmt(report.equalEntropySparsityP0, 6)}`
  );
  console.log(
    `Binary check at p0 = 0: collapsedToBinary=${report.p0CollapseCheck.collapsedToBinary}, ` +
      `maxAbsDiff=${report.p0CollapseCheck.maxAbsDiff}`
  );
  console.log(
    `Linear entropy scaling vs rounded D_t/D_1: ` +
      `meanRelErr=${(report.entropyScalingCheck.meanRelativeErrorVsTheory * 100).toFixed(2)}%, ` +
      `maxRelErr=${(report.entropyScalingCheck.maxRelativeErrorVsTheory * 100).toFixed(2)}%`
  );
  console.log('');
  console.log('### Matched-Bit-Budget & Control Summary (Linear + Cubic)');
  console.log(
    '| p0 | H(p0) | D_t | Equal-D Linear SNR | Matched-Bit SNR vs 1-Bit | Ternary / Gaussian (D_t) | Equal-D Cubic 2+1 RMS | Equal-D Cubic Triple RMS |'
  );
  console.log(
    '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'
  );

  for (const p0 of keyP0s) {
    const lin = report.matchedBudgetComparisons.find(
      (c) => Math.abs(c.sparsityP0 - p0) < 1e-3 && c.nonlinearity === 'linear'
    );
    const cub = report.matchedBudgetComparisons.find(
      (c) => Math.abs(c.sparsityP0 - p0) < 1e-3 && c.nonlinearity === 'cubic'
    );
    if (!lin || !cub) continue;
    console.log(
      `| ${fmt(lin.sparsityP0)} | ${fmt(lin.entropyBitsPerWeight)} | ${lin.matchedDimensionDt} | ` +
        `${fmt(lin.equalParamSnrRatioVsBinary)}x | ${fmt(lin.snrRatioVsBinaryMatchedBits)}x | ` +
        `${fmt(lin.snrRatioVsGaussianNullAtDt)}x | ${fmt(cub.cubic2Plus1CrossRatioEqualParamVsBinary)}x | ` +
        `${fmt(cub.cubicTripleCrossRatioEqualParamVsBinary)}x |`
    );
  }

  console.log('');
  console.log('### Readout comparisons (p0 = 0.90 vs. 1-Bit & Matched-Dim Gaussian)');
  console.log('| Nonlinearity | Matched-Bit SNR vs 1-Bit | Ternary / Gaussian | 6 dB load vs 1-Bit | 6 dB load vs Gaussian |');
  console.log('| :--- | ---: | ---: | ---: | ---: |');
  for (const nl of report.config.nonlinearities) {
    const c = report.matchedBudgetComparisons.find(
      (row) => Math.abs(row.sparsityP0 - 0.9) < 1e-6 && row.nonlinearity === nl
    );
    if (!c) continue;
    console.log(
      `| ${nl} | ${fmt(c.snrRatioVsBinaryMatchedBits)}x | ${fmt(c.snrRatioVsGaussianNullAtDt)}x | ` +
        `${fmt(c.snr6dBCliffRatioVsBinaryMatchedBits)}x | ${fmt(c.snr6dBCliffRatioVsGaussianNullAtDt)}x |`
    );
  }

}
