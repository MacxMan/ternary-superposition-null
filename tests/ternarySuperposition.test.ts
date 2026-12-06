import assert from 'node:assert/strict';
import test from 'node:test';
import { createRng, randNormal } from '../src/rng.ts';
import {
  applyNonlinearity,
  decomposeCubicCrossTerms,
  findEqualEntropySparsity,
  generateFeatureDictionary,
  matchedBitBudgetDimension,
  runTernarySuperpositionFalsificationSuite,
  shannonEntropyTernary,
} from '../src/ternarySuperposition.ts';

test('Shannon entropy and matched-bit-budget sizing satisfy exact information-theoretic identities', () => {
  assert.equal(shannonEntropyTernary(0), 1.0);
  assert.equal(shannonEntropyTernary(1), 0.0);
  assert.ok(Math.abs(shannonEntropyTernary(1 / 3) - Math.log2(3)) < 1e-12);
  assert.ok(Math.abs(shannonEntropyTernary(0.5) - 1.5) < 1e-12);

  const pStar = findEqualEntropySparsity();
  assert.ok(Math.abs(pStar - 0.772909) < 1e-4, `Expected p0* ~ 0.772909, got ${pStar}`);
  assert.ok(Math.abs(shannonEntropyTernary(pStar) - 1.0) < 1e-10);

  const h09 = shannonEntropyTernary(0.9);
  assert.ok(h09 > 0.56 && h09 < 0.58, `Expected H(0.9) ~ 0.569, got ${h09}`);

  const grid = [0, 0.1, 0.2, 1 / 3, 0.5, 0.65, 0.773, 0.85, 0.9];
  for (const p0 of grid) {
    const matched = matchedBitBudgetDimension(192, p0);
    assert.ok(
      matched.relativeBitError < 0.01,
      `Bit-budget rounding error too large at p0=${p0}: ${matched.relativeBitError}`
    );
  }
});

test('decomposeCubicCrossTerms matches brute-force O(M^3) triple expansion to machine precision', () => {
  const M = 6;
  const D = 32;
  const rng = createRng(1337);
  const vectors: Float64Array[] = [];
  const p1 = new Float64Array(D);
  const p2 = new Float64Array(D);
  const p3 = new Float64Array(D);

  for (let m = 0; m < M; m++) {
    const v = new Float64Array(D);
    for (let d = 0; d < D; d++) {
      const val = randNormal(rng) * 0.35;
      v[d] = val;
      p1[d] += val;
      p2[d] += val * val;
      p3[d] += val * val * val;
    }
    vectors.push(v);
  }

  const fast = decomposeCubicCrossTerms(p1, p2, p3);

  for (let d = 0; d < D; d++) {
    let brute21 = 0;
    for (let a = 0; a < M; a++) {
      for (let b = 0; b < M; b++) {
        if (a !== b) {
          brute21 += 3 * vectors[a][d] * vectors[a][d] * vectors[b][d];
        }
      }
    }

    let bruteTriple = 0;
    for (let a = 0; a < M; a++) {
      for (let b = a + 1; b < M; b++) {
        for (let c = b + 1; c < M; c++) {
          bruteTriple += 6 * vectors[a][d] * vectors[b][d] * vectors[c][d];
        }
      }
    }

    assert.ok(
      Math.abs(fast.twoPlusOne[d] - brute21) < 1e-12,
      `2+1 mismatch at d=${d}: ${fast.twoPlusOne[d]} vs ${brute21}`
    );
    assert.ok(
      Math.abs(fast.triple[d] - bruteTriple) < 1e-12,
      `triple mismatch at d=${d}: ${fast.triple[d]} vs ${bruteTriple}`
    );
    assert.ok(
      Math.abs(fast.totalCross[d] - (brute21 + bruteTriple)) < 1e-12,
      `total mismatch at d=${d}`
    );
  }
});

test('generateFeatureDictionary enforces exact unit-norm rows and zero-vector guard', () => {
  const dict = generateFeatureDictionary({
    kind: 'ternary',
    numFeaturesN: 64,
    dimension: 120,
    sparsityP0: 0.9,
    rng: createRng(99),
  });
  for (let i = 0; i < dict.numFeaturesN; i++) {
    let normSq = 0;
    for (let d = 0; d < dict.dimension; d++) {
      const w = dict.weights[i * dict.dimension + d];
      normSq += w * w;
    }
    assert.ok(Math.abs(normSq - 1.0) < 1e-12, `Row ${i} normSq=${normSq}`);
  }
  assert.equal(applyNonlinearity(0, 'linear'), 0);
  assert.equal(applyNonlinearity(0, 'tanh'), 0);
  assert.equal(applyNonlinearity(0, 'gelu'), 0);
  assert.equal(applyNonlinearity(0, 'cubic'), 0);
});

test('Full falsification suite: determinism, exact p0->0 collapse, entropy scaling, cubic kurtosis, and verdict consistency', () => {
  const reportA = runTernarySuperpositionFalsificationSuite();
  const reportB = runTernarySuperpositionFalsificationSuite();

  assert.equal(reportA.verdict, reportB.verdict);
  assert.equal(reportA.summary, reportB.summary);
  assert.deepEqual(reportA.matchedBudgetComparisons, reportB.matchedBudgetComparisons);

  assert.equal(reportA.p0CollapseCheck.collapsedToBinary, true);
  assert.equal(reportA.p0CollapseCheck.maxAbsDiff, 0);
  assert.equal(reportA.p0CollapseCheck.maxSnrDbDiff, 0);

  assert.ok(
    reportA.entropyScalingCheck.maxRelativeErrorVsTheory < 0.12,
    `Linear entropy scaling error exceeded 12%: ${reportA.entropyScalingCheck.maxRelativeErrorVsTheory}`
  );
  const pThird = reportA.matchedBudgetComparisons.find(
    (c) => Math.abs(c.sparsityP0 - 1 / 3) < 1e-6 && c.nonlinearity === 'linear'
  )!;
  const pNine = reportA.matchedBudgetComparisons.find(
    (c) => Math.abs(c.sparsityP0 - 0.9) < 1e-6 && c.nonlinearity === 'linear'
  )!;
  assert.ok(
    pThird.snrRatioVsBinaryMatchedBits < 0.72,
    `Expected p0=1/3 matched-bit penalty (~0.63x), got ${pThird.snrRatioVsBinaryMatchedBits}`
  );
  assert.ok(
    pNine.snrRatioVsBinaryMatchedBits > 1.55,
    `Expected p0=0.9 matched-bit dimension scaling (~1.76x), got ${pNine.snrRatioVsBinaryMatchedBits}`
  );

  assert.ok(
    Math.abs(pNine.snrRatioVsGaussianNullAtDt - 1.0) < 0.1,
    `Expected ternary/Gaussian ratio ~1.0 at D_t(0.9), got ${pNine.snrRatioVsGaussianNullAtDt}`
  );

  const pSixFiveCubic = reportA.matchedBudgetComparisons.find(
    (c) => Math.abs(c.sparsityP0 - 0.65) < 1e-6 && c.nonlinearity === 'cubic'
  )!;
  const pNineCubic = reportA.matchedBudgetComparisons.find(
    (c) => Math.abs(c.sparsityP0 - 0.9) < 1e-6 && c.nonlinearity === 'cubic'
  )!;
  assert.ok(
    pNineCubic.cubic2Plus1CrossRatioEqualParamVsBinary > 1.12 &&
      pNineCubic.cubic2Plus1CrossRatioEqualParamVsBinary >
        pSixFiveCubic.cubic2Plus1CrossRatioEqualParamVsBinary,
    `Expected monotonic 2+1 cubic cross-term kurtosis boost (>1.12x at p0=0.9), got ${pNineCubic.cubic2Plus1CrossRatioEqualParamVsBinary}`
  );
  assert.ok(
    Math.abs(pNineCubic.cubicTripleCrossRatioEqualParamVsBinary - 1.0) < 0.15,
    `Expected distinct-triple cross-term invariance (~1.0x) at p0=0.9, got ${pNineCubic.cubicTripleCrossRatioEqualParamVsBinary}`
  );

  for (const nl of reportA.config.nonlinearities) {
    const pts = reportA.binaryBaselinePoints.filter((p) => p.nonlinearity === nl);
    assert.ok(pts[0].snrDb > pts[pts.length - 1].snrDb + 4.0, `Expected SNR drop with load for ${nl}`);
    const cliff = reportA.cliffsByArmSparsityNonlinearity[`binary_1bit|p0=0.000000|nl=${nl}`];
    assert.ok(cliff !== undefined);
    assert.ok(cliff.topMF1CliffBitLoad > 0 && cliff.topMF1CliffBitLoad <= 0.5);
  }

  const anyJointPass = reportA.matchedBudgetComparisons.some(
    (c) => c.passesJointAdvantageThreshold
  );
  assert.equal(reportA.phaseTransitionDetected, anyJointPass);
  assert.equal(
    reportA.verdict,
    anyJointPass ? 'VERIFIED_EFFECT' : 'FALSIFIED_BIT_SCALING_ONLY'
  );
  assert.ok(reportA.honestTraps.length >= 3);
});
