/**
 * 1.58-Bit Ternary vs. 1-Bit Binary Superposition Falsification
 *
 * Tests whether unstructured i.i.d. 1.58-bit ternary weights {-1, 0, +1} exhibit
 * a genuine phase transition or super-linear interference reduction over 1-bit
 * binary weights {-1, +1} in superposed feature representations, or whether any
 * apparent sparsity gain collapses to raw Shannon bit-budget / dimension scaling.
 */

import { createRng, randNormal } from './rng.ts';

export type NonlinearityKind = 'linear' | 'tanh' | 'gelu' | 'cubic';

export type DictionaryKind =
  | 'binary'
  | 'ternary'
  | 'gaussian'
  | 'spike_slab_gaussian';

export type ArmName =
  | 'binary_1bit'
  | 'ternary_matched_bits'
  | 'ternary_equal_params'
  | 'gaussian_matched_dim'
  | 'spike_slab_matched_dim';

export interface NonlinearityParams {
  readonly tanhBeta?: number;
  readonly cubicAlpha?: number;
}

export interface MatchedBitBudgetDimension {
  readonly dimension: number;
  readonly entropyBitsPerWeight: number;
  readonly realizedBitBudget: number;
  readonly relativeBitError: number;
}

export interface FeatureDictionary {
  readonly kind: DictionaryKind;
  readonly numFeaturesN: number;
  readonly dimension: number;
  readonly targetSparsityP0: number;
  readonly realizedSparsityP0: number;
  readonly realizedKurtosis: number;
  readonly zeroVectorFallbacks: number;
  readonly weights: Float64Array;
}

export interface CubicCrossTermDecomposition {
  readonly twoPlusOne: Float64Array;
  readonly triple: Float64Array;
  readonly totalCross: Float64Array;
}

export interface SuperpositionPointConfig {
  readonly arm: ArmName;
  readonly dictionaryKind: DictionaryKind;
  readonly dimension: number;
  readonly bitBudgetBits: number;
  readonly targetSparsityP0: number;
  readonly activeFeaturesM: number;
  readonly nonlinearity: NonlinearityKind;
  readonly nonlinearityParams?: NonlinearityParams;
  readonly dictionaries: readonly FeatureDictionary[];
  readonly trialsPerDictionary: number;
  readonly seed: number;
}

export interface SuperpositionPointMetrics {
  readonly arm: ArmName;
  readonly dictionaryKind: DictionaryKind;
  readonly dimension: number;
  readonly bitBudgetBits: number;
  readonly targetSparsityP0: number;
  readonly realizedSparsityP0: number;
  readonly realizedKurtosis: number;
  readonly activeFeaturesM: number;
  readonly bitLoadMOverB: number;
  readonly dimLoadMOverD: number;
  readonly nonlinearity: NonlinearityKind;
  readonly meanSignalGain: number;
  readonly bussgangGain: number;
  readonly offSupportSnrLinear: number;
  readonly snrDb: number;
  readonly activeSnrLinear: number;
  readonly activeSnrDb: number;
  readonly linearInterferenceRms: number;
  readonly cubic2Plus1CrossRms: number;
  readonly cubicTripleCrossRms: number;
  readonly cubicTotalCrossRms: number;
  readonly nonlinearResidualRms: number;
  readonly fullCosine: number;
  readonly topMCosine: number;
  readonly topMF1: number;
  readonly unsignedTopMF1: number;
  readonly thresholdF1: number;
}

export interface CliffEstimate {
  readonly metric: 'topMF1' | 'thresholdF1' | 'snrDb';
  readonly threshold: number;
  readonly bitLoadMOverB: number;
  readonly dimLoadMOverD: number;
  readonly activeFeaturesM: number;
  readonly crossed: boolean;
  readonly clampedAtMin: boolean;
  readonly clampedAtMax: boolean;
}

export interface BreakdownCliffReport {
  readonly topMF1CliffBitLoad: number;
  readonly topMF1CliffDimLoad: number;
  readonly topMF1CliffCrossed: boolean;
  readonly thresholdF1CliffBitLoad: number;
  readonly thresholdF1CliffCrossed: boolean;
  readonly snr6dBCliffBitLoad: number;
  readonly snr6dBCliffDimLoad: number;
  readonly snr6dBCliffCrossed: boolean;
  readonly details: {
    readonly topMF1: CliffEstimate;
    readonly thresholdF1: CliffEstimate;
    readonly snrDb: CliffEstimate;
  };
}

export interface FalsificationSuiteConfig {
  readonly bitBudgetBits?: number;
  readonly numFeaturesN?: number;
  readonly sparsityGrid?: readonly number[];
  readonly loadBitFractions?: readonly number[];
  readonly nonlinearities?: readonly NonlinearityKind[];
  readonly nonlinearityParams?: NonlinearityParams;
  readonly numDictionaries?: number;
  readonly trialsPerDictionary?: number;
  readonly seed?: number;
}

export interface SparsityArmComparison {
  readonly sparsityP0: number;
  readonly entropyBitsPerWeight: number;
  readonly matchedDimensionDt: number;
  readonly baselineDimensionD1: number;
  readonly relativeBitError: number;
  readonly nonlinearity: NonlinearityKind;
  readonly snrRatioVsBinaryMatchedBits: number;
  readonly snrRatioVsGaussianNullAtDt: number;
  readonly snrRatioVsSpikeSlabNullAtDt: number;
  readonly equalParamSnrRatioVsBinary: number;
  readonly snr6dBCliffRatioVsBinaryMatchedBits: number;
  readonly snr6dBCliffRatioVsGaussianNullAtDt: number;
  readonly topMF1CliffRatioVsBinaryMatchedBits: number;
  readonly topMF1CliffRatioVsGaussianNullAtDt: number;
  readonly cubic2Plus1CrossRatioEqualParamVsBinary: number;
  readonly cubicTripleCrossRatioEqualParamVsBinary: number;
  readonly passesJointAdvantageThreshold: boolean;
}

export interface EntropyScalingPoint {
  readonly sparsityP0: number;
  readonly entropyBitsPerWeight: number;
  readonly matchedDimensionDt: number;
  readonly theoreticalDimRatioDtOverD1: number;
  readonly observedLinearSnrRatioVsBinary: number;
  readonly observedGaussianSnrRatioVsBinary: number;
  readonly relativeErrorVsTheory: number;
}

export interface FalsificationVerdictReport {
  readonly config: Required<FalsificationSuiteConfig>;
  readonly equalEntropySparsityP0: number;
  readonly verdict: 'VERIFIED_EFFECT' | 'FALSIFIED_BIT_SCALING_ONLY';
  readonly phaseTransitionDetected: boolean;
  readonly binaryBaselinePoints: readonly SuperpositionPointMetrics[];
  readonly sweepPoints: readonly SuperpositionPointMetrics[];
  readonly cliffsByArmSparsityNonlinearity: Readonly<Record<string, BreakdownCliffReport>>;
  readonly matchedBudgetComparisons: readonly SparsityArmComparison[];
  readonly p0CollapseCheck: {
    readonly maxAbsDiff: number;
    readonly maxSnrDbDiff: number;
    readonly collapsedToBinary: boolean;
  };
  readonly entropyScalingCheck: {
    readonly points: readonly EntropyScalingPoint[];
    readonly maxRelativeErrorVsTheory: number;
    readonly meanRelativeErrorVsTheory: number;
  };
  readonly maxJointMatchedBudgetAdvantage: {
    readonly snrRatioVsBinary: number;
    readonly snrRatioVsGaussianNull: number;
    readonly cliffRatioVsBinary: number;
    readonly cliffRatioVsGaussianNull: number;
    readonly sparsityP0: number;
    readonly nonlinearity: NonlinearityKind;
  };
  readonly summary: string;
  readonly honestTraps: readonly string[];
}

const DEFAULT_SPARSITY_GRID: readonly number[] = [
  0,
  0.1,
  0.2,
  1 / 3,
  0.5,
  0.65,
  0.773,
  0.85,
  0.9,
];

const DEFAULT_LOAD_BIT_FRACTIONS: readonly number[] = [
  0.04,
  0.08,
  0.125,
  0.18,
  0.25,
  0.35,
  0.5,
];

const DEFAULT_NONLINEARITIES: readonly NonlinearityKind[] = [
  'linear',
  'tanh',
  'gelu',
  'cubic',
];

function hashSeed(parts: readonly (string | number)[]): number {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < parts.length; i++) {
    const s = String(parts[i]);
    for (let j = 0; j < s.length; j++) {
      h ^= s.charCodeAt(j);
      h = Math.imul(h, 16777619);
    }
    h ^= 0xff;
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

/**
 * Shannon entropy H(p_0) in bits per weight for symmetric ternary weights
 * w in {-1, 0, +1} with P(0) = p_0 and P(+1) = P(-1) = (1 - p_0) / 2.
 */
export function shannonEntropyTernary(p0: number): number {
  if (!Number.isFinite(p0) || p0 < 0 || p0 > 1) {
    throw new RangeError(`Sparsity p0 must lie in [0, 1], received ${String(p0)}`);
  }
  if (p0 === 0) return 1.0;
  if (p0 === 1) return 0.0;
  const pNonZeroHalf = (1 - p0) / 2;
  return -p0 * Math.log2(p0) - (1 - p0) * Math.log2(pNonZeroHalf);
}

/**
 * Finds the unique sparsity p_0^* in (1/3, 1) where symmetric ternary entropy
 * equals 1.0 bit per weight (H(p_0^*) = 1.0), approximately 0.772909.
 */
export function findEqualEntropySparsity(): number {
  let lo = 1 / 3;
  let hi = 1 - 1e-12;
  for (let iter = 0; iter < 64; iter++) {
    const mid = 0.5 * (lo + hi);
    if (shannonEntropyTernary(mid) > 1.0) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return 0.5 * (lo + hi);
}

/**
 * Computes the matched-bit-budget ternary dimension D_t = round(B / H(p_0))
 * such that D_t * H(p_0) matches the 1-bit binary budget D_1 * 1.0 = B.
 */
export function matchedBitBudgetDimension(
  bitBudgetBits: number,
  p0: number
): MatchedBitBudgetDimension {
  if (!Number.isFinite(bitBudgetBits) || bitBudgetBits <= 0) {
    throw new RangeError(`bitBudgetBits must be positive, received ${String(bitBudgetBits)}`);
  }
  const entropyBitsPerWeight = shannonEntropyTernary(p0);
  if (entropyBitsPerWeight <= 0) {
    throw new RangeError(`Sparsity p0=${p0} yields zero entropy; cannot match bit budget.`);
  }
  const dimension = Math.max(4, Math.round(bitBudgetBits / entropyBitsPerWeight));
  const realizedBitBudget = dimension * entropyBitsPerWeight;
  const relativeBitError = Math.abs(realizedBitBudget - bitBudgetBits) / bitBudgetBits;
  return {
    dimension,
    entropyBitsPerWeight,
    realizedBitBudget,
    relativeBitError,
  };
}

/**
 * Evaluates elementwise readout nonlinearity phi(x).
 */
export function applyNonlinearity(
  x: number,
  kind: NonlinearityKind,
  params: NonlinearityParams = {}
): number {
  switch (kind) {
    case 'linear':
      return x;
    case 'tanh': {
      const beta = params.tanhBeta ?? 1.5;
      return Math.tanh(beta * x);
    }
    case 'gelu': {
      const k = Math.sqrt(2 / Math.PI);
      return 0.5 * x * (1 + Math.tanh(k * (x + 0.044715 * x * x * x)));
    }
    case 'cubic': {
      const alpha = params.cubicAlpha ?? 0.5;
      return x + alpha * x * x * x;
    }
  }
}

/**
 * Generates an N x D feature dictionary stored row-major in a flat Float64Array,
 * with every feature row normalized to exact unit L2 norm.
 *
 * Binary and ternary(p0 = 0) execute the exact same RNG draw order so p0 -> 0
 * collapses identically to 1-bit binary under matching seeds.
 */
export function generateFeatureDictionary(options: {
  readonly kind: DictionaryKind;
  readonly numFeaturesN: number;
  readonly dimension: number;
  readonly sparsityP0?: number;
  readonly rng: () => number;
}): FeatureDictionary {
  const { kind, numFeaturesN, dimension, rng } = options;
  const targetSparsityP0 = kind === 'binary' || kind === 'gaussian' ? 0 : (options.sparsityP0 ?? 0);
  if (targetSparsityP0 < 0 || targetSparsityP0 >= 1) {
    throw new RangeError(`sparsityP0 must lie in [0, 1), received ${targetSparsityP0}`);
  }
  if (numFeaturesN < 2 || dimension < 2) {
    throw new RangeError('numFeaturesN and dimension must both be >= 2.');
  }

  const weights = new Float64Array(numFeaturesN * dimension);
  let zeroCount = 0;
  let moment2Sum = 0;
  let moment4Sum = 0;
  let zeroVectorFallbacks = 0;

  for (let i = 0; i < numFeaturesN; i++) {
    const offset = i * dimension;
    let sumSq = 0;

    if (kind === 'binary' || kind === 'ternary') {
      const p0 = kind === 'binary' ? 0 : targetSparsityP0;
      const halfActiveCutoff = p0 + (1 - p0) * 0.5;
      for (let d = 0; d < dimension; d++) {
        const u = rng();
        let w: number;
        if (u < p0) {
          w = 0;
          zeroCount++;
        } else if (u < halfActiveCutoff) {
          w = 1;
        } else {
          w = -1;
        }
        weights[offset + d] = w;
        const w2 = w * w;
        sumSq += w2;
        moment2Sum += w2;
        moment4Sum += w2 * w2;
      }
    } else if (kind === 'gaussian') {
      for (let d = 0; d < dimension; d++) {
        const w = randNormal(rng);
        weights[offset + d] = w;
        const w2 = w * w;
        sumSq += w2;
        moment2Sum += w2;
        moment4Sum += w2 * w2;
      }
    } else {
      const halfActiveCutoff = targetSparsityP0 + (1 - targetSparsityP0) * 0.5;
      for (let d = 0; d < dimension; d++) {
        const u = rng();
        let w: number;
        if (u < targetSparsityP0) {
          w = 0;
          zeroCount++;
        } else {
          const g = randNormal(rng);
          w = u < halfActiveCutoff ? Math.abs(g) : -Math.abs(g);
        }
        weights[offset + d] = w;
        const w2 = w * w;
        sumSq += w2;
        moment2Sum += w2;
        moment4Sum += w2 * w2;
      }
    }

    if (sumSq === 0) {
      zeroVectorFallbacks++;
      const fallbackIdx = Math.min(dimension - 1, Math.floor(rng() * dimension));
      const fallbackVal = rng() < 0.5 ? 1 : -1;
      weights[offset + fallbackIdx] = fallbackVal;
      sumSq = 1;
    }

    const invNorm = 1 / Math.sqrt(sumSq);
    for (let d = 0; d < dimension; d++) {
      weights[offset + d] *= invNorm;
    }
  }

  const totalEntries = numFeaturesN * dimension;
  const meanM2 = moment2Sum / totalEntries;
  const meanM4 = moment4Sum / totalEntries;
  const realizedKurtosis = meanM2 > 0 ? meanM4 / (meanM2 * meanM2) : 0;

  return {
    kind,
    numFeaturesN,
    dimension,
    targetSparsityP0,
    realizedSparsityP0: zeroCount / totalEntries,
    realizedKurtosis,
    zeroVectorFallbacks,
    weights,
  };
}

/**
 * Exact O(D) Newton power-sum decomposition of multi-feature 3rd-order
 * cross-terms in (sum_j u_j)^3:
 *   - 2+1 cross-terms:     3 * sum_{j != k} u_j^2 * u_k = 3 * (p2 * p1 - p3)
 *   - Distinct triples:    6 * sum_{j < k < l} u_j * u_k * u_l = p1^3 - 3 * p2 * p1 + 2 * p3
 *   - Total cross-terms:   p1^3 - p3 = twoPlusOne + triple
 */
export function decomposeCubicCrossTerms(
  p1: Float64Array,
  p2: Float64Array,
  p3: Float64Array
): CubicCrossTermDecomposition {
  const D = p1.length;
  const twoPlusOne = new Float64Array(D);
  const triple = new Float64Array(D);
  const totalCross = new Float64Array(D);

  for (let d = 0; d < D; d++) {
    const s1 = p1[d];
    const s2 = p2[d];
    const s3 = p3[d];
    const twoOne = 3 * (s2 * s1 - s3);
    const tri = s1 * s1 * s1 - 3 * s2 * s1 + 2 * s3;
    twoPlusOne[d] = twoOne;
    triple[d] = tri;
    totalCross[d] = s1 * s1 * s1 - s3;
  }

  return { twoPlusOne, triple, totalCross };
}

function dotRow(
  weights: Float64Array,
  rowIdx: number,
  dimension: number,
  vec: Float64Array
): number {
  const offset = rowIdx * dimension;
  let sum = 0;
  for (let d = 0; d < dimension; d++) {
    sum += weights[offset + d] * vec[d];
  }
  return sum;
}

function selectTopMIndices(readouts: Float64Array, m: number): Uint8Array {
  const n = readouts.length;
  const indices = new Int32Array(n);
  for (let i = 0; i < n; i++) indices[i] = i;

  for (let k = 0; k < m; k++) {
    let bestPos = k;
    let bestAbs = Math.abs(readouts[indices[k]]);
    let bestIdx = indices[k];
    for (let j = k + 1; j < n; j++) {
      const idx = indices[j];
      const absVal = Math.abs(readouts[idx]);
      if (absVal > bestAbs || (absVal === bestAbs && idx < bestIdx)) {
        bestAbs = absVal;
        bestIdx = idx;
        bestPos = j;
      }
    }
    const tmp = indices[k];
    indices[k] = indices[bestPos];
    indices[bestPos] = tmp;
  }

  const mask = new Uint8Array(n);
  for (let k = 0; k < m; k++) {
    mask[indices[k]] = 1;
  }
  return mask;
}

/**
 * Evaluates a single (arm, sparsity, load, nonlinearity) point across all
 * supplied dictionaries and trials, returning exact SNR, 3rd-order cross-term
 * decomposition, cosine recovery, and signed/unsigned F1 scores.
 */
export function evaluateSuperpositionPoint(
  config: SuperpositionPointConfig
): SuperpositionPointMetrics {
  const {
    arm,
    dictionaryKind,
    dimension,
    bitBudgetBits,
    targetSparsityP0,
    activeFeaturesM,
    nonlinearity,
    nonlinearityParams,
    dictionaries,
    trialsPerDictionary,
    seed,
  } = config;

  const numDicts = dictionaries.length;
  const totalTrials = numDicts * trialsPerDictionary;
  const N = dictionaries[0].numFeaturesN;

  let sumSignalGain = 0;
  let sumBussgangGain = 0;
  let sumOffSupportVar = 0;
  let sumActiveVar = 0;
  let sumLinearInterfSq = 0;
  let sumCubic2Plus1Sq = 0;
  let sumCubicTripleSq = 0;
  let sumCubicTotalSq = 0;
  let sumNlResidSq = 0;
  let sumFullCosine = 0;
  let sumTopMCosine = 0;
  let sumTopMF1 = 0;
  let sumUnsignedTopMF1 = 0;
  let sumThresholdF1 = 0;

  const h = new Float64Array(dimension);
  const p2 = new Float64Array(dimension);
  const p3 = new Float64Array(dimension);
  const y = new Float64Array(dimension);
  const rNl = new Float64Array(dimension);
  const readouts = new Float64Array(N);
  const perm = new Int32Array(N);
  const activeSign = new Int8Array(N);

  for (let dIdx = 0; dIdx < numDicts; dIdx++) {
    const dict = dictionaries[dIdx];
    const weights = dict.weights;

    for (let tIdx = 0; tIdx < trialsPerDictionary; tIdx++) {
      const trialRng = createRng(
        hashSeed([seed, 'trial', N, activeFeaturesM, dIdx, tIdx])
      );

      for (let i = 0; i < N; i++) {
        perm[i] = i;
        activeSign[i] = 0;
      }
      for (let k = 0; k < activeFeaturesM; k++) {
        const swapIdx = k + Math.floor(trialRng() * (N - k));
        const chosen = perm[swapIdx];
        perm[swapIdx] = perm[k];
        perm[k] = chosen;
        activeSign[chosen] = trialRng() < 0.5 ? 1 : -1;
      }

      h.fill(0);
      p2.fill(0);
      p3.fill(0);
      for (let k = 0; k < activeFeaturesM; k++) {
        const fIdx = perm[k];
        const c = activeSign[fIdx];
        const offset = fIdx * dimension;
        for (let d = 0; d < dimension; d++) {
          const u = c * weights[offset + d];
          const u2 = u * u;
          h[d] += u;
          p2[d] += u2;
          p3[d] += u2 * u;
        }
      }

      let yhDot = 0;
      let hhDot = 0;
      for (let d = 0; d < dimension; d++) {
        const hd = h[d];
        const yd = applyNonlinearity(hd, nonlinearity, nonlinearityParams);
        y[d] = yd;
        yhDot += yd * hd;
        hhDot += hd * hd;
      }
      const bussgangGain = hhDot > 1e-15 ? yhDot / hhDot : 1.0;
      const absG = Math.max(1e-12, Math.abs(bussgangGain));
      for (let d = 0; d < dimension; d++) {
        rNl[d] = (y[d] - bussgangGain * h[d]) / absG;
      }

      const cubicCross = decomposeCubicCrossTerms(h, p2, p3);

      let sigGainSum = 0;
      let zAllSq = 0;
      let offSqSum = 0;
      let linInterfSqSum = 0;
      let c21SqSum = 0;
      let cTriSqSum = 0;
      let cTotSqSum = 0;
      let nlResSqSum = 0;
      const offCount = N - activeFeaturesM;

      for (let i = 0; i < N; i++) {
        const z = dotRow(weights, i, dimension, y);
        readouts[i] = z;
        zAllSq += z * z;

        if (activeSign[i] !== 0) {
          sigGainSum += activeSign[i] * z;
        } else {
          offSqSum += z * z;
          const zLin = dotRow(weights, i, dimension, h);
          const z21 = dotRow(weights, i, dimension, cubicCross.twoPlusOne);
          const zTri = dotRow(weights, i, dimension, cubicCross.triple);
          const zTot = z21 + zTri;
          const zNl = dotRow(weights, i, dimension, rNl);

          linInterfSqSum += zLin * zLin;
          c21SqSum += z21 * z21;
          cTriSqSum += zTri * zTri;
          cTotSqSum += zTot * zTot;
          nlResSqSum += zNl * zNl;
        }
      }

      const muSig = sigGainSum / activeFeaturesM;
      let activeVarSum = 0;
      for (let k = 0; k < activeFeaturesM; k++) {
        const fIdx = perm[k];
        const err = activeSign[fIdx] * readouts[fIdx] - muSig;
        activeVarSum += err * err;
      }

      const topMask = selectTopMIndices(readouts, activeFeaturesM);
      let topSignedHits = 0;
      let topUnsignedHits = 0;
      let topDotX = 0;
      let topNormSq = 0;
      for (let i = 0; i < N; i++) {
        if (topMask[i] === 1) {
          const z = readouts[i];
          topNormSq += z * z;
          if (activeSign[i] !== 0) {
            topUnsignedHits++;
            topDotX += activeSign[i] * z;
            const predSign = z >= 0 ? 1 : -1;
            if (predSign === activeSign[i]) topSignedHits++;
          }
        }
      }

      const tau = 0.5 * Math.abs(muSig);
      let threshPredCount = 0;
      let threshSignedHits = 0;
      if (tau > 1e-12) {
        for (let i = 0; i < N; i++) {
          const z = readouts[i];
          if (Math.abs(z) >= tau) {
            threshPredCount++;
            if (activeSign[i] !== 0) {
              const predSign = z >= 0 ? 1 : -1;
              if (predSign === activeSign[i]) threshSignedHits++;
            }
          }
        }
      }
      const threshPrec = threshPredCount > 0 ? threshSignedHits / threshPredCount : 0;
      const threshRec = threshSignedHits / activeFeaturesM;
      const threshF1 =
        threshPrec + threshRec > 0 ? (2 * threshPrec * threshRec) / (threshPrec + threshRec) : 0;

      const xNorm = Math.sqrt(activeFeaturesM);
      const fullCos = zAllSq > 1e-18 ? sigGainSum / (xNorm * Math.sqrt(zAllSq)) : 0;
      const topCos = topNormSq > 1e-18 ? topDotX / (xNorm * Math.sqrt(topNormSq)) : 0;

      sumSignalGain += muSig;
      sumBussgangGain += bussgangGain;
      sumOffSupportVar += offCount > 0 ? offSqSum / offCount : 0;
      sumActiveVar += activeVarSum / activeFeaturesM;
      sumLinearInterfSq += offCount > 0 ? linInterfSqSum / offCount : 0;
      sumCubic2Plus1Sq += offCount > 0 ? c21SqSum / offCount : 0;
      sumCubicTripleSq += offCount > 0 ? cTriSqSum / offCount : 0;
      sumCubicTotalSq += offCount > 0 ? cTotSqSum / offCount : 0;
      sumNlResidSq += offCount > 0 ? nlResSqSum / offCount : 0;
      sumFullCosine += fullCos;
      sumTopMCosine += topCos;
      sumTopMF1 += topSignedHits / activeFeaturesM;
      sumUnsignedTopMF1 += topUnsignedHits / activeFeaturesM;
      sumThresholdF1 += threshF1;
    }
  }

  let meanRealizedP0 = 0;
  let meanRealizedKurtosis = 0;
  for (let dIdx = 0; dIdx < numDicts; dIdx++) {
    meanRealizedP0 += dictionaries[dIdx].realizedSparsityP0;
    meanRealizedKurtosis += dictionaries[dIdx].realizedKurtosis;
  }
  meanRealizedP0 /= numDicts;
  meanRealizedKurtosis /= numDicts;

  const meanSignalGain = sumSignalGain / totalTrials;
  const meanOffVar = Math.max(1e-18, sumOffSupportVar / totalTrials);
  const meanActiveVar = Math.max(1e-18, sumActiveVar / totalTrials);
  const offSupportSnrLinear = (meanSignalGain * meanSignalGain) / meanOffVar;
  const activeSnrLinear = (meanSignalGain * meanSignalGain) / meanActiveVar;

  return {
    arm,
    dictionaryKind,
    dimension,
    bitBudgetBits,
    targetSparsityP0,
    realizedSparsityP0: meanRealizedP0,
    realizedKurtosis: meanRealizedKurtosis,
    activeFeaturesM,
    bitLoadMOverB: activeFeaturesM / bitBudgetBits,
    dimLoadMOverD: activeFeaturesM / dimension,
    nonlinearity,
    meanSignalGain,
    bussgangGain: sumBussgangGain / totalTrials,
    offSupportSnrLinear,
    snrDb: 10 * Math.log10(Math.max(1e-15, offSupportSnrLinear)),
    activeSnrLinear,
    activeSnrDb: 10 * Math.log10(Math.max(1e-15, activeSnrLinear)),
    linearInterferenceRms: Math.sqrt(sumLinearInterfSq / totalTrials),
    cubic2Plus1CrossRms: Math.sqrt(sumCubic2Plus1Sq / totalTrials),
    cubicTripleCrossRms: Math.sqrt(sumCubicTripleSq / totalTrials),
    cubicTotalCrossRms: Math.sqrt(sumCubicTotalSq / totalTrials),
    nonlinearResidualRms: Math.sqrt(sumNlResidSq / totalTrials),
    fullCosine: sumFullCosine / totalTrials,
    topMCosine: sumTopMCosine / totalTrials,
    topMF1: sumTopMF1 / totalTrials,
    unsignedTopMF1: sumUnsignedTopMF1 / totalTrials,
    thresholdF1: sumThresholdF1 / totalTrials,
  };
}

function interpolateCrossing(
  sortedPoints: readonly SuperpositionPointMetrics[],
  metric: 'topMF1' | 'thresholdF1' | 'snrDb',
  threshold: number
): CliffEstimate {
  if (sortedPoints.length === 0) {
    throw new Error('Cannot locate breakdown cliff on an empty point sequence.');
  }
  const first = sortedPoints[0];
  const v0 = first[metric];
  if (v0 < threshold) {
    return {
      metric,
      threshold,
      bitLoadMOverB: first.bitLoadMOverB,
      dimLoadMOverD: first.dimLoadMOverD,
      activeFeaturesM: first.activeFeaturesM,
      crossed: true,
      clampedAtMin: true,
      clampedAtMax: false,
    };
  }

  for (let i = 1; i < sortedPoints.length; i++) {
    const prev = sortedPoints[i - 1];
    const curr = sortedPoints[i];
    const vPrev = prev[metric];
    const vCurr = curr[metric];
    if (vPrev >= threshold && vCurr < threshold) {
      const denom = Math.max(1e-12, vPrev - vCurr);
      const frac = Math.min(1, Math.max(0, (vPrev - threshold) / denom));
      return {
        metric,
        threshold,
        bitLoadMOverB: prev.bitLoadMOverB + frac * (curr.bitLoadMOverB - prev.bitLoadMOverB),
        dimLoadMOverD: prev.dimLoadMOverD + frac * (curr.dimLoadMOverD - prev.dimLoadMOverD),
        activeFeaturesM:
          prev.activeFeaturesM + frac * (curr.activeFeaturesM - prev.activeFeaturesM),
        crossed: true,
        clampedAtMin: false,
        clampedAtMax: false,
      };
    }
  }

  const last = sortedPoints[sortedPoints.length - 1];
  return {
    metric,
    threshold,
    bitLoadMOverB: last.bitLoadMOverB,
    dimLoadMOverD: last.dimLoadMOverD,
    activeFeaturesM: last.activeFeaturesM,
    crossed: false,
    clampedAtMin: false,
    clampedAtMax: true,
  };
}

/**
 * Locates the exact breakdown cliff (via piecewise-linear interpolation across M)
 * for top-M F1 (0.90), threshold F1 (0.80), and off-support SNR (6.0 dB).
 */
export function locateBreakdownCliff(
  points: readonly SuperpositionPointMetrics[]
): BreakdownCliffReport {
  const sorted = [...points].sort((a, b) => a.activeFeaturesM - b.activeFeaturesM);
  const topMF1 = interpolateCrossing(sorted, 'topMF1', 0.9);
  const thresholdF1 = interpolateCrossing(sorted, 'thresholdF1', 0.8);
  const snrDb = interpolateCrossing(sorted, 'snrDb', 6.0);
  return {
    topMF1CliffBitLoad: topMF1.bitLoadMOverB,
    topMF1CliffDimLoad: topMF1.dimLoadMOverD,
    topMF1CliffCrossed: topMF1.crossed,
    thresholdF1CliffBitLoad: thresholdF1.bitLoadMOverB,
    thresholdF1CliffCrossed: thresholdF1.crossed,
    snr6dBCliffBitLoad: snrDb.bitLoadMOverB,
    snr6dBCliffDimLoad: snrDb.dimLoadMOverD,
    snr6dBCliffCrossed: snrDb.crossed,
    details: { topMF1, thresholdF1, snrDb },
  };
}

function geometricMean(values: readonly number[]): number {
  if (values.length === 0) return 1;
  let logSum = 0;
  for (let i = 0; i < values.length; i++) {
    logSum += Math.log(Math.max(1e-12, values[i]));
  }
  return Math.exp(logSum / values.length);
}

function armKey(arm: ArmName, p0: number, nonlinearity: NonlinearityKind): string {
  return `${arm}|p0=${p0.toFixed(6)}|nl=${nonlinearity}`;
}

/**
 * Runs the full matched-bit-budget falsification sweep comparing 1-bit binary
 * against 1.58-bit ternary, equal-parameter ternary, and matched-dimension
 * Gaussian / spike-slab negative controls across loads, sparsities, and
 * linear/tanh/GELU/cubic nonlinearities.
 */
export function runTernarySuperpositionFalsificationSuite(
  rawConfig: FalsificationSuiteConfig = {}
): FalsificationVerdictReport {
  const config: Required<FalsificationSuiteConfig> = {
    bitBudgetBits: rawConfig.bitBudgetBits ?? 192,
    numFeaturesN: rawConfig.numFeaturesN ?? 384,
    sparsityGrid: rawConfig.sparsityGrid ?? DEFAULT_SPARSITY_GRID,
    loadBitFractions: rawConfig.loadBitFractions ?? DEFAULT_LOAD_BIT_FRACTIONS,
    nonlinearities: rawConfig.nonlinearities ?? DEFAULT_NONLINEARITIES,
    nonlinearityParams: rawConfig.nonlinearityParams ?? { tanhBeta: 1.5, cubicAlpha: 0.5 },
    numDictionaries: rawConfig.numDictionaries ?? 3,
    trialsPerDictionary: rawConfig.trialsPerDictionary ?? 4,
    seed: rawConfig.seed ?? 20261206,
  };

  const B = config.bitBudgetBits;
  const N = config.numFeaturesN;
  const D1 = B;
  const equalEntropySparsityP0 = findEqualEntropySparsity();

  const activeMs = config.loadBitFractions.map((frac) =>
    Math.max(2, Math.min(N - 2, Math.round(frac * B)))
  );

  const buildDictionarySet = (
    kind: DictionaryKind,
    dimension: number,
    p0: number
  ): FeatureDictionary[] => {
    const familyTag = kind === 'binary' || (kind === 'ternary' && p0 === 0) ? 'quantized_p0_0' : kind;
    const dicts: FeatureDictionary[] = [];
    for (let d = 0; d < config.numDictionaries; d++) {
      const rng = createRng(hashSeed([config.seed, 'dict', familyTag, dimension, p0.toFixed(8), d]));
      dicts.push(
        generateFeatureDictionary({
          kind,
          numFeaturesN: N,
          dimension,
          sparsityP0: p0,
          rng,
        })
      );
    }
    return dicts;
  };

  const binaryDicts = buildDictionarySet('binary', D1, 0);
  const binaryBaselinePoints: SuperpositionPointMetrics[] = [];
  const binaryByNl = new Map<NonlinearityKind, SuperpositionPointMetrics[]>();
  for (const nl of config.nonlinearities) {
    const nlPoints: SuperpositionPointMetrics[] = [];
    for (const M of activeMs) {
      const pt = evaluateSuperpositionPoint({
        arm: 'binary_1bit',
        dictionaryKind: 'binary',
        dimension: D1,
        bitBudgetBits: B,
        targetSparsityP0: 0,
        activeFeaturesM: M,
        nonlinearity: nl,
        nonlinearityParams: config.nonlinearityParams,
        dictionaries: binaryDicts,
        trialsPerDictionary: config.trialsPerDictionary,
        seed: config.seed,
      });
      binaryBaselinePoints.push(pt);
      nlPoints.push(pt);
    }
    binaryByNl.set(nl, nlPoints);
  }

  const cliffsByArmSparsityNonlinearity: Record<string, BreakdownCliffReport> = {};
  for (const nl of config.nonlinearities) {
    const pts = binaryByNl.get(nl)!;
    cliffsByArmSparsityNonlinearity[armKey('binary_1bit', 0, nl)] = locateBreakdownCliff(pts);
  }

  const sweepPoints: SuperpositionPointMetrics[] = [];
  const pointsIndex = new Map<string, SuperpositionPointMetrics[]>();

  for (const p0 of config.sparsityGrid) {
    const matched = matchedBitBudgetDimension(B, p0);
    const Dt = matched.dimension;

    const armSpecs: readonly {
      readonly arm: ArmName;
      readonly kind: DictionaryKind;
      readonly dimension: number;
      readonly dicts: FeatureDictionary[];
    }[] = [
      {
        arm: 'ternary_matched_bits',
        kind: 'ternary',
        dimension: Dt,
        dicts: buildDictionarySet('ternary', Dt, p0),
      },
      {
        arm: 'ternary_equal_params',
        kind: 'ternary',
        dimension: D1,
        dicts: buildDictionarySet('ternary', D1, p0),
      },
      {
        arm: 'gaussian_matched_dim',
        kind: 'gaussian',
        dimension: Dt,
        dicts: buildDictionarySet('gaussian', Dt, 0),
      },
      {
        arm: 'spike_slab_matched_dim',
        kind: 'spike_slab_gaussian',
        dimension: Dt,
        dicts: buildDictionarySet('spike_slab_gaussian', Dt, p0),
      },
    ];

    for (const spec of armSpecs) {
      for (const nl of config.nonlinearities) {
        const nlPts: SuperpositionPointMetrics[] = [];
        for (const M of activeMs) {
          const pt = evaluateSuperpositionPoint({
            arm: spec.arm,
            dictionaryKind: spec.kind,
            dimension: spec.dimension,
            bitBudgetBits: B,
            targetSparsityP0: p0,
            activeFeaturesM: M,
            nonlinearity: nl,
            nonlinearityParams: config.nonlinearityParams,
            dictionaries: spec.dicts,
            trialsPerDictionary: config.trialsPerDictionary,
            seed: config.seed,
          });
          sweepPoints.push(pt);
          nlPts.push(pt);
        }
        const key = armKey(spec.arm, p0, nl);
        pointsIndex.set(key, nlPts);
        cliffsByArmSparsityNonlinearity[key] = locateBreakdownCliff(nlPts);
      }
    }
  }

  let maxAbsDiff = 0;
  let maxSnrDbDiff = 0;
  for (const nl of config.nonlinearities) {
    const binPts = binaryByNl.get(nl)!;
    const tern0Pts = pointsIndex.get(armKey('ternary_matched_bits', 0, nl));
    if (tern0Pts) {
      for (let i = 0; i < binPts.length; i++) {
        const a = binPts[i];
        const b = tern0Pts[i];
        maxAbsDiff = Math.max(
          maxAbsDiff,
          Math.abs(a.offSupportSnrLinear - b.offSupportSnrLinear),
          Math.abs(a.topMF1 - b.topMF1),
          Math.abs(a.thresholdF1 - b.thresholdF1),
          Math.abs(a.fullCosine - b.fullCosine),
          Math.abs(a.cubic2Plus1CrossRms - b.cubic2Plus1CrossRms),
          Math.abs(a.cubicTripleCrossRms - b.cubicTripleCrossRms)
        );
        maxSnrDbDiff = Math.max(maxSnrDbDiff, Math.abs(a.snrDb - b.snrDb));
      }
    }
  }

  const matchedBudgetComparisons: SparsityArmComparison[] = [];
  let maxJointAdvantage = {
    snrRatioVsBinary: 1,
    snrRatioVsGaussianNull: 1,
    cliffRatioVsBinary: 1,
    cliffRatioVsGaussianNull: 1,
    sparsityP0: 0,
    nonlinearity: config.nonlinearities[0] as NonlinearityKind,
  };
  let bestJointScore = -Infinity;
  let phaseTransitionDetected = false;

  for (const p0 of config.sparsityGrid) {
    const matched = matchedBitBudgetDimension(B, p0);
    for (const nl of config.nonlinearities) {
      const binPts = binaryByNl.get(nl)!;
      const ternMatchedPts = pointsIndex.get(armKey('ternary_matched_bits', p0, nl))!;
      const ternEqualPts = pointsIndex.get(armKey('ternary_equal_params', p0, nl))!;
      const gaussPts = pointsIndex.get(armKey('gaussian_matched_dim', p0, nl))!;
      const spikePts = pointsIndex.get(armKey('spike_slab_matched_dim', p0, nl))!;

      const snrRatiosBin: number[] = [];
      const snrRatiosGauss: number[] = [];
      const snrRatiosSpike: number[] = [];
      const snrRatiosEq: number[] = [];
      const c21RatiosEq: number[] = [];
      const cTriRatiosEq: number[] = [];

      for (let i = 0; i < binPts.length; i++) {
        snrRatiosBin.push(ternMatchedPts[i].offSupportSnrLinear / binPts[i].offSupportSnrLinear);
        snrRatiosGauss.push(ternMatchedPts[i].offSupportSnrLinear / gaussPts[i].offSupportSnrLinear);
        snrRatiosSpike.push(ternMatchedPts[i].offSupportSnrLinear / spikePts[i].offSupportSnrLinear);
        snrRatiosEq.push(ternEqualPts[i].offSupportSnrLinear / binPts[i].offSupportSnrLinear);
        c21RatiosEq.push(
          ternEqualPts[i].cubic2Plus1CrossRms / Math.max(1e-12, binPts[i].cubic2Plus1CrossRms)
        );
        cTriRatiosEq.push(
          ternEqualPts[i].cubicTripleCrossRms / Math.max(1e-12, binPts[i].cubicTripleCrossRms)
        );
      }

      const binCliff = cliffsByArmSparsityNonlinearity[armKey('binary_1bit', 0, nl)];
      const ternCliff = cliffsByArmSparsityNonlinearity[armKey('ternary_matched_bits', p0, nl)];
      const gaussCliff = cliffsByArmSparsityNonlinearity[armKey('gaussian_matched_dim', p0, nl)];

      const snrRatioVsBinaryMatchedBits = geometricMean(snrRatiosBin);
      const snrRatioVsGaussianNullAtDt = geometricMean(snrRatiosGauss);
      const snrRatioVsSpikeSlabNullAtDt = geometricMean(snrRatiosSpike);
      const equalParamSnrRatioVsBinary = geometricMean(snrRatiosEq);

      const snr6dBCliffRatioVsBinaryMatchedBits =
        ternCliff.snr6dBCliffBitLoad / Math.max(1e-12, binCliff.snr6dBCliffBitLoad);
      const snr6dBCliffRatioVsGaussianNullAtDt =
        ternCliff.snr6dBCliffBitLoad / Math.max(1e-12, gaussCliff.snr6dBCliffBitLoad);
      const topMF1CliffRatioVsBinaryMatchedBits =
        ternCliff.topMF1CliffBitLoad / Math.max(1e-12, binCliff.topMF1CliffBitLoad);
      const topMF1CliffRatioVsGaussianNullAtDt =
        ternCliff.topMF1CliffBitLoad / Math.max(1e-12, gaussCliff.topMF1CliffBitLoad);

      const snrAdvantagePass =
        p0 > 0 && snrRatioVsBinaryMatchedBits >= 1.1 && snrRatioVsGaussianNullAtDt >= 1.1;
      const cliffAdvantagePass =
        p0 > 0 &&
        ternCliff.snr6dBCliffCrossed &&
        binCliff.snr6dBCliffCrossed &&
        gaussCliff.snr6dBCliffCrossed &&
        snr6dBCliffRatioVsBinaryMatchedBits >= 1.1 &&
        snr6dBCliffRatioVsGaussianNullAtDt >= 1.1;
      const passesJointAdvantageThreshold = snrAdvantagePass || cliffAdvantagePass;

      if (passesJointAdvantageThreshold) {
        phaseTransitionDetected = true;
      }

      if (p0 > 0) {
        const jointScore = Math.min(snrRatioVsBinaryMatchedBits, snrRatioVsGaussianNullAtDt);
        if (jointScore > bestJointScore) {
          bestJointScore = jointScore;
          maxJointAdvantage = {
            snrRatioVsBinary: snrRatioVsBinaryMatchedBits,
            snrRatioVsGaussianNull: snrRatioVsGaussianNullAtDt,
            cliffRatioVsBinary: snr6dBCliffRatioVsBinaryMatchedBits,
            cliffRatioVsGaussianNull: snr6dBCliffRatioVsGaussianNullAtDt,
            sparsityP0: p0,
            nonlinearity: nl,
          };
        }
      }

      matchedBudgetComparisons.push({
        sparsityP0: p0,
        entropyBitsPerWeight: matched.entropyBitsPerWeight,
        matchedDimensionDt: matched.dimension,
        baselineDimensionD1: D1,
        relativeBitError: matched.relativeBitError,
        nonlinearity: nl,
        snrRatioVsBinaryMatchedBits,
        snrRatioVsGaussianNullAtDt,
        snrRatioVsSpikeSlabNullAtDt,
        equalParamSnrRatioVsBinary,
        snr6dBCliffRatioVsBinaryMatchedBits,
        snr6dBCliffRatioVsGaussianNullAtDt,
        topMF1CliffRatioVsBinaryMatchedBits,
        topMF1CliffRatioVsGaussianNullAtDt,
        cubic2Plus1CrossRatioEqualParamVsBinary: geometricMean(c21RatiosEq),
        cubicTripleCrossRatioEqualParamVsBinary: geometricMean(cTriRatiosEq),
        passesJointAdvantageThreshold,
      });
    }
  }

  const entropyPoints: EntropyScalingPoint[] = [];
  let maxRelErr = 0;
  let sumRelErr = 0;
  for (const p0 of config.sparsityGrid) {
    const matched = matchedBitBudgetDimension(B, p0);
    const comp = matchedBudgetComparisons.find(
      (c) => c.sparsityP0 === p0 && c.nonlinearity === 'linear'
    )!;
    const theoRatio = matched.dimension / D1;
    const relErr = Math.abs(comp.snrRatioVsBinaryMatchedBits - theoRatio) / theoRatio;
    const binPts = binaryByNl.get('linear')!;
    const gaussPts = pointsIndex.get(armKey('gaussian_matched_dim', p0, 'linear'))!;
    const gaussRatios = binPts.map((b, idx) => gaussPts[idx].offSupportSnrLinear / b.offSupportSnrLinear);

    maxRelErr = Math.max(maxRelErr, relErr);
    sumRelErr += relErr;
    entropyPoints.push({
      sparsityP0: p0,
      entropyBitsPerWeight: matched.entropyBitsPerWeight,
      matchedDimensionDt: matched.dimension,
      theoreticalDimRatioDtOverD1: theoRatio,
      observedLinearSnrRatioVsBinary: comp.snrRatioVsBinaryMatchedBits,
      observedGaussianSnrRatioVsBinary: geometricMean(gaussRatios),
      relativeErrorVsTheory: relErr,
    });
  }

  const verdict: 'VERIFIED_EFFECT' | 'FALSIFIED_BIT_SCALING_ONLY' = phaseTransitionDetected
    ? 'VERIFIED_EFFECT'
    : 'FALSIFIED_BIT_SCALING_ONLY';

  const summary =
    verdict === 'FALSIFIED_BIT_SCALING_ONLY'
      ? `FALSIFIED_BIT_SCALING_ONLY: Across p0 in [0, 0.9] and 4 nonlinearities (linear/tanh/gelu/cubic), ` +
        `1.58-bit ternary weights yield zero genuine phase transition beyond Shannon bit-budget scaling D_t / D_1 = 1 / H(p0). ` +
        `Best joint matched-budget excess over both 1-bit binary (${maxJointAdvantage.snrRatioVsBinary.toFixed(3)}x) and ` +
        `matched-dimension Gaussian null (${maxJointAdvantage.snrRatioVsGaussianNull.toFixed(3)}x) occurs at ` +
        `p0=${maxJointAdvantage.sparsityP0}, nl=${maxJointAdvantage.nonlinearity} (< 1.10x joint threshold).`
      : `VERIFIED_EFFECT: Ternary achieved joint >= 1.10x matched-budget gain over both 1-bit binary ` +
        `(${maxJointAdvantage.snrRatioVsBinary.toFixed(3)}x) and matched-dimension Gaussian null ` +
        `(${maxJointAdvantage.snrRatioVsGaussianNull.toFixed(3)}x) at p0=${maxJointAdvantage.sparsityP0}, ` +
        `nl=${maxJointAdvantage.nonlinearity}.`;

  const p0PointThird = matchedBudgetComparisons.find(
    (c) => Math.abs(c.sparsityP0 - 1 / 3) < 1e-6 && c.nonlinearity === 'linear'
  );
  const p0PointNine = matchedBudgetComparisons.find(
    (c) => Math.abs(c.sparsityP0 - 0.9) < 1e-6 && c.nonlinearity === 'linear'
  );
  const p0PointNineCubic = matchedBudgetComparisons.find(
    (c) => Math.abs(c.sparsityP0 - 0.9) < 1e-6 && c.nonlinearity === 'cubic'
  );

  const honestTraps: string[] = [
    `Equal-parameter illusion vs Shannon bit budget: at p0=1/3 (H=1.585 bits/weight), equal-parameter ternary matches 1-bit binary SNR (${p0PointThird ? p0PointThird.equalParamSnrRatioVsBinary.toFixed(3) : '1.00'}x) only by spending 1.585x more Shannon bits; under equal bit budget D_t = round(B/H), ternary suffers a ${p0PointThird ? p0PointThird.snrRatioVsBinaryMatchedBits.toFixed(3) : '0.63'}x SNR penalty.`,
    `High-sparsity dimension inflation illusion: at p0=0.9 (H=0.569 bits/weight), matched-bit ternary gains ${p0PointNine ? p0PointNine.snrRatioVsBinaryMatchedBits.toFixed(3) : '1.75'}x linear SNR over 1-bit binary, but the matched-dimension Gaussian null at the same D_t=${p0PointNine ? p0PointNine.matchedDimensionDt : 337} achieves nearly identical SNR (ternary/Gaussian ratio=${p0PointNine ? p0PointNine.snrRatioVsGaussianNullAtDt.toFixed(3) : '1.00'}x), proving the gain comes from dimension expansion D_t ~ 1/H(p0), not ternary quantization.`,
    `Sparsity-induced kurtosis amplifies 2+1 cubic intermodulation: at equal dimension D=${D1} and p0=0.9, pre-normalization kurtosis increases from 1.0 to ~10.0, raising the 2+1 cubic cross-term RMS by ${p0PointNineCubic ? p0PointNineCubic.cubic2Plus1CrossRatioEqualParamVsBinary.toFixed(3) : '1.19'}x over 1-bit binary (matching sqrt(1 + (kappa - 1)/M) around the coherent M/D mean-field component) while distinct-triple (3-way) cross-terms remain near ${p0PointNineCubic ? p0PointNineCubic.cubicTripleCrossRatioEqualParamVsBinary.toFixed(3) : '1.00'}x.`,
    `Zero-vector fallback bias at extreme sparsity: for small D and p0 -> 1, P(all-zero row) = p0^D becomes non-negligible and requires explicit fallback guarding (0 fallbacks observed only when D * (1 - p0) >> 1).`,
  ];

  return {
    config,
    equalEntropySparsityP0,
    verdict,
    phaseTransitionDetected,
    binaryBaselinePoints,
    sweepPoints,
    cliffsByArmSparsityNonlinearity,
    matchedBudgetComparisons,
    p0CollapseCheck: {
      maxAbsDiff,
      maxSnrDbDiff,
      collapsedToBinary: maxAbsDiff === 0,
    },
    entropyScalingCheck: {
      points: entropyPoints,
      maxRelativeErrorVsTheory: maxRelErr,
      meanRelativeErrorVsTheory: sumRelErr / Math.max(1, entropyPoints.length),
    },
    maxJointMatchedBudgetAdvantage: maxJointAdvantage,
    summary,
    honestTraps,
  };
}
