/**
 * Tensor-core and distributed-inference physics primitives (pure functions).
 *
 * Exact TypeScript mirror of
 * services/roofline-engine-python/app/tensor_core_physics.py.
 * Every expression is evaluated in the same operation order as the Python
 * reference so that both runtimes agree with tests/golden_vectors.json to
 * within 1e-9 relative tolerance.
 *
 * Units: TFLOP/s, TB/s, FLOP/Byte; parameter counts in billions (1 B = 1e9);
 * memory results in bytes (SI).
 */

export interface TensorGpuSpec {
  readonly peakTflopsFp16: number;
  readonly peakTflopsFp8: number;
  readonly peakTflopsFp4: number | null;
  readonly hbmBwTbs: number;
  readonly hbmGb: number;
  readonly sramKibPerSm: number;
  readonly sms: number;
}

export type TensorGpuId = "H100_SXM" | "B200";

export const TENSOR_GPU_SPECS: Readonly<Record<TensorGpuId, TensorGpuSpec>> = {
  H100_SXM: {
    peakTflopsFp16: 989,
    peakTflopsFp8: 1979,
    peakTflopsFp4: null,
    hbmBwTbs: 3.35,
    hbmGb: 80,
    sramKibPerSm: 228,
    sms: 132,
  },
  B200: {
    peakTflopsFp16: 2250,
    peakTflopsFp8: 4500,
    peakTflopsFp4: 9000,
    hbmBwTbs: 8.0,
    hbmGb: 192,
    sramKibPerSm: 228,
    sms: 148,
  },
};

export type RooflineRegime = "MEMORY_BOUND" | "COMPUTE_BOUND";
export type ZeroStage = 0 | 1 | 2 | 3;

export interface KvCacheInput {
  nLayers: number;
  nKvHeads: number;
  dHead: number;
  seqLen: number;
  batch: number;
  bytesPerElem: number;
}

export interface FlashAttentionInput {
  seqLen: number;
  dHead: number;
  sramBytes: number;
  bytesPerElem: number;
}

export interface FlashAttentionIo {
  naiveBytes: number;
  flashBytes: number;
  savingsRatio: number;
}

export interface ZeroMemoryInput {
  paramsB: number;
  nGpus: number;
  stage: ZeroStage;
  optimizerK?: number;
}

export interface TpPpInput {
  paramsB: number;
  bytesPerParam: number;
  tp: number;
  pp: number;
}

export interface MoeInput {
  totalParamsB: number;
  activeParamsB: number;
  bytesPerParam: number;
}

export interface MoeFootprint {
  hbmWeightBytes: number;
  flopsPerToken: number;
  activeRatio: number;
}

export interface PagedAttentionInput {
  seqLens: readonly number[];
  blockSize?: number;
  reservedMaxLen: number;
}

export interface PagedAttentionWaste {
  pagedWastePct: number;
  contiguousWastePct: number;
}

/* ------------------------------------------------------------------------ */
/* Validation helpers                                                        */
/* ------------------------------------------------------------------------ */
function num(name: string, value: unknown, positive = false): number {
  if (typeof value !== "number") {
    throw new RangeError(name + " must be a number");
  }
  if (!Number.isFinite(value)) {
    throw new RangeError(name + " must be finite");
  }
  if (value < 0) {
    throw new RangeError(name + " must be non-negative");
  }
  if (positive && value <= 0) {
    throw new RangeError(name + " must be positive");
  }
  return value;
}

function int(name: string, value: unknown, minimum = 0): number {
  const v = num(name, value);
  if (!Number.isInteger(v)) {
    throw new RangeError(name + " must be an integer");
  }
  if (v < minimum) {
    throw new RangeError(name + " must be >= " + String(minimum));
  }
  return v;
}

/* ------------------------------------------------------------------------ */
/* Roofline                                                                  */
/* ------------------------------------------------------------------------ */
export function ridgePoint(peakTflops: number, peakBwTbs: number): number {
  const p = num("peakTflops", peakTflops, true);
  const b = num("peakBwTbs", peakBwTbs, true);
  return p / b;
}

export function attainableTflops(ai: number, peakTflops: number, peakBwTbs: number): number {
  const a = num("ai", ai);
  const p = num("peakTflops", peakTflops, true);
  const b = num("peakBwTbs", peakBwTbs, true);
  return Math.min(p, a * b);
}

export function rooflineRegime(ai: number, peakTflops: number, peakBwTbs: number): RooflineRegime {
  const a = num("ai", ai);
  const ridge = ridgePoint(peakTflops, peakBwTbs);
  return a < ridge ? "MEMORY_BOUND" : "COMPUTE_BOUND";
}

export function prefillIntensity(batch: number, promptTokens: number, bytesPerParam: number): number {
  const bt = int("batch", batch, 1);
  const t = int("promptTokens", promptTokens, 1);
  const bp = num("bytesPerParam", bytesPerParam, true);
  return (2 * bt * t) / bp;
}

export function decodeIntensity(batch: number, bytesPerParam: number): number {
  const bt = int("batch", batch, 1);
  const bp = num("bytesPerParam", bytesPerParam, true);
  return (2 * bt) / bp;
}

/* ------------------------------------------------------------------------ */
/* Memory footprints                                                         */
/* ------------------------------------------------------------------------ */
export function kvCacheBytes(input: KvCacheInput): number {
  const l = int("nLayers", input.nLayers, 1);
  const h = int("nKvHeads", input.nKvHeads, 1);
  const d = int("dHead", input.dHead, 1);
  const s = int("seqLen", input.seqLen);
  const b = int("batch", input.batch, 1);
  const e = num("bytesPerElem", input.bytesPerElem, true);
  return 2 * l * h * d * s * b * e;
}

export function flashAttentionIo(input: FlashAttentionInput): FlashAttentionIo {
  const n = int("seqLen", input.seqLen, 1);
  const d = int("dHead", input.dHead, 1);
  const sram = num("sramBytes", input.sramBytes, true);
  const e = num("bytesPerElem", input.bytesPerElem, true);
  const mEl = Math.floor(sram / e);
  const br = Math.max(1, Math.floor(mEl / (4 * d)));
  const naiveElems = 4 * n * d + 4 * n * n;
  const flashElems = 2 * n * d + Math.ceil(n / br) * 2 * n * d;
  const naiveBytes = naiveElems * e;
  const flashBytes = flashElems * e;
  return { naiveBytes, flashBytes, savingsRatio: naiveBytes / flashBytes };
}

export function zeroMemoryPerGpuBytes(input: ZeroMemoryInput): number {
  const psi = num("paramsB", input.paramsB) * 1e9;
  const n = int("nGpus", input.nGpus, 1);
  const k = num("optimizerK", input.optimizerK ?? 12);
  const stage: unknown = input.stage;
  if (stage === 0) return (4 + k) * psi;
  if (stage === 1) return 4 * psi + (k * psi) / n;
  if (stage === 2) return 2 * psi + ((2 + k) * psi) / n;
  if (stage === 3) return ((4 + k) * psi) / n;
  throw new RangeError("stage must be 0, 1, 2 or 3");
}

export function tpPpWeightBytesPerGpu(input: TpPpInput): number {
  const p = num("paramsB", input.paramsB);
  const bp = num("bytesPerParam", input.bytesPerParam, true);
  const t = int("tp", input.tp, 1);
  const q = int("pp", input.pp, 1);
  return (p * 1e9 * bp) / (t * q);
}

export function moeFootprint(input: MoeInput): MoeFootprint {
  const total = num("totalParamsB", input.totalParamsB, true);
  const active = num("activeParamsB", input.activeParamsB);
  const bp = num("bytesPerParam", input.bytesPerParam, true);
  if (active > total) {
    throw new RangeError("activeParamsB must not exceed totalParamsB");
  }
  return {
    hbmWeightBytes: total * 1e9 * bp,
    flopsPerToken: 2 * active * 1e9,
    activeRatio: active / total,
  };
}

export function pagedAttentionWaste(input: PagedAttentionInput): PagedAttentionWaste {
  if (!Array.isArray(input.seqLens) || input.seqLens.length === 0) {
    throw new RangeError("seqLens must be a non-empty array");
  }
  const bs = int("blockSize", input.blockSize ?? 16, 1);
  const reserved = int("reservedMaxLen", input.reservedMaxLen, 1);
  const lens = input.seqLens.map((x) => int("seqLens[i]", x));
  let totalLen = 0;
  let totalAlloc = 0;
  for (const length of lens) {
    if (length > reserved) {
      throw new RangeError("seqLens must not exceed reservedMaxLen");
    }
    const alloc = Math.ceil(length / bs) * bs;
    totalAlloc += alloc;
    totalLen += length;
  }
  const paged = totalAlloc === 0 ? 0 : (100 * (totalAlloc - totalLen)) / totalAlloc;
  const contiguous = 100 * (1 - totalLen / (lens.length * reserved));
  return { pagedWastePct: paged, contiguousWastePct: contiguous };
}

export function speculativeExpectedTokens(alpha: number, k: number): number {
  const a = num("alpha", alpha);
  if (a > 1) {
    throw new RangeError("alpha must be in [0, 1]");
  }
  const kk = int("k", k);
  if (a === 1) return kk + 1;
  return (1 - a ** (kk + 1)) / (1 - a);
}

export function costPerMillionTokensUsd(gpuHourlyUsd: number, nGpus: number, tokensPerSec: number): number {
  const price = num("gpuHourlyUsd", gpuHourlyUsd);
  const n = int("nGpus", nGpus, 1);
  const tps = num("tokensPerSec", tokensPerSec, true);
  return ((price * n) / (tps * 3600)) * 1e6;
}
