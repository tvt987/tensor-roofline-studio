import {
  allocatePagedBlocks,
  GPU_CATALOG,
  MODEL_CATALOG,
  type BlockState,
  type RooflineParams,
  type WeightPrecision,
} from './rooflineEngine';
import {
  attainableTflops,
  decodeIntensity,
  flashAttentionIo,
  kvCacheBytes,
  prefillIntensity,
  ridgePoint,
  zeroMemoryPerGpuBytes,
} from './tensorCorePhysics';

export type AttentionMode = 'flash3' | 'naive';
export type ZeroStage = 0 | 1 | 2 | 3;
export type LightingMode = 'blackwell' | 'cleanroom';
export type CameraPreset = 'hero' | 'hbm-macro' | 'prefill-decode' | 'top-down' | 'cutaway';

/** Axis domain of the sculpted log-log roofline canopy. */
export const CANOPY_AXIS = {
  aiLogMin: -1,
  aiLogMax: 4,
  batchLog2Max: 8,
  xMin: -6,
  xMax: 6,
  zFront: -0.9,
  zBack: -5.5,
  yBase: 0.62,
  heightPerDecade: 1.18,
  tflopsLogFloor: -1,
  mfuPeak: 0.68,
  bwEfficiency: 0.82,
} as const;

export const ZERO_TRAINING_PARAMS_B = 70;
export const ZERO_DATA_PARALLEL_GPUS = 8;
export const H100_SRAM_BYTES_PER_SM = 228 * 1024;

export interface ObservatoryInputs {
  readonly params: RooflineParams;
  readonly attention: AttentionMode;
  readonly zeroStage: ZeroStage;
}

export interface ZeroColumnSpec {
  readonly paramsGb: number;
  readonly gradsGb: number;
  readonly optimizerGb: number;
  readonly totalGb: number;
}

export interface ObservatorySnapshot {
  readonly gpuLabel: string;
  readonly peakTflops: number;
  readonly hbmBwTbs: number;
  readonly ridgeAi: number;
  readonly bytesPerParam: number;
  readonly decodeAi: number;
  readonly prefillAi: number;
  readonly decodeTflops: number;
  readonly prefillTflops: number;
  readonly decodeBound: 'MEMORY_BOUND' | 'COMPUTE_BOUND';
  readonly prefillBound: 'MEMORY_BOUND' | 'COMPUTE_BOUND';
  readonly kvBytesTotal: number;
  readonly kvGbPerGpu: number;
  readonly flashSavings: number;
  readonly flashHbmMb: number;
  readonly naiveHbmMb: number;
  readonly blocks: readonly BlockState[];
  readonly fragmentationPct: number;
  readonly utilizationPct: number;
  readonly zeroStage: ZeroStage;
  readonly zeroColumn: ZeroColumnSpec;
  readonly zeroBaselineGb: number;
  readonly attention: AttentionMode;
  readonly pagedAttention: boolean;
  readonly batchSize: number;
  readonly promptTokens: number;
  readonly tensorParallel: number;
  readonly weightPrecision: WeightPrecision;
}

export function bytesPerParamFor(precision: WeightPrecision): number {
  switch (precision) {
    case 'FP16':
      return 2;
    case 'FP8':
      return 1;
    case 'INT4_AWQ':
    case 'NVFP4':
      return 0.5;
    default:
      return 2;
  }
}

export function peakTflopsFor(params: RooflineParams): number {
  const gpu = GPU_CATALOG[params.gpuId];
  if (params.weightPrecision === 'FP16') return gpu.fp16Tflops;
  if (params.weightPrecision === 'NVFP4') return gpu.nvfp4Tflops;
  return gpu.fp8Tflops;
}

/** Saturating Model-FLOPs-Utilization vs batch size (68% plateau). */
export function mfuForBatch(batch: number): number {
  const b = Math.max(1, batch);
  return CANOPY_AXIS.mfuPeak * (0.45 + 0.55 * (b / (b + 12)));
}

export function aiToX(ai: number): number {
  const l = Math.log10(Math.max(1e-6, ai));
  const t = (l - CANOPY_AXIS.aiLogMin) / (CANOPY_AXIS.aiLogMax - CANOPY_AXIS.aiLogMin);
  const c = Math.min(1, Math.max(0, t));
  return CANOPY_AXIS.xMin + c * (CANOPY_AXIS.xMax - CANOPY_AXIS.xMin);
}

export function xToAi(x: number): number {
  const t = (x - CANOPY_AXIS.xMin) / (CANOPY_AXIS.xMax - CANOPY_AXIS.xMin);
  return Math.pow(10, CANOPY_AXIS.aiLogMin + t * (CANOPY_AXIS.aiLogMax - CANOPY_AXIS.aiLogMin));
}

export function batchToZ(batch: number): number {
  const t = Math.min(1, Math.max(0, Math.log2(Math.max(1, batch)) / CANOPY_AXIS.batchLog2Max));
  return CANOPY_AXIS.zFront + t * (CANOPY_AXIS.zBack - CANOPY_AXIS.zFront);
}

export function zToBatch(z: number): number {
  const t = (z - CANOPY_AXIS.zFront) / (CANOPY_AXIS.zBack - CANOPY_AXIS.zFront);
  return Math.pow(2, Math.min(1, Math.max(0, t)) * CANOPY_AXIS.batchLog2Max);
}

/** Achieved TFLOP/s on the sculpted canopy (smooth-min of MFU plateau and BW ramp). */
export function canopyTflops(ai: number, batch: number, peakTflops: number, bwTbs: number): number {
  const plateau = peakTflops * mfuForBatch(batch);
  const ramp = ai * bwTbs * CANOPY_AXIS.bwEfficiency;
  const p = 6;
  return Math.pow(Math.pow(plateau, -p) + Math.pow(ramp, -p), -1 / p);
}

export function tflopsToY(tflops: number): number {
  const l = Math.log10(Math.max(1e-6, tflops));
  return CANOPY_AXIS.yBase + Math.max(0, l - CANOPY_AXIS.tflopsLogFloor) * CANOPY_AXIS.heightPerDecade;
}

export function canopyRidgeAi(batch: number, peakTflops: number, bwTbs: number): number {
  return (peakTflops * mfuForBatch(batch)) / (bwTbs * CANOPY_AXIS.bwEfficiency);
}

export function computeObservatorySnapshot(inputs: ObservatoryInputs): ObservatorySnapshot {
  const { params, attention, zeroStage } = inputs;
  const gpu = GPU_CATALOG[params.gpuId];
  const model = MODEL_CATALOG[params.modelId];
  const peak = peakTflopsFor(params);
  const bw = gpu.hbmBwTbS;
  const bpp = bytesPerParamFor(params.weightPrecision);
  const ridge = ridgePoint(peak, bw);
  const decodeAi = decodeIntensity(params.batchSize, bpp);
  const prefillAi = prefillIntensity(params.batchSize, params.promptTokens, bpp);
  const decodeT = attainableTflops(decodeAi, peak, bw);
  const prefillT = attainableTflops(prefillAi, peak, bw);
  const kvElemBytes = params.kvPrecision === 'FP16' ? 2 : 1;
  const kvTotal = kvCacheBytes({
    nLayers: model.numLayers,
    nKvHeads: model.numKvHeads,
    dHead: model.headDim,
    seqLen: params.promptTokens + params.outputTokens,
    batch: params.batchSize,
    bytesPerElem: kvElemBytes,
  });
  const io = flashAttentionIo({
    seqLen: params.promptTokens,
    dHead: model.headDim,
    sramBytes: H100_SRAM_BYTES_PER_SM,
    bytesPerElem: 2,
  });

  const seqsForMatrix = Math.max(4, Math.min(36, Math.round(params.batchSize / 2)));
  const effectiveTokens = Math.min(
    192,
    Math.max(48, Math.round((params.promptTokens + params.outputTokens) / 32)),
  );
  const sharedBlocks = params.pagedAttention ? Math.max(2, Math.round(params.prefixCacheRatio * 14)) : 0;
  const alloc = allocatePagedBlocks(128, seqsForMatrix, effectiveTokens, params.pagedAttention, sharedBlocks);

  const zeroArgs = { paramsB: ZERO_TRAINING_PARAMS_B, nGpus: ZERO_DATA_PARALLEL_GPUS, optimizerK: 12 };
  const psi = ZERO_TRAINING_PARAMS_B * 1e9;
  const n = ZERO_DATA_PARALLEL_GPUS;
  const paramsBytes = zeroStage >= 3 ? (2 * psi) / n : 2 * psi;
  const gradsBytes = zeroStage >= 2 ? (2 * psi) / n : 2 * psi;
  const optBytes = zeroStage >= 1 ? (12 * psi) / n : 12 * psi;
  const total = zeroMemoryPerGpuBytes({ ...zeroArgs, stage: zeroStage });
  const baseline = zeroMemoryPerGpuBytes({ ...zeroArgs, stage: 0 });

  return {
    gpuLabel: gpu.shortName,
    peakTflops: peak,
    hbmBwTbs: bw,
    ridgeAi: ridge,
    bytesPerParam: bpp,
    decodeAi,
    prefillAi,
    decodeTflops: decodeT,
    prefillTflops: prefillT,
    decodeBound: decodeAi < ridge ? 'MEMORY_BOUND' : 'COMPUTE_BOUND',
    prefillBound: prefillAi < ridge ? 'MEMORY_BOUND' : 'COMPUTE_BOUND',
    kvBytesTotal: kvTotal,
    kvGbPerGpu: kvTotal / 1e9 / Math.max(1, params.tensorParallel),
    flashSavings: io.savingsRatio,
    flashHbmMb: io.flashBytes / 1e6,
    naiveHbmMb: io.naiveBytes / 1e6,
    blocks: alloc.blocks,
    fragmentationPct: alloc.fragmentationPct,
    utilizationPct: alloc.utilizationPct,
    zeroStage,
    zeroColumn: {
      paramsGb: paramsBytes / 1e9,
      gradsGb: gradsBytes / 1e9,
      optimizerGb: optBytes / 1e9,
      totalGb: total / 1e9,
    },
    zeroBaselineGb: baseline / 1e9,
    attention,
    pagedAttention: params.pagedAttention,
    batchSize: params.batchSize,
    promptTokens: params.promptTokens,
    tensorParallel: params.tensorParallel,
    weightPrecision: params.weightPrecision,
  };
}
