export type WeightPrecision = "FP16" | "FP8" | "INT4_AWQ" | "NVFP4";
export type KvPrecision = "FP16" | "FP8_E4M3";
export type InterconnectType = "NVLINK_5" | "NVLINK_4" | "INFINIBAND_NDR" | "ROCE_400G";

export type GpuId =
  | "RTX_4090"
  | "L40S"
  | "A100_80"
  | "H100_80"
  | "H200_141"
  | "B200_192";

export type ModelId =
  | "QWEN3_32B"
  | "LLAMA33_70B"
  | "MISTRAL_24B"
  | "GEMMA3_27B"
  | "DEEPSEEK_R1_671B";

export interface GpuSpec {
  gpuId: GpuId;
  name: string;
  shortName: string;
  arch: string;
  vramGb: number;
  hbmBwTbS: number;
  fp16Tflops: number;
  fp8Tflops: number;
  nvfp4Tflops: number;
  nvfp4Native: boolean;
  hourlyUsd: number;
}

export interface LlmModelSpec {
  modelId: ModelId;
  name: string;
  hfRepo: string;
  totalParamsB: number;
  activeParamsB: number;
  numLayers: number;
  numKvHeads: number;
  headDim: number;
  defaultContext: number;
  architectureNote: string;
}

export interface InterconnectSpec {
  interconnectId: InterconnectType;
  name: string;
  shortName: string;
  rawBwGbS: number;
  efficiency: number;
  rdmaSetupMs: number;
  pipelinedOverlapFactor: number;
}

export interface RooflineParams {
  gpuId: GpuId;
  modelId: ModelId;
  tensorParallel: number;
  weightPrecision: WeightPrecision;
  kvPrecision: KvPrecision;
  batchSize: number;
  promptTokens: number;
  outputTokens: number;
  pagedAttention: boolean;
  prefixCacheRatio: number;
  speculativeK: number;
  speculativeAlpha: number;
}

export interface RooflineAnalysis {
  gpu: string;
  gpuShort: string;
  model: string;
  weightPrecision: WeightPrecision;
  nvfp4Native: boolean;
  tensorParallel: number;
  oom: boolean;
  totalVramGb: number;
  weightsGb: number;
  kvPoolGb: number;
  vramUtilizationPct: number;
  kvWastePct: number;
  maxBatchFit: number;
  effTflops: number;
  effBwTbS: number;
  ridgePointFlopsPerByte: number;
  prefillOi: number;
  prefillAchievedTflops: number;
  decodeOi: number;
  decodeAchievedTflops: number;
  prefillRegime: "COMPUTE_BOUND" | "MEMORY_BANDWIDTH_BOUND";
  decodeRegime: "COMPUTE_BOUND" | "MEMORY_BANDWIDTH_BOUND";
  ttftMs: number;
  baseTpotMs: number;
  tpotMs: number;
  speculativeSpeedup: number;
  expectedTokensPerStep: number;
  throughputTokS: number;
  clusterHourlyUsd: number;
  costPer1mTokensUsd: number;
  vllmCommand: string;
  k8sYaml: string;
}

export type BlockState = 0 | 1 | 2 | 3; // 0=FREE, 1=SHARED_PREFIX_COW, 2=ACTIVE_KV, 3=WASTED_FRAGMENTATION

export interface PagedBlockAllocation {
  totalBlocks: number;
  placedSequences: number;
  requestedSequences: number;
  activeBlocks: number;
  sharedBlocks: number;
  wastedBlocks: number;
  freeBlocks: number;
  utilizationPct: number;
  fragmentationPct: number;
  blocks: BlockState[];
}

export interface DisaggregatedClusterParams {
  gpuId: GpuId;
  modelId: ModelId;
  totalGpus: number;
  prefillGpus: number;
  weightPrecision: WeightPrecision;
  kvPrecision: KvPrecision;
  interconnect: InterconnectType;
  batchSize: number;
  promptTokens: number;
  outputTokens: number;
  prefixCacheRatio: number;
}

export interface KvTransferBreakdown {
  interconnectId: InterconnectType;
  name: string;
  rawBwGbS: number;
  effectiveBwGbS: number;
  rdmaSetupMs: number;
  serializationMs: number;
  wireTransferMs: number;
  totalKvTransferMs: number;
  pipelinedKvOverheadMs: number;
}

export type BottleneckPool =
  | "BALANCED"
  | "PREFILL_BOUND"
  | "DECODE_BOUND"
  | "PREFILL_OOM"
  | "DECODE_OOM";

export interface DisaggregatedSplitPoint {
  prefillGpus: number;
  decodeGpus: number;
  prefillPoolOom: boolean;
  decodePoolOom: boolean;
  disaggTtftMs: number;
  disaggPrefillComputeMs: number;
  disaggP50TpotMs: number;
  disaggP99TpotMs: number;
  p99TpotReductionPct: number;
  prefillPoolRps: number;
  decodePoolRps: number;
  disaggGoodputRps: number;
  goodputGainPct: number;
  bottleneckPool: BottleneckPool;
}

export interface DisaggregatedClusterAnalysis {
  gpu: string;
  model: string;
  weightPrecision: WeightPrecision;
  kvPrecision: KvPrecision;
  interconnect: InterconnectType;
  interconnectName: string;
  totalGpus: number;
  prefillGpus: number;
  decodeGpus: number;
  optimalPrefillGpus: number;
  optimalDecodeGpus: number;
  clusterHourlyUsd: number;
  kvTransferMb: number;
  kvTransferBreakdown: KvTransferBreakdown;
  nvlink5VsIbSpeedup: number;
  interconnectComparison: KvTransferBreakdown[];
  colocatedTtftMs: number;
  colocatedP50TpotMs: number;
  colocatedP99TpotMs: number;
  colocatedPrefillStallMs: number;
  colocatedGoodputRps: number;
  disaggTtftMs: number;
  disaggPrefillComputeMs: number;
  disaggP50TpotMs: number;
  disaggP99TpotMs: number;
  p99TpotReductionPct: number;
  prefillPoolRps: number;
  decodePoolRps: number;
  disaggGoodputRps: number;
  goodputGainPct: number;
  prefillPoolOom: boolean;
  decodePoolOom: boolean;
  bottleneckPool: BottleneckPool;
  splitSweep: DisaggregatedSplitPoint[];
}

export type QueueAlarmState =
  | "HEALTHY"
  | "ELEVATED_LOAD"
  | "NEAR_SATURATION"
  | "SLA_BREACH"
  | "QUEUE_SATURATION"
  | "OOM_COLLAPSE";

export interface QueueSlaParams {
  gpuId: GpuId;
  modelId: ModelId;
  tensorParallel: number;
  weightPrecision: WeightPrecision;
  kvPrecision: KvPrecision;
  arrivalRps: number;
  promptTokens: number;
  outputTokens: number;
  maxBatchSize: number;
  pagedAttention: boolean;
  prefixCacheRatio: number;
  speculativeK: number;
  speculativeAlpha: number;
  ttftSlaMs: number;
  tpotSlaMs: number;
  serviceCv: number;
}

export interface HockeyStickPoint {
  arrivalRps: number;
  rho: number;
  p50TtftMs: number;
  p95TtftMs: number;
  p99TtftMs: number;
  p99QueueWaitMs: number;
  overallSlaAttainmentPct: number;
}

export interface PrecisionMatrixRow {
  weightPrecision: WeightPrecision;
  bytesPerParam: number;
  nvfp4Native: boolean;
  weightsGb: number;
  oom: boolean;
  effTflops: number;
  throughputTokS: number;
  serviceRateMu: number;
  rho: number;
  p99TtftMs: number;
  p95TpotMs: number;
  overallSlaAttainmentPct: number;
  slaPass: boolean;
  costPer1mTokensUsd: number;
}

export interface QueueSlaAnalysis {
  gpu: string;
  model: string;
  weightPrecision: WeightPrecision;
  kvPrecision: KvPrecision;
  nvfp4Native: boolean;
  tensorParallel: number;
  effectiveBatchSize: number;
  serviceCv: number;
  ttftSlaMs: number;
  tpotSlaMs: number;
  serviceRateMu: number;
  maxSustainableRps: number;
  meanServiceTimeMs: number;
  throughputTokS: number;
  weightsGb: number;
  costPer1mTokensUsd: number;
  arrivalRps: number;
  rho: number;
  stable: boolean;
  saturated: boolean;
  meanQueueWaitMs: number;
  p50QueueWaitMs: number;
  p95QueueWaitMs: number;
  p99QueueWaitMs: number;
  p50TtftMs: number;
  p95TtftMs: number;
  p99TtftMs: number;
  p50TpotMs: number;
  p95TpotMs: number;
  p99TpotMs: number;
  ttftSlaAttainmentPct: number;
  tpotSlaAttainmentPct: number;
  overallSlaAttainmentPct: number;
  slaPass: boolean;
  alarmState: QueueAlarmState;
  hockeyStickCurve: HockeyStickPoint[];
  precisionMatrix: PrecisionMatrixRow[];
}

export interface ClusterArchitectureDossier {
  schemaVersion: "3.0.0";
  studio: "Tensor Roofline Studio";
  generatedAtIso: string;
  topology: RooflineParams;
  roofline: RooflineAnalysis;
  disaggregated: {
    params: DisaggregatedClusterParams;
    summary: Omit<DisaggregatedClusterAnalysis, "splitSweep">;
    splitCount: number;
  };
  queueSla: {
    params: QueueSlaParams;
    summary: Omit<QueueSlaAnalysis, "hockeyStickCurve">;
    curvePoints: number;
  };
}

export const GPU_CATALOG: Record<GpuId, GpuSpec> = {
  RTX_4090: {
    gpuId: "RTX_4090",
    name: "NVIDIA RTX 4090 24GB",
    shortName: "RTX 4090",
    arch: "Ada Lovelace / GDDR6X",
    vramGb: 24.0,
    hbmBwTbS: 1.008,
    fp16Tflops: 330.0,
    fp8Tflops: 660.0,
    nvfp4Tflops: 660.0,
    nvfp4Native: false,
    hourlyUsd: 0.45,
  },
  L40S: {
    gpuId: "L40S",
    name: "NVIDIA L40S 48GB",
    shortName: "L40S 48G",
    arch: "Ada Lovelace / GDDR6",
    vramGb: 48.0,
    hbmBwTbS: 0.864,
    fp16Tflops: 362.0,
    fp8Tflops: 733.0,
    nvfp4Tflops: 733.0,
    nvfp4Native: false,
    hourlyUsd: 1.15,
  },
  A100_80: {
    gpuId: "A100_80",
    name: "NVIDIA A100 80GB SXM",
    shortName: "A100 80G",
    arch: "Ampere / HBM2e",
    vramGb: 80.0,
    hbmBwTbS: 2.039,
    fp16Tflops: 312.0,
    fp8Tflops: 312.0,
    nvfp4Tflops: 312.0,
    nvfp4Native: false,
    hourlyUsd: 1.85,
  },
  H100_80: {
    gpuId: "H100_80",
    name: "NVIDIA H100 80GB SXM",
    shortName: "H100 80G",
    arch: "Hopper / HBM3",
    vramGb: 80.0,
    hbmBwTbS: 3.35,
    fp16Tflops: 989.0,
    fp8Tflops: 1979.0,
    nvfp4Tflops: 1979.0,
    nvfp4Native: false,
    hourlyUsd: 2.95,
  },
  H200_141: {
    gpuId: "H200_141",
    name: "NVIDIA H200 141GB HBM3e",
    shortName: "H200 141G",
    arch: "Hopper / HBM3e",
    vramGb: 141.0,
    hbmBwTbS: 4.8,
    fp16Tflops: 989.0,
    fp8Tflops: 1979.0,
    nvfp4Tflops: 1979.0,
    nvfp4Native: false,
    hourlyUsd: 3.85,
  },
  B200_192: {
    gpuId: "B200_192",
    name: "NVIDIA B200 192GB HBM3e",
    shortName: "B200 192G",
    arch: "Blackwell / HBM3e",
    vramGb: 192.0,
    hbmBwTbS: 8.0,
    fp16Tflops: 2250.0,
    fp8Tflops: 4500.0,
    nvfp4Tflops: 9000.0,
    nvfp4Native: true,
    hourlyUsd: 6.2,
  },
};

export const MODEL_CATALOG: Record<ModelId, LlmModelSpec> = {
  QWEN3_32B: {
    modelId: "QWEN3_32B",
    name: "Qwen-3 32B Instruct",
    hfRepo: "Qwen/Qwen3-32B",
    totalParamsB: 32.5,
    activeParamsB: 32.5,
    numLayers: 64,
    numKvHeads: 8,
    headDim: 128,
    defaultContext: 32768,
    architectureNote: "Dense GQA 64L / 8 KV heads",
  },
  LLAMA33_70B: {
    modelId: "LLAMA33_70B",
    name: "Llama-3.3 70B Instruct",
    hfRepo: "meta-llama/Llama-3.3-70B-Instruct",
    totalParamsB: 70.6,
    activeParamsB: 70.6,
    numLayers: 80,
    numKvHeads: 8,
    headDim: 128,
    defaultContext: 32768,
    architectureNote: "Dense GQA 80L / 8 KV heads",
  },
  MISTRAL_24B: {
    modelId: "MISTRAL_24B",
    name: "Mistral-Small-3 24B",
    hfRepo: "mistralai/Mistral-Small-24B-Instruct-2501",
    totalParamsB: 24.0,
    activeParamsB: 24.0,
    numLayers: 40,
    numKvHeads: 8,
    headDim: 128,
    defaultContext: 32768,
    architectureNote: "Dense Low-Latency GQA 40L",
  },
  GEMMA3_27B: {
    modelId: "GEMMA3_27B",
    name: "Gemma-3 27B IT",
    hfRepo: "google/gemma-3-27b-it",
    totalParamsB: 27.4,
    activeParamsB: 27.4,
    numLayers: 62,
    numKvHeads: 16,
    headDim: 128,
    defaultContext: 32768,
    architectureNote: "Dense Multimodal GQA 62L / 16 KV",
  },
  DEEPSEEK_R1_671B: {
    modelId: "DEEPSEEK_R1_671B",
    name: "DeepSeek-R1 671B MoE (37B Active)",
    hfRepo: "deepseek-ai/DeepSeek-R1",
    totalParamsB: 671.0,
    activeParamsB: 37.0,
    numLayers: 61,
    numKvHeads: 8,
    headDim: 128,
    defaultContext: 65536,
    architectureNote: "Sparse MoE 256 Experts (37B Active)",
  },
};

export const INTERCONNECT_CATALOG: Record<InterconnectType, InterconnectSpec> = {
  NVLINK_5: {
    interconnectId: "NVLINK_5",
    name: "NVLink 5 Switch (1.8 TB/s)",
    shortName: "NVLink 5",
    rawBwGbS: 1800.0,
    efficiency: 0.85,
    rdmaSetupMs: 0.04,
    pipelinedOverlapFactor: 0.55,
  },
  NVLINK_4: {
    interconnectId: "NVLINK_4",
    name: "NVLink 4 Switch (900 GB/s)",
    shortName: "NVLink 4",
    rawBwGbS: 900.0,
    efficiency: 0.84,
    rdmaSetupMs: 0.06,
    pipelinedOverlapFactor: 0.55,
  },
  INFINIBAND_NDR: {
    interconnectId: "INFINIBAND_NDR",
    name: "InfiniBand NDR (400 Gbps RDMA)",
    shortName: "IB NDR 400G",
    rawBwGbS: 50.0,
    efficiency: 0.82,
    rdmaSetupMs: 0.45,
    pipelinedOverlapFactor: 0.55,
  },
  ROCE_400G: {
    interconnectId: "ROCE_400G",
    name: "RoCEv2 400GbE Lossless",
    shortName: "RoCEv2 400G",
    rawBwGbS: 50.0,
    efficiency: 0.74,
    rdmaSetupMs: 0.85,
    pipelinedOverlapFactor: 0.5,
  },
};

export const WEIGHT_BYTES: Record<WeightPrecision, number> = {
  FP16: 2.0,
  FP8: 1.0,
  INT4_AWQ: 0.56,
  NVFP4: 0.52,
};

const KV_BYTES: Record<KvPrecision, number> = {
  FP16: 2.0,
  FP8_E4M3: 1.0,
};

const PRECISION_ORDER: WeightPrecision[] = ["FP16", "FP8", "INT4_AWQ", "NVFP4"];

const roundTo = (v: number, digits: number): number => {
  const factor = 10 ** digits;
  return Math.round(v * factor) / factor;
};

function peakTflopsForPrecision(gpu: GpuSpec, precision: WeightPrecision): number {
  if (precision === "NVFP4") return gpu.nvfp4Tflops;
  if (precision === "FP8" || precision === "INT4_AWQ") return gpu.fp8Tflops;
  return gpu.fp16Tflops;
}

export function computeRooflineAnalysis(params: RooflineParams): RooflineAnalysis {
  const gpu = GPU_CATALOG[params.gpuId];
  const model = MODEL_CATALOG[params.modelId];

  const tp = Math.max(1, Math.min(8, Math.round(params.tensorParallel)));
  const batch = Math.max(1, Math.min(512, Math.round(params.batchSize)));
  const promptLen = Math.max(64, Math.min(131072, Math.round(params.promptTokens)));
  const genLen = Math.max(16, Math.min(16384, Math.round(params.outputTokens)));
  const seqLen = promptLen + genLen;
  const prefixRatio = Math.max(0.0, Math.min(0.85, params.prefixCacheRatio));

  // 1) Memory Budget
  const totalVramGb = gpu.vramGb * tp;
  const weightsGb = model.totalParamsB * WEIGHT_BYTES[params.weightPrecision] * 1.04;
  const kvBytesPerToken =
    2.0 * model.numLayers * model.numKvHeads * model.headDim * KV_BYTES[params.kvPrecision];
  const rawKvPerSeqGb = (kvBytesPerToken * seqLen) / 1024 ** 3;

  let wastePct = 3.6;
  let kvPoolNeededGb = 0;

  if (params.pagedAttention) {
    const effectiveRatio = 1.0 - prefixRatio + prefixRatio / Math.max(1, batch);
    wastePct = 3.6;
    kvPoolNeededGb = rawKvPerSeqGb * batch * effectiveRatio * (1.0 + wastePct / 100.0);
  } else {
    wastePct = 62.0;
    kvPoolNeededGb = rawKvPerSeqGb * batch * (1.0 / (1.0 - wastePct / 100.0));
  }

  const availableKvGb = Math.max(0.0, totalVramGb * 0.9 - weightsGb);
  const oom = weightsGb + kvPoolNeededGb > totalVramGb * 0.92;
  const maxBatchFit =
    availableKvGb > 0 ? Math.floor(availableKvGb / Math.max(1e-6, kvPoolNeededGb / batch)) : 0;

  // 2) GPU Roofline Physics
  const peakTflopsPerGpu = peakTflopsForPrecision(gpu, params.weightPrecision);
  const effTflops = peakTflopsPerGpu * tp * 0.68;
  const effBwTbS = gpu.hbmBwTbS * tp * 0.82;
  const ridgePoint = effTflops / effBwTbS;

  const activeWeightBytes = model.activeParamsB * 1e9 * WEIGHT_BYTES[params.weightPrecision];
  const prefillFlops = 2.0 * (model.activeParamsB * 1e9) * (batch * promptLen);
  const prefillBytes = activeWeightBytes + kvBytesPerToken * batch * promptLen;
  const prefillOi = prefillFlops / Math.max(1.0, prefillBytes);
  const prefillAchievedTflops = Math.min(effTflops, prefillOi * effBwTbS);
  const ttftMs = (prefillFlops / (prefillAchievedTflops * 1e12)) * 1000.0;

  const decodeFlops = 2.0 * (model.activeParamsB * 1e9) * batch;
  const decodeBytes = activeWeightBytes + kvPoolNeededGb * 1024 ** 3;
  const decodeOi = decodeFlops / Math.max(1.0, decodeBytes);
  const decodeAchievedTflops = Math.min(effTflops, decodeOi * effBwTbS);
  const baseTpotMs = (decodeFlops / (decodeAchievedTflops * 1e12)) * 1000.0;

  // 3) Speculative Decoding Expected Speedup
  const alpha = Math.max(0.0, Math.min(0.96, params.speculativeAlpha));
  const kDraft = Math.max(0, Math.min(8, Math.round(params.speculativeK)));
  let expectedTokensPerStep = 1.0;
  let specSpeedup = 1.0;
  if (kDraft > 0 && alpha > 0.05) {
    expectedTokensPerStep = (1.0 - alpha ** (kDraft + 1)) / Math.max(1e-6, 1.0 - alpha);
    const stepCost = 1.0 + 0.07 * kDraft + 0.12;
    specSpeedup = Math.max(1.0, expectedTokensPerStep / stepCost);
  }

  const tpotMs = baseTpotMs / specSpeedup;
  const throughputTokS = (batch * 1000.0) / Math.max(0.1, tpotMs);
  const clusterHourlyUsd = gpu.hourlyUsd * tp;
  const costPer1mTokensUsd =
    (clusterHourlyUsd / 3600.0 / Math.max(1.0, throughputTokS)) * 1_000_000.0;

  // 4) Production vLLM Command + Kubernetes Serving Deployment
  const kvFlag = params.kvPrecision === "FP8_E4M3" ? "--kv-cache-dtype fp8" : "--kv-cache-dtype auto";
  const quantFlag =
    params.weightPrecision === "NVFP4"
      ? "--quantization modelopt_fp4"
      : params.weightPrecision === "INT4_AWQ"
        ? "--quantization awq_marlin"
        : params.weightPrecision === "FP8"
          ? "--quantization fp8"
          : "";
  const prefixFlag =
    params.pagedAttention && prefixRatio > 0 ? "--enable-prefix-caching" : "";
  const specFlag = kDraft > 0 ? `--num-speculative-tokens ${kDraft}` : "";
  const maxNumSeqs = Math.max(batch, Math.min(256, maxBatchFit));

  const vllmFlags = [
    model.hfRepo,
    `--tensor-parallel-size ${tp}`,
    quantFlag,
    kvFlag,
    prefixFlag,
    specFlag,
    `--max-model-len ${Math.min(model.defaultContext, Math.max(seqLen, 4096))}`,
    `--max-num-seqs ${maxNumSeqs}`,
    "--gpu-memory-utilization 0.92",
  ].filter(Boolean);

  const vllmCommand = `vllm serve ${vllmFlags.join(" \\\n  ")}`;

  const deployName = model.modelId.toLowerCase().replace(/_/g, "-");
  const k8sYaml = [
    "apiVersion: apps/v1",
    "kind: Deployment",
    "metadata:",
    `  name: vllm-${deployName}`,
    "  labels:",
    "    app.kubernetes.io/part-of: tensor-roofline-studio",
    `    accelerator.tvt987.io/sku: ${gpu.gpuId.toLowerCase()}`,
    `    precision.tvt987.io/weights: ${params.weightPrecision.toLowerCase()}`,
    "spec:",
    "  replicas: 1",
    "  selector:",
    "    matchLabels:",
    `      app: vllm-${deployName}`,
    "  template:",
    "    metadata:",
    "      labels:",
    `        app: vllm-${deployName}`,
    "    spec:",
    "      containers:",
    "        - name: vllm-openai",
    "          image: vllm/vllm-openai:v0.8.5",
    "          args:",
    ...vllmFlags.flatMap((flag) => {
      const parts = flag.split(" ");
      return parts.map((p) => `            - "${p}"`);
    }),
    "          resources:",
    "            limits:",
    `              nvidia.com/gpu: "${tp}"`,
    "          ports:",
    "            - containerPort: 8000",
    "              name: http-openai",
  ].join("\n");

  return {
    gpu: gpu.name,
    gpuShort: gpu.shortName,
    model: model.name,
    weightPrecision: params.weightPrecision,
    nvfp4Native: params.weightPrecision === "NVFP4" && gpu.nvfp4Native,
    tensorParallel: tp,
    oom,
    totalVramGb: roundTo(totalVramGb, 1),
    weightsGb: roundTo(weightsGb, 2),
    kvPoolGb: roundTo(kvPoolNeededGb, 2),
    vramUtilizationPct: roundTo(
      Math.min(150.0, ((weightsGb + kvPoolNeededGb) / totalVramGb) * 100.0),
      1
    ),
    kvWastePct: wastePct,
    maxBatchFit,
    effTflops: roundTo(effTflops, 1),
    effBwTbS: roundTo(effBwTbS, 2),
    ridgePointFlopsPerByte: roundTo(ridgePoint, 1),
    prefillOi: roundTo(prefillOi, 1),
    prefillAchievedTflops: roundTo(prefillAchievedTflops, 1),
    decodeOi: roundTo(decodeOi, 2),
    decodeAchievedTflops: roundTo(decodeAchievedTflops, 1),
    prefillRegime: prefillOi >= ridgePoint ? "COMPUTE_BOUND" : "MEMORY_BANDWIDTH_BOUND",
    decodeRegime: decodeOi >= ridgePoint ? "COMPUTE_BOUND" : "MEMORY_BANDWIDTH_BOUND",
    ttftMs: roundTo(ttftMs, 1),
    baseTpotMs: roundTo(baseTpotMs, 2),
    tpotMs: roundTo(tpotMs, 2),
    speculativeSpeedup: roundTo(specSpeedup, 2),
    expectedTokensPerStep: roundTo(expectedTokensPerStep, 2),
    throughputTokS: roundTo(throughputTokS, 1),
    clusterHourlyUsd: roundTo(clusterHourlyUsd, 2),
    costPer1mTokensUsd: roundTo(costPer1mTokensUsd, 4),
    vllmCommand,
    k8sYaml,
  };
}

export function allocatePagedBlocks(
  totalBlocks: number,
  activeSequences: number,
  tokensPerSeq: number,
  pagedAttention: boolean,
  prefixSharedBlocks = 6
): PagedBlockAllocation {
  const blockSize = 16;
  const usedBlocksPerSeq = Math.max(1, Math.ceil(tokensPerSeq / blockSize));
  const maxSeqBlocks = Math.max(usedBlocksPerSeq + 3, Math.floor(usedBlocksPerSeq * 2.2));

  const blocks: BlockState[] = Array.from({ length: totalBlocks }, () => 0);
  let placedSeqs = 0;
  let cursor = 0;

  if (pagedAttention) {
    const shared = Math.min(prefixSharedBlocks, totalBlocks);
    for (let i = 0; i < shared; i++) {
      blocks[i] = 1;
    }
    cursor = shared;
    const privateNeeded = Math.max(
      1,
      usedBlocksPerSeq - Math.min(shared, Math.floor(usedBlocksPerSeq * 0.45))
    );
    for (let s = 0; s < activeSequences; s++) {
      if (cursor + privateNeeded > totalBlocks) break;
      for (let j = 0; j < privateNeeded; j++) {
        blocks[cursor] = 2;
        cursor += 1;
      }
      placedSeqs += 1;
    }
  } else {
    for (let s = 0; s < activeSequences; s++) {
      if (cursor + maxSeqBlocks > totalBlocks) break;
      for (let j = 0; j < maxSeqBlocks; j++) {
        blocks[cursor] = j < usedBlocksPerSeq ? 2 : 3;
        cursor += 1;
      }
      placedSeqs += 1;
    }
  }

  let sharedCnt = 0;
  let activeCnt = 0;
  let wasteCnt = 0;
  let freeCnt = 0;
  for (const b of blocks) {
    if (b === 1) {
      sharedCnt += 1;
      activeCnt += 1;
    } else if (b === 2) {
      activeCnt += 1;
    } else if (b === 3) {
      wasteCnt += 1;
    } else {
      freeCnt += 1;
    }
  }

  return {
    totalBlocks,
    placedSequences: placedSeqs,
    requestedSequences: activeSequences,
    activeBlocks: activeCnt,
    sharedBlocks: sharedCnt,
    wastedBlocks: wasteCnt,
    freeBlocks: freeCnt,
    utilizationPct: roundTo((activeCnt / Math.max(1, totalBlocks)) * 100.0, 1),
    fragmentationPct: roundTo((wasteCnt / Math.max(1, totalBlocks)) * 100.0, 1),
    blocks,
  };
}

function computeKvTransferBreakdown(
  gpu: GpuSpec,
  ic: InterconnectSpec,
  kvTransferGb: number
): KvTransferBreakdown {
  const effBwGbS = ic.rawBwGbS * ic.efficiency;
  const rdmaSetupMs = ic.rdmaSetupMs;
  const serializationMs = (kvTransferGb / (gpu.hbmBwTbS * 1000.0 * 0.65)) * 1000.0;
  const wireTransferMs = (kvTransferGb / effBwGbS) * 1000.0;
  const totalKvTransferMs = rdmaSetupMs + serializationMs + wireTransferMs;
  const pipelinedKvOverheadMs =
    rdmaSetupMs +
    serializationMs * 0.5 +
    wireTransferMs * (1.0 - ic.pipelinedOverlapFactor);

  return {
    interconnectId: ic.interconnectId,
    name: ic.name,
    rawBwGbS: roundTo(ic.rawBwGbS, 1),
    effectiveBwGbS: roundTo(effBwGbS, 1),
    rdmaSetupMs: roundTo(rdmaSetupMs, 3),
    serializationMs: roundTo(serializationMs, 3),
    wireTransferMs: roundTo(wireTransferMs, 3),
    totalKvTransferMs: roundTo(totalKvTransferMs, 3),
    pipelinedKvOverheadMs: roundTo(pipelinedKvOverheadMs, 3),
  };
}

function evalDisaggregatedSplit(
  gpu: GpuSpec,
  model: LlmModelSpec,
  totalGpus: number,
  prefillGpus: number,
  weightPrecision: WeightPrecision,
  kvPrecision: KvPrecision,
  ic: InterconnectSpec,
  batch: number,
  promptLen: number,
  genLen: number,
  prefixRatio: number,
  kvBreakdown: KvTransferBreakdown,
  colocP99TpotMs: number,
  colocGoodputRps: number
): DisaggregatedSplitPoint {
  const decodeGpus = totalGpus - prefillGpus;
  const weightsGb = model.totalParamsB * WEIGHT_BYTES[weightPrecision] * 1.04;
  const kvBytesPerToken =
    2.0 * model.numLayers * model.numKvHeads * model.headDim * KV_BYTES[kvPrecision];
  const seqLen = promptLen + genLen;
  const effectiveRatio = 1.0 - prefixRatio + prefixRatio / Math.max(1, batch);
  const kvPerSeqBytes = kvBytesPerToken * seqLen * effectiveRatio * 1.036;
  const kvPoolDecodeGb = (kvPerSeqBytes * batch) / 1024 ** 3;

  const minTpFit = Math.max(1, Math.ceil(weightsGb / (gpu.vramGb * 0.85)));
  const effReplicaTp = Math.min(totalGpus, minTpFit);

  const prefillPoolOom = prefillGpus * gpu.vramGb * 0.92 < weightsGb;
  const decodePoolOom = decodeGpus * gpu.vramGb * 0.92 < weightsGb + kvPoolDecodeGb;

  const peakTflopsPerGpu = peakTflopsForPrecision(gpu, weightPrecision);
  const activeWeightBytes = model.activeParamsB * 1e9 * WEIGHT_BYTES[weightPrecision];

  const pTp = Math.min(prefillGpus, effReplicaTp);
  const pReplicas = prefillGpus / Math.max(1, pTp);
  const pRepTflops = peakTflopsPerGpu * pTp * 0.74;
  const pRepBwTbS = gpu.hbmBwTbS * pTp * 0.82;

  const singlePrefillFlops = 2.0 * (model.activeParamsB * 1e9) * promptLen;
  const singlePrefillBytes = activeWeightBytes + kvBytesPerToken * promptLen;
  const singlePrefillOi = singlePrefillFlops / Math.max(1.0, singlePrefillBytes);
  const pAchievedTflops = Math.min(pRepTflops, singlePrefillOi * pRepBwTbS);
  const disaggPrefillComputeMs = (singlePrefillFlops / (pAchievedTflops * 1e12)) * 1000.0;

  const prefillShare = prefillGpus / totalGpus;
  const starvationPenalty = 1.0 + Math.max(0.0, 0.2 - prefillShare) * 2.5;
  const disaggTtftMs =
    disaggPrefillComputeMs * starvationPenalty + kvBreakdown.pipelinedKvOverheadMs;
  const prefillPoolRps = pReplicas * (1000.0 / Math.max(0.5, disaggPrefillComputeMs));

  const dTp = Math.min(decodeGpus, effReplicaTp);
  const dReplicas = decodeGpus / Math.max(1, dTp);
  const dBatchPerRep = batch / Math.max(0.5, dReplicas);
  const dDecodeBytes = activeWeightBytes + kvPerSeqBytes * dBatchPerRep;
  const dDecodeFlops = 2.0 * (model.activeParamsB * 1e9) * dBatchPerRep;
  const dDecodeOi = dDecodeFlops / Math.max(1.0, dDecodeBytes);
  const dRepTflops = peakTflopsPerGpu * dTp * 0.68;
  const dRepBwTbS = gpu.hbmBwTbS * dTp * 0.86;
  const dAchievedTflops = Math.min(dRepTflops, dDecodeOi * dRepBwTbS);
  const disaggP50TpotMs = (dDecodeFlops / (dAchievedTflops * 1e12)) * 1000.0;
  const disaggP99TpotMs = disaggP50TpotMs * 1.14 + ic.rdmaSetupMs;

  const decodePoolRps =
    dReplicas * ((dBatchPerRep * 1000.0) / Math.max(0.5, disaggP50TpotMs * genLen));
  const disaggGoodputRps =
    prefillPoolOom || decodePoolOom ? 0.0 : Math.min(prefillPoolRps, decodePoolRps);

  const p99TpotReductionPct =
    ((colocP99TpotMs - disaggP99TpotMs) / Math.max(0.01, colocP99TpotMs)) * 100.0;
  const goodputGainPct =
    ((disaggGoodputRps - colocGoodputRps) / Math.max(1e-6, colocGoodputRps)) * 100.0;

  let bottleneckPool: BottleneckPool = "BALANCED";
  if (prefillPoolOom) bottleneckPool = "PREFILL_OOM";
  else if (decodePoolOom) bottleneckPool = "DECODE_OOM";
  else if (prefillPoolRps < decodePoolRps * 0.85) bottleneckPool = "PREFILL_BOUND";
  else if (decodePoolRps < prefillPoolRps * 0.85) bottleneckPool = "DECODE_BOUND";

  return {
    prefillGpus,
    decodeGpus,
    prefillPoolOom,
    decodePoolOom,
    disaggTtftMs: roundTo(disaggTtftMs, 1),
    disaggPrefillComputeMs: roundTo(disaggPrefillComputeMs, 1),
    disaggP50TpotMs: roundTo(disaggP50TpotMs, 2),
    disaggP99TpotMs: roundTo(disaggP99TpotMs, 2),
    p99TpotReductionPct: roundTo(p99TpotReductionPct, 1),
    prefillPoolRps: roundTo(prefillPoolRps, 2),
    decodePoolRps: roundTo(decodePoolRps, 2),
    disaggGoodputRps: roundTo(disaggGoodputRps, 2),
    goodputGainPct: roundTo(goodputGainPct, 1),
    bottleneckPool,
  };
}

export function computeDisaggregatedCluster(
  params: DisaggregatedClusterParams
): DisaggregatedClusterAnalysis {
  const gpu = GPU_CATALOG[params.gpuId];
  const model = MODEL_CATALOG[params.modelId];
  const ic = INTERCONNECT_CATALOG[params.interconnect];

  const nGpus = Math.max(2, Math.min(64, Math.round(params.totalGpus)));
  const pGpus = Math.max(1, Math.min(nGpus - 1, Math.round(params.prefillGpus)));
  const batch = Math.max(1, Math.min(512, Math.round(params.batchSize)));
  const promptLen = Math.max(64, Math.min(131072, Math.round(params.promptTokens)));
  const genLen = Math.max(16, Math.min(16384, Math.round(params.outputTokens)));
  const prefixRatio = Math.max(0.0, Math.min(0.85, params.prefixCacheRatio));

  const weightsGb = model.totalParamsB * WEIGHT_BYTES[params.weightPrecision] * 1.04;
  const kvBytesPerToken =
    2.0 * model.numLayers * model.numKvHeads * model.headDim * KV_BYTES[params.kvPrecision];
  const seqLen = promptLen + genLen;
  const effectiveRatio = 1.0 - prefixRatio + prefixRatio / Math.max(1, batch);
  const kvPerSeqBytes = kvBytesPerToken * seqLen * effectiveRatio * 1.036;

  const kvTransferBytes = kvBytesPerToken * promptLen * (1.0 - prefixRatio);
  const kvTransferMb = kvTransferBytes / 1024 ** 2;
  const kvTransferGb = kvTransferBytes / 1024 ** 3;

  const interconnectComparison = Object.values(INTERCONNECT_CATALOG).map((spec) =>
    computeKvTransferBreakdown(gpu, spec, kvTransferGb)
  );
  const activeKvBreakdown = interconnectComparison.find(
    (x) => x.interconnectId === params.interconnect
  )!;
  const nv5Item = interconnectComparison.find((x) => x.interconnectId === "NVLINK_5")!;
  const ibItem = interconnectComparison.find((x) => x.interconnectId === "INFINIBAND_NDR")!;
  const nvlink5VsIbSpeedup =
    ibItem.totalKvTransferMs / Math.max(1e-4, nv5Item.totalKvTransferMs);

  const minTpFit = Math.max(1, Math.ceil(weightsGb / (gpu.vramGb * 0.85)));
  const effReplicaTp = Math.min(nGpus, minTpFit);
  const colocReplicas = nGpus / Math.max(1, effReplicaTp);

  const peakTflopsPerGpu = peakTflopsForPrecision(gpu, params.weightPrecision);
  const activeWeightBytes = model.activeParamsB * 1e9 * WEIGHT_BYTES[params.weightPrecision];

  const repTflops = peakTflopsPerGpu * effReplicaTp * 0.68;
  const repBwPrefill = gpu.hbmBwTbS * effReplicaTp * 0.82;
  const repBwColocDecode = gpu.hbmBwTbS * effReplicaTp * 0.78;

  const singlePrefillFlops = 2.0 * (model.activeParamsB * 1e9) * promptLen;
  const singlePrefillBytes = activeWeightBytes + kvBytesPerToken * promptLen;
  const singlePrefillOi = singlePrefillFlops / Math.max(1.0, singlePrefillBytes);
  const singlePrefillTflops = Math.min(repTflops, singlePrefillOi * repBwPrefill);
  const singleReqPrefillMs = (singlePrefillFlops / (singlePrefillTflops * 1e12)) * 1000.0;

  const batchPerRep = batch / Math.max(0.5, colocReplicas);
  const colocDecodeBytes = activeWeightBytes + kvPerSeqBytes * batchPerRep;
  const colocDecodeFlops = 2.0 * (model.activeParamsB * 1e9) * batchPerRep;
  const colocDecodeOi = colocDecodeFlops / Math.max(1.0, colocDecodeBytes);
  const colocDecodeTflops = Math.min(repTflops, colocDecodeOi * repBwColocDecode);
  const colocBaseTpotMs = (colocDecodeFlops / (colocDecodeTflops * 1e12)) * 1000.0;

  const prefillChunkTokens = Math.min(promptLen, 512.0);
  const chunkStallMs = singleReqPrefillMs * (prefillChunkTokens / Math.max(1.0, promptLen));
  const colocatedP50TpotMs = colocBaseTpotMs + chunkStallMs * 0.25;
  const colocatedP99TpotMs = colocBaseTpotMs * 1.18 + chunkStallMs * 0.85;
  const colocatedTtftMs = singleReqPrefillMs * (1.0 + 0.22 * Math.min(2.0, batch / 32.0));

  const colocPrefillRps = colocReplicas * (1000.0 / Math.max(0.5, singleReqPrefillMs));
  const colocDecodeRps =
    colocReplicas * ((batchPerRep * 1000.0) / Math.max(0.5, colocatedP50TpotMs * genLen));
  const colocatedRawRps =
    1.0 / (1.0 / Math.max(1e-6, colocPrefillRps) + 1.0 / Math.max(1e-6, colocDecodeRps));
  const interferencePenalty = Math.max(
    0.45,
    Math.min(0.95, (colocBaseTpotMs / Math.max(0.1, colocatedP99TpotMs)) * 1.45)
  );
  const colocatedGoodputRps = colocatedRawRps * interferencePenalty;

  const roundedColocP99 = roundTo(colocatedP99TpotMs, 2);
  const roundedColocGoodput = roundTo(colocatedGoodputRps, 2);

  let sweepCandidates: number[] = [];
  if (nGpus <= 16) {
    for (let p = 1; p < nGpus; p++) sweepCandidates.push(p);
  } else {
    const step = Math.max(1, Math.floor(nGpus / 12));
    const s = new Set<number>();
    for (let p = 1; p < nGpus; p += step) s.add(p);
    s.add(pGpus);
    s.add(nGpus - 1);
    sweepCandidates = Array.from(s).sort((a, b) => a - b);
  }

  const splitSweep = sweepCandidates.map((p) =>
    evalDisaggregatedSplit(
      gpu,
      model,
      nGpus,
      p,
      params.weightPrecision,
      params.kvPrecision,
      ic,
      batch,
      promptLen,
      genLen,
      prefixRatio,
      activeKvBreakdown,
      roundedColocP99,
      roundedColocGoodput
    )
  );

  const selected = splitSweep.find((s) => s.prefillGpus === pGpus)!;
  const validSplits = splitSweep.filter((s) => !s.prefillPoolOom && !s.decodePoolOom);
  const bestSplit =
    validSplits.length > 0
      ? validSplits.reduce((best, cur) =>
          cur.disaggGoodputRps > best.disaggGoodputRps ? cur : best
        )
      : selected;

  return {
    gpu: gpu.name,
    model: model.name,
    weightPrecision: params.weightPrecision,
    kvPrecision: params.kvPrecision,
    interconnect: params.interconnect,
    interconnectName: ic.name,
    totalGpus: nGpus,
    prefillGpus: pGpus,
    decodeGpus: nGpus - pGpus,
    optimalPrefillGpus: bestSplit.prefillGpus,
    optimalDecodeGpus: bestSplit.decodeGpus,
    clusterHourlyUsd: roundTo(gpu.hourlyUsd * nGpus, 2),
    kvTransferMb: roundTo(kvTransferMb, 2),
    kvTransferBreakdown: activeKvBreakdown,
    nvlink5VsIbSpeedup: roundTo(nvlink5VsIbSpeedup, 1),
    interconnectComparison,
    colocatedTtftMs: roundTo(colocatedTtftMs, 1),
    colocatedP50TpotMs: roundTo(colocatedP50TpotMs, 2),
    colocatedP99TpotMs: roundedColocP99,
    colocatedPrefillStallMs: roundTo(chunkStallMs * 0.85, 2),
    colocatedGoodputRps: roundedColocGoodput,
    disaggTtftMs: selected.disaggTtftMs,
    disaggPrefillComputeMs: selected.disaggPrefillComputeMs,
    disaggP50TpotMs: selected.disaggP50TpotMs,
    disaggP99TpotMs: selected.disaggP99TpotMs,
    p99TpotReductionPct: selected.p99TpotReductionPct,
    prefillPoolRps: selected.prefillPoolRps,
    decodePoolRps: selected.decodePoolRps,
    disaggGoodputRps: selected.disaggGoodputRps,
    goodputGainPct: selected.goodputGainPct,
    prefillPoolOom: selected.prefillPoolOom,
    decodePoolOom: selected.decodePoolOom,
    bottleneckPool: selected.bottleneckPool,
    splitSweep,
  };
}

interface Mg1OperatingPoint {
  arrivalRps: number;
  rho: number;
  stable: boolean;
  saturated: boolean;
  meanQueueWaitMs: number;
  p50QueueWaitMs: number;
  p95QueueWaitMs: number;
  p99QueueWaitMs: number;
  p50TtftMs: number;
  p95TtftMs: number;
  p99TtftMs: number;
  p50TpotMs: number;
  p95TpotMs: number;
  p99TpotMs: number;
  ttftSlaAttainmentPct: number;
  tpotSlaAttainmentPct: number;
  overallSlaAttainmentPct: number;
  slaPass: boolean;
  alarmState: QueueAlarmState;
}

function evalMg1OperatingPoint(
  arrivalRps: number,
  serviceRateMu: number,
  meanServiceTimeS: number,
  singlePrefillMs: number,
  baseTpotMs: number,
  cv: number,
  ttftSlaMs: number,
  tpotSlaMs: number,
  oomCollapse: boolean
): Mg1OperatingPoint {
  if (oomCollapse || serviceRateMu <= 0.0) {
    return {
      arrivalRps: roundTo(arrivalRps, 2),
      rho: 9.99,
      stable: false,
      saturated: true,
      meanQueueWaitMs: 12000.0,
      p50QueueWaitMs: 9999.0,
      p95QueueWaitMs: 19999.0,
      p99QueueWaitMs: 29999.0,
      p50TtftMs: roundTo(singlePrefillMs + 9999.0, 1),
      p95TtftMs: roundTo(singlePrefillMs + 19999.0, 1),
      p99TtftMs: roundTo(singlePrefillMs + 29999.0, 1),
      p50TpotMs: roundTo(baseTpotMs * 1.8, 2),
      p95TpotMs: roundTo(baseTpotMs * 2.4, 2),
      p99TpotMs: roundTo(baseTpotMs * 3.0, 2),
      ttftSlaAttainmentPct: 0.0,
      tpotSlaAttainmentPct: 0.0,
      overallSlaAttainmentPct: 0.0,
      slaPass: false,
      alarmState: "OOM_COLLAPSE",
    };
  }

  const rho = arrivalRps / serviceRateMu;
  if (rho >= 0.995) {
    return {
      arrivalRps: roundTo(arrivalRps, 2),
      rho: roundTo(Math.min(9.99, rho), 3),
      stable: false,
      saturated: true,
      meanQueueWaitMs: 12000.0,
      p50QueueWaitMs: 9999.0,
      p95QueueWaitMs: 19999.0,
      p99QueueWaitMs: 29999.0,
      p50TtftMs: roundTo(singlePrefillMs * 1.5 + 9999.0, 1),
      p95TtftMs: roundTo(singlePrefillMs * 1.5 + 19999.0, 1),
      p99TtftMs: roundTo(singlePrefillMs * 1.5 + 29999.0, 1),
      p50TpotMs: roundTo(baseTpotMs * 1.6, 2),
      p95TpotMs: roundTo(baseTpotMs * 2.1, 2),
      p99TpotMs: roundTo(baseTpotMs * 2.8, 2),
      ttftSlaAttainmentPct: 0.0,
      tpotSlaAttainmentPct: 0.0,
      overallSlaAttainmentPct: 0.0,
      slaPass: false,
      alarmState: "QUEUE_SATURATION",
    };
  }

  const pkFactor = (1.0 + cv * cv) / (2.0 * (1.0 - rho));
  const meanQueueWaitMs = rho * pkFactor * meanServiceTimeS * 1000.0;
  const condWaitMs = pkFactor * meanServiceTimeS * 1000.0;

  const p50QueueWaitMs = rho > 0.5 ? condWaitMs * Math.log(rho / 0.5) : 0.0;
  const p95QueueWaitMs = rho > 0.05 ? condWaitMs * Math.log(rho / 0.05) : 0.0;
  const p99QueueWaitMs = rho > 0.01 ? condWaitMs * Math.log(rho / 0.01) : 0.0;

  const execTtftMs = singlePrefillMs * (1.0 + 0.15 * rho);
  const p50TtftMs = execTtftMs + p50QueueWaitMs;
  const p95TtftMs = execTtftMs * 1.12 + p95QueueWaitMs;
  const p99TtftMs = execTtftMs * 1.25 + p99QueueWaitMs;

  const loadTpotMs = baseTpotMs * (0.7 + 0.3 * rho);
  const p50TpotMs = loadTpotMs;
  const p95TpotMs = loadTpotMs * (1.0 + 0.22 * rho);
  const p99TpotMs = loadTpotMs * (1.0 + 0.48 * rho);

  const budgetMs = ttftSlaMs - execTtftMs;
  const ttftSlaAttainmentPct =
    budgetMs < 0.0
      ? 0.0
      : Math.max(
          0.0,
          Math.min(100.0, (1.0 - rho * Math.exp(-budgetMs / Math.max(0.01, condWaitMs))) * 100.0)
        );

  let tpotSlaAttainmentPct = 0.0;
  if (p99TpotMs <= tpotSlaMs) {
    tpotSlaAttainmentPct = 99.6;
  } else if (p95TpotMs <= tpotSlaMs) {
    const frac = (tpotSlaMs - p95TpotMs) / Math.max(0.01, p99TpotMs - p95TpotMs);
    tpotSlaAttainmentPct = 95.0 + 4.0 * frac;
  } else if (p50TpotMs <= tpotSlaMs) {
    const frac = (tpotSlaMs - p50TpotMs) / Math.max(0.01, p95TpotMs - p50TpotMs);
    tpotSlaAttainmentPct = 50.0 + 45.0 * frac;
  } else {
    tpotSlaAttainmentPct = Math.max(0.0, 50.0 * (tpotSlaMs / Math.max(0.01, p50TpotMs)) ** 2);
  }

  const overallSlaAttainmentPct = Math.min(ttftSlaAttainmentPct, tpotSlaAttainmentPct);
  const slaPass = p95TtftMs <= ttftSlaMs && p95TpotMs <= tpotSlaMs;

  let alarmState: QueueAlarmState = "HEALTHY";
  if (!slaPass) alarmState = "SLA_BREACH";
  else if (rho >= 0.85) alarmState = "NEAR_SATURATION";
  else if (rho >= 0.7) alarmState = "ELEVATED_LOAD";

  return {
    arrivalRps: roundTo(arrivalRps, 2),
    rho: roundTo(rho, 3),
    stable: true,
    saturated: false,
    meanQueueWaitMs: roundTo(meanQueueWaitMs, 1),
    p50QueueWaitMs: roundTo(p50QueueWaitMs, 1),
    p95QueueWaitMs: roundTo(p95QueueWaitMs, 1),
    p99QueueWaitMs: roundTo(p99QueueWaitMs, 1),
    p50TtftMs: roundTo(p50TtftMs, 1),
    p95TtftMs: roundTo(p95TtftMs, 1),
    p99TtftMs: roundTo(p99TtftMs, 1),
    p50TpotMs: roundTo(p50TpotMs, 2),
    p95TpotMs: roundTo(p95TpotMs, 2),
    p99TpotMs: roundTo(p99TpotMs, 2),
    ttftSlaAttainmentPct: roundTo(ttftSlaAttainmentPct, 1),
    tpotSlaAttainmentPct: roundTo(tpotSlaAttainmentPct, 1),
    overallSlaAttainmentPct: roundTo(overallSlaAttainmentPct, 1),
    slaPass,
    alarmState,
  };
}

function computeSinglePrecisionQueueCore(params: QueueSlaParams, precision: WeightPrecision) {
  const probe = computeRooflineAnalysis({
    gpuId: params.gpuId,
    modelId: params.modelId,
    tensorParallel: params.tensorParallel,
    weightPrecision: precision,
    kvPrecision: params.kvPrecision,
    batchSize: params.maxBatchSize,
    promptTokens: params.promptTokens,
    outputTokens: params.outputTokens,
    pagedAttention: params.pagedAttention,
    prefixCacheRatio: params.prefixCacheRatio,
    speculativeK: params.speculativeK,
    speculativeAlpha: params.speculativeAlpha,
  });

  const oomCollapse = probe.maxBatchFit === 0;
  const effBatch = oomCollapse ? 1 : Math.max(1, Math.min(params.maxBatchSize, probe.maxBatchFit));
  const roof =
    !oomCollapse && effBatch !== params.maxBatchSize
      ? computeRooflineAnalysis({
          gpuId: params.gpuId,
          modelId: params.modelId,
          tensorParallel: params.tensorParallel,
          weightPrecision: precision,
          kvPrecision: params.kvPrecision,
          batchSize: effBatch,
          promptTokens: params.promptTokens,
          outputTokens: params.outputTokens,
          pagedAttention: params.pagedAttention,
          prefixCacheRatio: params.prefixCacheRatio,
          speculativeK: params.speculativeK,
          speculativeAlpha: params.speculativeAlpha,
        })
      : probe;

  const gpu = GPU_CATALOG[params.gpuId];
  const model = MODEL_CATALOG[params.modelId];
  const tp = Math.max(1, Math.min(8, Math.round(params.tensorParallel)));
  const promptLen = Math.max(64, Math.min(131072, Math.round(params.promptTokens)));
  const genLen = Math.max(16, Math.min(16384, Math.round(params.outputTokens)));
  const cv = Math.max(0.1, Math.min(2.5, params.serviceCv));

  const peakTflopsPerGpu = peakTflopsForPrecision(gpu, precision);
  const effTflops = peakTflopsPerGpu * tp * 0.68;
  const effBwTbS = gpu.hbmBwTbS * tp * 0.82;
  const activeWeightBytes = model.activeParamsB * 1e9 * WEIGHT_BYTES[precision];
  const kvBytesPerToken =
    2.0 * model.numLayers * model.numKvHeads * model.headDim * KV_BYTES[params.kvPrecision];

  const singlePrefillFlops = 2.0 * (model.activeParamsB * 1e9) * promptLen;
  const singlePrefillBytes = activeWeightBytes + kvBytesPerToken * promptLen;
  const singlePrefillOi = singlePrefillFlops / Math.max(1.0, singlePrefillBytes);
  const singlePrefillTflops = Math.min(effTflops, singlePrefillOi * effBwTbS);
  const singlePrefillS = singlePrefillFlops / (singlePrefillTflops * 1e12);
  const singlePrefillMs = singlePrefillS * 1000.0;

  const decodeServiceS = genLen / Math.max(1.0, roof.throughputTokS);
  const meanServiceTimeS = singlePrefillS + decodeServiceS;
  const serviceRateMu = oomCollapse ? 0.0 : 1.0 / Math.max(1e-6, meanServiceTimeS);

  const op = evalMg1OperatingPoint(
    Math.max(0.05, params.arrivalRps),
    serviceRateMu,
    meanServiceTimeS,
    singlePrefillMs,
    roof.tpotMs,
    cv,
    Math.max(10.0, params.ttftSlaMs),
    Math.max(1.0, params.tpotSlaMs),
    oomCollapse
  );

  return {
    roof,
    op,
    serviceRateMu,
    meanServiceTimeS,
    singlePrefillMs,
    effBatch,
    oomCollapse,
    cv,
  };
}

export function computeQueueSlaAnalysis(params: QueueSlaParams): QueueSlaAnalysis {
  const core = computeSinglePrecisionQueueCore(params, params.weightPrecision);
  const { roof, op, serviceRateMu, meanServiceTimeS, singlePrefillMs, effBatch, oomCollapse, cv } =
    core;
  const ttftSlaMs = Math.max(10.0, params.ttftSlaMs);
  const tpotSlaMs = Math.max(1.0, params.tpotSlaMs);

  const curveRhos = [
    0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.78, 0.84, 0.88, 0.92, 0.95, 0.97, 0.985,
  ];
  const hockeyStickCurve: HockeyStickPoint[] =
    !oomCollapse && serviceRateMu > 0.0
      ? curveRhos.map((r) => {
          const pt = evalMg1OperatingPoint(
            r * serviceRateMu,
            serviceRateMu,
            meanServiceTimeS,
            singlePrefillMs,
            roof.tpotMs,
            cv,
            ttftSlaMs,
            tpotSlaMs,
            false
          );
          return {
            arrivalRps: pt.arrivalRps,
            rho: pt.rho,
            p50TtftMs: pt.p50TtftMs,
            p95TtftMs: pt.p95TtftMs,
            p99TtftMs: pt.p99TtftMs,
            p99QueueWaitMs: pt.p99QueueWaitMs,
            overallSlaAttainmentPct: pt.overallSlaAttainmentPct,
          };
        })
      : [];

  const precisionMatrix: PrecisionMatrixRow[] = PRECISION_ORDER.map((prec) => {
    const c = computeSinglePrecisionQueueCore(params, prec);
    return {
      weightPrecision: prec,
      bytesPerParam: WEIGHT_BYTES[prec],
      nvfp4Native: c.roof.nvfp4Native,
      weightsGb: c.roof.weightsGb,
      oom: c.oomCollapse,
      effTflops: c.roof.effTflops,
      throughputTokS: c.roof.throughputTokS,
      serviceRateMu: roundTo(c.serviceRateMu, 2),
      rho: c.op.rho,
      p99TtftMs: c.op.p99TtftMs,
      p95TpotMs: c.op.p95TpotMs,
      overallSlaAttainmentPct: c.op.overallSlaAttainmentPct,
      slaPass: c.op.slaPass,
      costPer1mTokensUsd: c.roof.costPer1mTokensUsd,
    };
  });

  return {
    gpu: roof.gpu,
    model: roof.model,
    weightPrecision: params.weightPrecision,
    kvPrecision: params.kvPrecision,
    nvfp4Native: roof.nvfp4Native,
    tensorParallel: roof.tensorParallel,
    effectiveBatchSize: effBatch,
    serviceCv: roundTo(cv, 2),
    ttftSlaMs: roundTo(ttftSlaMs, 1),
    tpotSlaMs: roundTo(tpotSlaMs, 1),
    serviceRateMu: roundTo(serviceRateMu, 2),
    maxSustainableRps: roundTo(serviceRateMu * 0.85, 2),
    meanServiceTimeMs: roundTo(meanServiceTimeS * 1000.0, 1),
    throughputTokS: roof.throughputTokS,
    weightsGb: roof.weightsGb,
    costPer1mTokensUsd: roof.costPer1mTokensUsd,
    ...op,
    hockeyStickCurve,
    precisionMatrix,
  };
}

export function buildArchitectureDossier(
  rooflineParams: RooflineParams,
  roofline: RooflineAnalysis,
  disaggParams: DisaggregatedClusterParams,
  disagg: DisaggregatedClusterAnalysis,
  queueParams: QueueSlaParams,
  queueSla: QueueSlaAnalysis,
  generatedAtIso = new Date().toISOString()
): ClusterArchitectureDossier {
  const { splitSweep, ...disaggSummary } = disagg;
  const { hockeyStickCurve, ...queueSummary } = queueSla;
  return {
    schemaVersion: "3.0.0",
    studio: "Tensor Roofline Studio",
    generatedAtIso,
    topology: rooflineParams,
    roofline,
    disaggregated: {
      params: disaggParams,
      summary: disaggSummary,
      splitCount: splitSweep.length,
    },
    queueSla: {
      params: queueParams,
      summary: queueSummary,
      curvePoints: hockeyStickCurve.length,
    },
  };
}

export interface FleetComparisonRow {
  gpuId: GpuId;
  gpuName: string;
  arch: string;
  recommendedTp: number;
  analysis: RooflineAnalysis;
}

export function compareFleetAcrossGpus(base: RooflineParams): FleetComparisonRow[] {
  const gpuIds: GpuId[] = ["RTX_4090", "L40S", "A100_80", "H100_80", "H200_141", "B200_192"];
  return gpuIds.map((gpuId) => {
    const spec = GPU_CATALOG[gpuId];
    let bestTp = base.tensorParallel;
    let candidate = computeRooflineAnalysis({ ...base, gpuId, tensorParallel: bestTp });
    if (candidate.oom) {
      for (const tp of [1, 2, 4, 8]) {
        const probe = computeRooflineAnalysis({ ...base, gpuId, tensorParallel: tp });
        bestTp = tp;
        candidate = probe;
        if (!probe.oom) break;
      }
    }
    return {
      gpuId,
      gpuName: spec.name,
      arch: spec.arch,
      recommendedTp: bestTp,
      analysis: candidate,
    };
  });
}

export interface WorkloadPreset {
  id: string;
  label: string;
  summary: string;
  params: RooflineParams;
}

export const WORKLOAD_PRESETS: WorkloadPreset[] = [
  {
    id: "h100-qwen32b",
    label: "H100 FP8 // Qwen-3 32B",
    summary: "Sweet-spot production cluster: PagedAttention + FP8 KV + Speculative K=4",
    params: {
      gpuId: "H100_80",
      modelId: "QWEN3_32B",
      tensorParallel: 1,
      weightPrecision: "FP8",
      kvPrecision: "FP8_E4M3",
      batchSize: 48,
      promptTokens: 2048,
      outputTokens: 512,
      pagedAttention: true,
      prefixCacheRatio: 0.45,
      speculativeK: 4,
      speculativeAlpha: 0.76,
    },
  },
  {
    id: "b200-nvfp4-llama70b",
    label: "2x B200 NVFP4 // Llama-3.3 70B",
    summary: "Blackwell native NVFP4 (0.52 B/param, 9000 TFLOPS/GPU) SLA-grade serving",
    params: {
      gpuId: "B200_192",
      modelId: "LLAMA33_70B",
      tensorParallel: 2,
      weightPrecision: "NVFP4",
      kvPrecision: "FP8_E4M3",
      batchSize: 64,
      promptTokens: 2048,
      outputTokens: 512,
      pagedAttention: true,
      prefixCacheRatio: 0.35,
      speculativeK: 4,
      speculativeAlpha: 0.72,
    },
  },
  {
    id: "b200-deepseek671b",
    label: "8x B200 // DeepSeek-R1 671B",
    summary: "Frontier MoE reasoning cluster (37B active params, 8TB/s HBM3e per GPU)",
    params: {
      gpuId: "B200_192",
      modelId: "DEEPSEEK_R1_671B",
      tensorParallel: 8,
      weightPrecision: "FP8",
      kvPrecision: "FP8_E4M3",
      batchSize: 96,
      promptTokens: 4096,
      outputTokens: 1024,
      pagedAttention: true,
      prefixCacheRatio: 0.4,
      speculativeK: 4,
      speculativeAlpha: 0.72,
    },
  },
  {
    id: "h200-llama70b",
    label: "2x H200 // Llama-3.3 70B",
    summary: "High-context 8k RAG serving with CoW shared system prompt caching",
    params: {
      gpuId: "H200_141",
      modelId: "LLAMA33_70B",
      tensorParallel: 2,
      weightPrecision: "FP8",
      kvPrecision: "FP8_E4M3",
      batchSize: 32,
      promptTokens: 8192,
      outputTokens: 768,
      pagedAttention: true,
      prefixCacheRatio: 0.6,
      speculativeK: 3,
      speculativeAlpha: 0.7,
    },
  },
  {
    id: "naive-oom-trap",
    label: "Naive Contiguous // OOM Trap",
    summary: "Demonstrates 62% KV-cache fragmentation collapse without PagedAttention",
    params: {
      gpuId: "A100_80",
      modelId: "LLAMA33_70B",
      tensorParallel: 2,
      weightPrecision: "FP16",
      kvPrecision: "FP16",
      batchSize: 40,
      promptTokens: 4096,
      outputTokens: 1024,
      pagedAttention: false,
      prefixCacheRatio: 0.0,
      speculativeK: 0,
      speculativeAlpha: 0.65,
    },
  },
];
