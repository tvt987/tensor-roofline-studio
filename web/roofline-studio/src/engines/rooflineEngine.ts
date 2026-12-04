export type WeightPrecision = "FP16" | "FP8" | "INT4_AWQ";
export type KvPrecision = "FP16" | "FP8_E4M3";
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

const WEIGHT_BYTES: Record<WeightPrecision, number> = {
  FP16: 2.0,
  FP8: 1.0,
  INT4_AWQ: 0.56,
};

const KV_BYTES: Record<KvPrecision, number> = {
  FP16: 2.0,
  FP8_E4M3: 1.0,
};

const roundTo = (v: number, digits: number): number => {
  const factor = 10 ** digits;
  return Math.round(v * factor) / factor;
};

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
  const peakTflopsPerGpu =
    params.weightPrecision === "FP8" || params.weightPrecision === "INT4_AWQ"
      ? gpu.fp8Tflops
      : gpu.fp16Tflops;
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
    params.weightPrecision === "INT4_AWQ"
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
    const privateNeeded = Math.max(1, usedBlocksPerSeq - Math.min(shared, Math.floor(usedBlocksPerSeq * 0.45)));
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
    // Pick smallest power-of-2 TP up to 8 that avoids OOM when possible, otherwise TP=8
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
    summary: "High-context 16k RAG serving with CoW shared system prompt caching",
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
