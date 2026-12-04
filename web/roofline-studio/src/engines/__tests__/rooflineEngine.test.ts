import { describe, expect, it } from "vitest";
import {
  allocatePagedBlocks,
  compareFleetAcrossGpus,
  computeRooflineAnalysis,
  GPU_CATALOG,
  MODEL_CATALOG,
  WEIGHT_BYTES,
  WORKLOAD_PRESETS,
} from "../rooflineEngine";

describe("Tensor Roofline Studio Physics Twin — Core & NVFP4", () => {
  it("FP8_E4M3 KV-cache cuts KV pool in half and doubles batch capacity vs FP16", () => {
    const base = {
      gpuId: "H100_80" as const,
      modelId: "QWEN3_32B" as const,
      tensorParallel: 1,
      weightPrecision: "FP8" as const,
      batchSize: 32,
      promptTokens: 4096,
      outputTokens: 1024,
      pagedAttention: true,
      prefixCacheRatio: 0.25,
      speculativeK: 0,
      speculativeAlpha: 0.7,
    };

    const fp16 = computeRooflineAnalysis({ ...base, kvPrecision: "FP16" });
    const fp8 = computeRooflineAnalysis({ ...base, kvPrecision: "FP8_E4M3" });

    expect(fp8.kvPoolGb).toBeLessThan(fp16.kvPoolGb * 0.55);
    expect(fp8.maxBatchFit).toBeGreaterThanOrEqual(fp16.maxBatchFit * 2 - 1);
  });

  it("PagedAttention eliminates contiguous fragmentation and fits far more sequences", () => {
    const paged = allocatePagedBlocks(128, 24, 96, true, 4);
    const naive = allocatePagedBlocks(128, 24, 96, false, 0);

    expect(paged.wastedBlocks).toBe(0);
    expect(naive.wastedBlocks).toBeGreaterThan(20);
    expect(paged.placedSequences).toBeGreaterThan(naive.placedSequences);
  });

  it("identifies Prefill as compute-bound and small-batch Decode as memory-bandwidth-bound", () => {
    const res = computeRooflineAnalysis({
      gpuId: "H100_80",
      modelId: "LLAMA33_70B",
      tensorParallel: 2,
      weightPrecision: "FP8",
      kvPrecision: "FP8_E4M3",
      batchSize: 4,
      promptTokens: 4096,
      outputTokens: 512,
      pagedAttention: true,
      prefixCacheRatio: 0.2,
      speculativeK: 0,
      speculativeAlpha: 0.7,
    });

    expect(res.prefillRegime).toBe("COMPUTE_BOUND");
    expect(res.decodeRegime).toBe("MEMORY_BANDWIDTH_BOUND");
    expect(res.prefillOi).toBeGreaterThan(res.ridgePointFlopsPerByte);
    expect(res.decodeOi).toBeLessThan(res.ridgePointFlopsPerByte);
  });

  it("Speculative decoding increases throughput and lowers unit cost per 1M tokens", () => {
    const base = {
      gpuId: "H200_141" as const,
      modelId: "LLAMA33_70B" as const,
      tensorParallel: 1,
      weightPrecision: "FP8" as const,
      kvPrecision: "FP8_E4M3" as const,
      batchSize: 16,
      promptTokens: 2048,
      outputTokens: 512,
      pagedAttention: true,
      prefixCacheRatio: 0.35,
    };

    const off = computeRooflineAnalysis({ ...base, speculativeK: 0, speculativeAlpha: 0.78 });
    const on = computeRooflineAnalysis({ ...base, speculativeK: 5, speculativeAlpha: 0.78 });

    expect(on.speculativeSpeedup).toBeGreaterThan(1.8);
    expect(on.tpotMs).toBeLessThan(off.tpotMs);
    expect(on.costPer1mTokensUsd).toBeLessThan(off.costPer1mTokensUsd);
  });

  it("detects OOM when 70B FP16 is placed onto a single RTX 4090 24GB", () => {
    const res = computeRooflineAnalysis({
      gpuId: "RTX_4090",
      modelId: "LLAMA33_70B",
      tensorParallel: 1,
      weightPrecision: "FP16",
      kvPrecision: "FP16",
      batchSize: 8,
      promptTokens: 2048,
      outputTokens: 512,
      pagedAttention: true,
      prefixCacheRatio: 0.0,
      speculativeK: 0,
      speculativeAlpha: 0.7,
    });

    expect(res.oom).toBe(true);
    expect(res.maxBatchFit).toBe(0);
  });

  it("generates production vLLM command and Kubernetes GPU deployment YAML", () => {
    const res = computeRooflineAnalysis(WORKLOAD_PRESETS[0].params);
    expect(res.vllmCommand).toContain("vllm serve Qwen/Qwen3-32B");
    expect(res.vllmCommand).toContain("--kv-cache-dtype fp8");
    expect(res.vllmCommand).toContain("--enable-prefix-caching");
    expect(res.k8sYaml).toContain("kind: Deployment");
    expect(res.k8sYaml).toContain('nvidia.com/gpu: "1"');
  });

  it("compares full 6-GPU fleet and auto-scales TP for frontier MoE models", () => {
    const rows = compareFleetAcrossGpus(WORKLOAD_PRESETS[2].params);
    expect(rows).toHaveLength(6);
    const b200 = rows.find((r) => r.gpuId === "B200_192");
    expect(b200?.analysis.oom).toBe(false);
    expect(b200?.analysis.throughputTokS).toBeGreaterThan(2000);
  });

  it("all 5 workload presets produce finite, valid telemetry", () => {
    expect(WORKLOAD_PRESETS).toHaveLength(5);
    for (const preset of WORKLOAD_PRESETS) {
      const res = computeRooflineAnalysis(preset.params);
      expect(Number.isFinite(res.ttftMs)).toBe(true);
      expect(Number.isFinite(res.tpotMs)).toBe(true);
      expect(Number.isFinite(res.costPer1mTokensUsd)).toBe(true);
      expect(res.throughputTokS).toBeGreaterThan(0);
    }
  });

  it("NVFP4 weight footprint uses exact 0.52 B/param and beats INT4_AWQ, FP8, FP16", () => {
    expect(WEIGHT_BYTES.NVFP4).toBe(0.52);
    const common = {
      gpuId: "B200_192" as const,
      modelId: "LLAMA33_70B" as const,
      tensorParallel: 2,
      kvPrecision: "FP8_E4M3" as const,
      batchSize: 32,
      promptTokens: 2048,
      outputTokens: 512,
      pagedAttention: true,
      prefixCacheRatio: 0.35,
      speculativeK: 4,
      speculativeAlpha: 0.72,
    };
    const fp16 = computeRooflineAnalysis({ ...common, weightPrecision: "FP16" });
    const fp8 = computeRooflineAnalysis({ ...common, weightPrecision: "FP8" });
    const awq = computeRooflineAnalysis({ ...common, weightPrecision: "INT4_AWQ" });
    const nv4 = computeRooflineAnalysis({ ...common, weightPrecision: "NVFP4" });

    expect(nv4.weightsGb).toBeCloseTo(70.6 * 0.52 * 1.04, 2);
    expect(nv4.weightsGb).toBeLessThan(awq.weightsGb);
    expect(awq.weightsGb).toBeLessThan(fp8.weightsGb);
    expect(fp8.weightsGb).toBeLessThan(fp16.weightsGb);
  });

  it("Blackwell B200 NVFP4 delivers 2x FP8 tensor TFLOPS and halves prefill TTFT", () => {
    const common = {
      gpuId: "B200_192" as const,
      modelId: "LLAMA33_70B" as const,
      tensorParallel: 2,
      kvPrecision: "FP8_E4M3" as const,
      batchSize: 32,
      promptTokens: 2048,
      outputTokens: 512,
      pagedAttention: true,
      prefixCacheRatio: 0.35,
      speculativeK: 4,
      speculativeAlpha: 0.72,
    };
    const fp8 = computeRooflineAnalysis({ ...common, weightPrecision: "FP8" });
    const nv4 = computeRooflineAnalysis({ ...common, weightPrecision: "NVFP4" });

    expect(nv4.nvfp4Native).toBe(true);
    expect(nv4.effTflops).toBeCloseTo(fp8.effTflops * 2.0, 1);
    expect(nv4.ttftMs).toBeCloseTo(fp8.ttftMs * 0.5, 1);
    expect(nv4.tpotMs).toBeLessThan(fp8.tpotMs);
  });

  it("non-Blackwell GPUs get NVFP4 memory savings without claiming native 2x compute", () => {
    const common = {
      gpuId: "H100_80" as const,
      modelId: "QWEN3_32B" as const,
      tensorParallel: 1,
      kvPrecision: "FP8_E4M3" as const,
      batchSize: 32,
      promptTokens: 2048,
      outputTokens: 512,
      pagedAttention: true,
      prefixCacheRatio: 0.35,
      speculativeK: 0,
      speculativeAlpha: 0.7,
    };
    const fp8 = computeRooflineAnalysis({ ...common, weightPrecision: "FP8" });
    const nv4 = computeRooflineAnalysis({ ...common, weightPrecision: "NVFP4" });

    expect(nv4.nvfp4Native).toBe(false);
    expect(nv4.effTflops).toBe(fp8.effTflops);
    expect(nv4.maxBatchFit).toBeGreaterThan(fp8.maxBatchFit);
  });

  it("NVFP4 emits --quantization modelopt_fp4 in both vLLM CLI and K8s YAML", () => {
    const res = computeRooflineAnalysis(WORKLOAD_PRESETS[1].params);
    expect(res.vllmCommand).toContain("--quantization modelopt_fp4");
    expect(res.k8sYaml).toContain("modelopt_fp4");
    expect(res.k8sYaml).toContain("precision.tvt987.io/weights: nvfp4");
  });

  it("Sparse MoE DeepSeek-R1 weights reflect 671B total while decode latency tracks 37B active", () => {
    const res = computeRooflineAnalysis(WORKLOAD_PRESETS[2].params);
    expect(res.weightsGb).toBeCloseTo(671.0 * 1.0 * 1.04, 1);
    expect(res.oom).toBe(false);
    expect(res.tpotMs).toBeLessThan(10.0);
  });

  it("prefix cache ratio lowers KV pool monotonically under PagedAttention", () => {
    const base = { ...WORKLOAD_PRESETS[0].params, pagedAttention: true };
    const r0 = computeRooflineAnalysis({ ...base, prefixCacheRatio: 0.0 });
    const r4 = computeRooflineAnalysis({ ...base, prefixCacheRatio: 0.4 });
    const r8 = computeRooflineAnalysis({ ...base, prefixCacheRatio: 0.8 });
    expect(r8.kvPoolGb).toBeLessThan(r4.kvPoolGb);
    expect(r4.kvPoolGb).toBeLessThan(r0.kvPoolGb);
  });

  it("contiguous static allocator incurs 62% fragmentation regardless of prefix cache", () => {
    const base = { ...WORKLOAD_PRESETS[0].params, pagedAttention: false };
    const c0 = computeRooflineAnalysis({ ...base, prefixCacheRatio: 0.0 });
    const c8 = computeRooflineAnalysis({ ...base, prefixCacheRatio: 0.8 });
    expect(c0.kvWastePct).toBe(62.0);
    expect(c8.kvWastePct).toBe(62.0);
    expect(c0.kvPoolGb).toBe(c8.kvPoolGb);
  });

  it("clamps extreme boundary inputs into physically safe ranges", () => {
    const res = computeRooflineAnalysis({
      gpuId: "H100_80",
      modelId: "MISTRAL_24B",
      tensorParallel: 99,
      weightPrecision: "FP8",
      kvPrecision: "FP8_E4M3",
      batchSize: 0,
      promptTokens: 1,
      outputTokens: 1,
      pagedAttention: true,
      prefixCacheRatio: 9.9,
      speculativeK: 99,
      speculativeAlpha: 9.9,
    });
    expect(res.tensorParallel).toBe(8);
    expect(res.throughputTokS).toBeGreaterThan(0);
    expect(res.speculativeSpeedup).toBeGreaterThanOrEqual(1.0);
  });

  it("GPU and Model catalogs expose all 6 GPUs and 5 models with Blackwell NVFP4 spec", () => {
    expect(Object.keys(GPU_CATALOG)).toHaveLength(6);
    expect(Object.keys(MODEL_CATALOG)).toHaveLength(5);
    expect(GPU_CATALOG.B200_192.nvfp4Tflops).toBe(9000.0);
    expect(GPU_CATALOG.B200_192.nvfp4Native).toBe(true);
  });

  it("PagedAttention physical block allocator conserves block totals across modes", () => {
    for (const paged of [true, false]) {
      const alloc = allocatePagedBlocks(128, 30, 112, paged, 4);
      expect(alloc.activeBlocks + alloc.wastedBlocks + alloc.freeBlocks).toBe(128);
      expect(alloc.blocks).toHaveLength(128);
    }
  });
});
