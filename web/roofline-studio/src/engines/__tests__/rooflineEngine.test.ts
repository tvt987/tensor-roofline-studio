import { describe, expect, it } from "vitest";
import {
  allocatePagedBlocks,
  compareFleetAcrossGpus,
  computeRooflineAnalysis,
  WORKLOAD_PRESETS,
} from "../rooflineEngine";

describe("Tensor Roofline Studio Physics Twin", () => {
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
    const rows = compareFleetAcrossGpus(WORKLOAD_PRESETS[1].params);
    expect(rows).toHaveLength(6);
    const b200 = rows.find((r) => r.gpuId === "B200_192");
    expect(b200?.analysis.oom).toBe(false);
    expect(b200?.analysis.throughputTokS).toBeGreaterThan(2000);
  });

  it("all 4 workload presets produce finite, valid telemetry", () => {
    for (const preset of WORKLOAD_PRESETS) {
      const res = computeRooflineAnalysis(preset.params);
      expect(Number.isFinite(res.ttftMs)).toBe(true);
      expect(Number.isFinite(res.tpotMs)).toBe(true);
      expect(Number.isFinite(res.costPer1mTokensUsd)).toBe(true);
      expect(res.throughputTokS).toBeGreaterThan(0);
    }
  });
});
