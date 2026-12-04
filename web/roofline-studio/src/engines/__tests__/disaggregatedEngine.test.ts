import { describe, expect, it } from "vitest";
import {
  computeDisaggregatedCluster,
  INTERCONNECT_CATALOG,
  type DisaggregatedClusterParams,
} from "../rooflineEngine";

const BASE_DISTSERVE: DisaggregatedClusterParams = {
  gpuId: "H100_80",
  modelId: "LLAMA33_70B",
  totalGpus: 8,
  prefillGpus: 3,
  weightPrecision: "FP8",
  kvPrecision: "FP8_E4M3",
  interconnect: "NVLINK_5",
  batchSize: 32,
  promptTokens: 4096,
  outputTokens: 512,
  prefixCacheRatio: 0.35,
};

describe("Disaggregated Prefill-Decode (DistServe / Splitwise) Engine", () => {
  it("conserves identical GPU budget across prefill and decode pools", () => {
    const res = computeDisaggregatedCluster(BASE_DISTSERVE);
    expect(res.prefillGpus + res.decodeGpus).toBe(res.totalGpus);
    expect(res.decodeGpus).toBe(5);
    expect(res.clusterHourlyUsd).toBeCloseTo(2.95 * 8, 2);
  });

  it("cuts P99 TPOT interference by 45% to 65% on 8x H100 Llama-3.3 70B", () => {
    const res = computeDisaggregatedCluster(BASE_DISTSERVE);
    expect(res.p99TpotReductionPct).toBeGreaterThanOrEqual(45.0);
    expect(res.p99TpotReductionPct).toBeLessThanOrEqual(65.0);
    expect(res.disaggP99TpotMs).toBeLessThan(res.colocatedP99TpotMs);
    expect(res.prefillPoolOom).toBe(false);
    expect(res.decodePoolOom).toBe(false);
  });

  it("cuts P99 TPOT interference by 45% to 65% on 8x B200 NVFP4 Llama-3.3 70B", () => {
    const res = computeDisaggregatedCluster({
      ...BASE_DISTSERVE,
      gpuId: "B200_192",
      prefillGpus: 2,
      weightPrecision: "NVFP4",
      batchSize: 48,
      promptTokens: 2048,
    });
    expect(res.p99TpotReductionPct).toBeGreaterThanOrEqual(45.0);
    expect(res.p99TpotReductionPct).toBeLessThanOrEqual(65.0);
  });

  it("cuts P99 TPOT interference by 45% to 65% on 8x H100 Qwen-3 32B", () => {
    const res = computeDisaggregatedCluster({
      ...BASE_DISTSERVE,
      modelId: "QWEN3_32B",
      promptTokens: 2048,
    });
    expect(res.p99TpotReductionPct).toBeGreaterThanOrEqual(45.0);
    expect(res.p99TpotReductionPct).toBeLessThanOrEqual(65.0);
  });

  it("NVLink 5 KV-cache transfer beats InfiniBand NDR by more than 15x", () => {
    const nv5 = computeDisaggregatedCluster({ ...BASE_DISTSERVE, interconnect: "NVLINK_5" });
    const ib = computeDisaggregatedCluster({ ...BASE_DISTSERVE, interconnect: "INFINIBAND_NDR" });
    expect(nv5.nvlink5VsIbSpeedup).toBeGreaterThan(15.0);
    expect(nv5.kvTransferBreakdown.totalKvTransferMs).toBeLessThan(1.0);
    expect(ib.kvTransferBreakdown.totalKvTransferMs).toBeGreaterThan(5.0);
    expect(nv5.disaggTtftMs).toBeLessThan(ib.disaggTtftMs);
  });

  it("preserves strict interconnect transfer latency ordering across all 4 fabrics", () => {
    const res = computeDisaggregatedCluster(BASE_DISTSERVE);
    const byId = Object.fromEntries(
      res.interconnectComparison.map((x) => [x.interconnectId, x.totalKvTransferMs])
    );
    expect(Object.keys(byId)).toHaveLength(Object.keys(INTERCONNECT_CATALOG).length);
    expect(byId.NVLINK_5).toBeLessThan(byId.NVLINK_4);
    expect(byId.NVLINK_4).toBeLessThan(byId.INFINIBAND_NDR);
    expect(byId.INFINIBAND_NDR).toBeLessThan(byId.ROCE_400G);
  });

  it("layer-wise pipelined KV streaming overhead is strictly below raw transfer time", () => {
    const res = computeDisaggregatedCluster({ ...BASE_DISTSERVE, interconnect: "INFINIBAND_NDR" });
    for (const ic of res.interconnectComparison) {
      expect(ic.pipelinedKvOverheadMs).toBeLessThan(ic.totalKvTransferMs);
      expect(ic.rdmaSetupMs).toBeGreaterThan(0);
    }
  });

  it("scales KV transfer payload linearly with prompt token length", () => {
    const p1k = computeDisaggregatedCluster({ ...BASE_DISTSERVE, promptTokens: 1024, interconnect: "INFINIBAND_NDR" });
    const p8k = computeDisaggregatedCluster({ ...BASE_DISTSERVE, promptTokens: 8192, interconnect: "INFINIBAND_NDR" });
    expect(p8k.kvTransferMb).toBeCloseTo(p1k.kvTransferMb * 8.0, 0);
    expect(p8k.kvTransferBreakdown.wireTransferMs).toBeGreaterThan(
      p1k.kvTransferBreakdown.wireTransferMs * 7.5
    );
  });

  it("reduces KV transfer payload proportionally with shared CoW prefix cache", () => {
    const cold = computeDisaggregatedCluster({ ...BASE_DISTSERVE, prefixCacheRatio: 0.0 });
    const warm = computeDisaggregatedCluster({ ...BASE_DISTSERVE, prefixCacheRatio: 0.5 });
    expect(warm.kvTransferMb).toBeCloseTo(cold.kvTransferMb * 0.5, 0);
  });

  it("FP8_E4M3 KV-cache cuts cross-pool KV transfer bytes in half vs FP16", () => {
    const fp16 = computeDisaggregatedCluster({ ...BASE_DISTSERVE, kvPrecision: "FP16" });
    const fp8 = computeDisaggregatedCluster({ ...BASE_DISTSERVE, kvPrecision: "FP8_E4M3" });
    expect(fp8.kvTransferMb).toBeCloseTo(fp16.kvTransferMb * 0.5, 0);
  });

  it("generates full 1..N-1 split sweep for 8-GPU clusters and bounded sweep for 32-GPU clusters", () => {
    const s8 = computeDisaggregatedCluster(BASE_DISTSERVE);
    expect(s8.splitSweep).toHaveLength(7);
    expect(s8.splitSweep.map((x) => x.prefillGpus)).toEqual([1, 2, 3, 4, 5, 6, 7]);

    const s32 = computeDisaggregatedCluster({
      ...BASE_DISTSERVE,
      gpuId: "H200_141",
      modelId: "DEEPSEEK_R1_671B",
      totalGpus: 32,
      prefillGpus: 10,
    });
    expect(s32.splitSweep.some((x) => x.prefillGpus === 10)).toBe(true);
    expect(s32.optimalPrefillGpus + s32.optimalDecodeGpus).toBe(32);
  });

  it("optimal split finder selects the non-OOM split with maximum goodput", () => {
    const res = computeDisaggregatedCluster({
      ...BASE_DISTSERVE,
      modelId: "QWEN3_32B",
      prefillGpus: 1,
    });
    const valid = res.splitSweep.filter((s) => !s.prefillPoolOom && !s.decodePoolOom);
    const best = valid.reduce((a, b) => (b.disaggGoodputRps > a.disaggGoodputRps ? b : a));
    expect(res.optimalPrefillGpus).toBe(best.prefillGpus);
    expect(res.optimalDecodeGpus).toBe(best.decodeGpus);
  });

  it("flags PREFILL_OOM when prefill pool cannot hold DeepSeek-R1 671B weights", () => {
    const res = computeDisaggregatedCluster({
      ...BASE_DISTSERVE,
      modelId: "DEEPSEEK_R1_671B",
      totalGpus: 16,
      prefillGpus: 1,
    });
    expect(res.prefillPoolOom).toBe(true);
    expect(res.bottleneckPool).toBe("PREFILL_OOM");
    expect(res.disaggGoodputRps).toBe(0.0);
  });

  it("shifts bottleneck regime between PREFILL_BOUND and DECODE_BOUND at extreme splits", () => {
    const pHeavy = computeDisaggregatedCluster({
      ...BASE_DISTSERVE,
      modelId: "QWEN3_32B",
      prefillGpus: 7,
      promptTokens: 1024,
      outputTokens: 1024,
    });
    const dHeavy = computeDisaggregatedCluster({
      ...BASE_DISTSERVE,
      modelId: "QWEN3_32B",
      prefillGpus: 1,
      promptTokens: 8192,
      outputTokens: 128,
    });
    expect(pHeavy.bottleneckPool).toBe("DECODE_BOUND");
    expect(dHeavy.bottleneckPool).toBe("PREFILL_BOUND");
  });
});
