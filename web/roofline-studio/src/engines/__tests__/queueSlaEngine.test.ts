import { describe, expect, it } from "vitest";
import {
  buildArchitectureDossier,
  computeDisaggregatedCluster,
  computeQueueSlaAnalysis,
  computeRooflineAnalysis,
  WORKLOAD_PRESETS,
  type QueueSlaParams,
} from "../rooflineEngine";

const BASE_QUEUE: QueueSlaParams = {
  gpuId: "B200_192",
  modelId: "LLAMA33_70B",
  tensorParallel: 2,
  weightPrecision: "NVFP4",
  kvPrecision: "FP8_E4M3",
  arrivalRps: 12.0,
  promptTokens: 2048,
  outputTokens: 512,
  maxBatchSize: 64,
  pagedAttention: true,
  prefixCacheRatio: 0.35,
  speculativeK: 4,
  speculativeAlpha: 0.72,
  ttftSlaMs: 500.0,
  tpotSlaMs: 35.0,
  serviceCv: 0.85,
};

describe("Continuous Batching M/G/1 Queueing SLA & Blackwell NVFP4 Engine", () => {
  it("keeps 2x B200 NVFP4 healthy and SLA-compliant at 12 RPS", () => {
    const res = computeQueueSlaAnalysis(BASE_QUEUE);
    expect(res.stable).toBe(true);
    expect(res.saturated).toBe(false);
    expect(res.rho).toBeLessThan(0.7);
    expect(res.slaPass).toBe(true);
    expect(res.alarmState).toBe("HEALTHY");
    expect(res.nvfp4Native).toBe(true);
  });

  it("enforces monotonic queue wait percentile ordering (0 <= P50 <= P95 <= P99)", () => {
    const res = computeQueueSlaAnalysis({ ...BASE_QUEUE, arrivalRps: 18.0 });
    expect(res.stable).toBe(true);
    expect(res.p50QueueWaitMs).toBeGreaterThanOrEqual(0);
    expect(res.p95QueueWaitMs).toBeGreaterThanOrEqual(res.p50QueueWaitMs);
    expect(res.p99QueueWaitMs).toBeGreaterThanOrEqual(res.p95QueueWaitMs);
  });

  it("enforces monotonic TTFT and TPOT percentile ordering", () => {
    const res = computeQueueSlaAnalysis({
      ...BASE_QUEUE,
      gpuId: "H100_80",
      modelId: "QWEN3_32B",
      weightPrecision: "FP8",
      arrivalRps: 6.0,
    });
    expect(res.p50TtftMs).toBeLessThanOrEqual(res.p95TtftMs);
    expect(res.p95TtftMs).toBeLessThanOrEqual(res.p99TtftMs);
    expect(res.p50TpotMs).toBeLessThanOrEqual(res.p95TpotMs);
    expect(res.p95TpotMs).toBeLessThanOrEqual(res.p99TpotMs);
  });

  it("Pollaczek-Khinchine wait time rises monotonically as arrival RPS approaches mu", () => {
    const low = computeQueueSlaAnalysis({ ...BASE_QUEUE, arrivalRps: 4.0 });
    const mid = computeQueueSlaAnalysis({ ...BASE_QUEUE, arrivalRps: 14.0 });
    const high = computeQueueSlaAnalysis({ ...BASE_QUEUE, arrivalRps: 22.0 });

    expect(low.rho).toBeLessThan(mid.rho);
    expect(mid.rho).toBeLessThan(high.rho);
    expect(low.meanQueueWaitMs).toBeLessThan(mid.meanQueueWaitMs);
    expect(mid.meanQueueWaitMs).toBeLessThan(high.meanQueueWaitMs);
    expect(low.p99TtftMs).toBeLessThan(mid.p99TtftMs);
    expect(mid.p99TtftMs).toBeLessThan(high.p99TtftMs);
  });

  it("triggers finite QUEUE_SATURATION alarm when arrival RPS exceeds service rate mu", () => {
    const base = computeQueueSlaAnalysis({
      ...BASE_QUEUE,
      gpuId: "H100_80",
      modelId: "QWEN3_32B",
      tensorParallel: 1,
      weightPrecision: "FP8",
      arrivalRps: 2.0,
    });
    const sat = computeQueueSlaAnalysis({
      ...BASE_QUEUE,
      gpuId: "H100_80",
      modelId: "QWEN3_32B",
      tensorParallel: 1,
      weightPrecision: "FP8",
      arrivalRps: base.serviceRateMu * 1.25,
    });

    expect(sat.stable).toBe(false);
    expect(sat.saturated).toBe(true);
    expect(sat.alarmState).toBe("QUEUE_SATURATION");
    expect(sat.slaPass).toBe(false);
    expect(Number.isFinite(sat.p99TtftMs)).toBe(true);
  });

  it("triggers OOM_COLLAPSE with zero service rate when weights cannot fit in HBM", () => {
    const res = computeQueueSlaAnalysis({
      ...BASE_QUEUE,
      gpuId: "RTX_4090",
      modelId: "LLAMA33_70B",
      tensorParallel: 1,
      weightPrecision: "FP16",
      arrivalRps: 1.0,
    });
    expect(res.alarmState).toBe("OOM_COLLAPSE");
    expect(res.serviceRateMu).toBe(0);
    expect(res.stable).toBe(false);
    expect(res.slaPass).toBe(false);
  });

  it("higher workload variability Cs significantly increases queueing wait", () => {
    const det = computeQueueSlaAnalysis({ ...BASE_QUEUE, arrivalRps: 16.0, serviceCv: 0.15 });
    const burst = computeQueueSlaAnalysis({ ...BASE_QUEUE, arrivalRps: 16.0, serviceCv: 1.8 });
    expect(burst.meanQueueWaitMs).toBeGreaterThan(det.meanQueueWaitMs * 2.5);
    expect(burst.p99QueueWaitMs).toBeGreaterThan(det.p99QueueWaitMs * 2.5);
  });

  it("median queue wait is 0 ms below 50% load and positive above 50% load", () => {
    const low = computeQueueSlaAnalysis({ ...BASE_QUEUE, arrivalRps: 8.0 });
    const high = computeQueueSlaAnalysis({ ...BASE_QUEUE, arrivalRps: 18.0 });
    expect(low.rho).toBeLessThan(0.5);
    expect(low.p50QueueWaitMs).toBe(0);
    expect(high.rho).toBeGreaterThan(0.5);
    expect(high.p50QueueWaitMs).toBeGreaterThan(0);
  });

  it("looser TTFT SLA target raises TTFT SLA attainment percentage", () => {
    const tight = computeQueueSlaAnalysis({ ...BASE_QUEUE, arrivalRps: 21.0, ttftSlaMs: 250 });
    const loose = computeQueueSlaAnalysis({ ...BASE_QUEUE, arrivalRps: 21.0, ttftSlaMs: 3000 });
    expect(loose.ttftSlaAttainmentPct).toBeGreaterThanOrEqual(tight.ttftSlaAttainmentPct);
  });

  it("flags SLA_BREACH on low-bandwidth GPU when TPOT exceeds SLA ceiling", () => {
    const res = computeQueueSlaAnalysis({
      ...BASE_QUEUE,
      gpuId: "L40S",
      modelId: "QWEN3_32B",
      tensorParallel: 1,
      weightPrecision: "FP8",
      arrivalRps: 0.5,
      speculativeK: 0,
      tpotSlaMs: 20.0,
    });
    expect(res.p95TpotMs).toBeGreaterThan(20.0);
    expect(res.slaPass).toBe(false);
    expect(res.alarmState).toBe("SLA_BREACH");
  });

  it("computes maxSustainableRps at exactly 85% of cluster service rate mu", () => {
    const res = computeQueueSlaAnalysis(BASE_QUEUE);
    expect(res.maxSustainableRps).toBeCloseTo(res.serviceRateMu * 0.85, 1);
  });

  it("generates a 14-point monotonic hockey-stick curve with >10x asymptote explosion", () => {
    const res = computeQueueSlaAnalysis(BASE_QUEUE);
    expect(res.hockeyStickCurve).toHaveLength(14);
    for (let i = 1; i < res.hockeyStickCurve.length; i++) {
      expect(res.hockeyStickCurve[i].rho).toBeGreaterThan(res.hockeyStickCurve[i - 1].rho);
      expect(res.hockeyStickCurve[i].p99TtftMs).toBeGreaterThanOrEqual(
        res.hockeyStickCurve[i - 1].p99TtftMs
      );
    }
    expect(res.hockeyStickCurve[13].p99TtftMs).toBeGreaterThan(
      res.hockeyStickCurve[0].p99TtftMs * 10
    );
  });

  it("precision matrix proves Blackwell NVFP4 rescues saturated FP16 and FP8 queues", () => {
    const res = computeQueueSlaAnalysis(BASE_QUEUE);
    expect(res.precisionMatrix.map((r) => r.weightPrecision)).toEqual([
      "FP16",
      "FP8",
      "INT4_AWQ",
      "NVFP4",
    ]);
    const byPrec = Object.fromEntries(res.precisionMatrix.map((r) => [r.weightPrecision, r]));
    expect(byPrec.NVFP4.bytesPerParam).toBe(0.52);
    expect(byPrec.NVFP4.serviceRateMu).toBeGreaterThan(byPrec.FP8.serviceRateMu);
    expect(byPrec.FP8.serviceRateMu).toBeGreaterThan(byPrec.FP16.serviceRateMu);
    expect(byPrec.FP16.slaPass).toBe(false);
    expect(byPrec.FP8.slaPass).toBe(false);
    expect(byPrec.NVFP4.slaPass).toBe(true);
  });

  it("builds a deterministic RFC-8259 JSON Cluster Architecture Dossier v3.0.0", () => {
    const rParams = WORKLOAD_PRESETS[1].params;
    const roof = computeRooflineAnalysis(rParams);
    const dParams = {
      gpuId: rParams.gpuId,
      modelId: rParams.modelId,
      totalGpus: 8,
      prefillGpus: 2,
      weightPrecision: rParams.weightPrecision,
      kvPrecision: rParams.kvPrecision,
      interconnect: "NVLINK_5" as const,
      batchSize: rParams.batchSize,
      promptTokens: rParams.promptTokens,
      outputTokens: rParams.outputTokens,
      prefixCacheRatio: rParams.prefixCacheRatio,
    };
    const disagg = computeDisaggregatedCluster(dParams);
    const qSla = computeQueueSlaAnalysis(BASE_QUEUE);

    const dossier = buildArchitectureDossier(
      rParams,
      roof,
      dParams,
      disagg,
      BASE_QUEUE,
      qSla,
      "2026-12-04T06:00:00.000Z"
    );
    const serialized = JSON.stringify(dossier);
    expect(serialized).not.toContain("NaN");
    expect(serialized).not.toContain("Infinity");
    const parsed = JSON.parse(serialized);
    expect(parsed.schemaVersion).toBe("3.0.0");
    expect(parsed.roofline.nvfp4Native).toBe(true);
    expect(parsed.disaggregated.splitCount).toBe(7);
    expect(parsed.queueSla.curvePoints).toBe(14);
  });
});
