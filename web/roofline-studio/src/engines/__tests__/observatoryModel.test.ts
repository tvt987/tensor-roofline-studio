import { describe, expect, it } from "vitest";
import { WORKLOAD_PRESETS } from "../rooflineEngine";
import {
  aiToX,
  batchToZ,
  canopyRidgeAi,
  canopyTflops,
  computeObservatorySnapshot,
  tflopsToY,
  xToAi,
  zToBatch,
} from "../observatoryModel";

describe("Observatory 3D Model & Canopy Coordinate Bijections", () => {
  it("inverts log10 AI <-> X and log2 Batch <-> Z cleanly across canopy bounds", () => {
    for (const ai of [0.2, 2.5, 48, 350, 4096]) {
      expect(xToAi(aiToX(ai))).toBeCloseTo(ai, 5);
    }
    for (const b of [1, 4, 16, 64, 256]) {
      expect(zToBatch(batchToZ(b))).toBeCloseTo(b, 5);
    }
  });

  it("produces monotonically increasing canopy height with AI and batch size", () => {
    const yLow = tflopsToY(canopyTflops(4, 8, 4500, 8.0));
    const yMid = tflopsToY(canopyTflops(120, 32, 4500, 8.0));
    const yHigh = tflopsToY(canopyTflops(4000, 128, 4500, 8.0));
    expect(yMid).toBeGreaterThan(yLow);
    expect(yHigh).toBeGreaterThan(yMid);
    expect(canopyRidgeAi(64, 9000, 8.0)).toBeGreaterThan(canopyRidgeAi(4, 9000, 8.0));
  });

  it("couples PagedAttention vs Contiguous fragmentation and ZeRO-0..3 memory cleanly", () => {
    const base = WORKLOAD_PRESETS[1].params;
    const paged = computeObservatorySnapshot({
      params: { ...base, pagedAttention: true },
      attention: "flash3",
      zeroStage: 3,
    });
    const contig = computeObservatorySnapshot({
      params: { ...base, pagedAttention: false },
      attention: "naive",
      zeroStage: 0,
    });

    expect(paged.blocks.length).toBe(128);
    expect(contig.fragmentationPct).toBeGreaterThan(paged.fragmentationPct);
    expect(paged.flashSavings).toBeGreaterThan(1.5);
    expect(paged.zeroColumn.totalGb).toBeLessThan(contig.zeroColumn.totalGb);
    expect(paged.zeroBaselineGb / paged.zeroColumn.totalGb).toBeCloseTo(8.0, 5);
  });
});
