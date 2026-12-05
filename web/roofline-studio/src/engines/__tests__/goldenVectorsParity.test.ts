import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  TENSOR_GPU_SPECS,
  attainableTflops,
  costPerMillionTokensUsd,
  decodeIntensity,
  flashAttentionIo,
  kvCacheBytes,
  moeFootprint,
  pagedAttentionWaste,
  prefillIntensity,
  ridgePoint,
  rooflineRegime,
  speculativeExpectedTokens,
  tpPpWeightBytesPerGpu,
  zeroMemoryPerGpuBytes,
  type ZeroStage,
} from "../tensorCorePhysics";

type GoldenValue = number | string | { [key: string]: number };
type GoldenArgs = Record<string, unknown>;

interface GoldenVector {
  id: string;
  fn: string;
  args: GoldenArgs;
  note?: string;
  expected?: GoldenValue;
  expectError?: boolean;
}

interface GoldenFile {
  schemaVersion: number;
  tolerance: { relative: number; absolute: number };
  gpuSpecs: Record<string, Record<string, number | null>>;
  vectors: GoldenVector[];
}

const THIS_DIR = dirname(fileURLToPath(import.meta.url));
const GOLDEN_PATH = resolve(THIS_DIR, "../../../../../tests/golden_vectors.json");
const RAW = readFileSync(GOLDEN_PATH, "utf-8");
const GOLDEN = JSON.parse(RAW) as GoldenFile;
const REL = GOLDEN.tolerance.relative;
const ABS = GOLDEN.tolerance.absolute;
const VALUE_VECTORS = GOLDEN.vectors.filter((v) => v.expectError !== true);
const ERROR_VECTORS = GOLDEN.vectors.filter((v) => v.expectError === true);

const n = (args: GoldenArgs, key: string): number => args[key] as number;
const opt = (args: GoldenArgs, key: string): number | undefined =>
  args[key] === undefined ? undefined : (args[key] as number);

function evaluateGolden(fn: string, a: GoldenArgs): GoldenValue {
  switch (fn) {
    case "ridgePoint":
      return ridgePoint(n(a, "peakTflops"), n(a, "peakBwTbs"));
    case "attainableTflops":
      return attainableTflops(n(a, "ai"), n(a, "peakTflops"), n(a, "peakBwTbs"));
    case "rooflineRegime":
      return rooflineRegime(n(a, "ai"), n(a, "peakTflops"), n(a, "peakBwTbs"));
    case "prefillIntensity":
      return prefillIntensity(n(a, "batch"), n(a, "promptTokens"), n(a, "bytesPerParam"));
    case "decodeIntensity":
      return decodeIntensity(n(a, "batch"), n(a, "bytesPerParam"));
    case "kvCacheBytes":
      return kvCacheBytes({
        nLayers: n(a, "nLayers"),
        nKvHeads: n(a, "nKvHeads"),
        dHead: n(a, "dHead"),
        seqLen: n(a, "seqLen"),
        batch: n(a, "batch"),
        bytesPerElem: n(a, "bytesPerElem"),
      });
    case "flashAttentionIo":
      return { ...flashAttentionIo({
        seqLen: n(a, "seqLen"),
        dHead: n(a, "dHead"),
        sramBytes: n(a, "sramBytes"),
        bytesPerElem: n(a, "bytesPerElem"),
      }) };
    case "zeroMemoryPerGpuBytes":
      return zeroMemoryPerGpuBytes({
        paramsB: n(a, "paramsB"),
        nGpus: n(a, "nGpus"),
        stage: n(a, "stage") as ZeroStage,
        optimizerK: opt(a, "optimizerK"),
      });
    case "tpPpWeightBytesPerGpu":
      return tpPpWeightBytesPerGpu({
        paramsB: n(a, "paramsB"),
        bytesPerParam: n(a, "bytesPerParam"),
        tp: n(a, "tp"),
        pp: n(a, "pp"),
      });
    case "moeFootprint":
      return { ...moeFootprint({
        totalParamsB: n(a, "totalParamsB"),
        activeParamsB: n(a, "activeParamsB"),
        bytesPerParam: n(a, "bytesPerParam"),
      }) };
    case "pagedAttentionWaste":
      return { ...pagedAttentionWaste({
        seqLens: a.seqLens as number[],
        blockSize: opt(a, "blockSize"),
        reservedMaxLen: n(a, "reservedMaxLen"),
      }) };
    case "speculativeExpectedTokens":
      return speculativeExpectedTokens(n(a, "alpha"), n(a, "k"));
    case "costPerMillionTokensUsd":
      return costPerMillionTokensUsd(n(a, "gpuHourlyUsd"), n(a, "nGpus"), n(a, "tokensPerSec"));
    default:
      throw new Error("unknown golden function: " + fn);
  }
}

function assertClose(actual: GoldenValue, expected: GoldenValue, path: string): void {
  if (typeof expected === "string") {
    expect(actual, path).toBe(expected);
    return;
  }
  if (typeof expected === "number") {
    expect(typeof actual, path).toBe("number");
    const got = actual as number;
    expect(Number.isFinite(got), path + " finite").toBe(true);
    const diff = Math.abs(got - expected);
    const bound = Math.max(REL * Math.max(Math.abs(got), Math.abs(expected)), ABS);
    expect(diff <= bound, path + ": " + String(got) + " vs " + String(expected)).toBe(true);
    return;
  }
  expect(typeof actual, path).toBe("object");
  const obj = actual as Record<string, number>;
  expect(Object.keys(obj).sort(), path + " keys").toEqual(Object.keys(expected).sort());
  for (const key of Object.keys(expected)) {
    assertClose(obj[key], expected[key], path + "." + key);
  }
}

describe("Golden vectors file integrity", () => {
  it("is UTF-8 without BOM", () => {
    expect(RAW.charCodeAt(0)).not.toBe(0xfeff);
  });

  it("has at least 100 vectors with unique ids", () => {
    const ids = GOLDEN.vectors.map((v) => v.id);
    expect(ids.length).toBeGreaterThanOrEqual(100);
    expect(new Set(ids).size).toBe(ids.length);
  });

  it("TENSOR_GPU_SPECS mirrors the golden JSON exactly", () => {
    expect(GOLDEN.gpuSpecs).toEqual(TENSOR_GPU_SPECS);
    expect(TENSOR_GPU_SPECS.H100_SXM.peakTflopsFp4).toBeNull();
    expect(TENSOR_GPU_SPECS.B200.peakTflopsFp4).toBe(9000);
  });
});

describe("Python-TypeScript golden vector parity (values)", () => {
  it.each(VALUE_VECTORS.map((v) => [v.id, v] as const))("%s", (_id, vector) => {
    const actual = evaluateGolden(vector.fn, vector.args);
    assertClose(actual, vector.expected as GoldenValue, vector.id);
  });
});

describe("Python-TypeScript golden vector parity (input validation)", () => {
  it.each(ERROR_VECTORS.map((v) => [v.id, v] as const))("%s throws", (_id, vector) => {
    expect(() => evaluateGolden(vector.fn, vector.args)).toThrow(RangeError);
  });
});

describe("Paper anchors", () => {
  it.each([
    [0, 120],
    [1, 31.40625],
    [2, 16.640625],
    [3, 1.875],
  ] as const)("ZeRO stage %i for Psi=7.5B, N=64 is %f GB", (stage, gb) => {
    expect(zeroMemoryPerGpuBytes({ paramsB: 7.5, nGpus: 64, stage }) / 1e9).toBeCloseTo(gb, 9);
  });

  it("Llama-3-70B KV cache is 320 KiB per token at FP16", () => {
    expect(
      kvCacheBytes({ nLayers: 80, nKvHeads: 8, dHead: 128, seqLen: 1, batch: 1, bytesPerElem: 2 })
    ).toBe(327680);
  });

  it("PagedAttention canonical case: 0% paged vs ~62% contiguous waste", () => {
    const out = pagedAttentionWaste({ seqLens: [512, 1024, 768, 816], blockSize: 16, reservedMaxLen: 2048 });
    expect(out.pagedWastePct).toBe(0);
    expect(out.contiguousWastePct).toBeGreaterThan(61);
    expect(out.contiguousWastePct).toBeLessThan(63);
  });

  it.each([Number.NaN, Number.POSITIVE_INFINITY, -1])("rejects invalid hourly price %f", (bad) => {
    expect(() => costPerMillionTokensUsd(bad, 1, 1000)).toThrow(RangeError);
  });
});
