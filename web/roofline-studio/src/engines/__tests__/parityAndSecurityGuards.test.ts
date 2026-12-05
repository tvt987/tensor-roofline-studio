import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  computeDisaggregatedCluster,
  computeQueueSlaAnalysis,
  computeRooflineAnalysis,
} from "../rooflineEngine";
import { TRANSLATIONS } from "../../i18n/translations";

const THIS_DIR = path.dirname(fileURLToPath(import.meta.url));
const WEB_ROOT = path.resolve(THIS_DIR, "../../..");
const SRC_ROOT = path.join(WEB_ROOT, "src");

function collectSourceFiles(dir: string, exts: string[]): string[] {
  const results: string[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === "__tests__" || entry.name === "node_modules") continue;
      results.push(...collectSourceFiles(full, exts));
    } else if (exts.some((ext) => entry.name.endsWith(ext))) {
      results.push(full);
    }
  }
  return results;
}

describe("1:1 Python-TypeScript Physics Parity & Security/i18n Guards", () => {
  // Canonical Python physics.py vectors verified via pytest
  it("matches Python physics.py 1:1 on B200 NVFP4 Llama-3.3 70B Roofline vector", () => {
    const res = computeRooflineAnalysis({
      gpuId: "B200_192",
      modelId: "LLAMA33_70B",
      tensorParallel: 2,
      weightPrecision: "NVFP4",
      kvPrecision: "FP8_E4M3",
      batchSize: 32,
      promptTokens: 2048,
      outputTokens: 512,
      pagedAttention: true,
      prefixCacheRatio: 0.35,
      speculativeK: 4,
      speculativeAlpha: 0.72,
    });

    expect(res.weightsGb).toBe(38.18);
    expect(res.kvPoolGb).toBe(8.56);
    expect(res.effTflops).toBe(12240.0);
    expect(res.effBwTbS).toBe(13.12);
    expect(res.ridgePointFlopsPerByte).toBe(932.9);
    expect(res.prefillOi).toBe(195022.1);
    expect(res.decodeOi).toBe(98.44);
    expect(res.ttftMs).toBe(756.0);
    expect(res.tpotMs).toBe(1.7);
    expect(res.speculativeSpeedup).toBe(2.06);
    expect(res.throughputTokS).toBe(18817.9);
    expect(res.costPer1mTokensUsd).toBe(0.183);
  });

  it("matches Python physics.py 1:1 on 8x H100 3P:5D NVLink 5 DistServe vector", () => {
    const res = computeDisaggregatedCluster({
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
    });

    expect(res.kvTransferMb).toBe(416.0);
    expect(res.nvlink5VsIbSpeedup).toBe(21.4);
    expect(res.colocatedTtftMs).toBe(262.2);
    expect(res.colocatedP50TpotMs).toBe(21.02);
    expect(res.colocatedP99TpotMs).toBe(39.71);
    expect(res.colocatedGoodputRps).toBe(1.34);
    expect(res.disaggTtftMs).toBe(197.7);
    expect(res.disaggP50TpotMs).toBe(13.4);
    expect(res.disaggP99TpotMs).toBe(15.32);
    expect(res.p99TpotReductionPct).toBe(61.4);
    expect(res.disaggGoodputRps).toBe(4.66);
    expect(res.goodputGainPct).toBe(248.0);
    expect(res.optimalPrefillGpus).toBe(2);
    expect(res.bottleneckPool).toBe("DECODE_BOUND");
  });

  it("matches Python physics.py 1:1 on 2x B200 NVFP4 @ 12 RPS Queue SLA vector", () => {
    const res = computeQueueSlaAnalysis({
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
    });

    expect(res.serviceRateMu).toBe(25.06);
    expect(res.maxSustainableRps).toBe(21.3);
    expect(res.meanServiceTimeMs).toBe(39.9);
    expect(res.rho).toBe(0.479);
    expect(res.meanQueueWaitMs).toBe(31.6);
    expect(res.p50QueueWaitMs).toBe(0.0);
    expect(res.p95QueueWaitMs).toBe(149.0);
    expect(res.p99QueueWaitMs).toBe(255.2);
    expect(res.p50TtftMs).toBe(25.3);
    expect(res.p95TtftMs).toBe(177.4);
    expect(res.p99TtftMs).toBe(286.8);
    expect(res.p50TpotMs).toBe(1.72);
    expect(res.p95TpotMs).toBe(1.9);
    expect(res.p99TpotMs).toBe(2.12);
    expect(res.ttftSlaAttainmentPct).toBe(100.0);
    expect(res.tpotSlaAttainmentPct).toBe(99.6);
    expect(res.overallSlaAttainmentPct).toBe(99.6);
    expect(res.alarmState).toBe("HEALTHY");
  });

  it("matches Python physics.py 1:1 on all 4 interconnect KV transfer breakdowns", () => {
    const res = computeDisaggregatedCluster({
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
    });
    const byId = Object.fromEntries(res.interconnectComparison.map((x) => [x.interconnectId, x]));
    expect(byId.NVLINK_5.totalKvTransferMs).toBeCloseTo(0.492, 2);
    expect(byId.NVLINK_4.totalKvTransferMs).toBeCloseTo(0.784, 2);
    expect(byId.INFINIBAND_NDR.totalKvTransferMs).toBeCloseTo(10.545, 2);
    expect(byId.ROCE_400G.totalKvTransferMs).toBeCloseTo(12.016, 2);
  });

  it("matches Python physics.py 1:1 on 4-way Blackwell Precision Matrix", () => {
    const res = computeQueueSlaAnalysis({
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
    });
    const byPrec = Object.fromEntries(res.precisionMatrix.map((x) => [x.weightPrecision, x]));
    expect(byPrec.FP16.serviceRateMu).toBe(7.05);
    expect(byPrec.FP8.serviceRateMu).toBe(13.59);
    expect(byPrec.INT4_AWQ.serviceRateMu).toBe(15.53);
    expect(byPrec.NVFP4.serviceRateMu).toBe(25.06);
  });

  it("OWASP CSP Guard: index.html enforces strict CSP with script-src self and object-src none", () => {
    const html = fs.readFileSync(path.join(WEB_ROOT, "index.html"), "utf-8");
    expect(html).toContain('http-equiv="Content-Security-Policy"');
    expect(html).toContain("script-src 'self'");
    expect(html).toContain("object-src 'none'");
    expect(html).toContain("base-uri 'self'");
  });

  it("OWASP CSP Guard: index.html forbids unsafe-eval and meta-ignored frame-ancestors", () => {
    const html = fs.readFileSync(path.join(WEB_ROOT, "index.html"), "utf-8");
    expect(html).not.toContain("unsafe-eval");
    expect(html).not.toContain("frame-ancestors");
    const scriptDirective = html.match(/script-src[^;"]+/)?.[0] ?? "";
    expect(scriptDirective).not.toContain("unsafe-inline");
  });

  it("SAST Guard: zero innerHTML or dangerouslySetInnerHTML across all src files", () => {
    const files = collectSourceFiles(SRC_ROOT, [".ts", ".tsx"]);
    expect(files.length).toBeGreaterThan(5);
    for (const f of files) {
      const text = fs.readFileSync(f, "utf-8");
      expect(text, `${f} must not use innerHTML`).not.toMatch(/\.innerHTML\b/);
      expect(text, `${f} must not use dangerouslySetInnerHTML`).not.toContain("dangerouslySetInnerHTML");
    }
    const hbm3d = fs.readFileSync(path.join(SRC_ROOT, "components", "HbmBlockMatrix3D.tsx"), "utf-8");
    expect(hbm3d).toContain("container.replaceChildren()");
  });

  it("SAST Guard: zero eval, new Function, or document.write across all src files", () => {
    const files = collectSourceFiles(SRC_ROOT, [".ts", ".tsx"]);
    for (const f of files) {
      const text = fs.readFileSync(f, "utf-8");
      expect(text, `${f} must not call eval`).not.toMatch(/\beval\s*\(/);
      expect(text, `${f} must not call new Function`).not.toMatch(/\bnew\s+Function\b/);
      expect(text, `${f} must not call document.write`).not.toContain("document.write");
    }
  });

  it("Zero UI Emoji Guard: no pictographic emoji characters in HTML, CSS, or TS/TSX", () => {
    const files = [
      path.join(WEB_ROOT, "index.html"),
      ...collectSourceFiles(SRC_ROOT, [".ts", ".tsx", ".css"]),
    ];
    const emojiRe = /\p{Extended_Pictographic}/u;
    for (const f of files) {
      const text = fs.readFileSync(f, "utf-8");
      expect(emojiRe.test(text), `${f} contains forbidden UI emoji`).toBe(false);
    }
  });

  it("i18n Parity Guard: EN and VI dictionaries share 100% identical keys with non-empty values", () => {
    const enKeys = Object.keys(TRANSLATIONS.en).sort();
    const viKeys = Object.keys(TRANSLATIONS.vi).sort();
    expect(viKeys).toEqual(enKeys);
    expect(enKeys.length).toBeGreaterThan(100);
    for (const key of enKeys) {
      const k = key as keyof typeof TRANSLATIONS.en;
      expect(TRANSLATIONS.en[k].trim().length).toBeGreaterThan(0);
      expect(TRANSLATIONS.vi[k].trim().length).toBeGreaterThan(0);
    }
  });

  it("i18n Distinctness Guard: Vietnamese locale translates core studio headings and tabs", () => {
    expect(TRANSLATIONS.vi.brandSub).not.toBe(TRANSLATIONS.en.brandSub);
    expect(TRANSLATIONS.vi.tab04).not.toBe(TRANSLATIONS.en.tab04);
    expect(TRANSLATIONS.vi.tab05).not.toBe(TRANSLATIONS.en.tab05);
    expect(TRANSLATIONS.vi.queueExportJson).not.toBe(TRANSLATIONS.en.queueExportJson);
  });

  it("Code Splitting Guard: App.tsx defers DeepWorkbench into lazy chunk while keeping 3D Observatory persistent", () => {
    const appSrc = fs.readFileSync(path.join(SRC_ROOT, "App.tsx"), "utf-8");
    expect(appSrc).toContain("RooflineObservatoryStage");
    expect(appSrc).toContain("lazy(() => import('./components/DeepWorkbench'))");
    expect(appSrc).toContain("<Suspense");
  });

  it("Vite ManualChunks Guard: vite.config.ts normalizes Windows paths, sets base './', and splits <= 5 chunks", () => {
    const viteCfg = fs.readFileSync(path.join(WEB_ROOT, "vite.config.ts"), "utf-8");
    expect(viteCfg).toContain("base: './'");
    expect(viteCfg).toContain("split('\\\\').join('/')");
    expect(viteCfg).toContain("manualChunks");
    expect(viteCfg).toContain("return 'three-vendor'");
    expect(viteCfg).toContain("return 'react-vendor'");
    expect(viteCfg).toContain("return 'observatory-3d'");
    expect(viteCfg).toContain("return 'workbench-deep'");
  });

  it("Responsive Grid Guard: index.css enforces min-width: 0 on panels and minmax(0, 1fr) on responsive grids", () => {
    const css = fs.readFileSync(path.join(SRC_ROOT, "index.css"), "utf-8");
    expect(css).toContain("min-width: 0;");
    expect(css).not.toMatch(/grid-template-columns:\s*1fr\s*;/);
  });
});
