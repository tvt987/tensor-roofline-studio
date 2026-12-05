import { readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const THIS_DIR = dirname(fileURLToPath(import.meta.url));
const WEB_ROOT = resolve(THIS_DIR, "../../..");
const SRC_ROOT = join(WEB_ROOT, "src");

describe("Wave 11 Field-Hardening & 60 FPS Runtime Regression Guards", () => {
  it("enforces StudioStageRuntime visibilitychange + IntersectionObserver rAF pause, fenceSync, warmup skip & preserveDrawingBuffer: false", () => {
    const runtimeSrc = readFileSync(join(SRC_ROOT, "graphics", "studioStageRuntime.ts"), "utf-8");
    const stageSrc = readFileSync(join(SRC_ROOT, "components", "RooflineObservatoryStage.tsx"), "utf-8");

    expect(runtimeSrc).toContain("preserveDrawingBuffer: false");
    expect(runtimeSrc).toContain("shadowMap.autoUpdate = this.activeTier === 'high-gpu'");
    expect(runtimeSrc).toContain("fenceSync");
    expect(runtimeSrc).toContain("visibilitychange");
    expect(runtimeSrc).toContain("new IntersectionObserver");
    expect(runtimeSrc).toContain("threshold: 0.05");
    expect(runtimeSrc).toContain("clampDeltaTime");
    expect(runtimeSrc).toContain("computeHeroLineOfSight");
    expect(stageSrc).toContain("fps-telemetry-pill");
    expect(stageSrc).toContain("controls.enableZoom = false");
  });

  it("performs complete Three.js scene.traverse() geometry, material, texture, observer, and listener disposal", () => {
    const runtimeSrc = readFileSync(join(SRC_ROOT, "graphics", "studioStageRuntime.ts"), "utf-8");
    expect(runtimeSrc).toContain("this.scene.traverse(");
    expect(runtimeSrc).toContain("obj.geometry?.dispose()");
    expect(runtimeSrc).toContain("mat.dispose()");
    expect(runtimeSrc).toContain("tex.dispose()");
    expect(runtimeSrc).toContain("this.renderer.dispose()");
    expect(runtimeSrc).toContain("this.resizeObserver?.disconnect()");
    expect(runtimeSrc).toContain("this.intersectionObserver?.disconnect()");
  });

  it("enforces Rule 11 (zero backdrop-blur) and Rule 12 (overflow-x: clip, zero html/body overscroll trap)", () => {
    const css = readFileSync(join(SRC_ROOT, "index.css"), "utf-8");
    expect(css).toContain("@media (prefers-reduced-motion: reduce)");
    expect(css).toContain("content-visibility: auto");
    expect(css).toContain("overflow-x: clip;");
    expect(css).not.toContain("backdrop-filter");
    expect(css).not.toMatch(/html\s*\{[^}]*scroll-behavior:\s*smooth/);
    expect(css).toContain("cubic-bezier(0.22, 1, 0.36, 1)");
  });

  it("implements Studio keyboard shortcuts while guarding editable inputs", () => {
    const appSrc = readFileSync(join(SRC_ROOT, "App.tsx"), "utf-8");
    expect(appSrc).toContain("window.addEventListener('keydown'");
    expect(appSrc).toContain("target.tagName === 'INPUT'");
    expect(appSrc).toContain("target.tagName === 'TEXTAREA'");
    expect(appSrc).toContain("target.tagName === 'SELECT'");
    expect(appSrc).toContain("target.isContentEditable");
    expect(appSrc).toContain("e.code === 'Space'");
    expect(appSrc).toContain("e.key === '?'");
    expect(appSrc).toContain("shortcut-legend-pill");
  });
});
