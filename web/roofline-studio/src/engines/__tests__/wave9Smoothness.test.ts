import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const THIS_DIR = path.dirname(fileURLToPath(import.meta.url));
const WEB_ROOT = path.resolve(THIS_DIR, "../../..");
const SRC_ROOT = path.join(WEB_ROOT, "src");

describe("Wave 9 VIP Pro Ultra & 60 FPS Smoothness Regression Guards", () => {
  it("enforces visibilitychange + IntersectionObserver rAF pause/resume with clamped dt and exponential camera lerp", () => {
    const src = fs.readFileSync(path.join(SRC_ROOT, "components", "HbmBlockMatrix3D.tsx"), "utf-8");
    expect(src).toContain('document.addEventListener("visibilitychange"');
    expect(src).toContain("document.hidden");
    expect(src).toContain("new IntersectionObserver");
    expect(src).toContain("threshold: 0.05");
    expect(src).toContain("Math.min(Math.max((now - lastTime) / 1000, 0), 0.05)");
    expect(src).toContain("Math.exp(");
    expect(src).toContain("Math.min(window.devicePixelRatio || 1, 2)");
    expect(src).toContain("prefers-reduced-motion: reduce");
    expect(src).toContain("fps-telemetry-pill");
  });

  it("performs complete Three.js scene.traverse() geometry, material, texture, observer, and listener disposal", () => {
    const src = fs.readFileSync(path.join(SRC_ROOT, "components", "HbmBlockMatrix3D.tsx"), "utf-8");
    expect(src).toContain("scene.traverse(");
    expect(src).toContain("geometry.dispose()");
    expect(src).toContain("mat.dispose()");
    expect(src).toContain('"isTexture" in value');
    expect(src).toContain("renderer?.dispose()");
    expect(src).toContain("observer?.disconnect()");
    expect(src).toContain('document.removeEventListener("visibilitychange"');
  });

  it("enforces CSS smoothness primitives and prefers-reduced-motion media query", () => {
    const css = fs.readFileSync(path.join(SRC_ROOT, "index.css"), "utf-8");
    expect(css).toContain("@media (prefers-reduced-motion: reduce)");
    expect(css).toContain("content-visibility: auto");
    expect(css).toContain("overscroll-behavior: contain");
    expect(css).toContain("cubic-bezier(0.22, 1, 0.36, 1)");
  });

  it("implements VIP Pro Studio keyboard shortcuts while guarding editable inputs", () => {
    const appSrc = fs.readFileSync(path.join(SRC_ROOT, "App.tsx"), "utf-8");
    expect(appSrc).toContain('window.addEventListener("keydown"');
    expect(appSrc).toContain('target.tagName === "INPUT"');
    expect(appSrc).toContain('target.tagName === "TEXTAREA"');
    expect(appSrc).toContain('target.tagName === "SELECT"');
    expect(appSrc).toContain("target.isContentEditable");
    expect(appSrc).toContain('e.code === "Space"');
    expect(appSrc).toContain('e.key === "?"');
    expect(appSrc).toContain("shortcut-legend-pill");
  });
});
