import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import type { BlockState, PagedBlockAllocation } from "../engines/rooflineEngine";
import { TRANSLATIONS, type StudioTranslations } from "../i18n/translations";

export type HbmCameraMode = "isometric" | "top" | "edge";

interface HbmBlockMatrix3DProps {
  allocation: PagedBlockAllocation;
  pagedAttention: boolean;
  oom: boolean;
  t?: StudioTranslations;
  paused?: boolean;
  cameraResetTick?: number;
  onTogglePause?: () => void;
}

const STATE_COLOR: Record<BlockState, number> = {
  0: 0x161d2b, // FREE HBM slot
  1: 0x00d8ff, // SHARED PREFIX CoW (Cyan)
  2: 0x10b981, // ACTIVE KV BLOCK (Emerald)
  3: 0xf43f5e, // WASTED FRAGMENTATION (Crimson)
};

function disposeMaterialAndTextures(mat: THREE.Material): void {
  for (const value of Object.values(mat)) {
    if (
      value &&
      typeof value === "object" &&
      "isTexture" in value &&
      typeof (value as THREE.Texture).dispose === "function"
    ) {
      (value as THREE.Texture).dispose();
    }
  }
  mat.dispose();
}

export const HbmBlockMatrix3D: React.FC<HbmBlockMatrix3DProps> = ({
  allocation,
  pagedAttention,
  oom,
  t = TRANSLATIONS.en,
  paused = false,
  cameraResetTick = 0,
  onTogglePause,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const fpsTextRef = useRef<HTMLSpanElement | null>(null);
  const meshesRef = useRef<THREE.Mesh[]>([]);
  const [orbitMode, setOrbitMode] = useState<HbmCameraMode>("isometric");
  const orbitModeRef = useRef<HbmCameraMode>("isometric");
  const controlRef = useRef({ paused, cameraResetTick });
  controlRef.current = { paused, cameraResetTick };
  const [webglFailed, setWebglFailed] = useState(false);

  useEffect(() => {
    orbitModeRef.current = orbitMode;
  }, [orbitMode]);

  useEffect(() => {
    if (cameraResetTick > 0) {
      setOrbitMode("isometric");
    }
  }, [cameraResetTick]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    let renderer: THREE.WebGLRenderer | null = null;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
    } catch {
      setWebglFailed(true);
      return;
    }

    const width = Math.max(300, container.clientWidth);
    const height = Math.max(280, container.clientHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    renderer.setSize(width, height);
    container.replaceChildren();
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(40, width / height, 0.1, 100);
    camera.position.set(11.5, 10.5, 13.5);
    camera.lookAt(0, 0.35, 0);

    const ambient = new THREE.AmbientLight(0xdbeafe, 0.75);
    scene.add(ambient);

    const keyLight = new THREE.DirectionalLight(0xff8547, 1.4);
    keyLight.position.set(10, 16, 10);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x00d8ff, 1.1);
    rimLight.position.set(-12, 9, -10);
    scene.add(rimLight);

    // Silicon wafer substrate baseplate
    const baseGeo = new THREE.BoxGeometry(15.2, 0.35, 8.2);
    const baseMat = new THREE.MeshStandardMaterial({
      color: 0x0b101b,
      metalness: 0.75,
      roughness: 0.35,
    });
    const baseMesh = new THREE.Mesh(baseGeo, baseMat);
    baseMesh.position.y = -0.35;
    scene.add(baseMesh);

    const gridHelper = new THREE.GridHelper(16, 16, 0x1e293b, 0x111827);
    gridHelper.position.y = -0.17;
    scene.add(gridHelper);

    // 16 x 8 = 128 physical 16-token HBM KV-cache blocks
    const blockGeo = new THREE.BoxGeometry(0.76, 1.0, 0.76);
    const meshes: THREE.Mesh[] = [];
    const cols = 16;
    const rows = 8;

    for (let idx = 0; idx < cols * rows; idx++) {
      const col = idx % cols;
      const row = Math.floor(idx / cols);
      const mat = new THREE.MeshStandardMaterial({
        color: STATE_COLOR[0],
        emissive: 0x000000,
        emissiveIntensity: 0.35,
        metalness: 0.35,
        roughness: 0.3,
      });
      const mesh = new THREE.Mesh(blockGeo, mat);
      mesh.position.set((col - (cols - 1) / 2) * 0.9, 0.25, (row - (rows - 1) / 2) * 0.9);
      scene.add(mesh);
      meshes.push(mesh);
    }
    meshesRef.current = meshes;

    let animId = 0;
    let disposed = false;
    let isTabVisible = !document.hidden;
    let isInViewport = true;
    let lastTime = performance.now();
    let elapsed = 0;
    let lastResetTick = controlRef.current.cameraResetTick;
    let fpsWindowStart = lastTime;
    let fpsFrameCount = 0;

    const reducedMotionQuery =
      typeof window !== "undefined" && typeof window.matchMedia === "function"
        ? window.matchMedia("(prefers-reduced-motion: reduce)")
        : null;
    let reducedMotion = reducedMotionQuery?.matches ?? false;
    const onMotionChange = (e: MediaQueryListEvent) => {
      reducedMotion = e.matches;
    };
    reducedMotionQuery?.addEventListener?.("change", onMotionChange);

    const targetCamPos = new THREE.Vector3(11.5, 10.5, 13.5);
    const targetLook = new THREE.Vector3(0, 0.35, 0);
    const currentLook = new THREE.Vector3(0, 0.35, 0);

    const animate = () => {
      if (disposed || !isTabVisible || !isInViewport) {
        animId = 0;
        return;
      }
      animId = requestAnimationFrame(animate);

      const now = performance.now();
      const dt = Math.min(Math.max((now - lastTime) / 1000, 0), 0.05);
      lastTime = now;

      const { paused: isPaused, cameraResetTick: resetTick } = controlRef.current;
      if (resetTick !== lastResetTick) {
        lastResetTick = resetTick;
        elapsed = 0;
      }

      const simDt = isPaused || reducedMotion ? 0 : dt;
      elapsed += simDt;

      // Frame-rate independent smooth exponential camera lerp across 60Hz/120Hz displays
      const mode = orbitModeRef.current;
      const angle = reducedMotion ? 0.82 : elapsed * 0.26 + 0.82;
      if (mode === "top") {
        targetCamPos.set(Math.cos(angle) * 2.8, 17.5, Math.sin(angle) * 2.8);
        targetLook.set(0, 0.2, 0);
      } else if (mode === "edge") {
        targetCamPos.set(13.8, 3.6, 5.4);
        targetLook.set(0, 0.55, 0);
      } else {
        targetCamPos.set(Math.cos(angle) * 15.8, 10.2, Math.sin(angle) * 15.8);
        targetLook.set(0, 0.35, 0);
      }

      const camAlpha = 1 - Math.exp(-5.0 * dt);
      camera.position.lerp(targetCamPos, camAlpha);
      currentLook.lerp(targetLook, camAlpha);
      camera.lookAt(currentLook);

      renderer?.render(scene, camera);

      // Throttled 500ms FPS / Frame-Time telemetry pill update (zero 60Hz React re-renders)
      fpsFrameCount += 1;
      const windowMs = now - fpsWindowStart;
      if (windowMs >= 500) {
        const fps = Math.round((fpsFrameCount * 1000) / windowMs);
        const frameMs = windowMs / Math.max(1, fpsFrameCount);
        if (fpsTextRef.current) {
          fpsTextRef.current.textContent = isPaused
            ? `PAUSED | ${frameMs.toFixed(1)} ms`
            : `${fps} FPS | ${frameMs.toFixed(1)} ms`;
        }
        fpsWindowStart = now;
        fpsFrameCount = 0;
      }
    };

    const syncLoopState = () => {
      const shouldRun = isTabVisible && isInViewport && !disposed;
      if (shouldRun && !animId) {
        lastTime = performance.now();
        fpsWindowStart = lastTime;
        fpsFrameCount = 0;
        animId = requestAnimationFrame(animate);
      } else if (!shouldRun && animId) {
        cancelAnimationFrame(animId);
        animId = 0;
      }
    };

    const onVisibilityChange = () => {
      isTabVisible = !document.hidden;
      syncLoopState();
    };
    document.addEventListener("visibilitychange", onVisibilityChange);

    let observer: IntersectionObserver | null = null;
    if (typeof IntersectionObserver !== "undefined") {
      observer = new IntersectionObserver(
        (entries) => {
          const entry = entries[0];
          if (!entry) return;
          isInViewport = entry.isIntersecting;
          syncLoopState();
        },
        { threshold: 0.05 }
      );
      observer.observe(container);
    }

    syncLoopState();

    const onResize = () => {
      if (!container || !renderer) return;
      const w = Math.max(300, container.clientWidth);
      const h = Math.max(280, container.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
      renderer.setSize(w, h);
    };
    window.addEventListener("resize", onResize);

    return () => {
      disposed = true;
      if (animId) {
        cancelAnimationFrame(animId);
        animId = 0;
      }
      document.removeEventListener("visibilitychange", onVisibilityChange);
      observer?.disconnect();
      window.removeEventListener("resize", onResize);
      reducedMotionQuery?.removeEventListener?.("change", onMotionChange);
      scene.traverse((obj) => {
        const renderable = obj as THREE.Mesh | THREE.Line | THREE.Points;
        if (renderable.geometry && typeof renderable.geometry.dispose === "function") {
          renderable.geometry.dispose();
        }
        const mat = renderable.material as THREE.Material | THREE.Material[] | undefined;
        if (Array.isArray(mat)) {
          mat.forEach(disposeMaterialAndTextures);
        } else if (mat) {
          disposeMaterialAndTextures(mat);
        }
      });
      scene.clear();
      renderer?.dispose();
    };
  }, []);

  // Update 128 HBM block heights and material states reactively without rebuilding WebGL context
  useEffect(() => {
    const meshes = meshesRef.current;
    if (!meshes.length) return;
    for (let i = 0; i < meshes.length; i++) {
      const state: BlockState = allocation.blocks[i] ?? 0;
      const mesh = meshes[i];
      const mat = mesh.material as THREE.MeshStandardMaterial;
      const hex = oom && state !== 0 ? 0xf43f5e : STATE_COLOR[state];
      mat.color.setHex(hex);
      mat.emissive.setHex(state === 0 ? 0x000000 : hex);
      mat.emissiveIntensity = state === 1 ? 0.52 : state === 2 ? 0.32 : state === 3 ? 0.45 : 0.05;

      const scaleY = state === 1 ? 2.15 : state === 2 ? 1.45 : state === 3 ? 0.72 : 0.22;
      mesh.scale.y = scaleY;
      mesh.position.y = scaleY * 0.5;
    }
  }, [allocation, oom]);

  if (webglFailed) {
    return (
      <div
        className="canvas-frame"
        style={{ padding: 14, display: "grid", gridTemplateColumns: "repeat(16, 1fr)", gap: 4 }}
      >
        {allocation.blocks.slice(0, 128).map((b, idx) => (
          <div
            key={idx}
            style={{
              background:
                b === 1 ? "#00d8ff" : b === 2 ? "#10b981" : b === 3 ? "#f43f5e" : "#161d2b",
              minHeight: 16,
            }}
          />
        ))}
      </div>
    );
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      <div className="canvas-frame">
        <div ref={containerRef} style={{ width: "100%", height: "100%" }} />
        <div
          style={{
            position: "absolute",
            top: 10,
            left: 10,
            display: "flex",
            flexWrap: "wrap",
            gap: 6,
            alignItems: "center",
            maxWidth: "calc(100% - 140px)",
          }}
        >
          <span className={`pill ${pagedAttention ? "accent-cyan" : "accent-crimson"}`}>
            {pagedAttention ? t.canvasPagedTag : t.canvasContigTag}
          </span>
          {oom && <span className="pill accent-crimson">{t.canvasOomTag}</span>}
        </div>
        <div
          style={{
            position: "absolute",
            top: 10,
            right: 10,
            display: "flex",
            flexWrap: "wrap",
            gap: 6,
            alignItems: "center",
            justifyContent: "flex-end",
          }}
        >
          <button
            type="button"
            className="preset-chip"
            onClick={() =>
              setOrbitMode((m) => (m === "isometric" ? "top" : m === "top" ? "edge" : "isometric"))
            }
          >
            {orbitMode === "isometric"
              ? t.canvasCamIso
              : orbitMode === "top"
                ? t.canvasCamTop
                : t.canvasCamEdge}
          </button>
          <button
            type="button"
            onClick={onTogglePause}
            data-testid="fps-telemetry-pill"
            title="Toggle 3D Stage (Space)"
            className={`pill ${paused ? "accent-copper" : "accent-emerald"}`}
            style={{ cursor: "pointer", padding: "5px 8px", backdropFilter: "blur(6px)" }}
          >
            <span
              style={{
                width: 6,
                height: 6,
                borderRadius: "50%",
                background: paused ? "#ff8547" : "#34d399",
                display: "inline-block",
              }}
            />
            <span ref={fpsTextRef}>{paused ? "PAUSED | 0.0 ms" : "60 FPS | 16.7 ms"}</span>
          </button>
        </div>
        <div
          style={{
            position: "absolute",
            bottom: 10,
            left: 10,
            right: 10,
            display: "flex",
            flexWrap: "wrap",
            gap: 8,
            justifyContent: "space-between",
            fontFamily: "var(--font-mono)",
            fontSize: 11,
            color: "#cbd5e1",
            background: "rgba(6, 7, 10, 0.82)",
            border: "1px solid rgba(148, 163, 184, 0.2)",
            padding: "6px 10px",
          }}
        >
          <span>
            {t.canvasSeqsPlaced}: {allocation.placedSequences}/{allocation.requestedSequences}
          </span>
          <span>
            {t.canvasUtilization}: {allocation.utilizationPct}%
          </span>
          <span style={{ color: allocation.fragmentationPct > 10 ? "#fb7185" : "#34d399" }}>
            {t.canvasFragWaste}: {allocation.fragmentationPct}%
          </span>
        </div>
      </div>

      <div className="legend-row">
        <span className="legend-item">
          <span className="swatch" style={{ background: "#00d8ff" }} />
          {t.legendSharedCow} ({allocation.sharedBlocks})
        </span>
        <span className="legend-item">
          <span className="swatch" style={{ background: "#10b981" }} />
          {t.legendActiveKv} ({allocation.activeBlocks - allocation.sharedBlocks})
        </span>
        <span className="legend-item">
          <span className="swatch" style={{ background: "#f43f5e" }} />
          {t.legendWastedFrag} ({allocation.wastedBlocks})
        </span>
        <span className="legend-item">
          <span className="swatch" style={{ background: "#1e293b", border: "1px solid #475569" }} />
          {t.legendFreePages} ({allocation.freeBlocks})
        </span>
      </div>
    </div>
  );
};

export default HbmBlockMatrix3D;
