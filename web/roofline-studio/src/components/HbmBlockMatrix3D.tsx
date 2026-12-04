import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import type { BlockState, PagedBlockAllocation } from "../engines/rooflineEngine";
import { TRANSLATIONS, type StudioTranslations } from "../i18n/translations";

interface HbmBlockMatrix3DProps {
  allocation: PagedBlockAllocation;
  pagedAttention: boolean;
  oom: boolean;
  t?: StudioTranslations;
}

const STATE_COLOR: Record<BlockState, number> = {
  0: 0x161d2b, // FREE HBM slot
  1: 0x00d8ff, // SHARED PREFIX CoW (Cyan)
  2: 0x10b981, // ACTIVE KV BLOCK (Emerald)
  3: 0xf43f5e, // WASTED FRAGMENTATION (Crimson)
};

export const HbmBlockMatrix3D: React.FC<HbmBlockMatrix3DProps> = ({
  allocation,
  pagedAttention,
  oom,
  t = TRANSLATIONS.en,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const meshesRef = useRef<THREE.Mesh[]>([]);
  const [orbitMode, setOrbitMode] = useState<"isometric" | "top">("isometric");
  const orbitModeRef = useRef<"isometric" | "top">("isometric");
  const [webglFailed, setWebglFailed] = useState(false);

  useEffect(() => {
    orbitModeRef.current = orbitMode;
  }, [orbitMode]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    let renderer: THREE.WebGLRenderer | null = null;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch {
      setWebglFailed(true);
      return;
    }

    const width = Math.max(300, container.clientWidth);
    const height = Math.max(280, container.clientHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    container.replaceChildren();
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(40, width / height, 0.1, 100);
    camera.position.set(11.5, 10.5, 13.5);
    camera.lookAt(0, 0, 0);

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
    let tStep = 0;
    const animate = () => {
      animId = requestAnimationFrame(animate);
      tStep += 0.008;

      const targetRadius = orbitModeRef.current === "top" ? 2.8 : 15.8;
      const targetY = orbitModeRef.current === "top" ? 17.5 : 10.2;
      const desiredX = Math.cos(tStep * 0.55) * targetRadius;
      const desiredZ = Math.sin(tStep * 0.55) * targetRadius;
      camera.position.x += (desiredX - camera.position.x) * 0.05;
      camera.position.y += (targetY - camera.position.y) * 0.05;
      camera.position.z += (desiredZ - camera.position.z) * 0.05;
      camera.lookAt(0, 0.35, 0);

      renderer?.render(scene, camera);
    };
    animate();

    const onResize = () => {
      if (!container || !renderer) return;
      const w = Math.max(300, container.clientWidth);
      const h = Math.max(280, container.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener("resize", onResize);

    return () => {
      cancelAnimationFrame(animId);
      window.removeEventListener("resize", onResize);
      blockGeo.dispose();
      baseGeo.dispose();
      baseMat.dispose();
      meshes.forEach((m) => (m.material as THREE.Material).dispose());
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
        <button
          type="button"
          className="preset-chip"
          onClick={() => setOrbitMode((m) => (m === "isometric" ? "top" : "isometric"))}
          style={{ position: "absolute", top: 10, right: 10 }}
        >
          {orbitMode === "isometric" ? t.canvasCamIso : t.canvasCamTop}
        </button>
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
