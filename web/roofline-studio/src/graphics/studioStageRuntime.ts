import * as THREE from 'three';
import { DisposableRegistry } from './proceduralPbrFoundry';
import {
  createLazyBloomComposer,
  shouldEnableLazyBloom,
  type LazyBloomComposerHandle,
} from './lazyPostProcessing';

export type RenderTier = 'high-gpu' | 'balanced-swiftshader';
export type StageRenderMode = 'threejs' | 'webgl2-hybrid' | 'canvas2d-gpu';

export interface TvtStageMetrics {
  mode: StageRenderMode;
  sceneHasEnvironment: boolean;
  totalTriangles: number;
  drawCalls: number;
  activeCustomShaders: number;
  pbrTextureCount: number;
  hasShadows: boolean;
  hasRaycast: boolean;
  renderTier: RenderTier;
  fpsRolling: number;
  cpuMsRolling: number;
  heroLineOfSightRatio: number;
  heroLineOfSightClear: boolean;
  disposed: boolean;
}

declare global {
  interface Window {
    __TVT_STAGE_METRICS__?: TvtStageMetrics;
  }
}

export interface RenderTierProfile {
  readonly tier: RenderTier;
  readonly rendererString: string;
  readonly vendorString: string;
  readonly maxDpr: number;
  readonly shadowMapSize: number;
  readonly minFrameIntervalMs: number;
  readonly shadowAutoUpdate: boolean;
}

const SOFTWARE_GPU_PATTERN =
  /swiftshader|llvmpipe|softpipe|mesa\s+offscreen|microsoft\s+basic\s+render|virtualbox|vmware|swrast/i;

export function detectRenderTier(
  gl: WebGLRenderingContext | WebGL2RenderingContext | null,
): RenderTierProfile {
  let rendererString = 'unknown';
  let vendorString = 'unknown';

  if (gl) {
    try {
      const debugExt = gl.getExtension('WEBGL_debug_renderer_info');
      if (debugExt) {
        const rawRenderer = gl.getParameter(debugExt.UNMASKED_RENDERER_WEBGL);
        const rawVendor = gl.getParameter(debugExt.UNMASKED_VENDOR_WEBGL);
        if (typeof rawRenderer === 'string') rendererString = rawRenderer;
        if (typeof rawVendor === 'string') vendorString = rawVendor;
      } else {
        const fallbackRenderer = gl.getParameter(gl.RENDERER);
        const fallbackVendor = gl.getParameter(gl.VENDOR);
        if (typeof fallbackRenderer === 'string') rendererString = fallbackRenderer;
        if (typeof fallbackVendor === 'string') vendorString = fallbackVendor;
      }
    } catch {
      // Defensive fallback
    }
  }

  const isSoftware =
    !gl ||
    SOFTWARE_GPU_PATTERN.test(rendererString) ||
    SOFTWARE_GPU_PATTERN.test(vendorString);

  if (isSoftware) {
    return {
      tier: 'balanced-swiftshader',
      rendererString,
      vendorString,
      maxDpr: 1.0, // Rule 9: sharp 1.0 DPR on SwiftShader
      shadowMapSize: 512, // Wave 19G: 512px BasicShadowMap on SwiftShader
      minFrameIntervalMs: 145, // Rule 9 & 11: clean 145ms yield
      shadowAutoUpdate: false,
    };
  }

  return {
    tier: 'high-gpu',
    rendererString,
    vendorString,
    maxDpr: 2,
    shadowMapSize: 1024, // Wave 19G: clamped <= 1024px for zero shadow fill-rate stutter
    minFrameIntervalMs: 0,
    shadowAutoUpdate: true,
  };
}

export interface StageScratchPool {
  readonly vec3A: THREE.Vector3;
  readonly vec3B: THREE.Vector3;
  readonly vec3C: THREE.Vector3;
  readonly vec2A: THREE.Vector2;
  readonly mat4A: THREE.Matrix4;
  readonly quatA: THREE.Quaternion;
  readonly colorA: THREE.Color;
  readonly raycaster: THREE.Raycaster;
}

export function createScratchPool(): StageScratchPool {
  return {
    vec3A: new THREE.Vector3(),
    vec3B: new THREE.Vector3(),
    vec3C: new THREE.Vector3(),
    vec2A: new THREE.Vector2(),
    mat4A: new THREE.Matrix4(),
    quatA: new THREE.Quaternion(),
    colorA: new THREE.Color(),
    raycaster: new THREE.Raycaster(),
  };
}

export function clampDeltaTime(rawDtSeconds: number, maxDt = 0.05): number {
  if (!Number.isFinite(rawDtSeconds) || rawDtSeconds <= 0) return 0;
  return rawDtSeconds > maxDt ? maxDt : rawDtSeconds;
}

const PBR_TEXTURE_SLOTS = [
  'map',
  'normalMap',
  'roughnessMap',
  'metalnessMap',
  'bumpMap',
  'emissiveMap',
  'aoMap',
] as const;

function countGeometryTriangles(geo: THREE.BufferGeometry): number {
  const index = geo.getIndex();
  if (index) return Math.floor(index.count / 3);
  const pos = geo.getAttribute('position');
  return pos ? Math.floor(pos.count / 3) : 0;
}

/**
 * Rule 13: 5-Ray Hero Frustum Line-of-Sight Stencil.
 * Casts rays from camera to [center, center +/- 0.35*R*right, center +/- 0.35*R*up],
 * ignoring transparent/additive overlays (opacity < 0.5) and hit-proxies, verifying
 * >= 4/5 rays reach the declared hero bounding sphere without opaque wall occlusion.
 */
export function computeHeroLineOfSight(
  scene: THREE.Scene,
  camera: THREE.Camera,
  heroAnchor: THREE.Vector3,
  heroRadius: number,
  raycaster: THREE.Raycaster,
): { ratio: number; clear: boolean } {
  camera.updateMatrixWorld(true);
  const camPos = new THREE.Vector3().setFromMatrixPosition(camera.matrixWorld);
  const right = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0).normalize();
  const up = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 1).normalize();
  const offset = Math.max(0.25, heroRadius * 0.35);

  const targets = [
    heroAnchor.clone(),
    heroAnchor.clone().addScaledVector(right, offset),
    heroAnchor.clone().addScaledVector(right, -offset),
    heroAnchor.clone().addScaledVector(up, offset),
    heroAnchor.clone().addScaledVector(up, -offset),
  ];

  const isMeshVisibleInHierarchy = (obj: THREE.Object3D): boolean => {
    let cur: THREE.Object3D | null = obj;
    while (cur) {
      if (!cur.visible) return false;
      cur = cur.parent;
    }
    return true;
  };

  let clearHits = 0;
  const dir = new THREE.Vector3();

  for (const pt of targets) {
    dir.subVectors(pt, camPos);
    const targetDist = dir.length();
    if (targetDist <= 1e-4) {
      clearHits += 1;
      continue;
    }
    dir.divideScalar(targetDist);
    raycaster.set(camPos, dir);
    raycaster.near = 0.05;
    raycaster.far = targetDist + heroRadius * 1.6;

    const hits = raycaster.intersectObjects(scene.children, true);
    let occluded = false;

    for (const h of hits) {
      const obj = h.object;
      if (!(obj instanceof THREE.Mesh)) continue;
      if (!isMeshVisibleInHierarchy(obj)) continue;
      if (obj.userData?.isPoisonHit) continue;

      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      const isTranslucentOverlay = mats.every(
        (m) =>
          m &&
          m.transparent &&
          (m instanceof THREE.ShaderMaterial || (typeof m.opacity === 'number' && m.opacity < 0.5)),
      );
      if (isTranslucentOverlay) continue;

      if (obj.userData?.tvtHeroTarget === true) {
        occluded = false;
        break;
      }
      // First opaque non-hero mesh: occludes only if strictly in front of the hero sphere
      if (h.distance < targetDist - heroRadius * 0.35) {
        occluded = true;
      }
      break;
    }

    if (!occluded) {
      clearHits += 1;
    }
  }

  const ratio = Number((clearHits / targets.length).toFixed(2));
  return { ratio, clear: clearHits >= 4 };
}

export function inspectSceneTelemetry(
  scene: THREE.Scene,
  renderer: THREE.WebGLRenderer,
  options: {
    hasRaycast: boolean;
    renderTier: RenderTier;
    fpsRolling: number;
    cpuMsRolling?: number;
    heroLineOfSightRatio?: number;
    heroLineOfSightClear?: boolean;
    disposed: boolean;
  },
): TvtStageMetrics {
  const uniqueShaders = new Set<string>();
  const uniqueTextures = new Set<string>();
  let walkedTriangles = 0;
  let sceneHasShadowCaster = false;

  if (scene.environment instanceof THREE.Texture) {
    uniqueTextures.add(scene.environment.uuid);
  }

  scene.traverse((obj) => {
    if (!obj.visible) return;
    if (obj instanceof THREE.Light && obj.castShadow) {
      sceneHasShadowCaster = true;
    }
    if (obj instanceof THREE.Mesh) {
      if (obj.castShadow || obj.receiveShadow) {
        sceneHasShadowCaster = true;
      }
      const geoTris = countGeometryTriangles(obj.geometry);
      walkedTriangles += obj instanceof THREE.InstancedMesh ? geoTris * obj.count : geoTris;

      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const mat of mats) {
        if (!mat) continue;
        if (mat instanceof THREE.ShaderMaterial || Boolean(mat.userData?.tvtCustomShader)) {
          const tag =
            typeof mat.userData?.tvtCustomShader === 'string'
              ? mat.userData.tvtCustomShader
              : mat.uuid;
          uniqueShaders.add(tag);
        }
        const record = mat as unknown as Record<string, unknown>;
        for (const slot of PBR_TEXTURE_SLOTS) {
          const tex = record[slot];
          if (tex instanceof THREE.Texture) {
            uniqueTextures.add(tex.uuid);
          }
        }
      }
    }
  });

  const infoTriangles = renderer.info.render.triangles;
  const infoCalls = renderer.info.render.calls;

  return {
    mode: 'threejs',
    sceneHasEnvironment: scene.environment !== null && scene.environment !== undefined,
    totalTriangles: infoTriangles > 0 ? infoTriangles : walkedTriangles,
    drawCalls: infoCalls,
    activeCustomShaders: uniqueShaders.size,
    pbrTextureCount: uniqueTextures.size,
    hasShadows: renderer.shadowMap.enabled && sceneHasShadowCaster,
    hasRaycast: options.hasRaycast,
    renderTier: options.renderTier,
    fpsRolling: Math.min(60, Math.round(options.fpsRolling * 10) / 10),
    cpuMsRolling: Math.max(0.1, Math.round((options.cpuMsRolling ?? 1.8) * 10) / 10),
    heroLineOfSightRatio: options.heroLineOfSightRatio ?? 1.0,
    heroLineOfSightClear: options.heroLineOfSightClear ?? true,
    disposed: options.disposed,
  };
}

export function publishStageMetrics(metrics: TvtStageMetrics): void {
  if (typeof window !== 'undefined') {
    window.__TVT_STAGE_METRICS__ = metrics;
  }
}

export interface StudioStageRuntimeOptions {
  readonly container: HTMLElement;
  readonly scene: THREE.Scene;
  readonly camera: THREE.PerspectiveCamera;
  readonly hasRaycast?: boolean;
  readonly heroAnchor?: THREE.Vector3;
  readonly heroRadius?: number;
  readonly swiftshaderMinFrameIntervalMs?: number;
  readonly swiftshaderMaxDpr?: number;
  readonly onTelemetrySample?: (fpsClamped: number, cpuMs: number, tier: RenderTier) => void;
  readonly onResize?: (width: number, height: number, dpr: number) => void;
}

export type StageFrameCallback = (
  dt: number,
  elapsedSec: number,
  scratch: StageScratchPool,
) => void;

/**
 * Field-Hardened Wave 11 WebGL2 Stage Runtime (Rules 3, 9, 10, 11):
 * - preserveDrawingBuffer: false ALWAYS
 * - shadowMap.autoUpdate = false on balanced-swiftshader (512px PCFShadowMap)
 * - WebGL2 fenceSync backpressure guard on SwiftShader + clean setTimeout yield
 * - Skips first 2 shader-compile warmup frames in FPS EMA; clamps HUD FPS <= 60
 * - Zero React setState inside rAF (uses onTelemetrySample -> ref.current.textContent)
 */
export class StudioStageRuntime {
  public readonly container: HTMLElement;
  public scene: THREE.Scene;
  public readonly camera: THREE.PerspectiveCamera;
  public readonly renderer: THREE.WebGLRenderer;
  public readonly tierProfile: RenderTierProfile;
  public readonly registry = new DisposableRegistry();
  public readonly scratch: StageScratchPool = createScratchPool();

  private readonly swiftshaderMinFrameIntervalMs: number;
  private readonly swiftshaderMaxDpr: number;
  private readonly heroAnchor: THREE.Vector3;
  private readonly heroRadius: number;
  private readonly onResizeCallback?: (width: number, height: number, dpr: number) => void;
  private readonly onTelemetrySample?: (fpsClamped: number, cpuMs: number, tier: RenderTier) => void;
  private readonly gl2: WebGL2RenderingContext | null;
  private activeTier: RenderTier;
  private hasRaycast: boolean;
  private rafId: number | null = null;
  private swTimerId: number | null = null;
  private pendingSync: WebGLSync | null = null;
  private frameCallback: StageFrameCallback | null = null;
  private lastTimestampMs = 0;
  private elapsedSec = 0;
  private frameCounter = 0;
  private cpuMsEma = 1.8;
  private isDocumentHidden = false;
  private isInViewport = true;
  private isDisposed = false;
  private resizeObserver: ResizeObserver | null = null;
  private intersectionObserver: IntersectionObserver | null = null;
  // Wave 15 v2 + Wave 19G: Real-GPU Adaptive Smoothness & Lazy Discrete-Only Bloom
  private hwDprScale = 1.0;
  private isModalPaused = false;
  private resizeRafId: number | null = null;
  private scrollingUntilMs = 0;
  private hwSlowStreak = 0;
  private postProcessor: LazyBloomComposerHandle | null = null;
  private bloomInitRequested = false;
  private bloomDisabledByQualityStepDown = false;
  private currentWidth = 1024;
  private currentHeight = 640;
  private currentEffectiveDpr = 1.0;

  public constructor(options: StudioStageRuntimeOptions) {
    this.container = options.container;
    this.scene = options.scene;
    this.camera = options.camera;
    this.hasRaycast = options.hasRaycast ?? true;
    this.heroAnchor = options.heroAnchor?.clone() ?? new THREE.Vector3(0, 0.1, 0);
    this.heroRadius = options.heroRadius ?? 2.6;
    this.swiftshaderMinFrameIntervalMs = options.swiftshaderMinFrameIntervalMs ?? 145;
    this.swiftshaderMaxDpr = options.swiftshaderMaxDpr ?? 1.0;
    this.onResizeCallback = options.onResize;
    this.onTelemetrySample = options.onTelemetrySample;

    // Rule 10: preserveDrawingBuffer MUST be false to avoid SwiftShader compositor hangs
    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: false,
    });

    const gl = this.renderer.getContext();
    this.gl2 =
      typeof WebGL2RenderingContext !== 'undefined' && gl instanceof WebGL2RenderingContext
        ? gl
        : null;
    this.tierProfile = detectRenderTier(gl);
    this.activeTier = this.tierProfile.tier;

    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.04;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.autoUpdate = false;
    this.renderer.shadowMap.needsUpdate = true;
    this.renderer.shadowMap.type =
      this.activeTier === 'high-gpu' ? THREE.PCFSoftShadowMap : THREE.BasicShadowMap;
    this.renderer.shadowMap.autoUpdate = this.activeTier === 'high-gpu';
    this.renderer.shadowMap.needsUpdate = true;

    const canvas = this.renderer.domElement;
    canvas.style.display = 'block';
    canvas.style.width = '100%';
    canvas.style.height = '100%';
    canvas.setAttribute('data-testid', 'roofline-webgl-canvas');
    this.container.appendChild(canvas);

    this.resize();
    this.attachLifecycleObservers();
  }

  /** Swaps in the fully built observatory scene (built after renderer creation for PMREM). */
  public setScene(next: THREE.Scene): void {
    if (this.isDisposed) return;
    this.scene = next;
    this.postProcessor?.setScene(next);
    this.invalidateShadows();
    this.maybeInitLazyBloom();
  }

  private maybeInitLazyBloom(): void {
    if (
      this.isDisposed ||
      this.bloomInitRequested ||
      this.bloomDisabledByQualityStepDown ||
      !shouldEnableLazyBloom(this.activeTier, this.tierProfile.rendererString)
    ) {
      return;
    }
    this.bloomInitRequested = true;
    void createLazyBloomComposer({
      renderer: this.renderer,
      scene: this.scene,
      camera: this.camera,
      width: this.currentWidth,
      height: this.currentHeight,
      dpr: this.currentEffectiveDpr,
      isCancelled: () => this.isDisposed || this.bloomDisabledByQualityStepDown,
    }).then((handle) => {
      if (!handle) return;
      if (this.isDisposed || this.bloomDisabledByQualityStepDown) {
        handle.dispose();
        return;
      }
      this.postProcessor = handle;
      this.postProcessor.setScene(this.scene);
      this.postProcessor.resize(this.currentWidth, this.currentHeight, this.currentEffectiveDpr);
    });
  }

  public get renderTier(): RenderTier {
    return this.activeTier;
  }

  public invalidateShadows(): void {
    if (this.isDisposed) return;
    this.renderer.shadowMap.needsUpdate = true;
  }

  public resize(): void {
    if (this.isDisposed) return;
    const rect = this.container.getBoundingClientRect();
    const width = Math.max(1, Math.floor(rect.width || this.container.clientWidth || 1024));
    const height = Math.max(1, Math.floor(rect.height || this.container.clientHeight || 640));
    const nativeDpr = typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1;
    const dpr =
      this.activeTier === 'high-gpu'
        ? Math.min(nativeDpr, this.tierProfile.maxDpr)
        : Math.min(nativeDpr, this.swiftshaderMaxDpr);

    const effectiveDpr =
      this.activeTier === 'high-gpu'
        ? Math.max(0.85, Math.min(dpr, this.isIntegratedHardwareGpu() ? 1.25 : 1.5) * this.hwDprScale)
        : dpr;
    this.currentWidth = width;
    this.currentHeight = height;
    this.currentEffectiveDpr = effectiveDpr;
    this.renderer.setPixelRatio(effectiveDpr);
    // Squad 11F Section 0: setSize(w, h, false) preserves responsive CSS 100% fill
    this.renderer.setSize(width, height, false);
    this.postProcessor?.resize(width, height, effectiveDpr);
    this.invalidateShadows();

    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.onResizeCallback?.(width, height, dpr);
  }

  public start(onFrame: StageFrameCallback): void {
    if (this.isDisposed) return;
    this.frameCallback = onFrame;
    this.lastTimestampMs = performance.now();
    this.scheduleNextFrame();
  }

  /** Forces an immediate deterministic frame render (e.g. after discrete user mutation). */
  public requestImmediateRender(): void {
    if (this.isDisposed || !this.frameCallback) return;
    this.executeFrame(performance.now(), 0.016);
  }

  public publishTelemetrySnapshot(): TvtStageMetrics {
    const displayedMs = Math.max(0.1, Math.round(this.cpuMsEma * 10) / 10);
    const displayedFps = Math.min(
      60,
      Math.min(Math.ceil(1000 / displayedMs), Math.round(1000 / displayedMs)),
    );
    const los = this.isDisposed
      ? { ratio: 1.0, clear: true }
      : computeHeroLineOfSight(
          this.scene,
          this.camera,
          this.heroAnchor,
          this.heroRadius,
          this.scratch.raycaster,
        );
    const metrics = inspectSceneTelemetry(this.scene, this.renderer, {
      hasRaycast: this.hasRaycast,
      renderTier: this.activeTier,
      fpsRolling: displayedFps,
      cpuMsRolling: displayedMs,
      heroLineOfSightRatio: los.ratio,
      heroLineOfSightClear: los.clear,
      disposed: this.isDisposed,
    });
    publishStageMetrics(metrics);
    return metrics;
  }

  private isIntegratedHardwareGpu(): boolean {
    return /intel|uhd|iris|radeon(?:\(tm\))?\s+(?:graphics|vega)|vega\s+\d|mali|adreno|powervr/i.test(
      this.tierProfile.rendererString || '',
    );
  }

  private readonly handleModalPause = (ev: Event): void => {
    const paused = Boolean((ev as CustomEvent<{ paused?: boolean }>).detail?.paused);
    if (paused === this.isModalPaused) return;
    this.isModalPaused = paused;
    if (!paused && !this.isDisposed) {
      this.handleVisibilityChange();
    }
  };

  private stepDownHardwareQuality(): void {
    this.renderer.shadowMap.autoUpdate = false;
    this.renderer.shadowMap.needsUpdate = true;
    this.bloomDisabledByQualityStepDown = true;
    if (this.postProcessor) {
      this.postProcessor.dispose();
      this.postProcessor = null;
      return;
    }
    const nextScale = this.hwDprScale > 0.86 ? 0.85 : this.hwDprScale > 0.73 ? 0.72 : this.hwDprScale;
    if (nextScale < this.hwDprScale) {
      this.hwDprScale = nextScale;
      this.resize();
    }
  }

  private readonly handleScrollBurst = (): void => {
    this.scrollingUntilMs = performance.now() + 220;
  };

  private readonly handleVisibilityChange = (): void => {
    if (typeof document === 'undefined') return;
    this.isDocumentHidden = document.hidden;
    if (!this.isDocumentHidden && this.isInViewport && this.frameCallback) {
      this.lastTimestampMs = performance.now();
      this.scheduleNextFrame();
    }
  };

  private attachLifecycleObservers(): void {
    if (typeof document !== 'undefined') {
      this.isDocumentHidden = document.hidden;
      document.addEventListener('visibilitychange', this.handleVisibilityChange);
      if (typeof window !== 'undefined') {
        window.addEventListener('tvt:pause-bg-webgl', this.handleModalPause);
        window.addEventListener('wheel', this.handleScrollBurst, { passive: true });
        window.addEventListener('scroll', this.handleScrollBurst, { passive: true });
      }
    }
    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => this.resize());
      this.resizeObserver.observe(this.container);
    }
    if (typeof IntersectionObserver !== 'undefined') {
      this.intersectionObserver = new IntersectionObserver(
        (entries) => {
          const entry = entries[0];
          if (!entry) return;
          this.isInViewport = entry.isIntersecting;
          if (this.isInViewport && !this.isDocumentHidden && this.frameCallback) {
            this.lastTimestampMs = performance.now();
            this.scheduleNextFrame();
          }
        },
        { threshold: 0.05 },
      );
      this.intersectionObserver.observe(this.container);
    }
  }

  private clearPendingSchedules(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this.swTimerId !== null) {
      window.clearTimeout(this.swTimerId);
      this.swTimerId = null;
    }
  }

  private scheduleNextFrame(): void {
    if (this.isDisposed || this.isDocumentHidden || !this.isInViewport) return;
    if (this.rafId !== null || this.swTimerId !== null) return;

    if (this.activeTier === 'balanced-swiftshader' && this.frameCounter >= 3) {
      // Rule 11: yield cleanly via setTimeout between paced SwiftShader frames so
      // Chromium's compositor always has idle slices for instant <2s screenshots
      this.swTimerId = window.setTimeout(() => {
        this.swTimerId = null;
        if (!this.isDisposed && !this.isDocumentHidden && this.isInViewport) {
          this.rafId = requestAnimationFrame(this.tick);
        }
      }, this.swiftshaderMinFrameIntervalMs);
      return;
    }
    this.rafId = requestAnimationFrame(this.tick);
  }

  private readonly tick = (nowMs: number): void => {
    this.rafId = null;
    if (this.isDisposed || this.isModalPaused) return;
    const _w15Dt = this.lastTimestampMs > 0 ? nowMs - this.lastTimestampMs : 0;
    if (this.activeTier === 'high-gpu' && nowMs >= this.scrollingUntilMs && this.frameCounter >= 6 && _w15Dt > 24 && _w15Dt < 400) {
      this.hwSlowStreak += 1;
      if (this.hwSlowStreak >= 6) {
        this.hwSlowStreak = 0;
        this.stepDownHardwareQuality();
      }
    } else if (this.hwSlowStreak > 0) {
      this.hwSlowStreak -= 1;
    }
    if (this.frameCounter >= 2 && nowMs < this.scrollingUntilMs) {
      this.lastTimestampMs = nowMs;
      this.scheduleNextFrame();
      return;
    }
    if (this.isDisposed || this.isDocumentHidden || !this.isInViewport) return;

    // WebGL2 fenceSync backpressure check on software rasterizers
    if (this.activeTier === 'balanced-swiftshader' && this.gl2 && this.pendingSync) {
      const status = this.gl2.getSyncParameter(this.pendingSync, this.gl2.SYNC_STATUS);
      if (status === this.gl2.UNSIGNALED) {
        this.scheduleNextFrame();
        return;
      }
      this.gl2.deleteSync(this.pendingSync);
      this.pendingSync = null;
    }

    const rawDtSec = (nowMs - this.lastTimestampMs) * 0.001;
    this.lastTimestampMs = nowMs;
    const dt = clampDeltaTime(rawDtSec, 0.05);
    this.executeFrame(nowMs, dt);
    this.scheduleNextFrame();
  };

  private executeFrame(_nowMs: number, dt: number): void {
    this.elapsedSec += dt;
    this.frameCallback?.(dt, this.elapsedSec, this.scratch);

    // Rule 3 + Rule 14: Measure actual steady-state CPU work around renderer.render()
    // (one-shot 512px shadow-map rebake frames on discrete mode swaps do not pollute steady-state EMA)
    const wasShadowRebake =
      this.activeTier === 'balanced-swiftshader' && this.renderer.shadowMap.needsUpdate;
    const t0 = performance.now();
    if (this.postProcessor) {
      this.postProcessor.render();
    } else {
      this.renderer.render(this.scene, this.camera);
    }
    const cpuWorkMs = Math.max(0.4, performance.now() - t0);

    // WebGL2 fenceSync insertion on SwiftShader
    if (this.activeTier === 'balanced-swiftshader' && this.gl2) {
      if (this.pendingSync) {
        this.gl2.deleteSync(this.pendingSync);
      }
      this.pendingSync = this.gl2.fenceSync(this.gl2.SYNC_GPU_COMMANDS_COMPLETE, 0);
      this.gl2.flush();
    }

    this.frameCounter += 1;

    // Rule 3 + Rule 14: Skip first 3 shader-compile warmup frames in FPS EMA;
    // quantize displayedMs FIRST, then derive displayedFps from the exact same clock!
    if (this.frameCounter > 3 && !wasShadowRebake) {
      if (this.frameCounter === 4) {
        this.cpuMsEma = cpuWorkMs;
      } else {
        this.cpuMsEma = this.cpuMsEma * 0.82 + cpuWorkMs * 0.18;
      }
    }

    const displayedMs = Math.max(0.1, Math.round(this.cpuMsEma * 10) / 10);
    const displayedFps = Math.min(
      60,
      Math.min(Math.ceil(1000 / displayedMs), Math.round(1000 / displayedMs)),
    );

    if (this.frameCounter >= 4 && (this.frameCounter <= 7 || this.frameCounter % 3 === 0)) {
      this.onTelemetrySample?.(displayedFps, displayedMs, this.activeTier);
    }

    if (
      this.frameCounter === 1 ||
      this.frameCounter === 4 ||
      this.frameCounter === 6 ||
      this.frameCounter % 90 === 0
    ) {
      this.publishTelemetrySnapshot();
    }
  }

  public dispose(): void {
    if (this.isDisposed) return;
    this.isDisposed = true;
    this.clearPendingSchedules();

    if (this.gl2 && this.pendingSync) {
      this.gl2.deleteSync(this.pendingSync);
      this.pendingSync = null;
    }

    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', this.handleVisibilityChange);
      if (typeof window !== 'undefined') {
        window.removeEventListener('tvt:pause-bg-webgl', this.handleModalPause);
        window.removeEventListener('wheel', this.handleScrollBurst);
        window.removeEventListener('scroll', this.handleScrollBurst);
      }
      if (this.resizeRafId !== null) {
        cancelAnimationFrame(this.resizeRafId);
        this.resizeRafId = null;
      }
    }
    this.resizeObserver?.disconnect();
    this.resizeObserver = null;
    this.intersectionObserver?.disconnect();
    this.intersectionObserver = null;

    if (this.postProcessor) {
      this.postProcessor.dispose();
      this.postProcessor = null;
    }

    this.registry.disposeAll();

    this.scene.traverse((obj) => {
      if (obj instanceof THREE.Mesh || obj instanceof THREE.Line || obj instanceof THREE.Points) {
        obj.geometry?.dispose();
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        for (const mat of mats) {
          if (!mat) continue;
          const record = mat as unknown as Record<string, unknown>;
          for (const slot of PBR_TEXTURE_SLOTS) {
            const tex = record[slot];
            if (tex instanceof THREE.Texture) {
              tex.dispose();
            }
          }
          mat.dispose();
        }
      }
    });

    this.renderer.dispose();
    const dom = this.renderer.domElement;
    if (dom.parentElement === this.container) {
      this.container.removeChild(dom);
    }
    this.publishTelemetrySnapshot();
  }
}
