import * as THREE from 'three';
import type { RenderTier } from './studioStageRuntime';

const SOFTWARE_OR_INTEGRATED_GPU_RE =
  /swiftshader|llvmpipe|softpipe|mesa\s+offscreen|microsoft\s+basic\s+render|virtualbox|vmware|swrast|intel|uhd|iris|radeon(?:\(tm\))?\s+(?:graphics|vega)|vega\s+\d|mali|adreno|powervr/i;

export function isIntegratedOrSoftwareGpu(rendererString: string): boolean {
  return SOFTWARE_OR_INTEGRATED_GPU_RE.test(rendererString || '');
}

/**
 * Discrete high-GPU bloom eligibility gate:
 * Cleanly bypasses postprocessing on SwiftShader/software rasterizers and integrated GPUs
 * so the three-postprocessing chunk is never downloaded or allocated on constrained hardware.
 */
export function shouldEnableLazyBloom(
  tier: RenderTier,
  rendererString: string,
): boolean {
  if (tier !== 'high-gpu') return false;
  if (!rendererString || rendererString === 'unknown') return false;
  return !isIntegratedOrSoftwareGpu(rendererString);
}

export interface LazyBloomComposerHandle {
  render(): void;
  resize(width: number, height: number, dpr: number): void;
  setScene(scene: THREE.Scene): void;
  dispose(): void;
}

export interface LazyBloomComposerOptions {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene: THREE.Scene;
  readonly camera: THREE.PerspectiveCamera;
  readonly width: number;
  readonly height: number;
  readonly dpr: number;
  readonly isCancelled: () => boolean;
}

/**
 * Lazily loads Three.js EffectComposer + RenderPass + UnrealBloomPass + OutputPass
 * via dynamic import() ONLY for eligible discrete GPUs.
 */
export async function createLazyBloomComposer(
  options: LazyBloomComposerOptions,
): Promise<LazyBloomComposerHandle | null> {
  if (options.isCancelled()) return null;

  try {
    const [
      { EffectComposer },
      { RenderPass },
      { UnrealBloomPass },
      { OutputPass },
    ] = await Promise.all([
      import('three/examples/jsm/postprocessing/EffectComposer.js'),
      import('three/examples/jsm/postprocessing/RenderPass.js'),
      import('three/examples/jsm/postprocessing/UnrealBloomPass.js'),
      import('three/examples/jsm/postprocessing/OutputPass.js'),
    ]);

    if (options.isCancelled()) return null;

    const composer = new EffectComposer(options.renderer);
    composer.setPixelRatio(options.dpr);
    composer.setSize(options.width, options.height);

    const renderPass = new RenderPass(options.scene, options.camera);
    const bloomPass = new UnrealBloomPass(
      new THREE.Vector2(options.width, options.height),
      0.22,
      0.34,
      0.92,
    );
    const outputPass = new OutputPass();

    composer.addPass(renderPass);
    composer.addPass(bloomPass);
    composer.addPass(outputPass);

    let disposed = false;

    return {
      render(): void {
        if (disposed) return;
        composer.render();
      },
      resize(width: number, height: number, dpr: number): void {
        if (disposed) return;
        composer.setPixelRatio(dpr);
        composer.setSize(width, height);
        bloomPass.resolution.set(width, height);
      },
      setScene(scene: THREE.Scene): void {
        if (disposed) return;
        renderPass.scene = scene;
      },
      dispose(): void {
        if (disposed) return;
        disposed = true;
        bloomPass.dispose();
        outputPass.dispose();
        composer.dispose();
      },
    };
  } catch {
    return null;
  }
}
