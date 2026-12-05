import * as THREE from 'three';

export interface StudioPmremRig {
  readonly texture: THREE.Texture;
  applyToScene(scene: THREE.Scene, intensity?: number): void;
  dispose(): void;
}

interface EnvPanelSpec {
  readonly position: readonly [number, number, number];
  readonly lookAt: readonly [number, number, number];
  readonly size: readonly [number, number];
  readonly colorHex: string;
  readonly intensity: number;
}

function buildPmremFromStudioScene(
  pmrem: THREE.PMREMGenerator,
  zenithHex: string,
  horizonHex: string,
  groundHex: string,
  panels: readonly EnvPanelSpec[],
  sigma = 0.032,
): THREE.WebGLRenderTarget {
  const envScene = new THREE.Scene();
  const disposables: Array<{ dispose(): void }> = [];

  const domeGeo = new THREE.SphereGeometry(48, 28, 18);
  const domeMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: {
      uZenith: { value: new THREE.Color(zenithHex) },
      uHorizon: { value: new THREE.Color(horizonHex) },
      uGround: { value: new THREE.Color(groundHex) },
    },
    vertexShader: /* glsl */ `
      varying vec3 vWorldDir;
      void main() {
        vWorldDir = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uZenith;
      uniform vec3 uHorizon;
      uniform vec3 uGround;
      varying vec3 vWorldDir;
      void main() {
        float h = vWorldDir.y;
        vec3 col = h >= 0.0
          ? mix(uHorizon, uZenith, pow(clamp(h, 0.0, 1.0), 0.55))
          : mix(uHorizon * 0.78, uGround, pow(clamp(-h, 0.0, 1.0), 0.45));
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
  envScene.add(new THREE.Mesh(domeGeo, domeMat));
  disposables.push(domeGeo, domeMat);

  const planeGeo = new THREE.PlaneGeometry(1, 1);
  disposables.push(planeGeo);

  for (const spec of panels) {
    const col = new THREE.Color(spec.colorHex).multiplyScalar(spec.intensity);
    const panelMat = new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide, toneMapped: false });
    const mesh = new THREE.Mesh(planeGeo, panelMat);
    mesh.position.set(spec.position[0], spec.position[1], spec.position[2]);
    mesh.scale.set(spec.size[0], spec.size[1], 1);
    mesh.lookAt(spec.lookAt[0], spec.lookAt[1], spec.lookAt[2]);
    envScene.add(mesh);
    disposables.push(panelMat);
  }

  const target = pmrem.fromScene(envScene, sigma);
  for (const item of disposables) item.dispose();
  return target;
}

class SinglePresetPMREM implements StudioPmremRig {
  private readonly target: THREE.WebGLRenderTarget;
  private readonly defaultIntensity: number;
  private isDisposed = false;

  public constructor(target: THREE.WebGLRenderTarget, defaultIntensity: number) {
    this.target = target;
    this.defaultIntensity = defaultIntensity;
  }

  public get texture(): THREE.Texture {
    return this.target.texture;
  }

  /** Rule 10: dirty-check scene.environment so materials are never invalidated redundantly. */
  public applyToScene(scene: THREE.Scene, intensity = this.defaultIntensity): void {
    if (this.isDisposed) return;
    if (scene.environment !== this.target.texture) {
      scene.environment = this.target.texture;
    }
    if (scene.environmentIntensity !== intensity) {
      scene.environmentIntensity = intensity;
    }
  }

  public dispose(): void {
    if (this.isDisposed) return;
    this.isDisposed = true;
    this.target.dispose();
  }
}

/**
 * Blackwell Deep-Graphite Obsidian Lab IBL: graphite void with NVFP4 copper-gold key
 * softbox, HBM3e emerald rim strip and cool steel top coffer for crisp metal speculars.
 */
export class ObsidianLabPMREM extends SinglePresetPMREM {
  public constructor(renderer: THREE.WebGLRenderer) {
    const pmrem = new THREE.PMREMGenerator(renderer);
    const target = buildPmremFromStudioScene(
      pmrem,
      '#11151b',
      '#1a1f27',
      '#07080a',
      [
        { position: [0, 22, 4], lookAt: [0, 0, 0], size: [20, 12], colorHex: '#d9e2ef', intensity: 1.55 },
        { position: [18, 9, 12], lookAt: [0, 2, 0], size: [12, 9], colorHex: '#ffb46b', intensity: 2.6 },
        { position: [-20, 6, -6], lookAt: [0, 2, 0], size: [5, 16], colorHex: '#3cf0b0', intensity: 1.75 },
        { position: [-8, 5, 20], lookAt: [0, 2, 0], size: [14, 5], colorHex: '#8fa3bf', intensity: 0.9 },
        { position: [0, -12, 0], lookAt: [0, 0, 0], size: [18, 18], colorHex: '#1c2129', intensity: 0.6 },
      ],
      0.04,
    );
    pmrem.dispose();
    super(target, 0.92);
  }
}

/**
 * Cleanroom Diagnostic Flood IBL: bright photolithography fab bay with amber-filtered
 * lithography strip, high-key white ceiling coffers and pale steel floor bounce.
 */
export class CleanroomFloodPMREM extends SinglePresetPMREM {
  public constructor(renderer: THREE.WebGLRenderer) {
    const pmrem = new THREE.PMREMGenerator(renderer);
    const target = buildPmremFromStudioScene(
      pmrem,
      '#dfe6ee',
      '#f3f5f7',
      '#c9ced5',
      [
        { position: [0, 24, 0], lookAt: [0, 0, 0], size: [30, 24], colorHex: '#ffffff', intensity: 3.1 },
        { position: [22, 12, 10], lookAt: [0, 1, 0], size: [16, 10], colorHex: '#fff3df', intensity: 2.4 },
        { position: [-22, 10, -6], lookAt: [0, 1, 0], size: [16, 10], colorHex: '#e8f4ff', intensity: 2.2 },
        { position: [0, 6, -22], lookAt: [0, 2, 0], size: [24, 3], colorHex: '#ffc46b', intensity: 1.6 },
        { position: [0, -14, 6], lookAt: [0, 0, 0], size: [24, 18], colorHex: '#e3e6ea', intensity: 1.1 },
      ],
      0.036,
    );
    pmrem.dispose();
    super(target, 1.0);
  }
}
