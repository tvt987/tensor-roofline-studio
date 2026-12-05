import * as THREE from 'three';

export interface DisposableResource {
  dispose(): void;
}

export class DisposableRegistry {
  private readonly resources = new Set<DisposableResource>();
  private trackedTextures = 0;

  public track<T extends DisposableResource>(resource: T): T {
    if (!this.resources.has(resource)) {
      this.resources.add(resource);
      if (resource instanceof THREE.Texture) {
        this.trackedTextures += 1;
      }
    }
    return resource;
  }

  public trackMany(items: readonly DisposableResource[]): void {
    for (const item of items) {
      this.track(item);
    }
  }

  public get count(): number {
    return this.resources.size;
  }

  public get textureCount(): number {
    return this.trackedTextures;
  }

  public disposeAll(): void {
    for (const res of this.resources) {
      res.dispose();
    }
    this.resources.clear();
    this.trackedTextures = 0;
  }
}

export interface PbrTextureStack {
  readonly id: string;
  readonly size: number;
  readonly map: THREE.DataTexture;
  readonly normalMap: THREE.DataTexture;
  readonly roughnessMap: THREE.DataTexture;
  readonly metalnessMap?: THREE.DataTexture;
  setRepeat(rx: number, ry: number): PbrTextureStack;
  dispose(): void;
}

export interface PbrGeneratorOptions {
  readonly size?: 256 | 512;
  readonly seed?: number;
  readonly repeatX?: number;
  readonly repeatY?: number;
  readonly normalStrength?: number;
  readonly registry?: DisposableRegistry;
}

export type BrushedMetalPreset =
  | 'fluted-bronze'
  | 'champagne-gold'
  | 'brushed-titanium'
  | 'anodized-obsidian'
  | 'nvfp4-copper'
  | 'blackwell-graphite';

export type ArchitecturalWoodPreset = 'smoked-oak' | 'hinoki-cypress' | 'walnut-slat';

function hash2DPeriodic(ix: number, iy: number, period: number, seed: number): number {
  const x = ((ix % period) + period) % period;
  const y = ((iy % period) + period) % period;
  let h = (x * 374761393 + y * 668265263 + seed * 1442695041) | 0;
  h = ((h ^ (h >>> 13)) * 1274126177) | 0;
  h = h ^ (h >>> 16);
  return (h >>> 0) / 4294967295;
}

function fade(t: number): number {
  return t * t * t * (t * (t * 6 - 15) + 10);
}

function valueNoisePeriodic(u: number, v: number, freq: number, seed: number): number {
  const period = Math.max(1, Math.round(freq));
  const fx = u * period;
  const fy = v * period;
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const tx = fade(fx - x0);
  const ty = fade(fy - y0);
  const v00 = hash2DPeriodic(x0, y0, period, seed);
  const v10 = hash2DPeriodic(x0 + 1, y0, period, seed);
  const v01 = hash2DPeriodic(x0, y0 + 1, period, seed);
  const v11 = hash2DPeriodic(x0 + 1, y0 + 1, period, seed);
  const nx0 = v00 + (v10 - v00) * tx;
  const nx1 = v01 + (v11 - v01) * tx;
  return nx0 + (nx1 - nx0) * ty;
}

function fbmPeriodic(
  u: number,
  v: number,
  baseFreq: number,
  octaves: number,
  seed: number,
  gain = 0.5,
): number {
  let sum = 0;
  let amp = 0.5;
  let norm = 0;
  let freq = baseFreq;
  for (let i = 0; i < octaves; i++) {
    sum += amp * valueNoisePeriodic(u, v, freq, seed + i * 97);
    norm += amp;
    freq *= 2;
    amp *= gain;
  }
  return norm > 0 ? sum / norm : 0;
}

function worleyPeriodic(u: number, v: number, cells: number, seed: number): number {
  const period = Math.max(1, Math.round(cells));
  const fx = u * period;
  const fy = v * period;
  const cx = Math.floor(fx);
  const cy = Math.floor(fy);
  let d1 = 9.0;
  for (let oy = -1; oy <= 1; oy++) {
    for (let ox = -1; ox <= 1; ox++) {
      const gx = cx + ox;
      const gy = cy + oy;
      const jx = hash2DPeriodic(gx, gy, period, seed + 17);
      const jy = hash2DPeriodic(gx, gy, period, seed + 53);
      const dist = Math.hypot(gx + jx - fx, gy + jy - fy);
      if (dist < d1) d1 = dist;
    }
  }
  return Math.min(1, d1);
}

function clampByte(v: number): number {
  const n = Math.round(v * 255);
  return n < 0 ? 0 : n > 255 ? 255 : n;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function createRgbaBuffer(size: number): Uint8Array<ArrayBuffer> {
  return new Uint8Array(new ArrayBuffer(size * size * 4));
}

function buildNormalBufferFromHeight(
  height: Float32Array,
  size: number,
  strength: number,
): Uint8Array<ArrayBuffer> {
  const cappedStrength = Math.min(strength, 0.65);
  const out = createRgbaBuffer(size);
  const mask = size - 1;
  const isPow2 = (size & mask) === 0;
  const sample = (x: number, y: number): number => {
    const wx = isPow2 ? x & mask : ((x % size) + size) % size;
    const wy = isPow2 ? y & mask : ((y % size) + size) % size;
    return height[wy * size + wx];
  };

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const tl = sample(x - 1, y - 1);
      const t = sample(x, y - 1);
      const tr = sample(x + 1, y - 1);
      const l = sample(x - 1, y);
      const r = sample(x + 1, y);
      const bl = sample(x - 1, y + 1);
      const b = sample(x, y + 1);
      const br = sample(x + 1, y + 1);

      const dx = (tr + 2 * r + br - (tl + 2 * l + bl)) * cappedStrength;
      const dy = (bl + 2 * b + br - (tl + 2 * t + tr)) * cappedStrength;
      const nx = -dx;
      const ny = -dy;
      const nz = 1.0;
      const invLen = 1.0 / Math.hypot(nx, ny, nz);

      const idx = (y * size + x) * 4;
      out[idx] = clampByte(nx * invLen * 0.5 + 0.5);
      out[idx + 1] = clampByte(ny * invLen * 0.5 + 0.5);
      out[idx + 2] = clampByte(nz * invLen * 0.5 + 0.5);
      out[idx + 3] = 255;
    }
  }
  return out;
}

function wrapDataTexture(
  data: Uint8Array<ArrayBuffer>,
  size: number,
  colorSpace: THREE.ColorSpace,
  repeatX: number,
  repeatY: number,
): THREE.DataTexture {
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.colorSpace = colorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(Math.max(0.35, repeatX), Math.max(0.35, repeatY));
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  return tex;
}

function finalizePbrStack(
  id: string,
  size: number,
  albedoRgba: Uint8Array<ArrayBuffer>,
  height: Float32Array,
  roughRgba: Uint8Array<ArrayBuffer>,
  options: PbrGeneratorOptions,
  metalRgba?: Uint8Array<ArrayBuffer>,
): PbrTextureStack {
  const repeatX = options.repeatX ?? 1;
  const repeatY = options.repeatY ?? 1;
  // Rule 2: cap normalStrength strictly <= 0.65
  const normalStrength = Math.min(options.normalStrength ?? 0.52, 0.65);

  const normalRgba = buildNormalBufferFromHeight(height, size, normalStrength);
  const map = wrapDataTexture(albedoRgba, size, THREE.SRGBColorSpace, repeatX, repeatY);
  const normalMap = wrapDataTexture(normalRgba, size, THREE.NoColorSpace, repeatX, repeatY);
  const roughnessMap = wrapDataTexture(roughRgba, size, THREE.NoColorSpace, repeatX, repeatY);
  const metalnessMap = metalRgba
    ? wrapDataTexture(metalRgba, size, THREE.NoColorSpace, repeatX, repeatY)
    : undefined;

  const allTex: THREE.DataTexture[] = [map, normalMap, roughnessMap];
  if (metalnessMap) allTex.push(metalnessMap);
  if (options.registry) {
    options.registry.trackMany(allTex);
  }

  const stack: PbrTextureStack = {
    id,
    size,
    map,
    normalMap,
    roughnessMap,
    metalnessMap,
    setRepeat(rx: number, ry: number): PbrTextureStack {
      for (const tex of allTex) {
        tex.repeat.set(Math.max(0.35, rx), Math.max(0.35, ry));
      }
      return stack;
    },
    dispose(): void {
      for (const tex of allTex) {
        tex.dispose();
      }
    },
  };
  return stack;
}

/** 1. Cool-Ivory Honed Limestone / Italian Travertine (Library Floor & Pilasters) */
export function createItalianTravertinePbr(options: PbrGeneratorOptions = {}): PbrTextureStack {
  const size = options.size ?? 256;
  const seed = options.seed ?? 101;
  const albedo = createRgbaBuffer(size);
  const rough = createRgbaBuffer(size);
  const height = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const warp = fbmPeriodic(u, v, 4, 3, seed, 0.52) * 0.14;
      const strata =
        0.5 +
        0.32 * Math.sin((v * 10 + warp * 8) * Math.PI * 2) +
        0.14 * Math.sin((v * 24 - warp * 12) * Math.PI * 2);
      const grain = fbmPeriodic(u, v, 14, 3, seed + 31, 0.5);
      const f1 = worleyPeriodic(u * 2, v * 0.7, 14, seed + 73);
      const pit = f1 < 0.12 ? (0.12 - f1) / 0.12 : 0;

      const slabU = (u * 2) % 1;
      const slabV = (v * 2) % 1;
      const joint = slabU < 0.008 || slabV < 0.008 ? 1.0 : 0.0;

      const veinFactor = clamp01(strata * 0.62 + grain * 0.38);
      // Cool archival ivory-travertine tone
      const r = lerp(0.84, 0.94, veinFactor) - pit * 0.1 - joint * 0.12;
      const g = lerp(0.83, 0.93, veinFactor) - pit * 0.1 - joint * 0.12;
      const b = lerp(0.80, 0.91, veinFactor) - pit * 0.09 - joint * 0.11;

      const idx = (y * size + x) * 4;
      albedo[idx] = clampByte(r);
      albedo[idx + 1] = clampByte(g);
      albedo[idx + 2] = clampByte(b);
      albedo[idx + 3] = 255;

      const rb = clampByte(clamp01(0.46 + (1 - veinFactor) * 0.16 + pit * 0.22 + joint * 0.24));
      rough[idx] = rb;
      rough[idx + 1] = rb;
      rough[idx + 2] = rb;
      rough[idx + 3] = 255;

      height[y * size + x] = clamp01(0.58 + (veinFactor - 0.5) * 0.18 - pit * 0.32 - joint * 0.4);
    }
  }

  return finalizePbrStack('italian-travertine', size, albedo, height, rough, {
    normalStrength: 0.52,
    ...options,
  });
}

/** 2. Sunlit Oak / Hinoki / Walnut Architectural Timber (Plinth & Archive Slats) */
export interface ArchitecturalWoodOptions extends PbrGeneratorOptions {
  readonly preset?: ArchitecturalWoodPreset;
  readonly planks?: number;
}

export function createArchitecturalWoodPbr(
  options: ArchitecturalWoodOptions = {},
): PbrTextureStack {
  const size = options.size ?? 256;
  const seed = options.seed ?? 606;
  const preset = options.preset ?? 'hinoki-cypress';
  const planks = options.planks ?? 6;

  const styles: Record<
    ArchitecturalWoodPreset,
    { light: readonly [number, number, number]; dark: readonly [number, number, number]; rough: number }
  > = {
    'smoked-oak': { light: [0.38, 0.28, 0.20], dark: [0.21, 0.15, 0.11], rough: 0.54 },
    'hinoki-cypress': { light: [0.82, 0.72, 0.58], dark: [0.66, 0.55, 0.42], rough: 0.48 },
    'walnut-slat': { light: [0.46, 0.33, 0.23], dark: [0.26, 0.18, 0.12], rough: 0.44 },
  };
  const style = styles[preset];
  const albedo = createRgbaBuffer(size);
  const rough = createRgbaBuffer(size);
  const height = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const plankIdx = Math.floor(u * planks);
      const localU = (u * planks) % 1;
      const groove = localU < 0.022 || localU > 0.978 ? 1.0 : 0.0;
      const plankOffset = hash2DPeriodic(plankIdx, 5, 32, seed) * 3.7;
      const warp = fbmPeriodic(u * 1.4, v * 0.4, 4, 3, seed + plankIdx * 13, 0.52);
      const ringCoord = (u * planks * 1.2 + warp * 2.1 + plankOffset) * Math.PI * 2;
      const rings = 0.5 + 0.5 * Math.sin(ringCoord);
      const fineFiber = valueNoisePeriodic(u * 32, v * 4, 4, seed + 71);
      const grain = clamp01(Math.pow(rings, 0.75) * 0.78 + fineFiber * 0.22);

      const idx = (y * size + x) * 4;
      albedo[idx] = clampByte(lerp(style.dark[0], style.light[0], grain) * (1 - groove * 0.45));
      albedo[idx + 1] = clampByte(lerp(style.dark[1], style.light[1], grain) * (1 - groove * 0.45));
      albedo[idx + 2] = clampByte(lerp(style.dark[2], style.light[2], grain) * (1 - groove * 0.45));
      albedo[idx + 3] = 255;

      const rb = clampByte(clamp01(style.rough + (1 - grain) * 0.16 + groove * 0.2));
      rough[idx] = rb;
      rough[idx + 1] = rb;
      rough[idx + 2] = rb;
      rough[idx + 3] = 255;

      height[y * size + x] = clamp01(0.55 + (grain - 0.5) * 0.18 - groove * 0.42);
    }
  }

  return finalizePbrStack(`wood-${preset}`, size, albedo, height, rough, {
    normalStrength: 0.48,
    ...options,
  });
}

/** 3. Brushed Champagne Gold / Titanium / Fluted Bronze / Anodized Obsidian */
export interface BrushedMetalOptions extends PbrGeneratorOptions {
  readonly preset?: BrushedMetalPreset;
  readonly flutedRibs?: number;
}

export function createBrushedMetalPbr(options: BrushedMetalOptions = {}): PbrTextureStack {
  const size = options.size ?? 256;
  const seed = options.seed ?? 303;
  const preset = options.preset ?? 'champagne-gold';
  const flutedRibs = options.flutedRibs ?? (preset === 'fluted-bronze' ? 20 : 0);

  const palettes: Record<
    BrushedMetalPreset,
    { base: readonly [number, number, number]; metal: number; roughBase: number }
  > = {
    'fluted-bronze': { base: [0.62, 0.47, 0.31], metal: 0.9, roughBase: 0.28 },
    'champagne-gold': { base: [0.83, 0.71, 0.50], metal: 0.92, roughBase: 0.24 },
    'brushed-titanium': { base: [0.60, 0.66, 0.76], metal: 0.90, roughBase: 0.26 },
    'anodized-obsidian': { base: [0.16, 0.20, 0.30], metal: 0.84, roughBase: 0.30 },
    'nvfp4-copper': { base: [0.86, 0.52, 0.30], metal: 0.94, roughBase: 0.22 },
    'blackwell-graphite': { base: [0.13, 0.14, 0.16], metal: 0.78, roughBase: 0.34 },
  };
  const cfg = palettes[preset];
  const albedo = createRgbaBuffer(size);
  const rough = createRgbaBuffer(size);
  const metal = createRgbaBuffer(size);
  const height = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const streak = fbmPeriodic(u * 10, v * 0.35, 8, 3, seed, 0.52);
      const fine = valueNoisePeriodic(u * 36, v * 1.5, 4, seed + 41);
      const flute = flutedRibs > 0 ? 0.5 + 0.5 * Math.cos(u * flutedRibs * Math.PI * 2) : 0.5;
      const patina = fbmPeriodic(u, v, 4, 2, seed + 83, 0.5);

      const shade = 0.88 + streak * 0.15 + (flute - 0.5) * 0.12 - (1 - patina) * 0.05;
      const idx = (y * size + x) * 4;
      albedo[idx] = clampByte(cfg.base[0] * shade);
      albedo[idx + 1] = clampByte(cfg.base[1] * shade);
      albedo[idx + 2] = clampByte(cfg.base[2] * shade);
      albedo[idx + 3] = 255;

      const rb = clampByte(clamp01(cfg.roughBase + (streak - 0.5) * 0.12 + (fine - 0.5) * 0.06));
      rough[idx] = rb;
      rough[idx + 1] = rb;
      rough[idx + 2] = rb;
      rough[idx + 3] = 255;

      const mb = clampByte(clamp01(cfg.metal - (1 - patina) * 0.06));
      metal[idx] = mb;
      metal[idx + 1] = mb;
      metal[idx + 2] = mb;
      metal[idx + 3] = 255;

      height[y * size + x] = clamp01(0.48 + flute * 0.36 + (streak - 0.5) * 0.12);
    }
  }

  return finalizePbrStack(
    `brushed-metal-${preset}`,
    size,
    albedo,
    height,
    rough,
    { normalStrength: 0.54, ...options },
    metal,
  );
}

/** 4. Precision Optical Calibration Deck (Recessed Archival Plinth Bed) */
export interface OpticalBreadboardOptions extends PbrGeneratorOptions {
  readonly holesPerTile?: number;
}

export function createOpticalBreadboardPbr(
  options: OpticalBreadboardOptions = {},
): PbrTextureStack {
  const size = options.size ?? 256;
  const seed = options.seed ?? 707;
  const holes = options.holesPerTile ?? 8;

  const albedo = createRgbaBuffer(size);
  const rough = createRgbaBuffer(size);
  const metal = createRgbaBuffer(size);
  const height = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    const lv = ((v * holes) % 1) - 0.5;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const lu = ((u * holes) % 1) - 0.5;
      const r = Math.hypot(lu, lv);
      const hole = r < 0.14 ? 1.0 : 0.0;
      const chamfer = r >= 0.14 && r < 0.20 ? 1.0 : 0.0;
      const brush = fbmPeriodic(u * 12, v * 1.5, 6, 3, seed, 0.5);

      const idx = (y * size + x) * 4;
      const baseR = hole ? 0.06 : chamfer ? 0.42 : 0.17 + brush * 0.06;
      const baseG = hole ? 0.08 : chamfer ? 0.46 : 0.21 + brush * 0.06;
      const baseB = hole ? 0.13 : chamfer ? 0.54 : 0.30 + brush * 0.07;
      albedo[idx] = clampByte(baseR);
      albedo[idx + 1] = clampByte(baseG);
      albedo[idx + 2] = clampByte(baseB);
      albedo[idx + 3] = 255;

      const rb = clampByte(hole ? 0.78 : chamfer ? 0.24 : 0.34 + (brush - 0.5) * 0.1);
      rough[idx] = rb;
      rough[idx + 1] = rb;
      rough[idx + 2] = rb;
      rough[idx + 3] = 255;

      const mb = clampByte(hole ? 0.25 : 0.82);
      metal[idx] = mb;
      metal[idx + 1] = mb;
      metal[idx + 2] = mb;
      metal[idx + 3] = 255;

      height[y * size + x] = hole ? 0.12 : chamfer ? 0.42 : 0.66 + (brush - 0.5) * 0.06;
    }
  }

  return finalizePbrStack(
    'optical-breadboard',
    size,
    albedo,
    height,
    rough,
    { normalStrength: 0.55, ...options },
    metal,
  );
}

/** 5. Blackwell Silicon Die: SM tile grid, copper redistribution traces and HBM PHY bumps */
export interface SiliconDieOptions extends PbrGeneratorOptions {
  readonly tilesPerSide?: number;
}

export function createSiliconDiePbr(options: SiliconDieOptions = {}): PbrTextureStack {
  const size = options.size ?? 256;
  const seed = options.seed ?? 909;
  const tiles = options.tilesPerSide ?? 8;

  const albedo = createRgbaBuffer(size);
  const rough = createRgbaBuffer(size);
  const metal = createRgbaBuffer(size);
  const height = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    const lv = (v * tiles) % 1;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const lu = (u * tiles) % 1;
      const street = lu < 0.05 || lu > 0.95 || lv < 0.05 || lv > 0.95 ? 1 : 0;
      const tileIdx = Math.floor(u * tiles) + Math.floor(v * tiles) * 7;
      const tileShade = hash2DPeriodic(tileIdx, 3, 64, seed);
      const traceH = Math.abs(((lv * 6) % 1) - 0.5) < 0.05 && lu > 0.18 && lu < 0.82 ? 1 : 0;
      const traceV = Math.abs(((lu * 4) % 1) - 0.5) < 0.04 && lv > 0.22 && lv < 0.78 ? 1 : 0;
      const trace = Math.max(traceH, traceV) * (1 - street);
      const bumpR = Math.hypot(((u * tiles * 4) % 1) - 0.5, ((v * tiles * 4) % 1) - 0.5);
      const bump = street && bumpR < 0.22 ? 1 : 0;
      const grain = fbmPeriodic(u, v, 16, 3, seed + 11, 0.5);

      const idx = (y * size + x) * 4;
      let r = 0.07 + tileShade * 0.04 + grain * 0.03;
      let g = 0.08 + tileShade * 0.04 + grain * 0.03;
      let b = 0.10 + tileShade * 0.05 + grain * 0.04;
      if (street) {
        r = 0.16;
        g = 0.17;
        b = 0.19;
      }
      if (trace) {
        r = 0.78;
        g = 0.47;
        b = 0.26;
      }
      if (bump) {
        r = 0.72;
        g = 0.74;
        b = 0.78;
      }
      albedo[idx] = clampByte(r);
      albedo[idx + 1] = clampByte(g);
      albedo[idx + 2] = clampByte(b);
      albedo[idx + 3] = 255;

      const rb = clampByte(trace ? 0.26 : bump ? 0.2 : street ? 0.5 : 0.32 + grain * 0.08);
      rough[idx] = rb;
      rough[idx + 1] = rb;
      rough[idx + 2] = rb;
      rough[idx + 3] = 255;

      const mb = clampByte(trace || bump ? 0.95 : street ? 0.5 : 0.62);
      metal[idx] = mb;
      metal[idx + 1] = mb;
      metal[idx + 2] = mb;
      metal[idx + 3] = 255;

      height[y * size + x] = clamp01(0.5 + trace * 0.22 + bump * 0.3 - street * 0.25 + (grain - 0.5) * 0.04);
    }
  }

  return finalizePbrStack(
    'silicon-die',
    size,
    albedo,
    height,
    rough,
    { normalStrength: 0.5, ...options },
    metal,
  );
}
