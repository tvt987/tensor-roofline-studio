import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import {
  CleanroomFloodPMREM,
  ObsidianLabPMREM,
  applyWorldBoxUVs,
  createBrushedMetalPbr,
  createContactShadowTexture,
  createHbmPagedBlockMaterial,
  createOpticalBreadboardPbr,
  createRooflineCanopyMaterial,
  createRooflineFacadeMaterial,
  createSectionCutawayMaterial,
  createSiliconDiePbr,
  createSramTileFlowMaterial,
  createSystolicMmaMaterial,
  type DisposableRegistry,
  type PbrTextureStack,
  type RenderTier,
} from '../graphics';
import {
  CANOPY_AXIS,
  aiToX,
  batchToZ,
  canopyRidgeAi,
  canopyTflops,
  tflopsToY,
  xToAi,
  zToBatch,
  type CameraPreset,
  type LightingMode,
  type ObservatorySnapshot,
} from '../engines/observatoryModel';
import {
  getRooflineActivityPhase,
  type RooflineActivityPhaseId,
} from '../engines/rooflineActivityDirector';
import { buildLivingRooflineActors } from './livingRooflineActors';

export interface CameraPresetSpec {
  readonly position: readonly [number, number, number];
  readonly target: readonly [number, number, number];
}

export const OBSERVATORY_CAMERA_PRESETS: Record<CameraPreset, CameraPresetSpec> = {
  hero: { position: [2.1, 8.6, 14.0], target: [0.1, 2.3, -1.6] },
  'hbm-macro': { position: [-2.6, 4.6, 7.4], target: [-2.9, 0.3, 2.3] },
  'prefill-decode': { position: [0.4, 4.4, 10.6], target: [0.2, 3.1, -3.2] },
  'top-down': { position: [0.2, 19.5, 2.6], target: [0.2, 0, -0.6] },
  cutaway: { position: [6.8, 3.6, 5.7], target: [4.9, 0.85, 2.35] },
};

export const HERO_ANCHOR = new THREE.Vector3(0, 3.0, -3.1);
export const HERO_RADIUS = 3.0;

export const KV_GRID_COLS = 16;
export const KV_GRID_ROWS = 8;
const KV_PITCH_X = 0.54;
const KV_PITCH_Z = 0.44;
const KV_CENTER = new THREE.Vector3(-2.9, 0.27, 2.35);
const SM_CENTER = new THREE.Vector3(4.9, 0.5, 2.35);
const HBM_CENTER = new THREE.Vector3(-7.1, 0.5, -2.6);
const PE_GRID = 16;
const ZERO_COLUMNS = 8;
const TILE_COUNT = 14;
const CANOPY_SEG_X = 88;
const CANOPY_SEG_Z = 36;
const PLINTH_TOP = 0.5;

export interface ObservatorySyncState {
  readonly snapshot: ObservatorySnapshot;
  readonly lighting: LightingMode;
  readonly cutaway: boolean;
  readonly selectedBlock: number | null;
  readonly activityPhase?: RooflineActivityPhaseId;
}

export type ObservatoryPick =
  | { readonly kind: 'block'; readonly index: number }
  | { readonly kind: 'prefill' }
  | { readonly kind: 'decode' }
  | { readonly kind: 'tensor-core' }
  | { readonly kind: 'hbm' }
  | { readonly kind: 'warp-arm' }
  | { readonly kind: 'console' };

export interface RooflineObservatoryController {
  readonly scene: THREE.Scene;
  pick(raycaster: THREE.Raycaster): ObservatoryPick | null;
  syncState(state: ObservatorySyncState): void;
  updateFrame(dt: number, elapsedSec: number, paused: boolean): void;
  dispose(): void;
}

function roundedRectPath<T extends THREE.Path>(
  target: T,
  cx: number,
  cy: number,
  w: number,
  h: number,
  r: number,
): T {
  const x0 = cx - w / 2;
  const y0 = cy - h / 2;
  target.moveTo(x0 + r, y0);
  target.lineTo(x0 + w - r, y0);
  target.quadraticCurveTo(x0 + w, y0, x0 + w, y0 + r);
  target.lineTo(x0 + w, y0 + h - r);
  target.quadraticCurveTo(x0 + w, y0 + h, x0 + w - r, y0 + h);
  target.lineTo(x0 + r, y0 + h);
  target.quadraticCurveTo(x0, y0 + h, x0, y0 + h - r);
  target.lineTo(x0, y0 + r);
  target.quadraticCurveTo(x0, y0, x0 + r, y0);
  return target;
}

function pbrMaterial(
  registry: DisposableRegistry,
  stack: PbrTextureStack,
  params: THREE.MeshStandardMaterialParameters = {},
): THREE.MeshStandardMaterial {
  return registry.track(
    new THREE.MeshStandardMaterial({
      map: stack.map,
      normalMap: stack.normalMap,
      roughnessMap: stack.roughnessMap,
      metalnessMap: stack.metalnessMap ?? null,
      normalScale: new THREE.Vector2(0.28, 0.28),
      metalness: 1,
      roughness: 1,
      ...params,
    }),
  );
}

function smoothstep(a: number, b: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

export function buildRooflineObservatory(
  renderer: THREE.WebGLRenderer,
  registry: DisposableRegistry,
  tier: RenderTier,
): RooflineObservatoryController {
  const scene = new THREE.Scene();
  const bgDark = new THREE.Color('#0a0c10');
  const bgLight = new THREE.Color('#e4e9ee');
  scene.background = bgDark.clone();
  const fog = new THREE.Fog(bgDark.getHex(), 28, 62);
  scene.fog = fog;

  const obsidianEnv = registry.track(new ObsidianLabPMREM(renderer));
  const cleanroomEnv = registry.track(new CleanroomFloodPMREM(renderer));
  obsidianEnv.applyToScene(scene);

  // Lights (Zero PointLights per Rule 10)
  const hemi = new THREE.HemisphereLight(0x9fb3cc, 0x0b0d10, 0.4);
  scene.add(hemi);
  const key = new THREE.DirectionalLight(0xffd6a8, 1.7);
  key.position.set(9, 16, 11);
  key.castShadow = true;
  const shadowSize = tier === 'high-gpu' ? 1024 : 512;
  key.shadow.mapSize.set(shadowSize, shadowSize);
  key.shadow.camera.left = -13;
  key.shadow.camera.right = 13;
  key.shadow.camera.top = 11;
  key.shadow.camera.bottom = -11;
  key.shadow.camera.near = 2;
  key.shadow.camera.far = 46;
  key.shadow.bias = -0.0006;
  key.shadow.normalBias = 0.025;
  scene.add(key);
  scene.add(key.target);
  const rim = new THREE.DirectionalLight(0x5cf0c0, 0.5);
  rim.position.set(-14, 7, -10);
  scene.add(rim);

  // PBR stacks (>= 20 procedural textures + PMREM env)
  const graphiteStack = createBrushedMetalPbr({ preset: 'blackwell-graphite', registry, seed: 11, repeatX: 3, repeatY: 3 });
  const copperStack = createBrushedMetalPbr({ preset: 'nvfp4-copper', registry, seed: 23, repeatX: 2, repeatY: 1 });
  const titaniumStack = createBrushedMetalPbr({ preset: 'brushed-titanium', registry, seed: 37, repeatX: 1.5, repeatY: 1.5 });
  const breadboardStack = createOpticalBreadboardPbr({ registry, seed: 41, repeatX: 16, repeatY: 16, holesPerTile: 8 });
  const dieStack = createSiliconDiePbr({ registry, seed: 53, repeatX: 1, repeatY: 1 });

  const floorMat = pbrMaterial(registry, breadboardStack, { color: new THREE.Color('#7d8794') });
  const graphiteMat = pbrMaterial(registry, graphiteStack, { color: new THREE.Color('#c9ced6') });
  const skirtMat = pbrMaterial(registry, graphiteStack, {
    color: new THREE.Color('#aeb4bd'),
    emissive: new THREE.Color('#1a120a'),
    emissiveIntensity: 0.6,
  });
  const copperMat = pbrMaterial(registry, copperStack, {
    emissive: new THREE.Color('#ff7a1f'),
    emissiveIntensity: 0.18,
  });
  const copperRailMat = pbrMaterial(registry, copperStack, {
    emissive: new THREE.Color('#ff9a3c'),
    emissiveIntensity: 0.55,
  });
  const titaniumMat = pbrMaterial(registry, titaniumStack);
  const dieMat = pbrMaterial(registry, dieStack, {
    emissive: new THREE.Color('#0c3a2a'),
    emissiveIntensity: 0.35,
  });

  // Floor
  const floorGeo = new THREE.PlaneGeometry(48, 48);
  floorGeo.rotateX(-Math.PI / 2);
  const floor = new THREE.Mesh(floorGeo, floorMat);
  floor.receiveShadow = true;
  scene.add(floor);

  // Plinth with recessed KV well
  const plinthShape = roundedRectPath(new THREE.Shape(), 0, 0.7, 16, 10.6, 0.6);
  const wellHole = roundedRectPath(new THREE.Path(), KV_CENTER.x, -KV_CENTER.z, 9.0, 3.8, 0.22);
  plinthShape.holes.push(wellHole);
  const plinthGeo = new THREE.ExtrudeGeometry(plinthShape, {
    depth: 0.42,
    bevelEnabled: true,
    bevelThickness: 0.04,
    bevelSize: 0.04,
    bevelSegments: 2,
    curveSegments: 8,
  });
  plinthGeo.rotateX(-Math.PI / 2);
  plinthGeo.translate(0, 0.04, 0);
  applyWorldBoxUVs(plinthGeo, 0.38);
  const plinth = new THREE.Mesh(plinthGeo, graphiteMat);
  plinth.castShadow = true;
  plinth.receiveShadow = true;
  scene.add(plinth);

  const trimShape = roundedRectPath(new THREE.Shape(), 0, 0.7, 16.26, 10.86, 0.72);
  trimShape.holes.push(roundedRectPath(new THREE.Path(), 0, 0.7, 16.02, 10.62, 0.6));
  const trimGeo = new THREE.ExtrudeGeometry(trimShape, { depth: 0.36, bevelEnabled: false, curveSegments: 8 });
  trimGeo.rotateX(-Math.PI / 2);
  trimGeo.translate(0, 0.06, 0);
  applyWorldBoxUVs(trimGeo, 0.5);
  const trim = new THREE.Mesh(trimGeo, copperMat);
  scene.add(trim);

  const wellFrameShape = roundedRectPath(new THREE.Shape(), KV_CENTER.x, -KV_CENTER.z, 9.24, 4.04, 0.3);
  wellFrameShape.holes.push(roundedRectPath(new THREE.Path(), KV_CENTER.x, -KV_CENTER.z, 9.0, 3.8, 0.22));
  const wellFrameGeo = new THREE.ExtrudeGeometry(wellFrameShape, { depth: 0.05, bevelEnabled: false, curveSegments: 6 });
  wellFrameGeo.rotateX(-Math.PI / 2);
  wellFrameGeo.translate(0, PLINTH_TOP, 0);
  applyWorldBoxUVs(wellFrameGeo, 0.5);
  scene.add(new THREE.Mesh(wellFrameGeo, copperMat));

  const wellFloorGeo = new THREE.PlaneGeometry(9.0, 3.8);
  wellFloorGeo.rotateX(-Math.PI / 2);
  const wellFloorMat = registry.track(
    new THREE.MeshStandardMaterial({ color: '#0b0d11', roughness: 0.55, metalness: 0.6 }),
  );
  const wellFloor = new THREE.Mesh(wellFloorGeo, wellFloorMat);
  wellFloor.position.set(KV_CENTER.x, 0.07, KV_CENTER.z);
  wellFloor.receiveShadow = true;
  scene.add(wellFloor);

  // 128-Block HBM Paged KV Crystal Matrix
  const blockHalf = new THREE.Vector3(0.23, 0.095, 0.17);
  const blockGeo = new RoundedBoxGeometry(blockHalf.x * 2, blockHalf.y * 2, blockHalf.z * 2, 1, 0.032);
  const blockCount = KV_GRID_COLS * KV_GRID_ROWS;
  const stateAttr = new THREE.InstancedBufferAttribute(new Float32Array(blockCount), 1);
  const seedAttr = new THREE.InstancedBufferAttribute(new Float32Array(blockCount), 1);
  const indexAttr = new THREE.InstancedBufferAttribute(new Float32Array(blockCount), 1);
  blockGeo.setAttribute('aState', stateAttr);
  blockGeo.setAttribute('aSeed', seedAttr);
  blockGeo.setAttribute('aIndex', indexAttr);
  const blockMat = createHbmPagedBlockMaterial(blockHalf);
  const blockMesh = new THREE.InstancedMesh(blockGeo, blockMat, blockCount);
  const m4 = new THREE.Matrix4();
  for (let i = 0; i < blockCount; i++) {
    const col = i % KV_GRID_COLS;
    const row = Math.floor(i / KV_GRID_COLS);
    const x = KV_CENTER.x + (col - (KV_GRID_COLS - 1) / 2) * KV_PITCH_X;
    const z = KV_CENTER.z + (row - (KV_GRID_ROWS - 1) / 2) * KV_PITCH_Z;
    m4.makeTranslation(x, KV_CENTER.y, z);
    blockMesh.setMatrixAt(i, m4);
    seedAttr.setX(i, ((i * 7919) % 101) / 101);
    indexAttr.setX(i, i);
  }
  blockMesh.instanceMatrix.needsUpdate = true;
  blockMesh.computeBoundingSphere();
  scene.add(blockMesh);

  // Hero: Log-Log Roofline Ridge Mountain (70% silhouette)
  const canopyVertCount = (CANOPY_SEG_X + 1) * (CANOPY_SEG_Z + 1);
  const canopyPos = new Float32Array(canopyVertCount * 3);
  const canopyUv = new Float32Array(canopyVertCount * 2);
  const canopyRegime = new Float32Array(canopyVertCount);
  const canopyH01 = new Float32Array(canopyVertCount);
  const canopyIdx: number[] = [];
  for (let j = 0; j <= CANOPY_SEG_Z; j++) {
    for (let i = 0; i <= CANOPY_SEG_X; i++) {
      const v = j * (CANOPY_SEG_X + 1) + i;
      canopyUv[v * 2] = i / CANOPY_SEG_X;
      canopyUv[v * 2 + 1] = j / CANOPY_SEG_Z;
      if (i < CANOPY_SEG_X && j < CANOPY_SEG_Z) {
        const a = v;
        const b = v + 1;
        const c = v + CANOPY_SEG_X + 1;
        const d = c + 1;
        canopyIdx.push(a, c, b, b, c, d);
      }
    }
  }
  const canopyGeo = new THREE.BufferGeometry();
  canopyGeo.setAttribute('position', new THREE.BufferAttribute(canopyPos, 3));
  canopyGeo.setAttribute('uv', new THREE.BufferAttribute(canopyUv, 2));
  canopyGeo.setAttribute('aRegime', new THREE.BufferAttribute(canopyRegime, 1));
  canopyGeo.setAttribute('aHeight01', new THREE.BufferAttribute(canopyH01, 1));
  canopyGeo.setIndex(canopyIdx);
  const canopyMat = createRooflineCanopyMaterial();
  const canopy = new THREE.Mesh(canopyGeo, canopyMat);
  canopy.renderOrder = 2;
  canopy.userData.tvtHeroTarget = true;
  scene.add(canopy);

  // Opaque sculpted skirt walls give the canopy solid architectural volume
  const skirtCols = 2 * (CANOPY_SEG_X + 1) + 2 * (CANOPY_SEG_Z + 1);
  const skirtPos = new Float32Array(skirtCols * 2 * 3);
  const skirtUv = new Float32Array(skirtCols * 2 * 2);
  const skirtIdx: number[] = [];
  const skirtRuns: Array<{ start: number; count: number }> = [];
  {
    let cursor = 0;
    const runs = [CANOPY_SEG_X + 1, CANOPY_SEG_X + 1, CANOPY_SEG_Z + 1, CANOPY_SEG_Z + 1];
    for (const count of runs) {
      skirtRuns.push({ start: cursor, count });
      for (let k = 0; k < count - 1; k++) {
        const top0 = (cursor + k) * 2;
        const bot0 = top0 + 1;
        const top1 = top0 + 2;
        const bot1 = top0 + 3;
        skirtIdx.push(top0, bot0, top1, top1, bot0, bot1);
      }
      cursor += count;
    }
  }
  const skirtGeo = new THREE.BufferGeometry();
  skirtGeo.setAttribute('position', new THREE.BufferAttribute(skirtPos, 3));
  skirtGeo.setAttribute('uv', new THREE.BufferAttribute(skirtUv, 2));
  skirtGeo.setIndex(skirtIdx);
  const skirtSideMat = registry.track(createRooflineFacadeMaterial());
  const skirt = new THREE.Mesh(skirtGeo, skirtSideMat);
  skirt.castShadow = true;
  skirt.receiveShadow = true;
  skirt.userData.tvtHeroTarget = true;
  scene.add(skirt);

  const railFront = new THREE.Mesh(new THREE.BufferGeometry(), copperRailMat);
  const railBack = new THREE.Mesh(new THREE.BufferGeometry(), copperRailMat);
  const ridgeSpine = new THREE.Mesh(new THREE.BufferGeometry(), copperRailMat);
  for (const m of [railFront, railBack, ridgeSpine]) {
    m.userData.tvtHeroTarget = true;
    m.castShadow = true;
    scene.add(m);
  }

  // Decade ticks (AI along front, batch along right flank)
  const tickGeo = new THREE.BoxGeometry(0.05, 0.03, 0.34);
  const tickCount = 6 + 9;
  const ticks = new THREE.InstancedMesh(tickGeo, copperMat, tickCount);
  for (let d = 0; d < 6; d++) {
    const x = aiToX(Math.pow(10, CANOPY_AXIS.aiLogMin + d));
    m4.makeTranslation(x, PLINTH_TOP + 0.02, CANOPY_AXIS.zFront + 0.36);
    ticks.setMatrixAt(d, m4);
  }
  for (let b = 0; b < 9; b++) {
    const z = batchToZ(Math.pow(2, b));
    m4.makeRotationY(Math.PI / 2).setPosition(CANOPY_AXIS.xMax + 0.38, PLINTH_TOP + 0.02, z);
    ticks.setMatrixAt(6 + b, m4);
  }
  ticks.instanceMatrix.needsUpdate = true;
  scene.add(ticks);

  // Prefill (compute plateau) vs Decode (HBM ramp) lofted LatheGeometry beacon orbs (Rule 1)
  const orbProfile = [
    new THREE.Vector2(0.001, -0.24),
    new THREE.Vector2(0.12, -0.2),
    new THREE.Vector2(0.21, -0.08),
    new THREE.Vector2(0.23, 0.04),
    new THREE.Vector2(0.17, 0.16),
    new THREE.Vector2(0.07, 0.24),
    new THREE.Vector2(0.001, 0.27),
  ];
  const orbGeo = new THREE.LatheGeometry(orbProfile, 28);
  orbGeo.computeVertexNormals();
  const ringGeo = new THREE.TorusGeometry(0.38, 0.024, 8, 48);
  const pillarGeo = new THREE.CylinderGeometry(0.025, 0.025, 1, 10, 1, true);
  pillarGeo.translate(0, 0.5, 0);

  const makeBeacon = (hex: string) => {
    const group = new THREE.Group();
    const orbMat = registry.track(
      new THREE.MeshStandardMaterial({ color: hex, emissive: hex, emissiveIntensity: 1.25, metalness: 0.3, roughness: 0.25 }),
    );
    const ringMat = registry.track(
      new THREE.MeshStandardMaterial({ color: hex, emissive: hex, emissiveIntensity: 0.8, metalness: 0.8, roughness: 0.3 }),
    );
    const pillarMat = registry.track(
      new THREE.MeshBasicMaterial({ color: hex, transparent: true, opacity: 0.4, depthWrite: false, blending: THREE.AdditiveBlending }),
    );
    const orb = new THREE.Mesh(orbGeo, orbMat);
    orb.userData.tvtHeroTarget = true;
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.rotation.x = Math.PI / 2;
    ring.userData.tvtHeroTarget = true;
    const pillar = new THREE.Mesh(pillarGeo, pillarMat);
    group.add(orb, ring);
    scene.add(group);
    scene.add(pillar);
    return { group, orb, ring, pillar };
  };
  const prefillBeacon = makeBeacon('#ffb15a');
  const decodeBeacon = makeBeacon('#2df5b4');

  // HBM3e 8-high stack -> L2 -> SRAM hierarchy
  const interposerGeo = new RoundedBoxGeometry(1.7, 0.16, 1.7, 2, 0.04);
  const interposer = new THREE.Mesh(interposerGeo, titaniumMat);
  interposer.position.set(HBM_CENTER.x, PLINTH_TOP + 0.08, HBM_CENTER.z);
  interposer.castShadow = true;
  interposer.receiveShadow = true;
  scene.add(interposer);

  const hbmDieGeo = new RoundedBoxGeometry(1.26, 0.11, 1.26, 1, 0.02);
  const hbmDies = new THREE.InstancedMesh(hbmDieGeo, dieMat, 8);
  for (let k = 0; k < 8; k++) {
    m4.makeTranslation(HBM_CENTER.x, PLINTH_TOP + 0.24 + k * 0.135, HBM_CENTER.z);
    hbmDies.setMatrixAt(k, m4);
  }
  hbmDies.instanceMatrix.needsUpdate = true;
  hbmDies.castShadow = true;
  scene.add(hbmDies);
  const logicDie = new THREE.Mesh(new RoundedBoxGeometry(1.3, 0.1, 1.3, 1, 0.02), copperMat);
  logicDie.position.set(HBM_CENTER.x, PLINTH_TOP + 0.24 + 8 * 0.135, HBM_CENTER.z);
  logicDie.castShadow = true;
  scene.add(logicDie);
  const tsvMat = registry.track(
    new THREE.MeshStandardMaterial({ color: '#21f0aa', emissive: '#21f0aa', emissiveIntensity: 1.4, roughness: 0.3 }),
  );
  const tsv = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.03, 0.03, 1.12, 8), tsvMat, 4);
  for (let k = 0; k < 4; k++) {
    const sx = k % 2 === 0 ? -0.66 : 0.66;
    const sz = k < 2 ? -0.66 : 0.66;
    m4.makeTranslation(HBM_CENTER.x + sx, PLINTH_TOP + 0.74, HBM_CENTER.z + sz);
    tsv.setMatrixAt(k, m4);
  }
  tsv.instanceMatrix.needsUpdate = true;
  scene.add(tsv);

  const scoreMatrixMat = registry.track(
    new THREE.MeshBasicMaterial({ color: '#ff2b4a', transparent: true, opacity: 0.75, depthWrite: false, blending: THREE.AdditiveBlending }),
  );
  const scoreMatrix = new THREE.Mesh(new THREE.BoxGeometry(1.24, 0.5, 1.24), scoreMatrixMat);
  scoreMatrix.position.set(HBM_CENTER.x, PLINTH_TOP + 1.65, HBM_CENTER.z);
  scene.add(scoreMatrix);

  const l2Slab = new THREE.Mesh(new RoundedBoxGeometry(1.5, 0.2, 0.62, 2, 0.04), dieMat);
  l2Slab.position.set(-0.9, PLINTH_TOP + 0.1, -0.2);
  l2Slab.castShadow = true;
  scene.add(l2Slab);

  // Tensor-Core SM module (cutaway systolic MMA)
  const pedestal = new THREE.Mesh(new RoundedBoxGeometry(2.95, 0.12, 2.95, 2, 0.04), titaniumMat);
  pedestal.position.set(SM_CENTER.x, PLINTH_TOP + 0.06, SM_CENTER.z);
  pedestal.receiveShadow = true;
  pedestal.castShadow = true;
  scene.add(pedestal);
  const dieBase = new THREE.Mesh(new RoundedBoxGeometry(2.36, 0.1, 2.36, 1, 0.02), dieMat);
  dieBase.position.set(SM_CENTER.x, PLINTH_TOP + 0.17, SM_CENTER.z);
  scene.add(dieBase);

  const peGeo = new THREE.BoxGeometry(0.11, 0.13, 0.11);
  const peCount = PE_GRID * PE_GRID;
  const gridAttr = new THREE.InstancedBufferAttribute(new Float32Array(peCount * 2), 2);
  peGeo.setAttribute('aGrid', gridAttr);
  const peMat = createSystolicMmaMaterial(PE_GRID);
  const peArray = new THREE.InstancedMesh(peGeo, peMat, peCount);
  for (let i = 0; i < peCount; i++) {
    const gx = i % PE_GRID;
    const gz = Math.floor(i / PE_GRID);
    m4.makeTranslation(
      SM_CENTER.x + (gx - (PE_GRID - 1) / 2) * 0.132,
      PLINTH_TOP + 0.29,
      SM_CENTER.z + (gz - (PE_GRID - 1) / 2) * 0.132,
    );
    peArray.setMatrixAt(i, m4);
    gridAttr.setXY(i, gx, gz);
  }
  peArray.instanceMatrix.needsUpdate = true;
  peArray.computeBoundingSphere();
  scene.add(peArray);

  const sramMat = registry.track(
    new THREE.MeshStandardMaterial({ color: '#19e3a1', emissive: '#19e3a1', emissiveIntensity: 0.9, metalness: 0.4, roughness: 0.3 }),
  );
  const sramBars = new THREE.InstancedMesh(new RoundedBoxGeometry(2.2, 0.16, 0.09, 1, 0.02), sramMat, 4);
  for (let k = 0; k < 4; k++) {
    const r = 1.12;
    const angle = (k * Math.PI) / 2;
    m4.makeRotationY(angle).setPosition(
      SM_CENTER.x + Math.sin(angle) * r,
      PLINTH_TOP + 0.3,
      SM_CENTER.z + Math.cos(angle) * r,
    );
    sramBars.setMatrixAt(k, m4);
  }
  sramBars.instanceMatrix.needsUpdate = true;
  scene.add(sramBars);

  const housingMat = createSectionCutawayMaterial('#2a2e35', '#ffa648');
  const housing = new THREE.Mesh(new RoundedBoxGeometry(2.66, 1.12, 2.66, 3, 0.1), housingMat);
  housing.position.set(SM_CENTER.x, PLINTH_TOP + 0.68, SM_CENTER.z);
  housing.castShadow = true;
  scene.add(housing);
  const housingCap = new THREE.Mesh(new THREE.PlaneGeometry(2.3, 2.3), dieMat);
  housingCap.rotation.x = -Math.PI / 2;
  housingCap.position.set(SM_CENTER.x, PLINTH_TOP + 1.245, SM_CENTER.z);
  scene.add(housingCap);

  // FlashAttention-3 SRAM tile flow vs naive HBM traffic
  const flashCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(HBM_CENTER.x + 0.5, PLINTH_TOP + 0.95, HBM_CENTER.z + 0.9),
    new THREE.Vector3(-6.4, PLINTH_TOP + 0.35, -0.35),
    new THREE.Vector3(-3.4, PLINTH_TOP + 0.32, -0.25),
    new THREE.Vector3(-0.9, PLINTH_TOP + 0.36, -0.2),
    new THREE.Vector3(2.0, PLINTH_TOP + 0.34, -0.2),
    new THREE.Vector3(3.55, PLINTH_TOP + 0.45, 0.85),
    new THREE.Vector3(SM_CENTER.x - 1.1, PLINTH_TOP + 0.5, SM_CENTER.z - 0.6),
  ]);
  const naiveCurveOut = new THREE.CatmullRomCurve3([
    new THREE.Vector3(HBM_CENTER.x + 0.75, PLINTH_TOP + 1.25, HBM_CENTER.z + 0.6),
    new THREE.Vector3(-6.0, PLINTH_TOP + 0.95, -0.55),
    new THREE.Vector3(-2.0, PLINTH_TOP + 0.75, -0.5),
    new THREE.Vector3(2.2, PLINTH_TOP + 0.7, -0.45),
    new THREE.Vector3(SM_CENTER.x - 0.6, PLINTH_TOP + 0.95, SM_CENTER.z - 1.2),
  ]);
  const naiveCurveBack = new THREE.CatmullRomCurve3([
    new THREE.Vector3(SM_CENTER.x - 0.2, PLINTH_TOP + 1.05, SM_CENTER.z - 1.25),
    new THREE.Vector3(2.4, PLINTH_TOP + 0.98, -0.62),
    new THREE.Vector3(-2.0, PLINTH_TOP + 1.05, -0.65),
    new THREE.Vector3(-5.8, PLINTH_TOP + 1.25, -0.7),
    new THREE.Vector3(HBM_CENTER.x + 0.6, PLINTH_TOP + 1.6, HBM_CENTER.z + 0.5),
  ]);
  const flashMat = createSramTileFlowMaterial('#22f0b0', 18);
  const naiveOutMat = createSramTileFlowMaterial('#ff3355', 9);
  const naiveBackMat = createSramTileFlowMaterial('#ff7a3d', 9);
  const flashTube = new THREE.Mesh(new THREE.TubeGeometry(flashCurve, 120, 0.075, 8, false), flashMat);
  const naiveOutTube = new THREE.Mesh(new THREE.TubeGeometry(naiveCurveOut, 96, 0.11, 8, false), naiveOutMat);
  const naiveBackTube = new THREE.Mesh(new THREE.TubeGeometry(naiveCurveBack, 96, 0.1, 8, false), naiveBackMat);
  for (const t of [flashTube, naiveOutTube, naiveBackTube]) {
    t.renderOrder = 3;
    scene.add(t);
  }

  const tileMat = registry.track(
    new THREE.MeshStandardMaterial({ color: '#22f0b0', emissive: '#22f0b0', emissiveIntensity: 1.1, metalness: 0.5, roughness: 0.25 }),
  );
  const tiles = new THREE.InstancedMesh(new RoundedBoxGeometry(0.2, 0.2, 0.2, 1, 0.03), tileMat, TILE_COUNT);
  tiles.frustumCulled = false;
  scene.add(tiles);

  // TP / PP / ZeRO-3 per-GPU memory columns
  const zeroBase = new THREE.Mesh(new RoundedBoxGeometry(0.72, 0.1, 4.6, 2, 0.03), titaniumMat);
  const zeroX = CANOPY_AXIS.xMax + 1.15;
  const zeroZ0 = -5.25;
  const zeroPitch = 0.54;
  zeroBase.position.set(zeroX, PLINTH_TOP + 0.05, zeroZ0 + ((ZERO_COLUMNS - 1) * zeroPitch) / 2);
  zeroBase.receiveShadow = true;
  scene.add(zeroBase);
  const segGeo = new THREE.BoxGeometry(0.32, 1, 0.32);
  segGeo.translate(0, 0.5, 0);
  const mkSegMat = (hex: string) =>
    registry.track(new THREE.MeshStandardMaterial({ color: hex, emissive: hex, emissiveIntensity: 0.35, metalness: 0.55, roughness: 0.32 }));
  const zeroParams = new THREE.InstancedMesh(segGeo, mkSegMat('#f0a24a'), ZERO_COLUMNS);
  const zeroGrads = new THREE.InstancedMesh(segGeo, mkSegMat('#f5c542'), ZERO_COLUMNS);
  const zeroOpt = new THREE.InstancedMesh(segGeo, mkSegMat('#3b82f6'), ZERO_COLUMNS);
  for (const z of [zeroParams, zeroGrads, zeroOpt]) {
    z.castShadow = true;
    z.frustumCulled = false;
    scene.add(z);
  }

  // Contact shadows (Rule 4 grounding)
  const contactTex = registry.track(createContactShadowTexture(128));
  const contactMat = registry.track(
    new THREE.MeshBasicMaterial({ map: contactTex, transparent: true, depthWrite: false, opacity: 0.9 }),
  );
  const contactGeo = new THREE.PlaneGeometry(1, 1);
  contactGeo.rotateX(-Math.PI / 2);
  for (const [x, z, s] of [
    [SM_CENTER.x, SM_CENTER.z, 3.9],
    [HBM_CENTER.x, HBM_CENTER.z, 2.5],
    [zeroX, zeroZ0 + 1.9, 2.2],
  ] as const) {
    const c = new THREE.Mesh(contactGeo, contactMat);
    c.position.set(x, PLINTH_TOP + 0.006, z);
    c.scale.set(s, 1, s * (x === zeroX ? 2.4 : 1));
    c.renderOrder = 1;
    scene.add(c);
  }

  // Wave 21C Context-Authentic Silicon-Compute Robotics (Warp-Scheduler Matrix Arm, CUDA Monolith, HBM3e Optical Shuttles, SRAM Cooling Fins)
  const livingActors = buildLivingRooflineActors(registry);
  scene.add(livingActors.group);

  // State-driven rebuilders
  let lastCanopyKey = '';
  let currentSnapshot: ObservatorySnapshot | null = null;
  let tileOnFlash = true;
  let simTime = 0;

  const canopyHeightMax = tflopsToY(20000) - CANOPY_AXIS.yBase;

  const rebuildTube = (mesh: THREE.Mesh, pts: THREE.Vector3[], radius: number, segments: number) => {
    const curve = new THREE.CatmullRomCurve3(pts);
    const geo = new THREE.TubeGeometry(curve, segments, radius, 7, false);
    mesh.geometry.dispose();
    mesh.geometry = geo;
  };

  const rebuildCanopy = (snap: ObservatorySnapshot) => {
    const peak = snap.peakTflops;
    const bw = snap.hbmBwTbs;
    const keyStr = `${peak}|${bw}`;
    if (keyStr === lastCanopyKey) return;
    lastCanopyKey = keyStr;

    const heightAt = (x: number, z: number) => tflopsToY(canopyTflops(xToAi(x), zToBatch(z), peak, bw));

    for (let j = 0; j <= CANOPY_SEG_Z; j++) {
      const z = CANOPY_AXIS.zFront + (j / CANOPY_SEG_Z) * (CANOPY_AXIS.zBack - CANOPY_AXIS.zFront);
      const batch = zToBatch(z);
      const ridge = canopyRidgeAi(batch, peak, bw);
      for (let i = 0; i <= CANOPY_SEG_X; i++) {
        const x = CANOPY_AXIS.xMin + (i / CANOPY_SEG_X) * (CANOPY_AXIS.xMax - CANOPY_AXIS.xMin);
        const ai = xToAi(x);
        const y = heightAt(x, z);
        const v = j * (CANOPY_SEG_X + 1) + i;
        canopyPos[v * 3] = x;
        canopyPos[v * 3 + 1] = y;
        canopyPos[v * 3 + 2] = z;
        canopyRegime[v] = smoothstep(-0.35, 0.35, Math.log10(ai / ridge));
        canopyH01[v] = (y - CANOPY_AXIS.yBase) / canopyHeightMax;
      }
    }
    canopyGeo.attributes.position.needsUpdate = true;
    canopyGeo.attributes.aRegime.needsUpdate = true;
    canopyGeo.attributes.aHeight01.needsUpdate = true;
    canopyGeo.computeVertexNormals();
    canopyGeo.computeBoundingSphere();
    canopyGeo.computeBoundingBox();

    const writeCol = (col: number, x: number, z: number, y: number, u: number) => {
      const t = col * 2;
      skirtPos[t * 3] = x;
      skirtPos[t * 3 + 1] = y - 0.01;
      skirtPos[t * 3 + 2] = z;
      skirtPos[(t + 1) * 3] = x;
      skirtPos[(t + 1) * 3 + 1] = PLINTH_TOP;
      skirtPos[(t + 1) * 3 + 2] = z;
      skirtUv[t * 2] = u;
      skirtUv[t * 2 + 1] = y * 0.4;
      skirtUv[(t + 1) * 2] = u;
      skirtUv[(t + 1) * 2 + 1] = PLINTH_TOP * 0.4;
    };
    const [front, back, left, right] = skirtRuns;
    for (let i = 0; i <= CANOPY_SEG_X; i++) {
      const x = CANOPY_AXIS.xMin + (i / CANOPY_SEG_X) * (CANOPY_AXIS.xMax - CANOPY_AXIS.xMin);
      writeCol(front.start + i, x, CANOPY_AXIS.zFront, heightAt(x, CANOPY_AXIS.zFront), x * 0.4);
      writeCol(back.start + i, x, CANOPY_AXIS.zBack, heightAt(x, CANOPY_AXIS.zBack), x * 0.4);
    }
    for (let j = 0; j <= CANOPY_SEG_Z; j++) {
      const z = CANOPY_AXIS.zFront + (j / CANOPY_SEG_Z) * (CANOPY_AXIS.zBack - CANOPY_AXIS.zFront);
      writeCol(left.start + j, CANOPY_AXIS.xMin, z, heightAt(CANOPY_AXIS.xMin, z), z * 0.4);
      writeCol(right.start + j, CANOPY_AXIS.xMax, z, heightAt(CANOPY_AXIS.xMax, z), z * 0.4);
    }
    skirtGeo.attributes.position.needsUpdate = true;
    skirtGeo.attributes.uv.needsUpdate = true;
    skirtGeo.computeVertexNormals();
    skirtGeo.computeBoundingSphere();

    const frontPts: THREE.Vector3[] = [];
    const backPts: THREE.Vector3[] = [];
    for (let k = 0; k <= 48; k++) {
      const x = CANOPY_AXIS.xMin + (k / 48) * (CANOPY_AXIS.xMax - CANOPY_AXIS.xMin);
      frontPts.push(new THREE.Vector3(x, heightAt(x, CANOPY_AXIS.zFront) + 0.02, CANOPY_AXIS.zFront));
      backPts.push(new THREE.Vector3(x, heightAt(x, CANOPY_AXIS.zBack) + 0.02, CANOPY_AXIS.zBack));
    }
    rebuildTube(railFront, frontPts, 0.05, 140);
    rebuildTube(railBack, backPts, 0.045, 140);
    const spinePts: THREE.Vector3[] = [];
    for (let k = 0; k <= 16; k++) {
      const z = CANOPY_AXIS.zFront + (k / 16) * (CANOPY_AXIS.zBack - CANOPY_AXIS.zFront);
      const x = aiToX(canopyRidgeAi(zToBatch(z), peak, bw));
      spinePts.push(new THREE.Vector3(x, heightAt(x, z) + 0.04, z));
    }
    rebuildTube(ridgeSpine, spinePts, 0.055, 64);
    canopyMat.uniforms.uRidgeX.value = spinePts[8].x;
    skirtSideMat.uniforms.uRidgeX.value = spinePts[0].x;
  };

  const placeBeacon = (
    beacon: ReturnType<typeof makeBeacon>,
    ai: number,
    batch: number,
    peak: number,
    bw: number,
  ) => {
    const x = Math.min(CANOPY_AXIS.xMax - 0.3, aiToX(ai));
    const z = batchToZ(batch);
    const y = tflopsToY(canopyTflops(xToAi(x), batch, peak, bw));
    beacon.group.position.set(x, y + 0.42, z);
    beacon.group.userData.baseY = y + 0.42;
    beacon.pillar.position.set(x, PLINTH_TOP, z);
    beacon.pillar.scale.set(1, Math.max(0.1, y + 0.2 - PLINTH_TOP), 1);
    return x;
  };

  let lastLighting: LightingMode | null = null;
  const applyLighting = (mode: LightingMode) => {
    if (lastLighting === mode) return;
    lastLighting = mode;
    const flood = mode === 'cleanroom' ? 1 : 0;
    if (mode === 'cleanroom') {
      cleanroomEnv.applyToScene(scene);
      (scene.background as THREE.Color).copy(bgLight);
      fog.color.copy(bgLight);
      fog.near = 34;
      fog.far = 80;
      hemi.color.set(0xffffff);
      hemi.groundColor.set(0x9aa3ad);
      hemi.intensity = 1.0;
      key.color.set(0xffffff);
      key.intensity = 2.3;
      rim.intensity = 0.25;
      floorMat.color.set('#c3cad3');
    } else {
      obsidianEnv.applyToScene(scene);
      (scene.background as THREE.Color).copy(bgDark);
      fog.color.copy(bgDark);
      fog.near = 28;
      fog.far = 62;
      hemi.color.set(0x9fb3cc);
      hemi.groundColor.set(0x0b0d10);
      hemi.intensity = 0.4;
      key.color.set(0xffd6a8);
      key.intensity = 1.7;
      rim.intensity = 0.5;
      floorMat.color.set('#7d8794');
    }
    canopyMat.uniforms.uFlood.value = flood;
    skirtSideMat.uniforms.uFlood.value = flood;
    blockMat.uniforms.uFlood.value = flood;
    peMat.uniforms.uFlood.value = flood;
    housingMat.uniforms.uFlood.value = flood;
  };

  const syncState = (state: ObservatorySyncState) => {
    const snap = state.snapshot;
    currentSnapshot = snap;
    rebuildCanopy(snap);

    const decX = placeBeacon(decodeBeacon, snap.decodeAi, snap.batchSize, snap.peakTflops, snap.hbmBwTbs);
    const preX = placeBeacon(prefillBeacon, snap.prefillAi, snap.batchSize, snap.peakTflops, snap.hbmBwTbs);
    canopyMat.uniforms.uDecodeX.value = decX;
    canopyMat.uniforms.uPrefillX.value = preX;
    skirtSideMat.uniforms.uDecodeX.value = decX;
    skirtSideMat.uniforms.uPrefillX.value = preX;
    canopyMat.uniforms.uFragmentation.value = snap.pagedAttention ? 0 : Math.min(1, snap.fragmentationPct / 62);

    for (let i = 0; i < blockCount; i++) {
      stateAttr.setX(i, snap.blocks[i] ?? 0);
    }
    stateAttr.needsUpdate = true;
    blockMat.uniforms.uSelected.value = state.selectedBlock ?? -1;

    const phaseSpec = getRooflineActivityPhase(state.activityPhase ?? 'naive-gemm');
    const flash = snap.attention === 'flash3';
    tileOnFlash = flash;
    flashMat.uniforms.uIntensity.value = flash ? 1.15 : 0.22;
    flashMat.uniforms.uSpeed.value = flash ? 0.28 + phaseSpec.rig.tileSpeed * 0.45 : 0.14;
    naiveOutTube.visible = !flash;
    naiveBackTube.visible = !flash;
    scoreMatrix.visible = !flash;
    tileMat.color.set(flash ? phaseSpec.rig.tilePrimaryHex : '#ff3355');
    tileMat.emissive.set(flash ? phaseSpec.rig.tilePrimaryHex : '#ff3355');
    peMat.uniforms.uRate.value = Math.max(flash ? 0.85 : 0.3, phaseSpec.rig.smWaveRate);

    const zScale = 2.5 / Math.max(1, snap.zeroBaselineGb);
    const col = snap.zeroColumn;
    for (let k = 0; k < ZERO_COLUMNS; k++) {
      const z = zeroZ0 + k * zeroPitch;
      const hp = Math.max(0.02, col.paramsGb * zScale);
      const hg = Math.max(0.02, col.gradsGb * zScale);
      const ho = Math.max(0.02, col.optimizerGb * zScale);
      const base = PLINTH_TOP + 0.1;
      m4.makeScale(1, hp, 1).setPosition(zeroX, base, z);
      zeroParams.setMatrixAt(k, m4);
      m4.makeScale(1, hg, 1).setPosition(zeroX, base + hp, z);
      zeroGrads.setMatrixAt(k, m4);
      m4.makeScale(1, ho, 1).setPosition(zeroX, base + hp + hg, z);
      zeroOpt.setMatrixAt(k, m4);
    }
    zeroParams.instanceMatrix.needsUpdate = true;
    zeroGrads.instanceMatrix.needsUpdate = true;
    zeroOpt.instanceMatrix.needsUpdate = true;

    housingMat.uniforms.uCut.value = state.cutaway ? 1 : 0;
    housingMat.uniforms.uPlaneY.value = state.cutaway ? PLINTH_TOP + 0.46 : 10;
    housingCap.visible = !state.cutaway;

    applyLighting(state.lighting);
    livingActors.syncState(phaseSpec.id, snap, state.lighting);
  };

  const tilePos = new THREE.Vector3();
  const updateFrame = (dt: number, elapsed: number, paused: boolean) => {
    if (!paused) simTime += dt;
    const t = simTime;
    canopyMat.uniforms.uTime.value = t;
    blockMat.uniforms.uTime.value = t;
    peMat.uniforms.uTime.value = t;
    housingMat.uniforms.uTime.value = t;
    flashMat.uniforms.uTime.value = t;
    naiveOutMat.uniforms.uTime.value = t;
    naiveBackMat.uniforms.uTime.value = t;

    const speed = tileOnFlash ? 0.11 : 0.035;
    const curve = tileOnFlash ? flashCurve : naiveCurveOut;
    for (let k = 0; k < TILE_COUNT; k++) {
      const u = (k / TILE_COUNT + t * speed) % 1;
      curve.getPointAt(u, tilePos);
      m4.makeRotationY(u * Math.PI * 2).setPosition(tilePos.x, tilePos.y + 0.16, tilePos.z);
      tiles.setMatrixAt(k, m4);
    }
    tiles.instanceMatrix.needsUpdate = true;

    for (const b of [prefillBeacon, decodeBeacon]) {
      const baseY = (b.group.userData.baseY as number | undefined) ?? b.group.position.y;
      b.group.position.y = baseY + Math.sin(t * 1.6 + (b === prefillBeacon ? 0 : 1.7)) * 0.06;
      b.ring.rotation.z = t * 0.8;
    }

    livingActors.update(dt, elapsed, paused);
  };

  const pick = (raycaster: THREE.Raycaster): ObservatoryPick | null => {
    const actorHit = livingActors.pick(raycaster);
    if (actorHit) return { kind: actorHit };
    const blockHits = raycaster.intersectObject(blockMesh, false);
    if (blockHits.length > 0 && blockHits[0].instanceId !== undefined) {
      return { kind: 'block', index: blockHits[0].instanceId };
    }
    if (raycaster.intersectObject(prefillBeacon.orb, false).length > 0) return { kind: 'prefill' };
    if (raycaster.intersectObject(decodeBeacon.orb, false).length > 0) return { kind: 'decode' };
    if (raycaster.intersectObjects([housing, peArray], false).length > 0) return { kind: 'tensor-core' };
    if (raycaster.intersectObjects([hbmDies, logicDie, interposer], false).length > 0) return { kind: 'hbm' };
    return null;
  };

  const dispose = () => {
    currentSnapshot = null;
    livingActors.dispose();
    for (const g of [orbGeo, ringGeo, pillarGeo, segGeo, contactGeo, tickGeo]) g.dispose();
  };

  void currentSnapshot;

  return { scene, pick, syncState, updateFrame, dispose };
}
