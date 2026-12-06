import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import type { DisposableRegistry } from '../graphics';
import {
  CANOPY_AXIS,
  aiToX,
  canopyRidgeAi,
  canopyTflops,
  tflopsToY,
  type LightingMode,
  type ObservatorySnapshot,
} from '../engines/observatoryModel';
import {
  getRooflineActivityPhase,
  type EngineerPoseMode,
  type RooflineActivityPhaseId,
  type RooflineActivityPhaseSpec,
} from '../engines/rooflineActivityDirector';

const PLINTH_TOP = 0.5;
const HBM_CENTER = new THREE.Vector3(-7.1, PLINTH_TOP, -2.6);
const L2_CENTER = new THREE.Vector3(-0.9, PLINTH_TOP, -0.2);
const SM_CENTER = new THREE.Vector3(4.9, PLINTH_TOP, 2.35);

const DECK_POS = new THREE.Vector3(2.52, PLINTH_TOP + 0.015, 2.68);
const CONSOLE_POS = new THREE.Vector3(2.14, PLINTH_TOP + 0.03, 2.24);
const ENGINEER_POS = new THREE.Vector3(2.92, PLINTH_TOP + 0.03, 3.04);

const SHUTTLE_TOTAL = 18;
const BUS_SHUTTLE_COUNT = 12;
const RIDGE_SHUTTLE_COUNT = SHUTTLE_TOTAL - BUS_SHUTTLE_COUNT;
const HALO_ORBIT_COUNT = 8;

export interface LivingRooflineActorsController {
  readonly group: THREE.Group;
  syncState(
    phaseId: RooflineActivityPhaseId,
    snapshot: ObservatorySnapshot,
    lighting: LightingMode,
  ): void;
  update(dt: number, elapsedSec: number, paused: boolean): void;
  pick(raycaster: THREE.Raycaster): 'engineer' | 'console' | null;
  dispose(): void;
}

function expLerp(current: number, target: number, rate: number, dt: number): number {
  const alpha = 1 - Math.exp(-rate * dt);
  return current + (target - current) * alpha;
}

function drawConsoleScreen(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  phase: RooflineActivityPhaseSpec,
  snapshot: ObservatorySnapshot,
  isLight: boolean,
): void {
  const rig = phase.rig;
  ctx.fillStyle = isLight ? '#0c1524' : '#070b12';
  ctx.fillRect(0, 0, w, h);

  // Subtle diagnostic grid
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
  ctx.lineWidth = 1;
  for (let x = 24; x < w; x += 32) {
    ctx.beginPath();
    ctx.moveTo(x, 42);
    ctx.lineTo(x, h - 14);
    ctx.stroke();
  }
  for (let y = 52; y < h - 12; y += 28) {
    ctx.beginPath();
    ctx.moveTo(14, y);
    ctx.lineTo(w - 14, y);
    ctx.stroke();
  }

  // Top header bar
  ctx.fillStyle = 'rgba(15, 23, 42, 0.92)';
  ctx.fillRect(0, 0, w, 38);
  ctx.fillStyle = phase.accentHex;
  ctx.fillRect(0, 36, w, 3);

  // Status dot + title
  ctx.fillStyle = phase.accentHex;
  ctx.beginPath();
  ctx.arc(18, 19, 5, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = '#f1f5f9';
  ctx.font = 'bold 14px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
  ctx.fillText('CUDA // HBM3e ROOFLINE', 30, 24);

  // Phase badge on top right
  const badgeText = `P${phase.stepCode} ${phase.labelEn.toUpperCase()}`;
  ctx.font = 'bold 12px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
  const badgeW = Math.min(200, ctx.measureText(badgeText).width + 18);
  ctx.fillStyle = phase.accentHex;
  ctx.fillRect(w - badgeW - 12, 8, badgeW, 22);
  ctx.fillStyle = '#060a10';
  ctx.fillText(badgeText, w - badgeW - 3, 23);

  // Left half: Mini Log-Log Roofline Graph
  const gx = 18;
  const gy = 52;
  const gw = 232;
  const gh = 166;
  ctx.fillStyle = 'rgba(8, 13, 22, 0.92)';
  ctx.fillRect(gx, gy, gw, gh);
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(gx, gy, gw, gh);

  // Roofline ramp + plateau
  const ridgePx = gx + gw * 0.48;
  const plateauPy = gy + 36;
  const basePy = gy + gh - 20;

  ctx.strokeStyle = '#19e3a1';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(gx + 16, basePy);
  ctx.lineTo(ridgePx, plateauPy);
  ctx.stroke();

  ctx.strokeStyle = '#f0a24a';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(ridgePx, plateauPy);
  ctx.lineTo(gx + gw - 14, plateauPy);
  ctx.stroke();

  // Vertical ridge drop line
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = 'rgba(245, 197, 66, 0.55)';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(ridgePx, plateauPy);
  ctx.lineTo(ridgePx, basePy);
  ctx.stroke();
  ctx.setLineDash([]);

  // Operating dot position along roofline based on active phase
  const opProgress =
    phase.index === 0 ? 0.24 : phase.index === 1 ? 0.56 : phase.index === 2 ? 0.8 : 0.92;
  let opX: number;
  let opY: number;
  if (opProgress <= 0.48) {
    const f = opProgress / 0.48;
    opX = gx + 16 + (ridgePx - (gx + 16)) * f;
    opY = basePy + (plateauPy - basePy) * f;
  } else {
    const f = (opProgress - 0.48) / 0.52;
    opX = ridgePx + (gx + gw - 18 - ridgePx) * f;
    opY = plateauPy;
  }

  ctx.fillStyle = phase.accentHex;
  ctx.beginPath();
  ctx.arc(opX, opY, 11, 0, Math.PI * 2);
  ctx.globalAlpha = 0.28;
  ctx.fill();
  ctx.globalAlpha = 1;
  ctx.beginPath();
  ctx.arc(opX, opY, 5.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.fillStyle = '#94a3b8';
  ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
  ctx.fillText('MEM WALL', gx + 10, basePy + 13);
  ctx.fillText('COMPUTE RIDGE', gx + gw - 92, gy + 16);
  ctx.fillStyle = '#e2e8f0';
  ctx.fillText(
    `${snapshot.gpuLabel} · ${Math.round(snapshot.peakTflops)} TF`,
    gx + 10,
    gy + 16,
  );

  // Right half: Live Occupancy & Bandwidth Meters
  const rx = 266;
  const rw = w - rx - 16;
  const drawBar = (
    y: number,
    label: string,
    pct: number,
    valueStr: string,
    color: string,
  ) => {
    ctx.fillStyle = '#94a3b8';
    ctx.font = 'bold 11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
    ctx.fillText(label, rx, y);
    ctx.fillStyle = '#f8fafc';
    ctx.fillText(valueStr, rx + rw - ctx.measureText(valueStr).width, y);

    const barY = y + 7;
    ctx.fillStyle = '#141e2e';
    ctx.fillRect(rx, barY, rw, 15);
    ctx.fillStyle = color;
    ctx.fillRect(rx + 1, barY + 1, Math.max(4, ((rw - 2) * pct) / 100), 13);
  };

  drawBar(
    68,
    'SM TENSOR OCC',
    rig.smOccupancyPct,
    `${rig.smOccupancyPct}%`,
    rig.smOccupancyPct >= 80 ? '#19e3a1' : '#f59e0b',
  );
  drawBar(
    116,
    'L1 SRAM HIT',
    rig.sramHitPct,
    `${rig.sramHitPct}%`,
    rig.sramHitPct >= 80 ? '#22d3ee' : '#f59e0b',
  );
  drawBar(
    164,
    'HBM3e BUS LOAD',
    rig.hbmBandwidthPct,
    `${rig.hbmBandwidthPct}%`,
    rig.hbmBandwidthPct >= 85 ? '#f43f5e' : '#f0a24a',
  );

  // Bottom readout strip
  ctx.fillStyle = 'rgba(15, 23, 42, 0.9)';
  ctx.fillRect(18, h - 54, w - 36, 40);
  ctx.strokeStyle = phase.accentHex;
  ctx.lineWidth = 1.2;
  ctx.strokeRect(18, h - 54, w - 36, 40);

  ctx.fillStyle = phase.accentHex;
  ctx.font = 'bold 13px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
  ctx.fillText(phase.telemetryTagEn, 30, h - 30);

  const ioText = `HBM IO CUT: ${rig.hbmSavingsMultiplier.toFixed(1)}x  |  BW ${snapshot.hbmBwTbs.toFixed(1)} TB/s`;
  ctx.fillStyle = '#cbd5e1';
  ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
  ctx.fillText(ioText, w - 26 - ctx.measureText(ioText).width, h - 30);
}

export function buildLivingRooflineActors(
  registry: DisposableRegistry,
): LivingRooflineActorsController {
  const group = new THREE.Group();
  group.name = 'LivingRooflineActors';

  const trackGeo = <T extends THREE.BufferGeometry>(g: T): T => registry.track(g);
  const trackMat = <T extends THREE.Material>(m: T): T => registry.track(m);

  // Shared materials (ZERO PointLights — emissive surfaces + scene Hemisphere/Directional)
  const deckMetalMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#1b2433',
      metalness: 0.72,
      roughness: 0.34,
    }),
  );
  const brassTrimMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#e5a93c',
      emissive: '#f59e0b',
      emissiveIntensity: 0.32,
      metalness: 0.85,
      roughness: 0.24,
    }),
  );
  const deckLedMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#f59e0b',
      emissive: '#f59e0b',
      emissiveIntensity: 1.25,
      metalness: 0.2,
      roughness: 0.3,
    }),
  );

  // ============================================================================
  // 1. OBSERVATION DECK PAD & ILLUMINATED CUDA / HBM3e ROOFLINE CONSOLE
  // ============================================================================
  const deckPad = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(1.54, 0.04, 1.98, 2, 0.015)),
    deckMetalMat,
  );
  deckPad.position.copy(DECK_POS);
  deckPad.receiveShadow = true;
  group.add(deckPad);

  const deckRim = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(1.6, 0.022, 2.04, 1, 0.01)),
    deckLedMat,
  );
  deckRim.position.set(DECK_POS.x, DECK_POS.y - 0.008, DECK_POS.z);
  group.add(deckRim);

  const consoleGroup = new THREE.Group();
  consoleGroup.position.copy(CONSOLE_POS);
  consoleGroup.rotation.y = 0.26;
  group.add(consoleGroup);

  const consoleHitTargets: THREE.Object3D[] = [];

  const consolePedestal = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.86, 0.1, 0.56, 2, 0.025)),
    deckMetalMat,
  );
  consolePedestal.position.set(0, 0.05, 0);
  consolePedestal.castShadow = true;
  consolePedestal.receiveShadow = true;
  consoleGroup.add(consolePedestal);
  consoleHitTargets.push(consolePedestal);

  const strutGeo = trackGeo(new RoundedBoxGeometry(0.11, 0.78, 0.22, 1, 0.02));
  for (const sx of [-0.28, 0.28]) {
    const strut = new THREE.Mesh(strutGeo, deckMetalMat);
    strut.position.set(sx, 0.46, -0.05);
    strut.rotation.x = -0.08;
    strut.castShadow = true;
    consoleGroup.add(strut);
  }

  const consoleChassis = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.98, 0.11, 0.52, 2, 0.03)),
    deckMetalMat,
  );
  consoleChassis.position.set(0, 0.88, 0.02);
  consoleChassis.rotation.x = 0.16;
  consoleChassis.castShadow = true;
  consoleGroup.add(consoleChassis);
  consoleHitTargets.push(consoleChassis);

  const consoleTrimStrip = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(1.0, 0.024, 0.54, 1, 0.01)),
    brassTrimMat,
  );
  consoleTrimStrip.position.set(0, 0.835, 0.025);
  consoleTrimStrip.rotation.x = 0.16;
  consoleGroup.add(consoleTrimStrip);

  // Tactile illuminated key deck + encoder dial
  const keyDeckMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#0e1726',
      emissive: '#1e3a5f',
      emissiveIntensity: 0.55,
      roughness: 0.4,
      metalness: 0.45,
    }),
  );
  const keyDeck = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.62, 0.024, 0.24, 1, 0.008)),
    keyDeckMat,
  );
  keyDeck.position.set(-0.08, 0.942, 0.09);
  keyDeck.rotation.x = 0.16;
  consoleGroup.add(keyDeck);

  const dialKnob = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.055, 0.062, 0.045, 16)),
    brassTrimMat,
  );
  dialKnob.position.set(0.34, 0.952, 0.08);
  dialKnob.rotation.x = 0.16;
  consoleGroup.add(dialKnob);

  // Procedural CanvasTexture for crisp live CUDA / HBM3e screen
  const screenCanvas = document.createElement('canvas');
  screenCanvas.width = 512;
  screenCanvas.height = 288;
  const screenCtx = screenCanvas.getContext('2d');
  const screenTex = registry.track(new THREE.CanvasTexture(screenCanvas));
  screenTex.colorSpace = THREE.SRGBColorSpace;
  screenTex.minFilter = THREE.LinearFilter;
  screenTex.magFilter = THREE.LinearFilter;

  const monitorFrame = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(1.08, 0.64, 0.055, 2, 0.02)),
    deckMetalMat,
  );
  monitorFrame.position.set(0, 1.34, -0.13);
  monitorFrame.rotation.x = -0.18;
  monitorFrame.castShadow = true;
  consoleGroup.add(monitorFrame);
  consoleHitTargets.push(monitorFrame);

  const screenMat = trackMat(
    new THREE.MeshBasicMaterial({
      map: screenTex,
    }),
  );
  const mainScreen = new THREE.Mesh(trackGeo(new THREE.PlaneGeometry(1.0, 0.56)), screenMat);
  mainScreen.position.set(0, 1.34, -0.098);
  mainScreen.rotation.x = -0.18;
  consoleGroup.add(mainScreen);
  consoleHitTargets.push(mainScreen);

  // Glowing bezel accent bar along top of console monitor
  const monitorBeaconMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#f59e0b',
      emissive: '#f59e0b',
      emissiveIntensity: 1.5,
      roughness: 0.25,
      metalness: 0.3,
    }),
  );
  const monitorTopBar = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(1.02, 0.026, 0.062, 1, 0.01)),
    monitorBeaconMat,
  );
  monitorTopBar.position.set(0, 1.665, -0.19);
  monitorTopBar.rotation.x = -0.18;
  consoleGroup.add(monitorTopBar);

  // Auxiliary left-wing mini occupancy panel
  const wingFrame = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.34, 0.42, 0.04, 1, 0.015)),
    deckMetalMat,
  );
  wingFrame.position.set(-0.68, 1.31, -0.02);
  wingFrame.rotation.set(-0.16, 0.42, 0);
  consoleGroup.add(wingFrame);

  const wingGlassMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#19e3a1',
      emissive: '#19e3a1',
      emissiveIntensity: 0.9,
      transparent: true,
      opacity: 0.78,
      roughness: 0.2,
      metalness: 0.1,
    }),
  );
  const wingScreen = new THREE.Mesh(trackGeo(new THREE.PlaneGeometry(0.28, 0.34)), wingGlassMat);
  wingScreen.position.set(-0.67, 1.31, 0.004);
  wingScreen.rotation.set(-0.16, 0.42, 0);
  consoleGroup.add(wingScreen);

  // Floating holographic matrix-tile prism spinning subtly above console left-top corner (clear of engineer silhouette)
  const holoCubeGroup = new THREE.Group();
  holoCubeGroup.position.set(-0.66, 1.72, 0.04);
  consoleGroup.add(holoCubeGroup);
  const holoCubeMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#19e3a1',
      emissive: '#19e3a1',
      emissiveIntensity: 1.2,
      transparent: true,
      opacity: 0.75,
      roughness: 0.15,
      metalness: 0.25,
    }),
  );
  const holoCube = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.16, 0.16, 0.16, 1, 0.025)),
    holoCubeMat,
  );
  holoCubeGroup.add(holoCube);
  const holoRing = new THREE.Mesh(
    trackGeo(new THREE.TorusGeometry(0.16, 0.012, 8, 28)),
    brassTrimMat,
  );
  holoRing.rotation.x = Math.PI / 2.4;
  holoCubeGroup.add(holoRing);

  // ============================================================================
  // 2. SCULPTED 3D ML PERFORMANCE SYSTEMS ENGINEER
  //    (Open bright smiling face, 3D eyes/catchlights, arched brows, cobalt glasses,
  //     back-tilted hair NEVER covering face, dark slate jacket + emerald-gold GPU chip insignia)
  // ============================================================================
  const engineerRoot = new THREE.Group();
  engineerRoot.position.copy(ENGINEER_POS);
  engineerRoot.rotation.y = -0.24;
  group.add(engineerRoot);

  const engineerHitTargets: THREE.Object3D[] = [];

  const skinMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#f4c8a6',
      emissive: '#3e2215',
      emissiveIntensity: 0.18,
      roughness: 0.6,
      metalness: 0.04,
    }),
  );
  const cheekMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#eca394',
      emissive: '#4d1e18',
      emissiveIntensity: 0.12,
      roughness: 0.72,
      metalness: 0.02,
    }),
  );
  const hairMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#221c1a',
      roughness: 0.54,
      metalness: 0.14,
    }),
  );
  const jacketMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#243247',
      emissive: '#0c1421',
      emissiveIntensity: 0.22,
      roughness: 0.52,
      metalness: 0.18,
    }),
  );
  const lapelMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#324663',
      roughness: 0.45,
      metalness: 0.22,
    }),
  );
  const ivoryShirtMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#f8f4ea',
      emissive: '#29261f',
      emissiveIntensity: 0.14,
      roughness: 0.62,
      metalness: 0.04,
    }),
  );
  const trouserMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#253247',
      emissive: '#0c1320',
      emissiveIntensity: 0.25,
      roughness: 0.56,
      metalness: 0.14,
    }),
  );
  const shoeMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#334155',
      roughness: 0.4,
      metalness: 0.24,
    }),
  );
  const emeraldAccentMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#19e3a1',
      emissive: '#19e3a1',
      emissiveIntensity: 1.25,
      roughness: 0.25,
      metalness: 0.4,
    }),
  );
  const scleraMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#ffffff',
      emissive: '#e2e8f0',
      emissiveIntensity: 0.34,
      roughness: 0.18,
      metalness: 0.02,
    }),
  );
  const irisMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#1b2a41',
      roughness: 0.15,
      metalness: 0.1,
    }),
  );
  const pupilMat = trackMat(
    new THREE.MeshBasicMaterial({ color: '#05080f' }),
  );
  const catchlightMat = trackMat(
    new THREE.MeshBasicMaterial({ color: '#ffffff' }),
  );
  const browMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#2a1f1c',
      roughness: 0.6,
    }),
  );
  const smileMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#c95f56',
      emissive: '#591d19',
      emissiveIntensity: 0.25,
      roughness: 0.45,
    }),
  );
  const cobaltFrameMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#2563eb',
      emissive: '#3b82f6',
      emissiveIntensity: 0.48,
      metalness: 0.72,
      roughness: 0.24,
    }),
  );
  const lensGlassMat = trackMat(
    new THREE.MeshBasicMaterial({
      color: '#93c5fd',
      transparent: true,
      opacity: 0.14,
      depthWrite: false,
    }),
  );

  // Grounding contact shadow disc under engineer boots
  const engShadow = new THREE.Mesh(
    trackGeo(new THREE.CircleGeometry(0.42, 24)),
    trackMat(
      new THREE.MeshBasicMaterial({
        color: '#03060c',
        transparent: true,
        opacity: 0.55,
        depthWrite: false,
      }),
    ),
  );
  engShadow.rotation.x = -Math.PI / 2;
  engShadow.position.y = 0.005;
  engineerRoot.add(engShadow);

  // Legs & sneakers (confident slight contrapposto stance)
  const buildLeg = (side: -1 | 1, zOff: number) => {
    const legGroup = new THREE.Group();
    legGroup.position.set(side * 0.125, 0, zOff);

    const shoe = new THREE.Mesh(
      trackGeo(new RoundedBoxGeometry(0.13, 0.1, 0.25, 2, 0.035)),
      shoeMat,
    );
    shoe.position.set(0, 0.055, 0.045);
    shoe.castShadow = true;
    legGroup.add(shoe);

    const soleStrip = new THREE.Mesh(
      trackGeo(new RoundedBoxGeometry(0.136, 0.022, 0.255, 1, 0.008)),
      emeraldAccentMat,
    );
    soleStrip.position.set(0, 0.018, 0.045);
    legGroup.add(soleStrip);

    const calf = new THREE.Mesh(
      trackGeo(new THREE.CylinderGeometry(0.068, 0.054, 0.45, 14)),
      trouserMat,
    );
    calf.position.set(0, 0.31, 0);
    calf.castShadow = true;
    legGroup.add(calf);

    const thigh = new THREE.Mesh(
      trackGeo(new THREE.CylinderGeometry(0.086, 0.07, 0.46, 14)),
      trouserMat,
    );
    thigh.position.set(0, 0.74, 0);
    thigh.castShadow = true;
    legGroup.add(thigh);

    engineerRoot.add(legGroup);
    engineerHitTargets.push(thigh, calf);
  };
  buildLeg(-1, -0.02);
  buildLeg(1, 0.04);

  // Pelvis / Belt
  const pelvis = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.42, 0.18, 0.24, 2, 0.06)),
    trouserMat,
  );
  pelvis.position.set(0, 0.99, 0.01);
  pelvis.castShadow = true;
  engineerRoot.add(pelvis);

  const beltBuckle = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.08, 0.045, 0.03, 1, 0.008)),
    brassTrimMat,
  );
  beltBuckle.position.set(0, 1.04, 0.125);
  engineerRoot.add(beltBuckle);

  // Upper Body Group (breathing + slight torso pivot)
  const upperBody = new THREE.Group();
  upperBody.position.set(0, 1.06, 0.01);
  engineerRoot.add(upperBody);

  // Ivory shirt core (visible in V-neck and front placket)
  const shirtCore = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.36, 0.52, 0.22, 2, 0.06)),
    ivoryShirtMat,
  );
  shirtCore.position.set(0, 0.28, 0.025);
  shirtCore.castShadow = true;
  upperBody.add(shirtCore);
  engineerHitTargets.push(shirtCore);

  // Sculpted dark-slate engineering jacket shell (back + left/right open panels)
  const jacketBack = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.48, 0.56, 0.18, 2, 0.06)),
    jacketMat,
  );
  jacketBack.position.set(0, 0.27, -0.035);
  jacketBack.castShadow = true;
  upperBody.add(jacketBack);
  engineerHitTargets.push(jacketBack);

  const sidePanelGeo = trackGeo(new RoundedBoxGeometry(0.19, 0.55, 0.23, 2, 0.05));
  const leftJacketPanel = new THREE.Mesh(sidePanelGeo, jacketMat);
  leftJacketPanel.position.set(-0.155, 0.265, 0.028);
  leftJacketPanel.castShadow = true;
  upperBody.add(leftJacketPanel);

  const rightJacketPanel = new THREE.Mesh(sidePanelGeo, jacketMat);
  rightJacketPanel.position.set(0.155, 0.265, 0.028);
  rightJacketPanel.castShadow = true;
  upperBody.add(rightJacketPanel);

  // Tailored collar lapels framing the ivory shirt
  const lapelGeo = trackGeo(new RoundedBoxGeometry(0.075, 0.28, 0.04, 1, 0.012));
  const leftLapel = new THREE.Mesh(lapelGeo, lapelMat);
  leftLapel.position.set(-0.085, 0.4, 0.132);
  leftLapel.rotation.z = -0.22;
  upperBody.add(leftLapel);

  const rightLapel = new THREE.Mesh(lapelGeo, lapelMat);
  rightLapel.position.set(0.085, 0.4, 0.132);
  rightLapel.rotation.z = 0.22;
  upperBody.add(rightLapel);

  // Emerald-Gold GPU Chip Insignia pinned on left breast (viewer's right, +X)
  const insigniaGroup = new THREE.Group();
  insigniaGroup.position.set(0.145, 0.37, 0.148);
  upperBody.add(insigniaGroup);

  const chipGoldFrame = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.086, 0.086, 0.018, 1, 0.008)),
    brassTrimMat,
  );
  insigniaGroup.add(chipGoldFrame);

  const chipEmeraldCore = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.05, 0.05, 0.022, 1, 0.006)),
    emeraldAccentMat,
  );
  chipEmeraldCore.position.z = 0.004;
  insigniaGroup.add(chipEmeraldCore);

  // Shoulder caps
  const shoulderGeo = trackGeo(new THREE.SphereGeometry(0.105, 16, 12));
  for (const sx of [-0.255, 0.255]) {
    const cap = new THREE.Mesh(shoulderGeo, jacketMat);
    cap.position.set(sx, 0.49, 0.01);
    upperBody.add(cap);
  }

  // Neck
  const neck = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.068, 0.078, 0.14, 14)),
    skinMat,
  );
  neck.position.set(0, 0.6, 0.01);
  upperBody.add(neck);

  // Head Group (open bright smiling face on +Z!)
  const headGroup = new THREE.Group();
  headGroup.position.set(0, 0.81, 0.015);
  upperBody.add(headGroup);

  const headMesh = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.215, 24, 18)), skinMat);
  headMesh.scale.set(0.94, 1.06, 0.96);
  headMesh.castShadow = true;
  headGroup.add(headMesh);
  engineerHitTargets.push(headMesh);

  // Sculpted ears
  const earGeo = trackGeo(new THREE.SphereGeometry(0.04, 12, 10));
  for (const sx of [-1, 1]) {
    const ear = new THREE.Mesh(earGeo, skinMat);
    ear.position.set(sx * 0.198, -0.006, -0.015);
    ear.scale.set(0.58, 1.12, 0.72);
    headGroup.add(ear);
  }

  // BACK-TILTED HAIR (CRITICAL: thetaLength = 0.46*PI <= 0.5*PI, rotation.x = -0.58, z = -0.085)
  // Leaves 100% of forehead, eyebrows, eyes, glasses, nose & smile OPEN and BRIGHT!
  const hairDome = new THREE.Mesh(
    trackGeo(new THREE.SphereGeometry(0.228, 24, 16, 0, Math.PI * 2, 0, Math.PI * 0.46)),
    hairMat,
  );
  hairDome.scale.set(0.98, 1.04, 1.04);
  hairDome.rotation.x = -0.58;
  hairDome.position.set(0, 0.034, -0.085);
  hairDome.castShadow = true;
  headGroup.add(hairDome);

  // Back nape / swept crown volume strictly behind z < -0.07
  const hairBackVolume = new THREE.Mesh(
    trackGeo(new THREE.SphereGeometry(0.165, 18, 14)),
    hairMat,
  );
  hairBackVolume.scale.set(1.06, 0.96, 0.78);
  hairBackVolume.position.set(0, -0.025, -0.145);
  headGroup.add(hairBackVolume);

  const sideLockGeo = trackGeo(new THREE.SphereGeometry(0.068, 12, 10));
  for (const sx of [-1, 1]) {
    const lock = new THREE.Mesh(sideLockGeo, hairMat);
    lock.scale.set(0.65, 1.32, 0.85);
    lock.position.set(sx * 0.176, 0.032, -0.082);
    headGroup.add(lock);
  }

  // 3D Expressive Eyes (sclera + iris + pupil + crisp white catchlight)
  const eyeGroups: THREE.Group[] = [];
  const scleraGeo = trackGeo(new THREE.SphereGeometry(0.034, 16, 12));
  const irisGeo = trackGeo(new THREE.SphereGeometry(0.021, 14, 10));
  const pupilGeo = trackGeo(new THREE.SphereGeometry(0.012, 12, 10));
  const catchGeo = trackGeo(new THREE.SphereGeometry(0.0082, 10, 8));

  for (const sx of [-1, 1]) {
    const eye = new THREE.Group();
    eye.position.set(sx * 0.072, 0.024, 0.186);

    const sclera = new THREE.Mesh(scleraGeo, scleraMat);
    sclera.scale.set(1.06, 0.92, 0.54);
    eye.add(sclera);

    const iris = new THREE.Mesh(irisGeo, irisMat);
    iris.scale.set(1.0, 1.0, 0.56);
    iris.position.set(0, 0, 0.013);
    eye.add(iris);

    const pupil = new THREE.Mesh(pupilGeo, pupilMat);
    pupil.scale.set(1.0, 1.0, 0.55);
    pupil.position.set(0, 0, 0.019);
    eye.add(pupil);

    const catchlight = new THREE.Mesh(catchGeo, catchlightMat);
    catchlight.position.set(0.008, 0.009, 0.023);
    eye.add(catchlight);

    headGroup.add(eye);
    eyeGroups.push(eye);
  }

  // Arched Eyebrows (animated expressively per phase)
  const browGeo = trackGeo(new THREE.TorusGeometry(0.044, 0.0085, 6, 12, Math.PI * 0.62));
  const leftBrow = new THREE.Mesh(browGeo, browMat);
  leftBrow.position.set(-0.072, 0.056, 0.194);
  leftBrow.rotation.z = Math.PI * 0.19;
  headGroup.add(leftBrow);

  const rightBrow = new THREE.Mesh(browGeo, browMat);
  rightBrow.position.set(0.072, 0.056, 0.194);
  rightBrow.rotation.z = Math.PI * 0.19;
  headGroup.add(rightBrow);

  // Sleek Cobalt Glasses (open thin rims framing eyes without blocking pupils)
  const glassesGroup = new THREE.Group();
  glassesGroup.position.set(0, 0.024, 0.214);
  headGroup.add(glassesGroup);

  const rimGeo = trackGeo(new THREE.TorusGeometry(0.054, 0.0072, 8, 22));
  const lensGeo = trackGeo(new THREE.CircleGeometry(0.05, 18));
  const templeGeo = trackGeo(new THREE.CylinderGeometry(0.005, 0.005, 0.22, 6));
  templeGeo.rotateX(Math.PI / 2);

  for (const sx of [-1, 1]) {
    const frameRim = new THREE.Mesh(rimGeo, cobaltFrameMat);
    frameRim.position.set(sx * 0.075, 0, 0);
    frameRim.scale.set(1.16, 0.84, 1);
    glassesGroup.add(frameRim);

    const lens = new THREE.Mesh(lensGeo, lensGlassMat);
    lens.position.set(sx * 0.075, 0, -0.002);
    lens.scale.set(1.12, 0.8, 1);
    glassesGroup.add(lens);

    const temple = new THREE.Mesh(templeGeo, cobaltFrameMat);
    temple.position.set(sx * 0.145, 0.008, -0.11);
    temple.rotation.y = sx * -0.14;
    glassesGroup.add(temple);
  }

  const noseBridge = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.0055, 0.0055, 0.036, 6)),
    cobaltFrameMat,
  );
  noseBridge.rotation.z = Math.PI / 2;
  noseBridge.position.set(0, 0.006, 0.004);
  glassesGroup.add(noseBridge);

  // Sculpted Nose, Warm Cheeks & Open Smiling Mouth
  const nose = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.022, 12, 10)), skinMat);
  nose.scale.set(0.85, 1.15, 0.95);
  nose.position.set(0, -0.018, 0.208);
  headGroup.add(nose);

  const cheekGeo = trackGeo(new THREE.SphereGeometry(0.032, 10, 8));
  for (const sx of [-1, 1]) {
    const cheek = new THREE.Mesh(cheekGeo, cheekMat);
    cheek.scale.set(1.2, 0.72, 0.35);
    cheek.position.set(sx * 0.102, -0.036, 0.168);
    headGroup.add(cheek);
  }

  const smileArc = new THREE.Mesh(
    trackGeo(new THREE.TorusGeometry(0.048, 0.0095, 8, 18, Math.PI * 0.78)),
    smileMat,
  );
  smileArc.position.set(0, -0.056, 0.19);
  smileArc.rotation.z = Math.PI * 1.11;
  headGroup.add(smileArc);

  // Articulated Arms & Hands
  const buildArm = (side: -1 | 1) => {
    const shoulder = new THREE.Group();
    shoulder.position.set(side * 0.272, 0.49, 0.015);
    upperBody.add(shoulder);

    const upperArm = new THREE.Mesh(
      trackGeo(new THREE.CylinderGeometry(0.064, 0.054, 0.31, 12)),
      jacketMat,
    );
    upperArm.position.set(0, -0.15, 0);
    upperArm.castShadow = true;
    shoulder.add(upperArm);

    const elbow = new THREE.Group();
    elbow.position.set(0, -0.3, 0);
    shoulder.add(elbow);

    const elbowCap = new THREE.Mesh(
      trackGeo(new THREE.SphereGeometry(0.056, 12, 10)),
      jacketMat,
    );
    elbow.add(elbowCap);

    const forearm = new THREE.Mesh(
      trackGeo(new THREE.CylinderGeometry(0.052, 0.043, 0.27, 12)),
      jacketMat,
    );
    forearm.position.set(0, -0.135, 0);
    forearm.castShadow = true;
    elbow.add(forearm);

    const cuff = new THREE.Mesh(
      trackGeo(new THREE.CylinderGeometry(0.046, 0.045, 0.032, 12)),
      emeraldAccentMat,
    );
    cuff.position.set(0, -0.265, 0);
    elbow.add(cuff);

    const hand = new THREE.Mesh(
      trackGeo(new RoundedBoxGeometry(0.068, 0.095, 0.045, 2, 0.018)),
      skinMat,
    );
    hand.position.set(0, -0.33, 0.012);
    elbow.add(hand);

    return { shoulder, elbow };
  };

  const leftArm = buildArm(-1);
  const rightArm = buildArm(1);

  // ============================================================================
  // 3. GOLDEN HIGH-BANDWIDTH MEMORY BUS LANES & GEMM TENSOR-TILE SHUTTLES
  // ============================================================================
  const busCurveA = new THREE.CatmullRomCurve3([
    new THREE.Vector3(HBM_CENTER.x + 0.55, PLINTH_TOP + 0.34, HBM_CENTER.z + 0.72),
    new THREE.Vector3(-5.95, PLINTH_TOP + 0.16, -0.45),
    new THREE.Vector3(-3.2, PLINTH_TOP + 0.14, -0.32),
    new THREE.Vector3(L2_CENTER.x, PLINTH_TOP + 0.24, L2_CENTER.z),
    new THREE.Vector3(1.65, PLINTH_TOP + 0.16, -0.08),
    new THREE.Vector3(3.38, PLINTH_TOP + 0.24, 0.85),
    new THREE.Vector3(SM_CENTER.x - 1.18, PLINTH_TOP + 0.42, SM_CENTER.z - 0.65),
  ]);
  const busCurveB = new THREE.CatmullRomCurve3([
    new THREE.Vector3(HBM_CENTER.x + 0.78, PLINTH_TOP + 0.34, HBM_CENTER.z + 0.5),
    new THREE.Vector3(-5.7, PLINTH_TOP + 0.16, -0.7),
    new THREE.Vector3(-3.1, PLINTH_TOP + 0.14, -0.56),
    new THREE.Vector3(L2_CENTER.x + 0.15, PLINTH_TOP + 0.24, L2_CENTER.z - 0.24),
    new THREE.Vector3(1.85, PLINTH_TOP + 0.16, -0.3),
    new THREE.Vector3(3.65, PLINTH_TOP + 0.24, 0.65),
    new THREE.Vector3(SM_CENTER.x - 0.9, PLINTH_TOP + 0.42, SM_CENTER.z - 0.92),
  ]);

  // Ascending compute-ridge feed curve arcing cleanly IN FRONT of the right roofline flank
  let ridgeAscentCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(SM_CENTER.x - 0.1, PLINTH_TOP + 1.55, SM_CENTER.z - 0.55),
    new THREE.Vector3(4.55, PLINTH_TOP + 2.85, 0.75),
    new THREE.Vector3(3.35, PLINTH_TOP + 4.35, -0.35),
    new THREE.Vector3(1.8, PLINTH_TOP + 5.45, -1.9),
  ]);

  const goldBusMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#f5b942',
      emissive: '#f59e0b',
      emissiveIntensity: 0.72,
      metalness: 0.82,
      roughness: 0.24,
    }),
  );
  const busTubeA = new THREE.Mesh(
    trackGeo(new THREE.TubeGeometry(busCurveA, 92, 0.042, 7, false)),
    goldBusMat,
  );
  const busTubeB = new THREE.Mesh(
    trackGeo(new THREE.TubeGeometry(busCurveB, 92, 0.038, 7, false)),
    goldBusMat,
  );
  group.add(busTubeA, busTubeB);

  const ridgeArchMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#19e3a1',
      emissive: '#19e3a1',
      emissiveIntensity: 0.95,
      transparent: true,
      opacity: 0.62,
      roughness: 0.25,
      metalness: 0.35,
    }),
  );
  const ridgeArchMesh = new THREE.Mesh(
    new THREE.TubeGeometry(ridgeAscentCurve, 64, 0.062, 8, false),
    ridgeArchMat,
  );
  ridgeArchMesh.userData.tvtHeroTarget = true;
  group.add(ridgeArchMesh);

  // 18 Animated GEMM Tensor-Tile Shuttles (outer metallic tile + glowing FP8/BF16 matrix core)
  const shuttleOuterGeo = trackGeo(new RoundedBoxGeometry(0.36, 0.125, 0.36, 1, 0.025));
  const shuttleOuterMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#19e3a1',
      emissive: '#19e3a1',
      emissiveIntensity: 1.05,
      metalness: 0.55,
      roughness: 0.24,
    }),
  );
  const shuttleOuterMesh = new THREE.InstancedMesh(
    shuttleOuterGeo,
    shuttleOuterMat,
    SHUTTLE_TOTAL,
  );
  shuttleOuterMesh.frustumCulled = false;
  group.add(shuttleOuterMesh);

  const shuttleCoreGeo = trackGeo(new RoundedBoxGeometry(0.18, 0.145, 0.18, 1, 0.02));
  const shuttleCoreMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#fde047',
      emissive: '#fde047',
      emissiveIntensity: 1.45,
      metalness: 0.35,
      roughness: 0.18,
    }),
  );
  const shuttleCoreMesh = new THREE.InstancedMesh(
    shuttleCoreGeo,
    shuttleCoreMat,
    SHUTTLE_TOTAL,
  );
  shuttleCoreMesh.frustumCulled = false;
  group.add(shuttleCoreMesh);

  // ============================================================================
  // 4. MEMORY-WALL WARNING HALO, FLASHATTENTION TILING HALO & PEAK RIDGE CROWN
  // ============================================================================

  // 4A. Crisp Amber Memory-Wall Bottleneck Warning Rings (HBM3e bank + Memory Slope)
  const memoryWallGroup = new THREE.Group();
  group.add(memoryWallGroup);

  const amberRingMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#f59e0b',
      emissive: '#ff6b1a',
      emissiveIntensity: 1.6,
      metalness: 0.45,
      roughness: 0.25,
      transparent: true,
      opacity: 0.92,
    }),
  );
  const amberAuraMat = trackMat(
    new THREE.MeshBasicMaterial({
      color: '#f59e0b',
      transparent: true,
      opacity: 0.32,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    }),
  );

  const hbmWallHalo = new THREE.Group();
  hbmWallHalo.position.set(HBM_CENTER.x, PLINTH_TOP + 1.52, HBM_CENTER.z);
  memoryWallGroup.add(hbmWallHalo);

  const hbmRingA = new THREE.Mesh(
    trackGeo(new THREE.TorusGeometry(1.18, 0.048, 8, 44)),
    amberRingMat,
  );
  hbmRingA.rotation.x = Math.PI / 2;
  hbmWallHalo.add(hbmRingA);

  const hbmRingB = new THREE.Mesh(
    trackGeo(new THREE.TorusGeometry(1.42, 0.026, 8, 44)),
    amberAuraMat,
  );
  hbmRingB.rotation.x = Math.PI / 2;
  hbmWallHalo.add(hbmRingB);

  // Horizontal amber memory-bus choke warning ring positioned cleanly in front of HBM corridor (zero wall clipping!)
  const slopeWallRing = new THREE.Mesh(
    trackGeo(new THREE.TorusGeometry(0.76, 0.044, 8, 36)),
    amberRingMat,
  );
  slopeWallRing.position.set(-5.35, PLINTH_TOP + 0.56, -0.42);
  slopeWallRing.rotation.set(Math.PI / 2, 0, 0);
  memoryWallGroup.add(slopeWallRing);

  // 4B. FlashAttention L1 SRAM Tiling Halo (hovering clearly above Tensor-Core SM & L2 SRAM)
  const tilingHaloGroup = new THREE.Group();
  tilingHaloGroup.position.set(SM_CENTER.x, PLINTH_TOP + 1.66, SM_CENTER.z);
  group.add(tilingHaloGroup);

  const haloEmeraldMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#19e3a1',
      emissive: '#19e3a1',
      emissiveIntensity: 1.75,
      metalness: 0.36,
      roughness: 0.2,
      transparent: true,
      opacity: 0.96,
    }),
  );
  const haloGoldMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#fbbf24',
      emissive: '#f59e0b',
      emissiveIntensity: 1.25,
      metalness: 0.72,
      roughness: 0.2,
      transparent: true,
      opacity: 0.92,
    }),
  );

  const smHaloOuter = new THREE.Mesh(
    trackGeo(new THREE.TorusGeometry(1.78, 0.068, 10, 56)),
    haloEmeraldMat,
  );
  smHaloOuter.rotation.x = Math.PI / 2;
  tilingHaloGroup.add(smHaloOuter);

  const smHaloInner = new THREE.Mesh(
    trackGeo(new THREE.TorusGeometry(1.44, 0.042, 8, 48)),
    haloGoldMat,
  );
  smHaloInner.rotation.set(Math.PI / 2 + 0.16, 0, 0);
  tilingHaloGroup.add(smHaloInner);

  const orbitTileGeo = trackGeo(new RoundedBoxGeometry(0.22, 0.11, 0.22, 1, 0.02));
  const haloOrbitTiles = new THREE.InstancedMesh(
    orbitTileGeo,
    haloEmeraldMat,
    HALO_ORBIT_COUNT,
  );
  haloOrbitTiles.frustumCulled = false;
  tilingHaloGroup.add(haloOrbitTiles);

  // L2 SRAM Bridge Ring
  const l2HaloRing = new THREE.Mesh(
    trackGeo(new THREE.TorusGeometry(0.94, 0.048, 8, 36)),
    haloEmeraldMat,
  );
  l2HaloRing.position.set(L2_CENTER.x, PLINTH_TOP + 0.44, L2_CENTER.z);
  l2HaloRing.rotation.x = Math.PI / 2;
  group.add(l2HaloRing);

  // 4C. Compute-Bound Peak TFLOPS Ridge Crown (hovers majestically above Roofline crest)
  const ridgeCrownGroup = new THREE.Group();
  ridgeCrownGroup.position.set(1.6, 5.9, -2.5);
  group.add(ridgeCrownGroup);

  const crownPrimaryMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#19e3a1',
      emissive: '#19e3a1',
      emissiveIntensity: 1.85,
      metalness: 0.35,
      roughness: 0.18,
      transparent: true,
      opacity: 0.96,
    }),
  );
  const crownAuraMat = trackMat(
    new THREE.MeshBasicMaterial({
      color: '#19e3a1',
      transparent: true,
      opacity: 0.3,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    }),
  );

  const crownMainRing = new THREE.Mesh(
    trackGeo(new THREE.TorusGeometry(1.46, 0.068, 10, 56)),
    crownPrimaryMat,
  );
  crownMainRing.rotation.x = Math.PI / 2;
  crownMainRing.userData.tvtHeroTarget = true;
  ridgeCrownGroup.add(crownMainRing);

  const crownGoldOrbit = new THREE.Mesh(
    trackGeo(new THREE.TorusGeometry(1.74, 0.04, 8, 56)),
    haloGoldMat,
  );
  crownGoldOrbit.rotation.set(Math.PI / 2 + 0.2, 0, 0);
  crownGoldOrbit.userData.tvtHeroTarget = true;
  ridgeCrownGroup.add(crownGoldOrbit);

  const crownAuraRing = new THREE.Mesh(
    trackGeo(new THREE.RingGeometry(1.0, 1.88, 48)),
    crownAuraMat,
  );
  crownAuraRing.rotation.x = -Math.PI / 2;
  crownAuraRing.userData.tvtHeroTarget = true;
  ridgeCrownGroup.add(crownAuraRing);

  // 6 Sculpted Crown Prongs / Chevrons around rim
  const prongGeo = trackGeo(new THREE.ConeGeometry(0.095, 0.36, 4));
  const crownProngs = new THREE.Group();
  ridgeCrownGroup.add(crownProngs);
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * Math.PI * 2;
    const prong = new THREE.Mesh(prongGeo, i % 2 === 0 ? crownPrimaryMat : haloGoldMat);
    prong.position.set(Math.cos(a) * 1.46, 0.22, Math.sin(a) * 1.46);
    prong.rotation.y = -a;
    prong.userData.tvtHeroTarget = true;
    crownProngs.add(prong);
  }

  // ============================================================================
  // CHOREOGRAPHY STATE & PRE-ALLOCATED SCRATCH OBJECTS (ZERO LOOP ALLOCATIONS!)
  // ============================================================================
  let activePhase = getRooflineActivityPhase('naive-gemm');
  let lastPhaseId: RooflineActivityPhaseId | null = null;
  let lastScreenKey = '';
  let lastRidgeKey = '';
  let ridgeTargetX = 1.6;
  let ridgeTargetY = 4.9;
  let simTime = 0;

  // Smoothly interpolated live rig parameters
  const live = {
    tileSpeed: activePhase.rig.tileSpeed,
    busGlow: activePhase.rig.busGlow,
    memoryWallPulse: activePhase.rig.memoryWallPulse,
    tilingHalo: activePhase.rig.tilingHaloIntensity,
    ridgeCrown: activePhase.rig.ridgeCrownIntensity,
    ridgeElev: activePhase.rig.ridgeCrownElevation,
    ridgeSurge: activePhase.rig.ridgeSurgeIntensity,
  };

  // Pre-allocated scratch math objects
  const scratchPos = new THREE.Vector3();
  const scratchTan = new THREE.Vector3();
  const scratchUp = new THREE.Vector3(0, 1, 0);
  const scratchMat = new THREE.Matrix4();
  const scratchQuat = new THREE.Quaternion();
  const scratchScale = new THREE.Vector3(1, 1, 1);
  const scratchTargetColor = new THREE.Color();
  const scratchCoreColor = new THREE.Color();
  const scratchCrownColor = new THREE.Color();
  const scratchZeroScale = new THREE.Vector3(0.0001, 0.0001, 0.0001);

  const rebuildRidgeArch = (rx: number, ry: number) => {
    const key = `${rx.toFixed(2)}|${ry.toFixed(2)}`;
    if (key === lastRidgeKey) return;
    lastRidgeKey = key;
    ridgeTargetX = rx;
    ridgeTargetY = ry;

    const crownX = Math.min(CANOPY_AXIS.xMax - 2.1, ridgeTargetX + 0.15);
    ridgeAscentCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(SM_CENTER.x - 0.1, PLINTH_TOP + 1.6, SM_CENTER.z - 0.5),
      new THREE.Vector3(SM_CENTER.x - 0.55, Math.max(ry * 0.68, 2.9), 0.72),
      new THREE.Vector3((SM_CENTER.x + crownX) * 0.55, Math.max(ry + 0.05, 4.1), -0.35),
      new THREE.Vector3(crownX, ry + 0.42, -2.35),
    ]);
    const nextGeo = new THREE.TubeGeometry(ridgeAscentCurve, 64, 0.062, 8, false);
    ridgeArchMesh.geometry.dispose();
    ridgeArchMesh.geometry = nextGeo;
  };

  // Pose targets helper (mutates pivots cleanly without allocations)
  const applyEngineerPose = (
    pose: EngineerPoseMode,
    t: number,
    dt: number,
    immediate = false,
  ) => {
    const breath = Math.sin(t * 2.1);
    upperBody.position.y = 1.06 + breath * 0.012;
    upperBody.scale.set(1 + breath * 0.008, 1, 1 + breath * 0.012);

    // Natural eye blink every ~3.9 seconds
    const blinkCycle = t % 3.9;
    const blinkScaleY =
      blinkCycle > 3.74 && blinkCycle < 3.88
        ? Math.max(0.12, Math.abs(Math.cos(((blinkCycle - 3.74) / 0.14) * Math.PI)))
        : 1.0;
    eyeGroups[0].scale.y = blinkScaleY;
    eyeGroups[1].scale.y = blinkScaleY;

    let bodyYaw = -0.22;
    let headYaw = 0.14;
    let headPitch = -0.05;
    let headRoll = 0.0;
    let browLift = 0.058;

    let lShX = -0.58;
    let lShZ = -0.18;
    let lElX = -0.75;

    let rShX = -0.45;
    let rShZ = 0.18;
    let rElX = -0.85;

    if (pose === 'inspect-stall') {
      // Leaning slightly toward CUDA console: left arm operating console controls, right hand relaxed outward inspecting stalls
      bodyYaw = -0.28;
      headYaw = -0.06 + Math.sin(t * 1.1) * 0.12;
      headPitch = 0.06 + Math.sin(t * 1.7) * 0.03;
      headRoll = 0.03;
      browLift = 0.052;
      lShX = -0.78 + Math.sin(t * 3.4) * 0.05;
      lShZ = -0.34;
      lElX = -0.62 + Math.cos(t * 4.2) * 0.06;
      rShX = -0.32;
      rShZ = 0.34;
      rElX = -0.95 + Math.sin(t * 1.4) * 0.05;
    } else if (pose === 'point-sram') {
      // Expressive presenter gesture: left arm on console, right arm sweeps OPEN OUTWARD (+Z) & UPWARD toward emerald SRAM Halo & soaring tiles!
      bodyYaw = -0.12;
      headYaw = 0.18 + Math.sin(t * 1.3) * 0.1;
      headPitch = -0.08 + Math.sin(t * 1.8) * 0.03;
      browLift = 0.066;
      lShX = -0.72 + Math.sin(t * 2.5) * 0.04;
      lShZ = -0.32;
      lElX = -0.62;
      rShX = -0.58 + Math.sin(t * 2.2) * 0.08;
      rShZ = 1.24 + Math.cos(t * 1.7) * 0.07;
      rElX = -0.28 + Math.sin(t * 2.2) * 0.06;
    } else if (pose === 'surge-ridge') {
      // Dynamic presenter pose pointing proudly high outward (+Z) toward the blazing cyan-gold Compute Ridge!
      bodyYaw = -0.06;
      headYaw = 0.16 + Math.sin(t * 1.6) * 0.12;
      headPitch = -0.15 + Math.sin(t * 2.0) * 0.04;
      browLift = 0.068;
      lShX = -0.78 + Math.sin(t * 3.0) * 0.06;
      lShZ = -0.36;
      lElX = -0.68;
      rShX = -0.75 + Math.sin(t * 2.6) * 0.08;
      rShZ = 1.78 + Math.sin(t * 1.9) * 0.07;
      rElX = -0.2 + Math.cos(t * 2.4) * 0.05;
    } else {
      // verify-crown: confident triumphant executive verification stance opening outward toward emerald Peak TFLOPS Crown
      bodyYaw = -0.1;
      headYaw = 0.1 + Math.sin(t * 1.0) * 0.14;
      headPitch = -0.12 + Math.sin(t * 1.4) * 0.04;
      browLift = 0.068;
      lShX = -0.68 + Math.sin(t * 1.6) * 0.04;
      lShZ = -0.3;
      lElX = -0.64;
      rShX = -0.65 + Math.sin(t * 1.8) * 0.06;
      rShZ = 1.54 + Math.cos(t * 1.5) * 0.05;
      rElX = -0.26;
    }

    if (immediate) {
      engineerRoot.rotation.y = bodyYaw;
      headGroup.rotation.set(headPitch, headYaw, headRoll);
      leftBrow.position.y = browLift;
      rightBrow.position.y = browLift;
      leftArm.shoulder.rotation.set(lShX, 0, lShZ);
      leftArm.elbow.rotation.x = lElX;
      rightArm.shoulder.rotation.set(rShX, 0, rShZ);
      rightArm.elbow.rotation.x = rElX;
      return;
    }

    const rate = 8.5;
    engineerRoot.rotation.y = expLerp(engineerRoot.rotation.y, bodyYaw, rate, dt);
    headGroup.rotation.y = expLerp(headGroup.rotation.y, headYaw, rate, dt);
    headGroup.rotation.x = expLerp(headGroup.rotation.x, headPitch, rate, dt);
    headGroup.rotation.z = expLerp(headGroup.rotation.z, headRoll, rate, dt);
    leftBrow.position.y = expLerp(leftBrow.position.y, browLift, rate, dt);
    rightBrow.position.y = expLerp(rightBrow.position.y, browLift, rate, dt);

    leftArm.shoulder.rotation.x = expLerp(leftArm.shoulder.rotation.x, lShX, rate, dt);
    leftArm.shoulder.rotation.z = expLerp(leftArm.shoulder.rotation.z, lShZ, rate, dt);
    leftArm.elbow.rotation.x = expLerp(leftArm.elbow.rotation.x, lElX, rate, dt);

    rightArm.shoulder.rotation.x = expLerp(rightArm.shoulder.rotation.x, rShX, rate, dt);
    rightArm.shoulder.rotation.z = expLerp(rightArm.shoulder.rotation.z, rShZ, rate, dt);
    rightArm.elbow.rotation.x = expLerp(rightArm.elbow.rotation.x, rElX, rate, dt);
  };

  const syncState = (
    phaseId: RooflineActivityPhaseId,
    snapshot: ObservatorySnapshot,
    lighting: LightingMode,
  ) => {
    const phaseSwitched = lastPhaseId !== phaseId;
    lastPhaseId = phaseId;
    activePhase = getRooflineActivityPhase(phaseId);
    const rig = activePhase.rig;
    const isLight = lighting === 'cleanroom';

    // Track Roofline Ridge position from live physics snapshot
    const midBatch = Math.max(1, snapshot.batchSize);
    const ridgeAi = canopyRidgeAi(midBatch, snapshot.peakTflops, snapshot.hbmBwTbs);
    const rx = Math.max(CANOPY_AXIS.xMin + 1.4, Math.min(CANOPY_AXIS.xMax - 1.2, aiToX(ridgeAi)));
    const ry = tflopsToY(canopyTflops(ridgeAi * 1.6, midBatch, snapshot.peakTflops, snapshot.hbmBwTbs));
    rebuildRidgeArch(rx, ry);

    // Redraw Console CanvasTexture ONLY on discrete phase/snapshot/lighting change
    const screenKey = `${phaseId}|${snapshot.gpuLabel}|${Math.round(snapshot.peakTflops)}|${snapshot.hbmBwTbs}|${lighting}`;
    if (screenCtx && screenKey !== lastScreenKey) {
      lastScreenKey = screenKey;
      drawConsoleScreen(
        screenCtx,
        screenCanvas.width,
        screenCanvas.height,
        activePhase,
        snapshot,
        isLight,
      );
      screenTex.needsUpdate = true;
    }

    // Immediate palette tint targets
    deckLedMat.color.set(activePhase.accentHex);
    deckLedMat.emissive.set(activePhase.accentHex);
    monitorBeaconMat.color.set(activePhase.accentHex);
    monitorBeaconMat.emissive.set(activePhase.accentHex);
    wingGlassMat.color.set(activePhase.accentHex);
    wingGlassMat.emissive.set(activePhase.accentHex);
    holoCubeMat.color.set(activePhase.accentHex);
    holoCubeMat.emissive.set(activePhase.accentHex);

    // Immediately settle discrete phase state so clicks & first paint are 100% crisp even on paced SwiftShader
    if (phaseSwitched) {
      live.tileSpeed = rig.tileSpeed;
      live.busGlow = rig.busGlow;
      live.memoryWallPulse = rig.memoryWallPulse;
      live.tilingHalo = rig.tilingHaloIntensity;
      live.ridgeCrown = rig.ridgeCrownIntensity;
      live.ridgeElev = rig.ridgeCrownElevation;
      live.ridgeSurge = rig.ridgeSurgeIntensity;

      shuttleOuterMat.color.set(rig.tilePrimaryHex);
      shuttleOuterMat.emissive.set(rig.tilePrimaryHex);
      shuttleCoreMat.color.set(rig.tileCoreHex);
      shuttleCoreMat.emissive.set(rig.tileCoreHex);
      ridgeArchMat.color.set(rig.crownHex);
      ridgeArchMat.emissive.set(rig.crownHex);
      crownPrimaryMat.color.set(rig.crownHex);
      crownPrimaryMat.emissive.set(rig.crownHex);
      crownAuraMat.color.set(rig.crownHex);

      const crownX = Math.min(CANOPY_AXIS.xMax - 2.1, ridgeTargetX + 0.15);
      ridgeCrownGroup.position.set(crownX, ridgeTargetY + 0.48 + rig.ridgeCrownElevation * 0.28, -2.55);
      applyEngineerPose(rig.engineerPose, simTime, 0.016, true);
    }
  };

  let shuttlePhaseOffset = 0;

  const update = (rawDt: number, _elapsedSec: number, paused: boolean) => {
    const dt = Math.min(0.05, Math.max(0, rawDt));
    const rig = activePhase.rig;

    if (!paused) {
      simTime += dt;
      shuttlePhaseOffset = (shuttlePhaseOffset + dt * live.tileSpeed * 0.28) % 1000;
    }
    const t = simTime;

    // Smoothly converge live rig scalars
    const damp = 8.0;
    live.tileSpeed = expLerp(live.tileSpeed, rig.tileSpeed, damp, dt);
    live.busGlow = expLerp(live.busGlow, rig.busGlow, damp, dt);
    live.memoryWallPulse = expLerp(live.memoryWallPulse, rig.memoryWallPulse, damp, dt);
    live.tilingHalo = expLerp(live.tilingHalo, rig.tilingHaloIntensity, damp, dt);
    live.ridgeCrown = expLerp(live.ridgeCrown, rig.ridgeCrownIntensity, damp, dt);
    live.ridgeElev = expLerp(live.ridgeElev, rig.ridgeCrownElevation, damp, dt);
    live.ridgeSurge = expLerp(live.ridgeSurge, rig.ridgeSurgeIntensity, damp, dt);

    // 1. Animate Engineer & Console holographic cube
    applyEngineerPose(rig.engineerPose, t, dt, false);
    holoCube.rotation.x = t * 0.85;
    holoCube.rotation.y = t * 1.15;
    holoCubeGroup.position.y = 1.72 + Math.sin(t * 2.4) * 0.035;
    holoRing.rotation.z = -t * 1.4;
    deckLedMat.emissiveIntensity = 0.95 + Math.sin(t * 3.0) * 0.3;

    // 2. Animate Golden Bus Lanes & Ascending Ridge Arch
    goldBusMat.emissiveIntensity = (0.48 + live.busGlow * 0.7) * (0.9 + 0.1 * Math.sin(t * 4.0));
    scratchCrownColor.set(rig.crownHex);
    ridgeArchMat.color.lerp(scratchCrownColor, 1 - Math.exp(-8 * dt));
    ridgeArchMat.emissive.lerp(scratchCrownColor, 1 - Math.exp(-8 * dt));
    const archVisible = live.ridgeSurge > 0.22;
    ridgeArchMesh.visible = archVisible;
    ridgeArchMat.opacity = Math.min(0.88, 0.24 + live.ridgeSurge * 0.52);
    ridgeArchMat.emissiveIntensity = 0.65 + live.ridgeSurge * 1.2;

    // 3. Animate 18 GEMM Tensor-Tile Shuttles (ZERO allocations)
    scratchTargetColor.set(rig.tilePrimaryHex);
    scratchCoreColor.set(rig.tileCoreHex);
    shuttleOuterMat.color.lerp(scratchTargetColor, 1 - Math.exp(-8 * dt));
    shuttleOuterMat.emissive.lerp(scratchTargetColor, 1 - Math.exp(-8 * dt));
    shuttleCoreMat.color.lerp(scratchCoreColor, 1 - Math.exp(-8 * dt));
    shuttleCoreMat.emissive.lerp(scratchCoreColor, 1 - Math.exp(-8 * dt));

    for (let i = 0; i < BUS_SHUTTLE_COUNT; i++) {
      const laneB = i % 2 === 1;
      const curve = laneB ? busCurveB : busCurveA;
      const u = (i / BUS_SHUTTLE_COUNT + shuttlePhaseOffset) % 1;
      curve.getPointAt(u, scratchPos);
      curve.getTangentAt(u, scratchTan);
      const yaw = Math.atan2(scratchTan.x, scratchTan.z);
      scratchQuat.setFromAxisAngle(scratchUp, yaw);

      // Slight vertical hover shimmer
      const hover = 0.15 + Math.sin(t * 3.2 + i * 0.9) * 0.03;
      scratchPos.y += hover;
      const activeScale = i < rig.tileCountActive ? 1.0 : 0.0001;
      scratchScale.set(activeScale, activeScale, activeScale);
      scratchMat.compose(scratchPos, scratchQuat, scratchScale);
      shuttleOuterMesh.setMatrixAt(i, scratchMat);
      shuttleCoreMesh.setMatrixAt(i, scratchMat);
    }

    for (let j = 0; j < RIDGE_SHUTTLE_COUNT; j++) {
      const idx = BUS_SHUTTLE_COUNT + j;
      const u = (j / RIDGE_SHUTTLE_COUNT + shuttlePhaseOffset * 1.35) % 1;
      ridgeAscentCurve.getPointAt(u, scratchPos);
      ridgeAscentCurve.getTangentAt(u, scratchTan);
      const yaw = Math.atan2(scratchTan.x, scratchTan.z);
      scratchQuat.setFromAxisAngle(scratchUp, yaw + t * 0.7);
      if (archVisible) {
        const s = 0.95 + 0.25 * Math.sin(u * Math.PI);
        scratchScale.set(s, s, s);
        scratchMat.compose(scratchPos, scratchQuat, scratchScale);
      } else {
        scratchMat.compose(scratchPos, scratchQuat, scratchZeroScale);
      }
      shuttleOuterMesh.setMatrixAt(idx, scratchMat);
      shuttleCoreMesh.setMatrixAt(idx, scratchMat);
    }
    shuttleOuterMesh.instanceMatrix.needsUpdate = true;
    shuttleCoreMesh.instanceMatrix.needsUpdate = true;

    // 4A. Amber Memory-Wall Bottleneck Halo (strong in Phase 1 Naive GEMM, hides once SRAM tiling clears bottleneck)
    const wallVis = live.memoryWallPulse > 0.2;
    memoryWallGroup.visible = wallVis;
    if (wallVis) {
      const pulse = 0.5 + 0.5 * Math.sin(t * 4.6);
      const wallScale = 0.74 + live.memoryWallPulse * 0.34 + pulse * 0.08 * live.memoryWallPulse;
      hbmWallHalo.scale.setScalar(wallScale);
      hbmWallHalo.rotation.y = t * 0.85;
      hbmRingB.scale.setScalar(1.0 + pulse * 0.14);
      slopeWallRing.scale.setScalar(0.75 + live.memoryWallPulse * 0.32 + pulse * 0.08);
      slopeWallRing.rotation.z = -t * 1.1;
      amberRingMat.opacity = Math.min(0.95, live.memoryWallPulse * (0.76 + pulse * 0.24));
      amberRingMat.emissiveIntensity = 1.25 + pulse * 0.95;
      amberAuraMat.opacity = live.memoryWallPulse * (0.2 + pulse * 0.22);
    }

    // 4B. FlashAttention L1 SRAM Tiling Halo (SM + L2 — blooms boldly above SM housing in Phase 2+)
    const haloVis = live.tilingHalo > 0.25;
    tilingHaloGroup.visible = haloVis;
    l2HaloRing.visible = haloVis;
    if (haloVis) {
      const haloScale = 0.65 + live.tilingHalo * 0.4;
      tilingHaloGroup.scale.setScalar(haloScale);
      tilingHaloGroup.position.y = PLINTH_TOP + 1.56 + live.tilingHalo * 0.24 + Math.sin(t * 2.1) * 0.04;
      smHaloOuter.rotation.z = t * (0.45 + live.tilingHalo * 0.65);
      smHaloInner.rotation.z = -t * (0.7 + live.tilingHalo * 0.85);
      haloEmeraldMat.opacity = Math.min(0.96, 0.25 + live.tilingHalo * 0.72);
      haloEmeraldMat.emissiveIntensity = 0.75 + live.tilingHalo * 1.45;
      haloGoldMat.opacity = Math.min(0.94, 0.22 + live.tilingHalo * 0.72);

      l2HaloRing.scale.setScalar(0.62 + live.tilingHalo * 0.44);
      l2HaloRing.rotation.z = -t * 1.1;

      for (let k = 0; k < HALO_ORBIT_COUNT; k++) {
        const a = (k / HALO_ORBIT_COUNT) * Math.PI * 2 + t * (0.6 + live.tilingHalo * 0.9);
        const r = 1.78;
        scratchPos.set(Math.cos(a) * r, Math.sin(t * 2.5 + k) * 0.09, Math.sin(a) * r);
        scratchQuat.setFromAxisAngle(scratchUp, -a);
        const ts = 0.55 + live.tilingHalo * 0.55;
        scratchScale.set(ts, ts, ts);
        scratchMat.compose(scratchPos, scratchQuat, scratchScale);
        haloOrbitTiles.setMatrixAt(k, scratchMat);
      }
      haloOrbitTiles.instanceMatrix.needsUpdate = true;
    }

    // 4C. Compute-Bound Peak TFLOPS Ridge Crown (hides during Naive GEMM, ignites emerald/gold cleanly below top HUD pills in Phase 2+)
    const crownVis = live.ridgeCrown > 0.2;
    ridgeCrownGroup.visible = crownVis;
    if (crownVis) {
      const crownX = Math.min(CANOPY_AXIS.xMax - 2.1, ridgeTargetX + 0.15);
      ridgeCrownGroup.position.x = expLerp(ridgeCrownGroup.position.x, crownX, 6.0, dt);
      const crownBaseY = ridgeTargetY + 0.48 + live.ridgeElev * 0.28 + Math.sin(t * 2.0) * 0.04;
      ridgeCrownGroup.position.y = expLerp(ridgeCrownGroup.position.y, crownBaseY, 6.0, dt);

      const crownScale = 0.78 + live.ridgeElev * 0.3;
      ridgeCrownGroup.scale.setScalar(crownScale);
      crownMainRing.rotation.z = t * (0.35 + live.ridgeCrown * 0.55);
      crownGoldOrbit.rotation.z = -t * (0.5 + live.ridgeCrown * 0.75);
      crownProngs.rotation.y = t * (0.28 + live.ridgeCrown * 0.42);

      crownPrimaryMat.color.lerp(scratchCrownColor, 1 - Math.exp(-8 * dt));
      crownPrimaryMat.emissive.lerp(scratchCrownColor, 1 - Math.exp(-8 * dt));
      crownPrimaryMat.emissiveIntensity = 0.85 + live.ridgeCrown * 1.25;
      crownPrimaryMat.opacity = Math.min(0.98, 0.48 + live.ridgeCrown * 0.5);
      crownAuraMat.color.lerp(scratchCrownColor, 1 - Math.exp(-8 * dt));
      crownAuraMat.opacity = Math.min(0.36, 0.1 + live.ridgeCrown * 0.2);
    }
  };

  const pick = (raycaster: THREE.Raycaster): 'engineer' | 'console' | null => {
    if (raycaster.intersectObjects(engineerHitTargets, false).length > 0) return 'engineer';
    if (raycaster.intersectObjects(consoleHitTargets, false).length > 0) return 'console';
    return null;
  };

  const dispose = () => {
    ridgeArchMesh.geometry.dispose();
  };

  return { group, syncState, update, pick, dispose };
}
