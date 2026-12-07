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
  type RooflineActivityPhaseId,
  type RooflineActivityPhaseSpec,
  type WarpArmMode,
} from '../engines/rooflineActivityDirector';

const PLINTH_TOP = 0.5;
const HBM_CENTER = new THREE.Vector3(-7.1, PLINTH_TOP, -2.6);
const L2_CENTER = new THREE.Vector3(-0.9, PLINTH_TOP, -0.2);
const SM_CENTER = new THREE.Vector3(4.9, PLINTH_TOP, 2.35);

// Warp-Scheduler Assembly Deck sits cleanly between KV Well (X <= 1.72) and SM Pedestal (X >= 3.425)
const DECK_POS = new THREE.Vector3(2.54, PLINTH_TOP + 0.015, 2.52);
const CONSOLE_POS = new THREE.Vector3(2.06, PLINTH_TOP + 0.035, 2.34);
const ARM_BASE_POS = new THREE.Vector3(2.86, PLINTH_TOP + 0.035, 2.94);
const PICKUP_DOCK_POS = new THREE.Vector3(2.34, PLINTH_TOP + 0.035, 1.54);

const SHUTTLE_TOTAL = 24;
const BUS_SHUTTLE_COUNT = 12;
const RAMP_SHUTTLE_COUNT = 6;
const RIDGE_SHUTTLE_COUNT = SHUTTLE_TOTAL - BUS_SHUTTLE_COUNT - RAMP_SHUTTLE_COUNT;
const HALO_ORBIT_COUNT = 8;

const SM_FIN_COUNT = 16; // 4 banks x 4 louvers around Tensor-Core SM perimeter
const HBM_FIN_COUNT = 8; // 4 corner stacks x 2 tiers flanking 8-high HBM3e manifold
const TOTAL_FIN_COUNT = SM_FIN_COUNT + HBM_FIN_COUNT;

export interface LivingRooflineActorsController {
  readonly group: THREE.Group;
  syncState(
    phaseId: RooflineActivityPhaseId,
    snapshot: ObservatorySnapshot,
    lighting: LightingMode,
  ): void;
  update(dt: number, elapsedSec: number, paused: boolean): void;
  pick(raycaster: THREE.Raycaster): 'warp-arm' | 'console' | null;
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
  ctx.fillStyle = 'rgba(15, 23, 42, 0.94)';
  ctx.fillRect(0, 0, w, 38);
  ctx.fillStyle = phase.accentHex;
  ctx.fillRect(0, 36, w, 3);

  // Status dot + title
  ctx.fillStyle = phase.accentHex;
  ctx.beginPath();
  ctx.arc(18, 19, 5, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = '#f1f5f9';
  ctx.font = 'bold 13px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
  ctx.fillText('BLACKWELL // WARP SCHEDULER', 30, 24);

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
  group.name = 'LivingRooflineSiliconActors';

  const trackGeo = <T extends THREE.BufferGeometry>(g: T): T => registry.track(g);
  const trackMat = <T extends THREE.Material>(m: T): T => registry.track(m);

  // Shared Blackwell Silicon-Robotics Materials (ZERO PointLights)
  const obsidianMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#161e2c',
      emissive: '#070b12',
      emissiveIntensity: 0.25,
      metalness: 0.78,
      roughness: 0.28,
    }),
  );
  const darkChassisMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#1e2838',
      metalness: 0.74,
      roughness: 0.34,
    }),
  );
  const titaniumAlloyMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#8896ab',
      metalness: 0.86,
      roughness: 0.24,
    }),
  );
  const blackwellGoldMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#e6ae44',
      emissive: '#f59e0b',
      emissiveIntensity: 0.36,
      metalness: 0.88,
      roughness: 0.22,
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
  const armConduitMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#19e3a1',
      emissive: '#19e3a1',
      emissiveIntensity: 1.45,
      metalness: 0.3,
      roughness: 0.2,
    }),
  );
  const heldTileCoreMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#19e3a1',
      emissive: '#19e3a1',
      emissiveIntensity: 1.75,
      metalness: 0.28,
      roughness: 0.16,
    }),
  );

  // ============================================================================
  // 1. WARP-SCHEDULER DECK PAD, LIVE CUDA TELEMETRY MONOLITH & HBM3e PICKUP DOCK
  // ============================================================================
  const deckPad = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(1.56, 0.04, 2.3, 2, 0.016)),
    darkChassisMat,
  );
  deckPad.position.copy(DECK_POS);
  deckPad.receiveShadow = true;
  group.add(deckPad);

  const deckRim = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(1.62, 0.022, 2.36, 1, 0.01)),
    deckLedMat,
  );
  deckRim.position.set(DECK_POS.x, DECK_POS.y - 0.008, DECK_POS.z);
  group.add(deckRim);

  // Corner titanium-gold deck anchor bolts
  const deckBoltGeo = trackGeo(new THREE.CylinderGeometry(0.036, 0.042, 0.055, 6));
  for (const bx of [-0.68, 0.68]) {
    for (const bz of [-1.04, 1.04]) {
      const bolt = new THREE.Mesh(deckBoltGeo, blackwellGoldMat);
      bolt.position.set(DECK_POS.x + bx, DECK_POS.y + 0.022, DECK_POS.z + bz);
      group.add(bolt);
    }
  }

  // Optical bus alignment strip running across deck from Pickup Dock to Arm Turret
  const deckTrace = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.09, 0.014, 1.38, 1, 0.004)),
    armConduitMat,
  );
  deckTrace.position.set(2.62, DECK_POS.y + 0.022, 2.24);
  deckTrace.rotation.y = -0.34;
  group.add(deckTrace);

  // Live CUDA Telemetry Monolith (illuminated Blackwell profiler console)
  const consoleGroup = new THREE.Group();
  consoleGroup.position.copy(CONSOLE_POS);
  consoleGroup.rotation.y = 0.25;
  group.add(consoleGroup);

  const consoleHitTargets: THREE.Object3D[] = [];

  const consolePedestal = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.84, 0.12, 0.56, 2, 0.025)),
    obsidianMat,
  );
  consolePedestal.position.set(0, 0.06, 0);
  consolePedestal.castShadow = true;
  consolePedestal.receiveShadow = true;
  consoleGroup.add(consolePedestal);
  consoleHitTargets.push(consolePedestal);

  const pedestalGoldTrim = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.88, 0.024, 0.6, 1, 0.008)),
    blackwellGoldMat,
  );
  pedestalGoldTrim.position.set(0, 0.022, 0);
  consoleGroup.add(pedestalGoldTrim);

  // Monolith structural columns + rear vertical heat-sink louvers
  const strutGeo = trackGeo(new RoundedBoxGeometry(0.11, 0.8, 0.24, 1, 0.02));
  for (const sx of [-0.28, 0.28]) {
    const strut = new THREE.Mesh(strutGeo, obsidianMat);
    strut.position.set(sx, 0.48, -0.05);
    strut.rotation.x = -0.08;
    strut.castShadow = true;
    consoleGroup.add(strut);
  }
  const monolithCorePillar = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.36, 0.72, 0.16, 1, 0.02)),
    darkChassisMat,
  );
  monolithCorePillar.position.set(0, 0.46, -0.08);
  monolithCorePillar.rotation.x = -0.08;
  consoleGroup.add(monolithCorePillar);

  const louverGeo = trackGeo(new RoundedBoxGeometry(0.026, 0.56, 0.08, 1, 0.006));
  for (let i = 0; i < 5; i++) {
    const fin = new THREE.Mesh(louverGeo, blackwellGoldMat);
    fin.position.set(-0.14 + i * 0.07, 0.48, -0.17);
    fin.rotation.x = -0.08;
    consoleGroup.add(fin);
  }

  const consoleChassis = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.96, 0.11, 0.5, 2, 0.03)),
    obsidianMat,
  );
  consoleChassis.position.set(0, 0.89, 0.02);
  consoleChassis.rotation.x = 0.16;
  consoleChassis.castShadow = true;
  consoleGroup.add(consoleChassis);
  consoleHitTargets.push(consoleChassis);

  const consoleTrimStrip = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.98, 0.024, 0.52, 1, 0.01)),
    blackwellGoldMat,
  );
  consoleTrimStrip.position.set(0, 0.845, 0.025);
  consoleTrimStrip.rotation.x = 0.16;
  consoleGroup.add(consoleTrimStrip);

  // Tactile bus key deck + brass warp-frequency encoder dial
  const keyDeckMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#0e1726',
      emissive: '#1e3a5f',
      emissiveIntensity: 0.58,
      roughness: 0.4,
      metalness: 0.45,
    }),
  );
  const keyDeck = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.6, 0.024, 0.24, 1, 0.008)),
    keyDeckMat,
  );
  keyDeck.position.set(-0.08, 0.952, 0.09);
  keyDeck.rotation.x = 0.16;
  consoleGroup.add(keyDeck);

  const dialKnob = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.055, 0.064, 0.048, 16)),
    blackwellGoldMat,
  );
  dialKnob.position.set(0.33, 0.962, 0.08);
  dialKnob.rotation.x = 0.16;
  consoleGroup.add(dialKnob);

  // Procedural CanvasTexture for crisp live BLACKWELL // WARP SCHEDULER screen
  const screenCanvas = document.createElement('canvas');
  screenCanvas.width = 512;
  screenCanvas.height = 288;
  const screenCtx = screenCanvas.getContext('2d');
  const screenTex = registry.track(new THREE.CanvasTexture(screenCanvas));
  screenTex.colorSpace = THREE.SRGBColorSpace;
  screenTex.minFilter = THREE.LinearFilter;
  screenTex.magFilter = THREE.LinearFilter;

  const monitorFrame = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(1.06, 0.64, 0.058, 2, 0.02)),
    obsidianMat,
  );
  monitorFrame.position.set(0, 1.35, -0.13);
  monitorFrame.rotation.x = -0.18;
  monitorFrame.castShadow = true;
  consoleGroup.add(monitorFrame);
  consoleHitTargets.push(monitorFrame);

  const screenMat = trackMat(
    new THREE.MeshBasicMaterial({
      map: screenTex,
    }),
  );
  const mainScreen = new THREE.Mesh(trackGeo(new THREE.PlaneGeometry(0.98, 0.56)), screenMat);
  mainScreen.position.set(0, 1.35, -0.096);
  mainScreen.rotation.x = -0.18;
  consoleGroup.add(mainScreen);
  consoleHitTargets.push(mainScreen);

  // Glowing bezel accent bar along top of monolith monitor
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
    trackGeo(new RoundedBoxGeometry(1.0, 0.026, 0.064, 1, 0.01)),
    monitorBeaconMat,
  );
  monitorTopBar.position.set(0, 1.675, -0.19);
  monitorTopBar.rotation.x = -0.18;
  consoleGroup.add(monitorTopBar);

  // Auxiliary left-wing warp occupancy panel
  const wingFrame = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.32, 0.42, 0.042, 1, 0.015)),
    obsidianMat,
  );
  wingFrame.position.set(-0.66, 1.32, -0.02);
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
  const wingScreen = new THREE.Mesh(trackGeo(new THREE.PlaneGeometry(0.26, 0.34)), wingGlassMat);
  wingScreen.position.set(-0.65, 1.32, 0.004);
  wingScreen.rotation.set(-0.16, 0.42, 0);
  consoleGroup.add(wingScreen);

  // Floating holographic FP8 tensor-tile prism spinning above monolith left crest
  const holoCubeGroup = new THREE.Group();
  holoCubeGroup.position.set(-0.65, 1.74, 0.03);
  consoleGroup.add(holoCubeGroup);
  const holoCubeMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#19e3a1',
      emissive: '#19e3a1',
      emissiveIntensity: 1.25,
      transparent: true,
      opacity: 0.78,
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
    trackGeo(new THREE.TorusGeometry(0.16, 0.013, 8, 28)),
    blackwellGoldMat,
  );
  holoRing.rotation.x = Math.PI / 2.4;
  holoCubeGroup.add(holoRing);

  // HBM3e Optical Pickup Dock Pedestal (aligned right underneath the HBM3e optical bus rail)
  const pickupDockGroup = new THREE.Group();
  pickupDockGroup.position.copy(PICKUP_DOCK_POS);
  group.add(pickupDockGroup);

  const dockBase = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.56, 0.14, 0.44, 2, 0.025)),
    obsidianMat,
  );
  dockBase.position.y = 0.07;
  dockBase.castShadow = true;
  dockBase.receiveShadow = true;
  pickupDockGroup.add(dockBase);

  const dockGuideGeo = trackGeo(new RoundedBoxGeometry(0.055, 0.34, 0.34, 1, 0.012));
  for (const gx of [-0.24, 0.24]) {
    const fork = new THREE.Mesh(dockGuideGeo, blackwellGoldMat);
    fork.position.set(gx, 0.28, 0);
    fork.castShadow = true;
    pickupDockGroup.add(fork);
  }
  const dockRing = new THREE.Mesh(
    trackGeo(new THREE.TorusGeometry(0.24, 0.018, 8, 28)),
    armConduitMat,
  );
  dockRing.rotation.x = Math.PI / 2;
  dockRing.position.y = 0.36;
  pickupDockGroup.add(dockRing);

  // Queued glowing FP8 tile pulsing in the HBM pickup cradle
  const dockTile = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.28, 0.075, 0.28, 1, 0.016)),
    heldTileCoreMat,
  );
  dockTile.position.y = 0.44;
  pickupDockGroup.add(dockTile);

  // ============================================================================
  // 2. PRIMARY NON-HUMAN ACTOR:
  //    ARTICULATED WARP-SCHEDULER MATRIX-TILE ASSEMBLER ARM
  //    (Obsidian-and-gold dual-joint Blackwell silicon manipulator actively
  //     picking emerald FP8 matrix tiles off the HBM3e rail & feeding them
  //     straight up into the golden FP8 Compute-Bound Plateau)
  // ============================================================================
  const armRoot = new THREE.Group();
  armRoot.name = 'WarpSchedulerMatrixArm';
  armRoot.position.copy(ARM_BASE_POS);
  group.add(armRoot);

  const armHitTargets: THREE.Object3D[] = [];

  // Grounding contact shadow disc beneath arm turret
  const armShadow = new THREE.Mesh(
    trackGeo(new THREE.CircleGeometry(0.46, 28)),
    trackMat(
      new THREE.MeshBasicMaterial({
        color: '#03060c',
        transparent: true,
        opacity: 0.58,
        depthWrite: false,
      }),
    ),
  );
  armShadow.rotation.x = -Math.PI / 2;
  armShadow.position.y = 0.005;
  armRoot.add(armShadow);

  // Heavy chamfered obsidian turret foundation + titanium mounting flange
  const turretFoundation = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.32, 0.39, 0.14, 16)),
    obsidianMat,
  );
  turretFoundation.position.y = 0.07;
  turretFoundation.castShadow = true;
  turretFoundation.receiveShadow = true;
  armRoot.add(turretFoundation);
  armHitTargets.push(turretFoundation);

  const turretFlange = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.28, 0.31, 0.06, 16)),
    titaniumAlloyMat,
  );
  turretFlange.position.y = 0.16;
  armRoot.add(turretFlange);

  // 6 machined gold mounting bolts around foundation rim
  const turretStudGeo = trackGeo(new THREE.CylinderGeometry(0.022, 0.025, 0.045, 6));
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * Math.PI * 2;
    const stud = new THREE.Mesh(turretStudGeo, blackwellGoldMat);
    stud.position.set(Math.cos(a) * 0.34, 0.125, Math.sin(a) * 0.34);
    armRoot.add(stud);
  }

  // Luminous azimuth optical encoder ring
  const azimuthRing = new THREE.Mesh(
    trackGeo(new THREE.TorusGeometry(0.325, 0.022, 8, 32)),
    armConduitMat,
  );
  azimuthRing.rotation.x = Math.PI / 2;
  azimuthRing.position.y = 0.145;
  armRoot.add(azimuthRing);

  // Rotating Azimuth Turret Yoke (forward axis = -Z toward HBM rail & Roofline Ridge)
  const azimuthPivot = new THREE.Group();
  azimuthPivot.position.set(0, 0.19, 0);
  armRoot.add(azimuthPivot);

  const turretDrum = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.23, 0.25, 0.16, 16)),
    obsidianMat,
  );
  turretDrum.position.y = 0.08;
  turretDrum.castShadow = true;
  azimuthPivot.add(turretDrum);
  armHitTargets.push(turretDrum);

  // Twin obsidian cheek plates supporting the horizontal shoulder servo drum
  const cheekGeo = trackGeo(new RoundedBoxGeometry(0.065, 0.32, 0.28, 2, 0.018));
  for (const sx of [-0.155, 0.155]) {
    const cheek = new THREE.Mesh(cheekGeo, obsidianMat);
    cheek.position.set(sx, 0.25, 0);
    cheek.castShadow = true;
    azimuthPivot.add(cheek);
    armHitTargets.push(cheek);
  }

  // Rear servo bus counterweight pack + gold heat fins on turret back (+Z)
  const rearServoPack = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.26, 0.22, 0.18, 2, 0.025)),
    darkChassisMat,
  );
  rearServoPack.position.set(0, 0.23, 0.18);
  rearServoPack.castShadow = true;
  azimuthPivot.add(rearServoPack);

  const rearStatusBar = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.2, 0.032, 0.022, 1, 0.006)),
    armConduitMat,
  );
  rearStatusBar.position.set(0, 0.27, 0.275);
  azimuthPivot.add(rearStatusBar);

  // Horizontal Gold Shoulder Servo Drum
  const shoulderServoGeo = trackGeo(new THREE.CylinderGeometry(0.145, 0.145, 0.4, 20));
  shoulderServoGeo.rotateZ(Math.PI / 2);
  const shoulderServoDrum = new THREE.Mesh(shoulderServoGeo, blackwellGoldMat);
  shoulderServoDrum.position.set(0, 0.34, 0);
  shoulderServoDrum.castShadow = true;
  azimuthPivot.add(shoulderServoDrum);
  armHitTargets.push(shoulderServoDrum);

  const servoCapRingGeo = trackGeo(new THREE.TorusGeometry(0.105, 0.016, 8, 24));
  servoCapRingGeo.rotateY(Math.PI / 2);
  for (const sx of [-0.205, 0.205]) {
    const capRing = new THREE.Mesh(servoCapRingGeo, armConduitMat);
    capRing.position.set(sx, 0.34, 0);
    azimuthPivot.add(capRing);
  }

  // JOINT 1: Lower Twin-Spar Articulated Boom (length = 0.96m)
  const shoulderPivot = new THREE.Group();
  shoulderPivot.position.set(0, 0.34, 0);
  azimuthPivot.add(shoulderPivot);

  const sparGeo = trackGeo(new RoundedBoxGeometry(0.062, 0.94, 0.13, 2, 0.016));
  for (const sx of [-0.105, 0.105]) {
    const spar = new THREE.Mesh(sparGeo, obsidianMat);
    spar.position.set(sx, 0.48, 0);
    spar.castShadow = true;
    shoulderPivot.add(spar);
    armHitTargets.push(spar);
  }

  // Machined gold structural cross-braces & twin titanium piezo damper rods
  const braceGeo = trackGeo(new RoundedBoxGeometry(0.26, 0.048, 0.145, 1, 0.012));
  for (const by of [0.24, 0.52, 0.78]) {
    const brace = new THREE.Mesh(braceGeo, blackwellGoldMat);
    brace.position.set(0, by, 0);
    shoulderPivot.add(brace);
  }
  const pistonGeo = trackGeo(new THREE.CylinderGeometry(0.022, 0.026, 0.72, 10));
  for (const sx of [-0.155, 0.155]) {
    const piston = new THREE.Mesh(pistonGeo, titaniumAlloyMat);
    piston.position.set(sx, 0.42, 0.06);
    shoulderPivot.add(piston);
  }

  // Luminous central Optical Tensor Conduit spine inside the lower boom
  const lowerConduit = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.036, 0.036, 0.88, 12)),
    armConduitMat,
  );
  lowerConduit.position.set(0, 0.48, -0.015);
  shoulderPivot.add(lowerConduit);

  // JOINT 2: Dual-Joint Elbow Servo Drum & Upper Articulated Forearm (length = 0.84m)
  const elbowPivot = new THREE.Group();
  elbowPivot.position.set(0, 0.96, 0);
  shoulderPivot.add(elbowPivot);

  const elbowServoGeo = trackGeo(new THREE.CylinderGeometry(0.125, 0.125, 0.34, 20));
  elbowServoGeo.rotateZ(Math.PI / 2);
  const elbowServoDrum = new THREE.Mesh(elbowServoGeo, blackwellGoldMat);
  elbowServoDrum.castShadow = true;
  elbowPivot.add(elbowServoDrum);
  armHitTargets.push(elbowServoDrum);

  const elbowCapRingGeo = trackGeo(new THREE.TorusGeometry(0.088, 0.015, 8, 24));
  elbowCapRingGeo.rotateY(Math.PI / 2);
  for (const sx of [-0.175, 0.175]) {
    const ring = new THREE.Mesh(elbowCapRingGeo, armConduitMat);
    ring.position.x = sx;
    elbowPivot.add(ring);
  }

  // Sculpted rear elbow counterweight blade
  const elbowCounterweight = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.15, 0.14, 0.24, 2, 0.025)),
    obsidianMat,
  );
  elbowCounterweight.position.set(0, 0.02, 0.16);
  elbowCounterweight.castShadow = true;
  elbowPivot.add(elbowCounterweight);

  // Tapered obsidian-titanium upper forearm chassis
  const forearmBody = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.145, 0.78, 0.12, 2, 0.022)),
    obsidianMat,
  );
  forearmBody.position.set(0, 0.42, 0);
  forearmBody.castShadow = true;
  elbowPivot.add(forearmBody);
  armHitTargets.push(forearmBody);

  // Dorsal & ventral gold bus rails + optical waveguide strips along forearm
  const railBarGeo = trackGeo(new RoundedBoxGeometry(0.032, 0.7, 0.028, 1, 0.006));
  for (const sx of [-0.082, 0.082]) {
    const rail = new THREE.Mesh(railBarGeo, blackwellGoldMat);
    rail.position.set(sx, 0.42, -0.025);
    elbowPivot.add(rail);
  }
  const forearmConduit = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.044, 0.68, 0.028, 1, 0.008)),
    armConduitMat,
  );
  forearmConduit.position.set(0, 0.42, -0.068);
  elbowPivot.add(forearmConduit);

  const forearmCollar = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.18, 0.06, 0.155, 1, 0.012)),
    titaniumAlloyMat,
  );
  forearmCollar.position.set(0, 0.74, 0);
  elbowPivot.add(forearmCollar);

  // JOINT 3: 3-Axis Electromagnetic Wrist Gimbal & Dual Parallel Tensor-Tile Gripper
  const wristPivot = new THREE.Group();
  wristPivot.position.set(0, 0.84, 0);
  elbowPivot.add(wristPivot);

  const wristServo = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.088, 0.098, 0.13, 16)),
    blackwellGoldMat,
  );
  wristServo.position.y = 0.04;
  wristServo.castShadow = true;
  wristPivot.add(wristServo);
  armHitTargets.push(wristServo);

  const wristLaserRing = new THREE.Mesh(
    trackGeo(new THREE.TorusGeometry(0.125, 0.016, 8, 24)),
    armConduitMat,
  );
  wristLaserRing.rotation.x = Math.PI / 2;
  wristLaserRing.position.y = 0.11;
  wristPivot.add(wristLaserRing);

  const gripperCrossbar = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.42, 0.06, 0.12, 2, 0.014)),
    obsidianMat,
  );
  gripperCrossbar.position.y = 0.145;
  gripperCrossbar.castShadow = true;
  wristPivot.add(gripperCrossbar);
  armHitTargets.push(gripperCrossbar);

  // Dual articulated electromagnetic gripper jaws (leftJaw & rightJaw slide/pinch around tile)
  const buildGripperJaw = (side: -1 | 1) => {
    const jawPivot = new THREE.Group();
    jawPivot.position.set(side * 0.19, 0.16, 0);
    wristPivot.add(jawPivot);

    const lowerFinger = new THREE.Mesh(
      trackGeo(new RoundedBoxGeometry(0.048, 0.22, 0.095, 2, 0.012)),
      obsidianMat,
    );
    lowerFinger.position.set(side * 0.02, 0.11, 0);
    lowerFinger.rotation.z = side * -0.14;
    lowerFinger.castShadow = true;
    jawPivot.add(lowerFinger);
    armHitTargets.push(lowerFinger);

    const clawTip = new THREE.Mesh(
      trackGeo(new RoundedBoxGeometry(0.044, 0.16, 0.088, 1, 0.01)),
      blackwellGoldMat,
    );
    clawTip.position.set(side * 0.015, 0.26, 0);
    clawTip.rotation.z = side * 0.22;
    jawPivot.add(clawTip);

    const emPad = new THREE.Mesh(
      trackGeo(new RoundedBoxGeometry(0.016, 0.12, 0.072, 1, 0.004)),
      armConduitMat,
    );
    emPad.position.set(side * -0.012, 0.255, 0);
    jawPivot.add(emPad);

    return jawPivot;
  };
  const leftJawPivot = buildGripperJaw(-1);
  const rightJawPivot = buildGripperJaw(1);

  // Held 3D Glowing Blackwell FP8 Tensor Matrix Tile (carried between electromagnetic jaws)
  const heldTileGroup = new THREE.Group();
  heldTileGroup.position.set(0, 0.36, 0);
  wristPivot.add(heldTileGroup);

  const heldTileBezel = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.35, 0.095, 0.35, 2, 0.018)),
    blackwellGoldMat,
  );
  heldTileBezel.castShadow = true;
  heldTileGroup.add(heldTileBezel);
  armHitTargets.push(heldTileBezel);

  const heldTileCore = new THREE.Mesh(
    trackGeo(new RoundedBoxGeometry(0.3, 0.132, 0.3, 1, 0.016)),
    heldTileCoreMat,
  );
  heldTileGroup.add(heldTileCore);
  armHitTargets.push(heldTileCore);

  // 4x2 micro tensor-core relief sub-blocks on top & bottom of held FP8 tile
  const subPadGeo = trackGeo(new RoundedBoxGeometry(0.074, 0.145, 0.074, 1, 0.008));
  for (const px of [-0.074, 0.074]) {
    for (const pz of [-0.074, 0.074]) {
      const pad = new THREE.Mesh(subPadGeo, obsidianMat);
      pad.position.set(px, 0, pz);
      heldTileGroup.add(pad);
    }
  }

  // Dynamic Optical Tensor Feed Beam (connects held FP8 tile straight up to Compute Plateau!)
  const feedBeamOuterMat = trackMat(
    new THREE.MeshBasicMaterial({
      color: '#19e3a1',
      transparent: true,
      opacity: 0.38,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    }),
  );
  const feedBeamCoreMat = trackMat(
    new THREE.MeshBasicMaterial({
      color: '#fde047',
      transparent: true,
      opacity: 0.72,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    }),
  );
  const armFeedBeam = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.048, 0.072, 1, 10, 1, true)),
    feedBeamOuterMat,
  );
  armFeedBeam.renderOrder = 4;
  group.add(armFeedBeam);

  const armFeedInnerBeam = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.016, 0.022, 1, 8, 1, true)),
    feedBeamCoreMat,
  );
  armFeedInnerBeam.renderOrder = 4;
  group.add(armFeedInnerBeam);

  const armFeedImpactRing = new THREE.Mesh(
    trackGeo(new THREE.TorusGeometry(0.32, 0.024, 8, 32)),
    feedBeamCoreMat,
  );
  armFeedImpactRing.rotation.x = Math.PI / 2;
  armFeedImpactRing.renderOrder = 4;
  group.add(armFeedImpactRing);

  // ============================================================================
  // 3. SECONDARY NON-HUMAN ACTOR A:
  //    AUTONOMOUS HBM3e OPTICAL-BUS TILE SHUTTLES (24 INSTANCED LOADER CARTS)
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

  // Dedicated HBM3e Memory-Bandwidth Optical Ramp Bus feeding past Pickup Dock -> SRAM Tiling Halo
  const hbmRampCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(HBM_CENTER.x + 0.72, PLINTH_TOP + 0.68, HBM_CENTER.z + 0.98),
    new THREE.Vector3(-5.55, PLINTH_TOP + 0.54, -0.42),
    new THREE.Vector3(-2.75, PLINTH_TOP + 0.58, -0.22),
    new THREE.Vector3(0.2, PLINTH_TOP + 0.6, 0.06),
    new THREE.Vector3(PICKUP_DOCK_POS.x, PLINTH_TOP + 0.52, PICKUP_DOCK_POS.z),
    new THREE.Vector3(3.52, PLINTH_TOP + 1.12, 1.66),
    new THREE.Vector3(SM_CENTER.x - 1.15, PLINTH_TOP + 1.54, SM_CENTER.z - 0.55),
  ]);

  // Ascending compute-ridge feed curve arcing cleanly in front of the right roofline flank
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
  const opticalRampMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#22d3ee',
      emissive: '#19e3a1',
      emissiveIntensity: 0.9,
      transparent: true,
      opacity: 0.76,
      metalness: 0.55,
      roughness: 0.22,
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
  const opticalRampTube = new THREE.Mesh(
    trackGeo(new THREE.TubeGeometry(hbmRampCurve, 96, 0.044, 7, false)),
    opticalRampMat,
  );
  group.add(busTubeA, busTubeB, opticalRampTube);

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

  // 24 Autonomous Loader Carts (3-part InstancedMesh: obsidian sled + glowing rails + FP8 payload)
  const shuttleChassisGeo = trackGeo(new RoundedBoxGeometry(0.32, 0.08, 0.44, 1, 0.02));
  const shuttleChassisMesh = new THREE.InstancedMesh(
    shuttleChassisGeo,
    obsidianMat,
    SHUTTLE_TOTAL,
  );
  shuttleChassisMesh.frustumCulled = false;
  group.add(shuttleChassisMesh);

  const shuttleRailGeo = trackGeo(new RoundedBoxGeometry(0.41, 0.056, 0.36, 1, 0.014));
  const shuttleRailMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#f5c542',
      emissive: '#f59e0b',
      emissiveIntensity: 1.45,
      metalness: 0.72,
      roughness: 0.18,
    }),
  );
  const shuttleRailMesh = new THREE.InstancedMesh(
    shuttleRailGeo,
    shuttleRailMat,
    SHUTTLE_TOTAL,
  );
  shuttleRailMesh.frustumCulled = false;
  group.add(shuttleRailMesh);

  const shuttlePayloadGeo = trackGeo(new RoundedBoxGeometry(0.24, 0.115, 0.26, 1, 0.022));
  const shuttlePayloadMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#19e3a1',
      emissive: '#19e3a1',
      emissiveIntensity: 1.35,
      metalness: 0.35,
      roughness: 0.18,
    }),
  );
  const shuttlePayloadMesh = new THREE.InstancedMesh(
    shuttlePayloadGeo,
    shuttlePayloadMat,
    SHUTTLE_TOTAL,
  );
  shuttlePayloadMesh.frustumCulled = false;
  group.add(shuttlePayloadMesh);

  // ============================================================================
  // 4. SECONDARY NON-HUMAN ACTOR B:
  //    ARTICULATED SRAM COOLING-FIN ACTUATORS (SM PERIMETER + HBM3e MANIFOLD)
  // ============================================================================
  const sramFinBodyGeo = trackGeo(new RoundedBoxGeometry(0.4, 0.56, 0.06, 1, 0.014));
  // Hinge from bottom edge so rotation.x flares fin cleanly outward!
  sramFinBodyGeo.translate(0, 0.28, 0);
  const sramFinBodyMesh = new THREE.InstancedMesh(
    sramFinBodyGeo,
    obsidianMat,
    TOTAL_FIN_COUNT,
  );
  sramFinBodyMesh.frustumCulled = false;
  group.add(sramFinBodyMesh);

  const sramFinEdgeGeo = trackGeo(new RoundedBoxGeometry(0.42, 0.075, 0.08, 1, 0.012));
  sramFinEdgeGeo.translate(0, 0.55, 0.01);
  const sramFinEdgeMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#22d3ee',
      emissive: '#19e3a1',
      emissiveIntensity: 1.38,
      metalness: 0.65,
      roughness: 0.2,
    }),
  );
  const sramFinEdgeMesh = new THREE.InstancedMesh(
    sramFinEdgeGeo,
    sramFinEdgeMat,
    TOTAL_FIN_COUNT,
  );
  sramFinEdgeMesh.frustumCulled = false;
  group.add(sramFinEdgeMesh);

  // Precomputed static anchor specs for all 24 cooling-fin actuators (zero loop allocations)
  interface FinAnchorSpec {
    readonly x: number;
    readonly y: number;
    readonly z: number;
    readonly yaw: number;
    readonly scaleX: number;
    readonly scaleY: number;
    readonly isHbm: boolean;
  }
  const finAnchors: FinAnchorSpec[] = [];
  const finSideOffsets = [-0.78, -0.26, 0.26, 0.78];
  const smPerim = 1.37;
  // 4 sides around SM module: +Z (front), -Z (back), +X (right), -X (left)
  for (let side = 0; side < 4; side++) {
    const yaw = (side * Math.PI) / 2;
    const sinY = Math.sin(yaw);
    const cosY = Math.cos(yaw);
    for (const off of finSideOffsets) {
      finAnchors.push({
        x: SM_CENTER.x + sinY * smPerim + cosY * off,
        y: PLINTH_TOP + 0.28,
        z: SM_CENTER.z + cosY * smPerim - sinY * off,
        yaw,
        scaleX: 1.0,
        scaleY: 1.0,
        isHbm: false,
      });
    }
  }
  // 8 vertical thermal-blade actuators flanking the 8-high HBM3e stack (4 diagonals x 2 tiers)
  for (let c = 0; c < 4; c++) {
    const yaw = Math.PI / 4 + (c * Math.PI) / 2;
    const r = 0.92;
    for (let tier = 0; tier < 2; tier++) {
      finAnchors.push({
        x: HBM_CENTER.x + Math.sin(yaw) * r,
        y: PLINTH_TOP + 0.22 + tier * 0.56,
        z: HBM_CENTER.z + Math.cos(yaw) * r,
        yaw,
        scaleX: 0.72,
        scaleY: 0.86,
        isHbm: true,
      });
    }
  }

  // ============================================================================
  // 5. MEMORY-WALL WARNING HALO, FLASHATTENTION TILING HALO & PEAK RIDGE CROWN
  // ============================================================================

  // 5A. Crisp Amber Memory-Wall Bottleneck Warning Rings (HBM3e bank + Memory Slope)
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

  const slopeWallRing = new THREE.Mesh(
    trackGeo(new THREE.TorusGeometry(0.76, 0.044, 8, 36)),
    amberRingMat,
  );
  slopeWallRing.position.set(-5.35, PLINTH_TOP + 0.56, -0.42);
  slopeWallRing.rotation.set(Math.PI / 2, 0, 0);
  memoryWallGroup.add(slopeWallRing);

  // 5B. FlashAttention L1 SRAM Tiling Halo (hovering clearly above Tensor-Core SM & L2 SRAM)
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

  // 5C. Compute-Bound Peak TFLOPS Ridge Crown (hovers majestically above Roofline crest)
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
    coolingFinFlare: activePhase.rig.coolingFinFlare,
    feedBeamIntensity: activePhase.rig.feedBeamIntensity,
  };

  // Pre-allocated scratch math objects
  const scratchPos = new THREE.Vector3();
  const scratchTan = new THREE.Vector3();
  const scratchUp = new THREE.Vector3(0, 1, 0);
  const scratchMat = new THREE.Matrix4();
  const scratchQuat = new THREE.Quaternion();
  const scratchEuler = new THREE.Euler(0, 0, 0, 'YXZ');
  const scratchScale = new THREE.Vector3(1, 1, 1);
  const scratchTargetColor = new THREE.Color();
  const scratchCoreColor = new THREE.Color();
  const scratchCrownColor = new THREE.Color();
  const scratchZeroScale = new THREE.Vector3(0.0001, 0.0001, 0.0001);
  const scratchTipPos = new THREE.Vector3();
  const scratchPlateauTarget = new THREE.Vector3(2.2, 4.85, -1.35);
  const scratchBeamMid = new THREE.Vector3();
  const scratchBeamDir = new THREE.Vector3();
  const scratchPayloadPos = new THREE.Vector3();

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

  // Articulated Warp-Scheduler Matrix-Tile Arm kinematics (zero per-frame allocations)
  const applyWarpArmKinematics = (
    mode: WarpArmMode,
    t: number,
    dt: number,
    immediate = false,
  ) => {
    let azYaw = 0.24;
    let shPitch = 0.34;
    let elPitch = -1.24;
    let wrPitch = 0.9;
    let wrRoll = 0.0;
    let jawOpen = 0.18; // jaw X offset around held tile
    let tileSpin = t * 0.9;

    if (mode === 'stall-scan') {
      // Phase 01: Sweeps cautiously over congested HBM3e pickup rail inspecting memory-wall bus stalls
      const scan = Math.sin(t * 1.15);
      azYaw = 0.44 + scan * 0.16;
      shPitch = 0.12 + Math.sin(t * 0.9) * 0.06;
      elPitch = -1.58 + Math.cos(t * 1.15) * 0.08;
      wrPitch = 0.42;
      wrRoll = scan * 0.18;
      jawOpen = 0.215 + Math.abs(scan) * 0.03;
      tileSpin = t * 0.35;
    } else if (mode === 'tile-transfer') {
      // Phase 02: Heroic cyclical pick-and-feed arc lifting glowing emerald FP8 tiles off HBM3e rail -> Compute Plateau!
      const wave = Math.sin(t * 1.45);
      azYaw = 0.28 + wave * 0.22;
      shPitch = 0.36 - wave * 0.12;
      elPitch = -1.16 - wave * 0.16;
      wrPitch = 0.8 + wave * 0.14;
      wrRoll = Math.cos(t * 1.45) * 0.12;
      jawOpen = 0.182 + Math.max(0, wave) * 0.022;
      tileSpin = t * 1.4;
    } else if (mode === 'fp8-surge') {
      // Phase 03: High-frequency dual-joint warp injection driving cyan-gold FP8 tiles rapidly up into plateau
      const pump = Math.sin(t * 2.85);
      azYaw = 0.08 + Math.sin(t * 1.65) * 0.18;
      shPitch = 0.26 + pump * 0.11;
      elPitch = -0.82 - pump * 0.18;
      wrPitch = 0.56 + pump * 0.08;
      wrRoll = Math.sin(t * 2.2) * 0.16;
      jawOpen = 0.178;
      tileSpin = t * 2.4;
    } else {
      // Phase 04 (ridge-lock): Monumental elevated zenith lock stabilizing emerald-gold master tile toward Peak Crown
      const hover = Math.sin(t * 1.35);
      azYaw = 0.14 + Math.sin(t * 0.85) * 0.12;
      shPitch = 0.18 + hover * 0.05;
      elPitch = -0.64 - hover * 0.06;
      wrPitch = 0.46;
      wrRoll = hover * 0.08;
      jawOpen = 0.178;
      tileSpin = t * 1.65;
    }

    if (immediate) {
      azimuthPivot.rotation.y = azYaw;
      shoulderPivot.rotation.x = shPitch;
      elbowPivot.rotation.x = elPitch;
      wristPivot.rotation.x = wrPitch;
      wristPivot.rotation.z = wrRoll;
      leftJawPivot.position.x = -jawOpen;
      rightJawPivot.position.x = jawOpen;
    } else {
      const rate = 8.5;
      azimuthPivot.rotation.y = expLerp(azimuthPivot.rotation.y, azYaw, rate, dt);
      shoulderPivot.rotation.x = expLerp(shoulderPivot.rotation.x, shPitch, rate, dt);
      elbowPivot.rotation.x = expLerp(elbowPivot.rotation.x, elPitch, rate, dt);
      wristPivot.rotation.x = expLerp(wristPivot.rotation.x, wrPitch, rate, dt);
      wristPivot.rotation.z = expLerp(wristPivot.rotation.z, wrRoll, rate, dt);
      leftJawPivot.position.x = expLerp(leftJawPivot.position.x, -jawOpen, rate, dt);
      rightJawPivot.position.x = expLerp(rightJawPivot.position.x, jawOpen, rate, dt);
    }

    heldTileGroup.rotation.y = tileSpin;
    heldTileGroup.position.y = 0.355 + Math.sin(t * 3.2) * 0.015;
    wristLaserRing.rotation.z = t * 1.8;
    azimuthRing.rotation.z = -t * 0.9;

    // Update dynamic optical tensor feed beam connecting held FP8 tile -> golden FP8 Compute Plateau
    const beamActive = live.feedBeamIntensity > 0.22;
    armFeedBeam.visible = beamActive;
    armFeedInnerBeam.visible = beamActive;
    armFeedImpactRing.visible = beamActive;
    if (beamActive) {
      armRoot.updateMatrixWorld(true);
      heldTileGroup.getWorldPosition(scratchTipPos);

      const plateauX = Math.min(CANOPY_AXIS.xMax - 1.6, Math.max(1.45, ridgeTargetX + 0.5));
      const plateauY = Math.min(4.25, Math.max(3.45, ridgeTargetY - 0.55));
      scratchPlateauTarget.set(plateauX, plateauY, CANOPY_AXIS.zFront + 0.08);

      scratchBeamDir.subVectors(scratchPlateauTarget, scratchTipPos);
      const dist = Math.max(0.2, scratchBeamDir.length());
      scratchBeamDir.divideScalar(dist);
      scratchBeamMid.lerpVectors(scratchTipPos, scratchPlateauTarget, 0.5);
      scratchQuat.setFromUnitVectors(scratchUp, scratchBeamDir);

      const pulse = 0.85 + 0.15 * Math.sin(t * 5.2);
      const rad = (0.75 + live.feedBeamIntensity * 0.32) * pulse;
      armFeedBeam.position.copy(scratchBeamMid);
      armFeedBeam.quaternion.copy(scratchQuat);
      armFeedBeam.scale.set(rad, dist, rad);

      armFeedInnerBeam.position.copy(scratchBeamMid);
      armFeedInnerBeam.quaternion.copy(scratchQuat);
      armFeedInnerBeam.scale.set(rad * 0.9, dist, rad * 0.9);

      armFeedImpactRing.position.copy(scratchPlateauTarget);
      armFeedImpactRing.position.y += 0.06;
      const ringScale = 0.72 + live.feedBeamIntensity * 0.32 + Math.sin(t * 4.4) * 0.08;
      armFeedImpactRing.scale.setScalar(ringScale);
      armFeedImpactRing.rotation.z = t * 1.4;

      feedBeamOuterMat.opacity = Math.min(0.46, live.feedBeamIntensity * 0.28 * pulse);
      feedBeamCoreMat.opacity = Math.min(0.86, live.feedBeamIntensity * 0.56 * pulse);
    }
  };

  // Update all 24 articulated SRAM & HBM3e Cooling-Fin Actuators (zero allocations)
  const updateCoolingFins = (t: number) => {
    const flare = live.coolingFinFlare;
    for (let i = 0; i < TOTAL_FIN_COUNT; i++) {
      const a = finAnchors[i];
      const ripple = Math.sin(t * 2.8 + i * 0.65) * 0.045;
      // HBM fins flare wider when Memory Wall is congested; SM fins flare wider as Tensor Core power climbs
      const localFlare = a.isHbm
        ? Math.max(0.22, live.memoryWallPulse * 0.75 + flare * 0.35)
        : flare;
      const tiltOut = 0.15 + localFlare * 0.42 + ripple;

      scratchPos.set(a.x, a.y, a.z);
      scratchEuler.set(tiltOut, a.yaw, 0, 'YXZ');
      scratchQuat.setFromEuler(scratchEuler);
      scratchScale.set(a.scaleX, a.scaleY, 1.0);
      scratchMat.compose(scratchPos, scratchQuat, scratchScale);
      sramFinBodyMesh.setMatrixAt(i, scratchMat);
      sramFinEdgeMesh.setMatrixAt(i, scratchMat);
    }
    sramFinBodyMesh.instanceMatrix.needsUpdate = true;
    sramFinEdgeMesh.instanceMatrix.needsUpdate = true;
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
      live.coolingFinFlare = rig.coolingFinFlare;
      live.feedBeamIntensity = rig.feedBeamIntensity;

      armConduitMat.color.set(rig.tilePrimaryHex);
      armConduitMat.emissive.set(rig.tilePrimaryHex);
      heldTileCoreMat.color.set(rig.tilePrimaryHex);
      heldTileCoreMat.emissive.set(rig.tilePrimaryHex);
      feedBeamOuterMat.color.set(rig.tilePrimaryHex);
      feedBeamCoreMat.color.set(rig.tileCoreHex);
      opticalRampMat.color.set(rig.tilePrimaryHex);
      opticalRampMat.emissive.set(rig.tilePrimaryHex);
      sramFinEdgeMat.color.set(rig.tilePrimaryHex);
      sramFinEdgeMat.emissive.set(rig.tilePrimaryHex);

      shuttlePayloadMat.color.set(rig.tilePrimaryHex);
      shuttlePayloadMat.emissive.set(rig.tilePrimaryHex);
      shuttleRailMat.color.set(rig.tileCoreHex);
      shuttleRailMat.emissive.set(rig.tileCoreHex);
      ridgeArchMat.color.set(rig.crownHex);
      ridgeArchMat.emissive.set(rig.crownHex);
      crownPrimaryMat.color.set(rig.crownHex);
      crownPrimaryMat.emissive.set(rig.crownHex);
      crownAuraMat.color.set(rig.crownHex);

      const crownX = Math.min(CANOPY_AXIS.xMax - 2.1, ridgeTargetX + 0.15);
      ridgeCrownGroup.position.set(crownX, ridgeTargetY + 0.48 + rig.ridgeCrownElevation * 0.28, -2.55);
      applyWarpArmKinematics(rig.armMode, simTime, 0.016, true);
      updateCoolingFins(simTime);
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
    const colorAlpha = 1 - Math.exp(-8 * dt);
    live.tileSpeed = expLerp(live.tileSpeed, rig.tileSpeed, damp, dt);
    live.busGlow = expLerp(live.busGlow, rig.busGlow, damp, dt);
    live.memoryWallPulse = expLerp(live.memoryWallPulse, rig.memoryWallPulse, damp, dt);
    live.tilingHalo = expLerp(live.tilingHalo, rig.tilingHaloIntensity, damp, dt);
    live.ridgeCrown = expLerp(live.ridgeCrown, rig.ridgeCrownIntensity, damp, dt);
    live.ridgeElev = expLerp(live.ridgeElev, rig.ridgeCrownElevation, damp, dt);
    live.ridgeSurge = expLerp(live.ridgeSurge, rig.ridgeSurgeIntensity, damp, dt);
    live.coolingFinFlare = expLerp(live.coolingFinFlare, rig.coolingFinFlare, damp, dt);
    live.feedBeamIntensity = expLerp(live.feedBeamIntensity, rig.feedBeamIntensity, damp, dt);

    scratchTargetColor.set(rig.tilePrimaryHex);
    scratchCoreColor.set(rig.tileCoreHex);
    scratchCrownColor.set(rig.crownHex);

    // 1. Animate Warp-Scheduler Matrix Arm, Optical Feed Beam, Pickup Dock & Monolith Holo Cube
    armConduitMat.color.lerp(scratchTargetColor, colorAlpha);
    armConduitMat.emissive.lerp(scratchTargetColor, colorAlpha);
    armConduitMat.emissiveIntensity = 1.15 + live.busGlow * 0.55 + Math.sin(t * 4.2) * 0.18;
    heldTileCoreMat.color.lerp(scratchTargetColor, colorAlpha);
    heldTileCoreMat.emissive.lerp(scratchTargetColor, colorAlpha);
    heldTileCoreMat.emissiveIntensity = 1.95 + Math.sin(t * 3.8) * 0.32;
    feedBeamOuterMat.color.lerp(scratchTargetColor, colorAlpha);
    feedBeamCoreMat.color.lerp(scratchCoreColor, colorAlpha);

    applyWarpArmKinematics(rig.armMode, t, dt, false);

    dockTile.rotation.y = t * 1.2;
    dockTile.position.y = 0.44 + Math.sin(t * 3.4) * 0.025;
    dockRing.rotation.z = t * 1.1;

    holoCube.rotation.x = t * 0.85;
    holoCube.rotation.y = t * 1.15;
    holoCubeGroup.position.y = 1.74 + Math.sin(t * 2.4) * 0.035;
    holoRing.rotation.z = -t * 1.4;
    deckLedMat.emissiveIntensity = 0.95 + Math.sin(t * 3.0) * 0.3;

    // 2. Animate Golden Bus Lanes, HBM3e Optical Ramp & Ascending Ridge Arch
    goldBusMat.emissiveIntensity = (0.48 + live.busGlow * 0.7) * (0.9 + 0.1 * Math.sin(t * 4.0));
    opticalRampMat.color.lerp(scratchTargetColor, colorAlpha);
    opticalRampMat.emissive.lerp(scratchTargetColor, colorAlpha);
    opticalRampMat.emissiveIntensity = 0.75 + live.busGlow * 0.65;

    ridgeArchMat.color.lerp(scratchCrownColor, colorAlpha);
    ridgeArchMat.emissive.lerp(scratchCrownColor, colorAlpha);
    const archVisible = live.ridgeSurge > 0.22;
    ridgeArchMesh.visible = archVisible;
    ridgeArchMat.opacity = Math.min(0.88, 0.24 + live.ridgeSurge * 0.52);
    ridgeArchMat.emissiveIntensity = 0.65 + live.ridgeSurge * 1.2;

    // 3. Animate 24 Autonomous HBM3e Optical-Bus Tile Shuttles (ZERO allocations)
    shuttlePayloadMat.color.lerp(scratchTargetColor, colorAlpha);
    shuttlePayloadMat.emissive.lerp(scratchTargetColor, colorAlpha);
    shuttleRailMat.color.lerp(scratchCoreColor, colorAlpha);
    shuttleRailMat.emissive.lerp(scratchCoreColor, colorAlpha);

    const writeShuttle = (
      idx: number,
      pos: THREE.Vector3,
      quat: THREE.Quaternion,
      scaleScalar: number,
    ) => {
      if (scaleScalar <= 0.001) {
        scratchMat.compose(pos, quat, scratchZeroScale);
        shuttleChassisMesh.setMatrixAt(idx, scratchMat);
        shuttleRailMesh.setMatrixAt(idx, scratchMat);
        shuttlePayloadMesh.setMatrixAt(idx, scratchMat);
        return;
      }
      scratchScale.set(scaleScalar, scaleScalar, scaleScalar);
      scratchMat.compose(pos, quat, scratchScale);
      shuttleChassisMesh.setMatrixAt(idx, scratchMat);
      shuttleRailMesh.setMatrixAt(idx, scratchMat);

      scratchPayloadPos.set(pos.x, pos.y + 0.085 * scaleScalar, pos.z);
      scratchMat.compose(scratchPayloadPos, quat, scratchScale);
      shuttlePayloadMesh.setMatrixAt(idx, scratchMat);
    };

    // 3A. 12 Twin-Bus Shuttles (HBM3e -> L2 -> SM)
    for (let i = 0; i < BUS_SHUTTLE_COUNT; i++) {
      const laneB = i % 2 === 1;
      const curve = laneB ? busCurveB : busCurveA;
      const u = (i / BUS_SHUTTLE_COUNT + shuttlePhaseOffset) % 1;
      curve.getPointAt(u, scratchPos);
      curve.getTangentAt(u, scratchTan);
      const yaw = Math.atan2(scratchTan.x, scratchTan.z);
      scratchQuat.setFromAxisAngle(scratchUp, yaw);
      scratchPos.y += 0.13 + Math.sin(t * 3.2 + i * 0.9) * 0.025;
      const activeScale = i < rig.tileCountActive ? 1.0 : 0.0;
      writeShuttle(i, scratchPos, scratchQuat, activeScale);
    }

    // 3B. 6 Optical-Bus Ramp Loader Carts (HBM3e Wall -> Pickup Dock -> Emerald SRAM Tiling Halo)
    for (let r = 0; r < RAMP_SHUTTLE_COUNT; r++) {
      const idx = BUS_SHUTTLE_COUNT + r;
      const u = (r / RAMP_SHUTTLE_COUNT + shuttlePhaseOffset * 1.15) % 1;
      hbmRampCurve.getPointAt(u, scratchPos);
      hbmRampCurve.getTangentAt(u, scratchTan);
      const yaw = Math.atan2(scratchTan.x, scratchTan.z);
      scratchQuat.setFromAxisAngle(scratchUp, yaw);
      scratchPos.y += 0.11 + Math.sin(t * 3.6 + r * 1.1) * 0.02;
      const activeScale = idx < rig.tileCountActive ? 0.96 : 0.0;
      writeShuttle(idx, scratchPos, scratchQuat, activeScale);
    }

    // 3C. 6 Ascending Compute-Ridge Shuttles (SM Halo -> Peak FP8 Plateau)
    for (let j = 0; j < RIDGE_SHUTTLE_COUNT; j++) {
      const idx = BUS_SHUTTLE_COUNT + RAMP_SHUTTLE_COUNT + j;
      const u = (j / RIDGE_SHUTTLE_COUNT + shuttlePhaseOffset * 1.35) % 1;
      ridgeAscentCurve.getPointAt(u, scratchPos);
      ridgeAscentCurve.getTangentAt(u, scratchTan);
      const yaw = Math.atan2(scratchTan.x, scratchTan.z);
      scratchQuat.setFromAxisAngle(scratchUp, yaw + t * 0.7);
      const s = archVisible ? 0.94 + 0.22 * Math.sin(u * Math.PI) : 0.0;
      writeShuttle(idx, scratchPos, scratchQuat, s);
    }
    shuttleChassisMesh.instanceMatrix.needsUpdate = true;
    shuttleRailMesh.instanceMatrix.needsUpdate = true;
    shuttlePayloadMesh.instanceMatrix.needsUpdate = true;

    // 4. Animate Articulated SRAM & HBM3e Cooling-Fin Actuators
    sramFinEdgeMat.color.lerp(scratchTargetColor, colorAlpha);
    sramFinEdgeMat.emissive.lerp(scratchTargetColor, colorAlpha);
    sramFinEdgeMat.emissiveIntensity = 0.95 + live.coolingFinFlare * 0.95;
    updateCoolingFins(t);

    // 5A. Amber Memory-Wall Bottleneck Halo (strong in Phase 1 Naive GEMM, hides once SRAM tiling clears bottleneck)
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

    // 5B. FlashAttention L1 SRAM Tiling Halo (SM + L2 — blooms boldly above SM housing in Phase 2+)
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

    // 5C. Compute-Bound Peak TFLOPS Ridge Crown (hides during Naive GEMM, ignites emerald/gold in Phase 2+)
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

      crownPrimaryMat.color.lerp(scratchCrownColor, colorAlpha);
      crownPrimaryMat.emissive.lerp(scratchCrownColor, colorAlpha);
      crownPrimaryMat.emissiveIntensity = 0.85 + live.ridgeCrown * 1.25;
      crownPrimaryMat.opacity = Math.min(0.98, 0.48 + live.ridgeCrown * 0.5);
      crownAuraMat.color.lerp(scratchCrownColor, colorAlpha);
      crownAuraMat.opacity = Math.min(0.36, 0.1 + live.ridgeCrown * 0.2);
    }
  };

  const pick = (raycaster: THREE.Raycaster): 'warp-arm' | 'console' | null => {
    if (raycaster.intersectObjects(armHitTargets, false).length > 0) return 'warp-arm';
    if (raycaster.intersectObjects(consoleHitTargets, false).length > 0) return 'console';
    return null;
  };

  const dispose = () => {
    ridgeArchMesh.geometry.dispose();
  };

  return { group, syncState, update, pick, dispose };
}
