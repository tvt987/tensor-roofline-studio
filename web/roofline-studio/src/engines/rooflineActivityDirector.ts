import type { AttentionMode } from './observatoryModel';

export type RooflineActivityPhaseId =
  | 'naive-gemm'
  | 'sram-tiling'
  | 'fp8-tensor'
  | 'ridge-lock';

export type EngineerPoseMode =
  | 'inspect-stall'
  | 'point-sram'
  | 'surge-ridge'
  | 'verify-crown';

export interface RooflineActorRigTargets {
  readonly tileSpeed: number;
  readonly tileCountActive: number;
  readonly busGlow: number;
  readonly memoryWallPulse: number;
  readonly tilingHaloIntensity: number;
  readonly ridgeCrownIntensity: number;
  readonly ridgeCrownElevation: number;
  readonly ridgeSurgeIntensity: number;
  readonly smWaveRate: number;
  readonly smOccupancyPct: number;
  readonly hbmBandwidthPct: number;
  readonly hbmSavingsMultiplier: number;
  readonly sramHitPct: number;
  readonly tilePrimaryHex: string;
  readonly tileCoreHex: string;
  readonly crownHex: string;
  readonly engineerPose: EngineerPoseMode;
}

export interface RooflineActivityPhaseSpec {
  readonly id: RooflineActivityPhaseId;
  readonly index: 0 | 1 | 2 | 3;
  readonly stepCode: '01' | '02' | '03' | '04';
  readonly labelEn: string;
  readonly labelVi: string;
  readonly summaryEn: string;
  readonly summaryVi: string;
  readonly telemetryTagEn: string;
  readonly telemetryTagVi: string;
  readonly accentHex: string;
  readonly durationSec: number;
  readonly coupledAttention: AttentionMode;
  readonly rig: RooflineActorRigTargets;
}

export interface RooflineDirectorState {
  readonly activePhaseId: RooflineActivityPhaseId;
  readonly autoCycle: boolean;
  readonly phaseElapsedSec: number;
  readonly completedCycles: number;
}

export interface RooflineDirectorStepResult {
  readonly state: RooflineDirectorState;
  readonly phaseChanged: boolean;
  readonly phase: RooflineActivityPhaseSpec;
}

export const ROOFLINE_ACTIVITY_PHASES: readonly RooflineActivityPhaseSpec[] = [
  {
    id: 'naive-gemm',
    index: 0,
    stepCode: '01',
    labelEn: 'Naive GEMM',
    labelVi: 'Nhân Ma Trận Cơ Bản',
    summaryEn: 'Heavy HBM traffic clogs the memory wall; amber bottleneck halo pulses as engineer inspects stalls.',
    summaryVi: 'Lưu lượng HBM dày đặc gây nghẽn tường bộ nhớ; vòng cảnh báo hổ phách nhấp nháy khi kỹ sư kiểm tra stall.',
    telemetryTagEn: 'HBM WALL · 28% SM OCC',
    telemetryTagVi: 'NGHẼN HBM · 28% SM',
    accentHex: '#f59e0b',
    durationSec: 7.5,
    coupledAttention: 'naive',
    rig: {
      tileSpeed: 0.16,
      tileCountActive: 10,
      busGlow: 0.42,
      memoryWallPulse: 1.0,
      tilingHaloIntensity: 0.12,
      ridgeCrownIntensity: 0.08,
      ridgeCrownElevation: 0.0,
      ridgeSurgeIntensity: 0.1,
      smWaveRate: 0.32,
      smOccupancyPct: 28,
      hbmBandwidthPct: 97,
      hbmSavingsMultiplier: 1.0,
      sramHitPct: 18,
      tilePrimaryHex: '#f59e0b',
      tileCoreHex: '#ff4d6d',
      crownHex: '#f59e0b',
      engineerPose: 'inspect-stall',
    },
  },
  {
    id: 'sram-tiling',
    index: 1,
    stepCode: '02',
    labelEn: 'SRAM Tiling',
    labelVi: 'Chia Khối SRAM L1',
    summaryEn: 'Glowing emerald tensor tiles stream cleanly into on-chip SRAM, slashing HBM reads by 8x.',
    summaryVi: 'Các khối tensor ngọc lục bảo trượt mượt vào SRAM trên chip, giảm 8x lượt đọc HBM.',
    telemetryTagEn: 'SRAM -8x HBM · 84% SM',
    telemetryTagVi: 'SRAM -8x HBM · 84% SM',
    accentHex: '#19e3a1',
    durationSec: 7.5,
    coupledAttention: 'flash3',
    rig: {
      tileSpeed: 0.56,
      tileCountActive: 16,
      busGlow: 0.92,
      memoryWallPulse: 0.14,
      tilingHaloIntensity: 1.0,
      ridgeCrownIntensity: 0.72,
      ridgeCrownElevation: 0.58,
      ridgeSurgeIntensity: 0.75,
      smWaveRate: 1.05,
      smOccupancyPct: 84,
      hbmBandwidthPct: 36,
      hbmSavingsMultiplier: 8.0,
      sramHitPct: 94,
      tilePrimaryHex: '#19e3a1',
      tileCoreHex: '#fde047',
      crownHex: '#19e3a1',
      engineerPose: 'point-sram',
    },
  },
  {
    id: 'fp8-tensor',
    index: 2,
    stepCode: '03',
    labelEn: 'FP8 Tensor',
    labelVi: 'Tăng Tốc Tensor Core FP8',
    summaryEn: 'High-speed cyan-gold matrix blocks surge up the roofline ridge hitting peak Tensor Core TFLOPS.',
    summaryVi: 'Các khối ma trận lam-vàng tốc độ cao bứt phá lên sống Roofline đạt đỉnh TFLOPS Tensor Core.',
    telemetryTagEn: 'FP8 MMA · 95% PEAK',
    telemetryTagVi: 'FP8 MMA · 95% ĐỈNH',
    accentHex: '#22d3ee',
    durationSec: 7.5,
    coupledAttention: 'flash3',
    rig: {
      tileSpeed: 0.92,
      tileCountActive: 18,
      busGlow: 1.2,
      memoryWallPulse: 0.0,
      tilingHaloIntensity: 0.92,
      ridgeCrownIntensity: 1.05,
      ridgeCrownElevation: 0.86,
      ridgeSurgeIntensity: 1.3,
      smWaveRate: 1.55,
      smOccupancyPct: 95,
      hbmBandwidthPct: 54,
      hbmSavingsMultiplier: 8.6,
      sramHitPct: 96,
      tilePrimaryHex: '#22d3ee',
      tileCoreHex: '#f5c542',
      crownHex: '#22d3ee',
      engineerPose: 'surge-ridge',
    },
  },
  {
    id: 'ridge-lock',
    index: 3,
    stepCode: '04',
    labelEn: 'Ridge Lock',
    labelVi: 'Đạt Đỉnh Hiệu Năng GPU',
    summaryEn: 'Emerald peak-efficiency verification crown illuminates the Roofline observatory and CUDA console.',
    summaryVi: 'Vương miện xác thực hiệu suất cực đại màu ngọc lục bảo thắp sáng đài Roofline và bảng CUDA.',
    telemetryTagEn: 'RIDGE LOCK · 98% MFU',
    telemetryTagVi: 'KHÓA ĐỈNH · 98% MFU',
    accentHex: '#10b981',
    durationSec: 7.5,
    coupledAttention: 'flash3',
    rig: {
      tileSpeed: 0.78,
      tileCountActive: 18,
      busGlow: 1.32,
      memoryWallPulse: 0.0,
      tilingHaloIntensity: 1.0,
      ridgeCrownIntensity: 1.45,
      ridgeCrownElevation: 1.0,
      ridgeSurgeIntensity: 1.15,
      smWaveRate: 1.35,
      smOccupancyPct: 98,
      hbmBandwidthPct: 62,
      hbmSavingsMultiplier: 9.2,
      sramHitPct: 98,
      tilePrimaryHex: '#10b981',
      tileCoreHex: '#fbbf24',
      crownHex: '#10b981',
      engineerPose: 'verify-crown',
    },
  },
] as const;

const PHASE_BY_ID: Record<RooflineActivityPhaseId, RooflineActivityPhaseSpec> = {
  'naive-gemm': ROOFLINE_ACTIVITY_PHASES[0],
  'sram-tiling': ROOFLINE_ACTIVITY_PHASES[1],
  'fp8-tensor': ROOFLINE_ACTIVITY_PHASES[2],
  'ridge-lock': ROOFLINE_ACTIVITY_PHASES[3],
};

export function getRooflineActivityPhase(
  id: RooflineActivityPhaseId,
): RooflineActivityPhaseSpec {
  return PHASE_BY_ID[id] ?? ROOFLINE_ACTIVITY_PHASES[0];
}

export function nextRooflineActivityPhaseId(
  current: RooflineActivityPhaseId,
): RooflineActivityPhaseId {
  const idx = getRooflineActivityPhase(current).index;
  return ROOFLINE_ACTIVITY_PHASES[(idx + 1) % ROOFLINE_ACTIVITY_PHASES.length].id;
}

export function prevRooflineActivityPhaseId(
  current: RooflineActivityPhaseId,
): RooflineActivityPhaseId {
  const idx = getRooflineActivityPhase(current).index;
  const len = ROOFLINE_ACTIVITY_PHASES.length;
  return ROOFLINE_ACTIVITY_PHASES[(idx - 1 + len) % len].id;
}

export function createRooflineDirectorState(
  initialPhase: RooflineActivityPhaseId = 'naive-gemm',
  autoCycle = false,
): RooflineDirectorState {
  return {
    activePhaseId: initialPhase,
    autoCycle,
    phaseElapsedSec: 0,
    completedCycles: 0,
  };
}

export function selectRooflineActivityPhase(
  state: RooflineDirectorState,
  phaseId: RooflineActivityPhaseId,
  keepAutoCycle = false,
): RooflineDirectorState {
  return {
    ...state,
    activePhaseId: getRooflineActivityPhase(phaseId).id,
    autoCycle: keepAutoCycle ? state.autoCycle : false,
    phaseElapsedSec: 0,
  };
}

export function toggleRooflineAutoCycle(
  state: RooflineDirectorState,
): RooflineDirectorState {
  return {
    ...state,
    autoCycle: !state.autoCycle,
    phaseElapsedSec: 0,
  };
}

export function clampDirectorDelta(rawDtSec: number, maxDt = 0.05): number {
  if (!Number.isFinite(rawDtSec) || rawDtSec <= 0) return 0;
  return rawDtSec > maxDt ? maxDt : rawDtSec;
}

export function stepRooflineActivityDirector(
  state: RooflineDirectorState,
  rawDtSec: number,
  paused = false,
): RooflineDirectorStepResult {
  const currentPhase = getRooflineActivityPhase(state.activePhaseId);
  if (paused || !state.autoCycle) {
    return { state, phaseChanged: false, phase: currentPhase };
  }

  const dt = clampDirectorDelta(rawDtSec, 0.05);
  if (dt <= 0) {
    return { state, phaseChanged: false, phase: currentPhase };
  }

  const nextElapsed = state.phaseElapsedSec + dt;
  if (nextElapsed < currentPhase.durationSec) {
    return {
      state: { ...state, phaseElapsedSec: nextElapsed },
      phaseChanged: false,
      phase: currentPhase,
    };
  }

  const nextId = nextRooflineActivityPhaseId(state.activePhaseId);
  const wrapped = nextId === ROOFLINE_ACTIVITY_PHASES[0].id;
  const nextPhase = getRooflineActivityPhase(nextId);
  return {
    state: {
      ...state,
      activePhaseId: nextId,
      phaseElapsedSec: 0,
      completedCycles: state.completedCycles + (wrapped ? 1 : 0),
    },
    phaseChanged: true,
    phase: nextPhase,
  };
}
