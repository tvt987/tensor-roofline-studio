import type { RooflineActivityPhaseId } from './rooflineActivityDirector';

export type RooflineTourStopId =
  | 'architect-console'
  | 'hbm-memory-wall'
  | 'tensor-ridge-peak'
  | 'observatory-overview';

export interface Vec3Tuple {
  readonly x: number;
  readonly y: number;
  readonly z: number;
}

export interface MutableVec3 {
  x: number;
  y: number;
  z: number;
}

export interface RooflineTourStopSpec {
  readonly id: RooflineTourStopId;
  readonly index: 0 | 1 | 2 | 3;
  readonly code: '01' | '02' | '03' | '04';
  readonly titleEn: string;
  readonly titleVi: string;
  readonly captionEn: string;
  readonly captionVi: string;
  readonly position: readonly [number, number, number];
  readonly target: readonly [number, number, number];
  readonly coupledPhase: RooflineActivityPhaseId;
  readonly transitionSec: number;
  readonly dwellSec: number;
}

export const ROOFLINE_GUIDED_TOUR_STOPS: readonly RooflineTourStopSpec[] = [
  {
    id: 'architect-console',
    index: 0,
    code: '01',
    titleEn: 'CUDA Kernel Architect & Profiler Console',
    titleVi: 'Kiến Trúc Sư CUDA & Bảng Hồ Sơ',
    captionEn: 'Live SM occupancy & SRAM tiling telemetry profiled beside the Blackwell die.',
    captionVi: 'Kỹ sư hệ thống ML phân tích độ phủ SM và chia khối SRAM ngay bên đài GPU.',
    position: [2.6, 3.8, 9.15],
    target: [1.55, 1.85, 1.15],
    coupledPhase: 'sram-tiling',
    transitionSec: 0.95,
    dwellSec: 5.4,
  },
  {
    id: 'hbm-memory-wall',
    index: 1,
    code: '02',
    titleEn: 'HBM3e Memory-Wall Slope & Tile Bus',
    titleVi: 'Tường Bộ Nhớ HBM3e & Bus Khối Tensor',
    captionEn: '8-high HBM3e stack, 128-page KV matrix, and golden tile lanes feeding L2 cache.',
    captionVi: 'Ngăn xếp HBM3e 8 tầng, ma trận 128 trang KV và tuyến bus vàng cấp L2.',
    position: [-6.8, 5.15, 6.4],
    target: [-3.7, 1.4, -0.8],
    coupledPhase: 'naive-gemm',
    transitionSec: 1.4,
    dwellSec: 5.2,
  },
  {
    id: 'tensor-ridge-peak',
    index: 2,
    code: '03',
    titleEn: 'Tensor Core Ridge & FP8 Peak Zone',
    titleVi: 'Sống Tensor Core & Vùng Đỉnh FP8',
    captionEn: '16x16 systolic MMA array driving FP8/NVFP4 warps up the copper compute ridge.',
    captionVi: 'Mảng tâm thu 16x16 MMA đẩy warp FP8/NVFP4 bứt phá lên sống Compute.',
    position: [7.6, 5.3, 6.8],
    target: [2.5, 2.25, -0.7],
    coupledPhase: 'fp8-tensor',
    transitionSec: 1.4,
    dwellSec: 5.2,
  },
  {
    id: 'observatory-overview',
    index: 3,
    code: '04',
    titleEn: 'Full Roofline Observatory Overview',
    titleVi: 'Toàn Cảnh Đài Quan Sát Roofline',
    captionEn: 'Complete log-log roofline mountain crowned at peak compute-bound efficiency.',
    captionVi: 'Toàn cảnh dãy núi Roofline log-log khóa đỉnh hiệu suất tính toán cực đại.',
    position: [2.1, 8.6, 14.0],
    target: [0.1, 2.3, -1.6],
    coupledPhase: 'ridge-lock',
    transitionSec: 1.45,
    dwellSec: 5.6,
  },
] as const;

export interface GuidedTourRuntimeState {
  readonly active: boolean;
  readonly stopIndex: number;
  readonly stage: 'gliding' | 'dwelling';
  readonly stageElapsedSec: number;
  readonly fromPos: readonly [number, number, number];
  readonly fromTarget: readonly [number, number, number];
}

export interface GuidedTourStepResult {
  readonly state: GuidedTourRuntimeState;
  readonly stopChanged: boolean;
  readonly stop: RooflineTourStopSpec;
  readonly glideProgress: number;
}

/**
 * C2-continuous quintic smoothstep (zero 1st and 2nd derivatives at endpoints).
 */
export function smoothstepC2(t: number): number {
  const x = Math.min(1, Math.max(0, t));
  return x * x * x * (x * (x * 6 - 15) + 10);
}

/**
 * Shortest signed angular delta in [-PI, PI].
 */
export function shortestAngleDelta(fromRad: number, toRad: number): number {
  return Math.atan2(Math.sin(toRad - fromRad), Math.cos(toRad - fromRad));
}

export function getRooflineTourStop(index: number): RooflineTourStopSpec {
  const len = ROOFLINE_GUIDED_TOUR_STOPS.length;
  const normalized = ((Math.trunc(index) % len) + len) % len;
  return ROOFLINE_GUIDED_TOUR_STOPS[normalized];
}

export function createIdleTourState(): GuidedTourRuntimeState {
  const overview = ROOFLINE_GUIDED_TOUR_STOPS[3];
  return {
    active: false,
    stopIndex: 0,
    stage: 'dwelling',
    stageElapsedSec: 0,
    fromPos: overview.position,
    fromTarget: overview.target,
  };
}

export function startGuidedTour(
  currentPos: readonly [number, number, number],
  currentTarget: readonly [number, number, number],
  startStopIndex = 0,
): GuidedTourRuntimeState {
  const stop = getRooflineTourStop(startStopIndex);
  return {
    active: true,
    stopIndex: stop.index,
    stage: 'gliding',
    stageElapsedSec: 0,
    fromPos: [currentPos[0], currentPos[1], currentPos[2]],
    fromTarget: [currentTarget[0], currentTarget[1], currentTarget[2]],
  };
}

export function cancelGuidedTour(state: GuidedTourRuntimeState): GuidedTourRuntimeState {
  if (!state.active) return state;
  return {
    ...state,
    active: false,
    stage: 'dwelling',
    stageElapsedSec: 0,
  };
}

export function jumpToGuidedTourStop(
  currentPos: readonly [number, number, number],
  currentTarget: readonly [number, number, number],
  stopIndex: number,
): GuidedTourRuntimeState {
  return startGuidedTour(currentPos, currentTarget, stopIndex);
}

/**
 * Zero-allocation C2 smoothstep spherical-offset + target camera interpolation.
 * Orbits cleanly around targets instead of cutting through central geometry.
 */
export function evaluateTourCameraPose(
  fromPos: readonly [number, number, number],
  fromTarget: readonly [number, number, number],
  toPos: readonly [number, number, number],
  toTarget: readonly [number, number, number],
  rawProgress01: number,
  outPos: MutableVec3,
  outTarget: MutableVec3,
): void {
  const u = smoothstepC2(rawProgress01);

  const tx = fromTarget[0] + (toTarget[0] - fromTarget[0]) * u;
  const ty = fromTarget[1] + (toTarget[1] - fromTarget[1]) * u;
  const tz = fromTarget[2] + (toTarget[2] - fromTarget[2]) * u;
  outTarget.x = tx;
  outTarget.y = ty;
  outTarget.z = tz;

  // Spherical offset from target for smooth arc trajectory
  const fx = fromPos[0] - fromTarget[0];
  const fy = fromPos[1] - fromTarget[1];
  const fz = fromPos[2] - fromTarget[2];
  const fr = Math.max(0.5, Math.hypot(fx, fy, fz));
  const fPhi = Math.acos(Math.max(-1, Math.min(1, fy / fr)));
  const fTheta = Math.atan2(fx, fz);

  const ex = toPos[0] - toTarget[0];
  const ey = toPos[1] - toTarget[1];
  const ez = toPos[2] - toTarget[2];
  const er = Math.max(0.5, Math.hypot(ex, ey, ez));
  const ePhi = Math.acos(Math.max(-1, Math.min(1, ey / er)));
  const eTheta = Math.atan2(ex, ez);

  const r = fr + (er - fr) * u;
  const phiRaw = fPhi + (ePhi - fPhi) * u;
  const phi = Math.max(0.12, Math.min(Math.PI * 0.47, phiRaw));
  const theta = fTheta + shortestAngleDelta(fTheta, eTheta) * u;

  const sinPhi = Math.sin(phi);
  outPos.x = tx + r * sinPhi * Math.sin(theta);
  outPos.y = ty + r * Math.cos(phi);
  outPos.z = tz + r * sinPhi * Math.cos(theta);
}

/**
 * Advances the 4-stop guided tour state machine cleanly.
 * Writes the evaluated pose directly into outPos & outTarget with zero per-frame allocations.
 */
export function stepGuidedTour(
  state: GuidedTourRuntimeState,
  rawDtSec: number,
  outPos: MutableVec3,
  outTarget: MutableVec3,
  paused = false,
): GuidedTourStepResult {
  const stop = getRooflineTourStop(state.stopIndex);
  if (!state.active || paused) {
    return {
      state,
      stopChanged: false,
      stop,
      glideProgress: state.stage === 'dwelling' ? 1 : Math.min(1, state.stageElapsedSec / Math.max(0.1, stop.transitionSec)),
    };
  }

  const dt = Number.isFinite(rawDtSec) && rawDtSec > 0 ? Math.min(0.45, rawDtSec) : 0;
  if (dt <= 0) {
    return {
      state,
      stopChanged: false,
      stop,
      glideProgress: state.stage === 'dwelling' ? 1 : Math.min(1, state.stageElapsedSec / Math.max(0.1, stop.transitionSec)),
    };
  }

  const nextElapsed = state.stageElapsedSec + dt;

  if (state.stage === 'gliding') {
    const progress = Math.min(1, nextElapsed / Math.max(0.1, stop.transitionSec));
    evaluateTourCameraPose(
      state.fromPos,
      state.fromTarget,
      stop.position,
      stop.target,
      progress,
      outPos,
      outTarget,
    );

    if (progress >= 1) {
      return {
        state: {
          ...state,
          stage: 'dwelling',
          stageElapsedSec: 0,
        },
        stopChanged: false,
        stop,
        glideProgress: 1,
      };
    }

    return {
      state: {
        ...state,
        stageElapsedSec: nextElapsed,
      },
      stopChanged: false,
      stop,
      glideProgress: progress,
    };
  }

  // Dwelling smoothly at active stop until dwellSec completes, then glide to next stop
  outPos.x = stop.position[0];
  outPos.y = stop.position[1];
  outPos.z = stop.position[2];
  outTarget.x = stop.target[0];
  outTarget.y = stop.target[1];
  outTarget.z = stop.target[2];

  if (nextElapsed < stop.dwellSec) {
    return {
      state: {
        ...state,
        stageElapsedSec: nextElapsed,
      },
      stopChanged: false,
      stop,
      glideProgress: 1,
    };
  }

  const nextStop = getRooflineTourStop(state.stopIndex + 1);
  return {
    state: {
      active: true,
      stopIndex: nextStop.index,
      stage: 'gliding',
      stageElapsedSec: 0,
      fromPos: stop.position,
      fromTarget: stop.target,
    },
    stopChanged: true,
    stop: nextStop,
    glideProgress: 0,
  };
}
