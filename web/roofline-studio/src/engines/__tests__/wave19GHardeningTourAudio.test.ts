import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it, vi } from 'vitest';
import {
  isIntegratedOrSoftwareGpu,
  shouldEnableLazyBloom,
} from '../../graphics/lazyPostProcessing';
import {
  ROOFLINE_GUIDED_TOUR_STOPS,
  cancelGuidedTour,
  createIdleTourState,
  evaluateTourCameraPose,
  getRooflineTourStop,
  jumpToGuidedTourStop,
  shortestAngleDelta,
  smoothstepC2,
  startGuidedTour,
  stepGuidedTour,
} from '../rooflineGuidedTour';
import {
  RooflineAudioFoley,
  computeFoleyModulation,
} from '../rooflineAudioFoley';

const THIS_DIR = path.dirname(fileURLToPath(import.meta.url));
const WEB_ROOT = path.resolve(THIS_DIR, '../../..');
const SRC_ROOT = path.join(WEB_ROOT, 'src');

function createMockAudioContext() {
  let state: AudioContextState = 'running';
  const oscCreated: Array<{ type: OscillatorType; started: boolean; stopped: boolean }> = [];
  const makeParam = () => ({
    setValueAtTime: vi.fn(),
    setTargetAtTime: vi.fn(),
    linearRampToValueAtTime: vi.fn(),
    exponentialRampToValueAtTime: vi.fn(),
    cancelScheduledValues: vi.fn(),
  });

  const ctx = {
    get state() {
      return state;
    },
    currentTime: 1.0,
    destination: {},
    createGain: vi.fn(() => ({
      gain: makeParam(),
      connect: vi.fn(),
      disconnect: vi.fn(),
    })),
    createBiquadFilter: vi.fn(() => ({
      type: 'lowpass' as BiquadFilterType,
      frequency: makeParam(),
      Q: makeParam(),
      connect: vi.fn(),
      disconnect: vi.fn(),
    })),
    createOscillator: vi.fn(() => {
      const rec = { type: 'sine' as OscillatorType, started: false, stopped: false };
      oscCreated.push(rec);
      return {
        get type() {
          return rec.type;
        },
        set type(v: OscillatorType) {
          rec.type = v;
        },
        frequency: makeParam(),
        connect: vi.fn(),
        disconnect: vi.fn(),
        start: vi.fn(() => {
          rec.started = true;
        }),
        stop: vi.fn(() => {
          rec.stopped = true;
        }),
      };
    }),
    suspend: vi.fn(async () => {
      state = 'suspended';
    }),
    resume: vi.fn(async () => {
      state = 'running';
    }),
    close: vi.fn(async () => {
      state = 'closed';
    }),
  };

  return {
    ctx: ctx as unknown as AudioContext,
    spies: ctx,
    oscCreated,
  };
}

describe('Wave 19G — Zero-Lag Hardening, Guided Tour & Procedural Web Audio Foley', () => {
  it('enforces modulePreload exclusion of lazy chunks and keeps vite/preload-helper in react-vendor', () => {
    const viteCfg = fs.readFileSync(path.join(WEB_ROOT, 'vite.config.ts'), 'utf-8');
    expect(viteCfg).toContain('modulePreload');
    expect(viteCfg).toContain('resolveDependencies');
    expect(viteCfg).toContain('ProjectDocsDrawer');
    expect(viteCfg).toContain('workbench-deep');
    expect(viteCfg).toContain('postprocessing');
    expect(viteCfg).toContain('three-postprocessing');

    // vite/preload-helper must sit inside the lightweight react-vendor block, never observatory-3d
    const reactBlock = viteCfg.match(/if\s*\(([^{}]+)\)\s*\{\s*return 'react-vendor';/)?.[1] ?? '';
    const obsBlock = viteCfg.match(/if\s*\(([^{}]+)\)\s*\{\s*return 'observatory-3d';/)?.[1] ?? '';
    expect(reactBlock).toContain('preload-helper');
    expect(obsBlock).not.toContain('preload-helper');
  });

  it('clamps shadow maps <= 1024 on high-gpu and 512 + BasicShadowMap on SwiftShader, with lazy discrete-only bloom', () => {
    const runtimeSrc = fs.readFileSync(path.join(SRC_ROOT, 'graphics', 'studioStageRuntime.ts'), 'utf-8');
    const sceneSrc = fs.readFileSync(path.join(SRC_ROOT, 'scene', 'buildRooflineObservatory.ts'), 'utf-8');
    const postSrc = fs.readFileSync(path.join(SRC_ROOT, 'graphics', 'lazyPostProcessing.ts'), 'utf-8');

    expect(runtimeSrc).not.toContain('shadowMapSize: 2048');
    expect(runtimeSrc).toContain('shadowMapSize: 1024');
    expect(runtimeSrc).toContain('shadowMapSize: 512');
    expect(runtimeSrc).toContain('THREE.BasicShadowMap');
    expect(sceneSrc).not.toContain('2048');
    expect(sceneSrc).toContain('tier === \'high-gpu\' ? 1024 : 512');

    // Zero static postprocessing imports; exclusively dynamic import()
    expect(postSrc).not.toMatch(/^import\s+.*(EffectComposer|UnrealBloomPass|OutputPass)/m);
    expect(postSrc).toContain("import('three/examples/jsm/postprocessing/EffectComposer.js')");
    expect(postSrc).toContain("import('three/examples/jsm/postprocessing/UnrealBloomPass.js')");
    expect(postSrc).toContain("import('three/examples/jsm/postprocessing/OutputPass.js')");

    // Bloom eligibility gate bypasses SwiftShader and integrated GPUs
    expect(shouldEnableLazyBloom('balanced-swiftshader', 'Google SwiftShader')).toBe(false);
    expect(shouldEnableLazyBloom('high-gpu', 'ANGLE (Intel, Intel(R) UHD Graphics 770)')).toBe(false);
    expect(shouldEnableLazyBloom('high-gpu', 'AMD Radeon(TM) Graphics')).toBe(false);
    expect(shouldEnableLazyBloom('high-gpu', 'unknown')).toBe(false);
    expect(isIntegratedOrSoftwareGpu('ANGLE (NVIDIA, NVIDIA GeForce RTX 4090)')).toBe(false);
    expect(shouldEnableLazyBloom('high-gpu', 'ANGLE (NVIDIA, NVIDIA GeForce RTX 4090)')).toBe(true);
  });

  it('uses React 19 useDeferredValue and startTransition in App.tsx and lazy-loads heavy 3D/docs/workbench chunks', () => {
    const appSrc = fs.readFileSync(path.join(SRC_ROOT, 'App.tsx'), 'utf-8');
    expect(appSrc).toContain('useDeferredValue');
    expect(appSrc).toContain('startTransition');
    expect(appSrc).toContain("lazy(() => import('./components/RooflineObservatoryStage'))");
    expect(appSrc).toContain("lazy(() => import('./components/DeepWorkbench'))");
    expect(appSrc).toContain("lazy(() => import('./components/ProjectDocsDrawer'))");
  });

  it('validates 4-Stop Guided Tour C2 smoothstep math, spherical interpolation, cycling, and manual cancel', () => {
    expect(ROOFLINE_GUIDED_TOUR_STOPS).toHaveLength(4);
    expect(ROOFLINE_GUIDED_TOUR_STOPS[0].id).toBe('warp-scheduler-arm');
    expect(ROOFLINE_GUIDED_TOUR_STOPS[0].titleEn).toBe('Warp-Scheduler Matrix Arm & Profiler Console');
    const emojiRe = /\p{Extended_Pictographic}/u;
    const humanActorRe = /CUDA Kernel Architect|Kiến Trúc Sư CUDA|Kỹ sư hệ thống ML|ML Systems Engineer/i;
    for (const stop of ROOFLINE_GUIDED_TOUR_STOPS) {
      expect(stop.titleEn.length).toBeGreaterThan(8);
      expect(stop.titleVi.length).toBeGreaterThan(8);
      expect(stop.titleVi).not.toBe(stop.titleEn);
      const joined = stop.titleEn + stop.titleVi + stop.captionEn + stop.captionVi;
      expect(emojiRe.test(joined)).toBe(false);
      expect(humanActorRe.test(joined)).toBe(false);
    }

    // C2 smoothstep boundary & symmetry checks
    expect(smoothstepC2(-0.5)).toBe(0);
    expect(smoothstepC2(0)).toBe(0);
    expect(smoothstepC2(0.5)).toBeCloseTo(0.5, 6);
    expect(smoothstepC2(1)).toBe(1);
    expect(smoothstepC2(1.5)).toBe(1);
    // Near-zero slope at endpoints (C1 & C2 smoothness)
    expect(smoothstepC2(0.01)).toBeLessThan(0.0001);
    expect(1 - smoothstepC2(0.99)).toBeLessThan(0.0001);

    // Shortest angle wrap across PI/-PI
    expect(Math.abs(shortestAngleDelta(Math.PI - 0.1, -Math.PI + 0.1))).toBeCloseTo(0.2, 5);

    // Zero-allocation spherical pose evaluation hits start and end cleanly
    const outPos = { x: 0, y: 0, z: 0 };
    const outTarget = { x: 0, y: 0, z: 0 };
    const s0 = getRooflineTourStop(0);
    const s1 = getRooflineTourStop(1);
    evaluateTourCameraPose(s0.position, s0.target, s1.position, s1.target, 0, outPos, outTarget);
    expect(outPos.x).toBeCloseTo(s0.position[0], 3);
    expect(outPos.y).toBeCloseTo(s0.position[1], 3);
    expect(outPos.z).toBeCloseTo(s0.position[2], 3);

    evaluateTourCameraPose(s0.position, s0.target, s1.position, s1.target, 1, outPos, outTarget);
    expect(outPos.x).toBeCloseTo(s1.position[0], 3);
    expect(outPos.y).toBeCloseTo(s1.position[1], 3);
    expect(outPos.z).toBeCloseTo(s1.position[2], 3);
    expect(outTarget.x).toBeCloseTo(s1.target[0], 3);

    // Full tour state machine glides -> dwells -> advances across all 4 stops and wraps
    let state = startGuidedTour([2.1, 8.6, 14.0], [0.1, 2.3, -1.6], 0);
    expect(state.active).toBe(true);
    expect(state.stopIndex).toBe(0);

    // Paused does not advance
    const pausedStep = stepGuidedTour(state, 0.2, outPos, outTarget, true);
    expect(pausedStep.state.stageElapsedSec).toBe(0);

    const visitedStops: number[] = [state.stopIndex];
    for (let i = 0; i < 160; i++) {
      const res = stepGuidedTour(state, 0.2, outPos, outTarget, false);
      state = res.state;
      if (res.stopChanged) {
        visitedStops.push(res.stop.index);
      }
    }
    expect(visitedStops.slice(0, 5)).toEqual([0, 1, 2, 3, 0]);

    // Jump & manual cancel
    const jumped = jumpToGuidedTourStop([0, 5, 10], [0, 1, 0], 2);
    expect(jumped.stopIndex).toBe(2);
    const cancelled = cancelGuidedTour(jumped);
    expect(cancelled.active).toBe(false);
    expect(createIdleTourState().active).toBe(false);
  });

  it('keeps Web Audio foley muted by default with zero AudioContext, safe fallback, modulation, and immediate pause/dispose', () => {
    // 1. Safe no-op fallback when AudioContext is absent
    const fallbackFoley = new RooflineAudioFoley({
      createContext: () => null,
      autoBindLifecycle: false,
    });
    expect(fallbackFoley.isEnabled).toBe(false);
    expect(fallbackFoley.hasAudioContext).toBe(false);
    expect(fallbackFoley.toggle()).toBe(false);
    expect(fallbackFoley.hasAudioContext).toBe(false);
    expect(() => fallbackFoley.tick(0.05, false)).not.toThrow();
    expect(() => fallbackFoley.playPhaseTransition('ridge-lock', true)).not.toThrow();
    fallbackFoley.dispose();

    // 2. Opt-in synthesis, modulation, pause & disposal with mocked AudioContext
    const mock = createMockAudioContext();
    const createSpy = vi.fn(() => mock.ctx);
    const foley = new RooflineAudioFoley({
      createContext: createSpy,
      autoBindLifecycle: false,
    });

    // Zero AudioContext created while muted
    expect(createSpy).not.toHaveBeenCalled();
    expect(foley.isEnabled).toBe(false);
    expect(foley.isSilenced).toBe(true);
    foley.tick(0.05, false);
    foley.playPhaseTransition('sram-tiling', true);
    expect(createSpy).not.toHaveBeenCalled();

    // User clicks Sound ON -> creates AudioContext and starts server-bay hum
    expect(foley.toggle()).toBe(true);
    expect(createSpy).toHaveBeenCalledTimes(1);
    expect(foley.hasAudioContext).toBe(true);
    expect(foley.isSilenced).toBe(false);
    expect(mock.oscCreated.length).toBeGreaterThanOrEqual(2);

    // Modulation responds to arithmetic intensity & FlashAttention-3
    const lowMod = computeFoleyModulation({
      arithmeticIntensity: 12,
      ridgeAi: 400,
      attention: 'naive',
      phaseId: 'naive-gemm',
      smOccupancyPct: 28,
    });
    const peakMod = computeFoleyModulation({
      arithmeticIntensity: 1200,
      ridgeAi: 400,
      attention: 'flash3',
      phaseId: 'ridge-lock',
      smOccupancyPct: 98,
    });
    expect(peakMod.pulseHz).toBeGreaterThan(lowMod.pulseHz);
    expect(peakMod.clickFreqHz).toBeGreaterThan(lowMod.clickFreqHz);
    expect(peakMod.humCutoffHz).toBeGreaterThan(lowMod.humCutoffHz);

    // Tick triggers warp-scheduler clicks & phase transition plays harmonic chord
    const beforeClicks = mock.oscCreated.length;
    foley.updateTelemetry({
      arithmeticIntensity: 1200,
      ridgeAi: 400,
      attention: 'flash3',
      phaseId: 'ridge-lock',
      smOccupancyPct: 98,
    });
    for (let i = 0; i < 12; i++) {
      foley.tick(0.05, false);
    }
    expect(mock.oscCreated.length).toBeGreaterThan(beforeClicks);

    const beforeChord = mock.oscCreated.length;
    foley.playPhaseTransition('ridge-lock', true);
    expect(mock.oscCreated.length).toBe(beforeChord + 5);

    const beforeChime = mock.oscCreated.length;
    foley.playTourStopChime(1);
    expect(mock.oscCreated.length).toBe(beforeChime + 1);

    // External pause (Docs open / tvt:pause-bg-webgl) immediately silences & suspends
    foley.setExternalPause(true);
    expect(foley.isSilenced).toBe(true);
    expect(mock.spies.suspend).toHaveBeenCalled();

    // Resumes when pause clears while user has Sound ON
    foley.setExternalPause(false);
    expect(foley.isSilenced).toBe(false);
    expect(mock.spies.resume).toHaveBeenCalled();

    // Dispose cleans up and closes AudioContext
    foley.dispose();
    expect(foley.isDisposed).toBe(true);
    expect(foley.hasAudioContext).toBe(false);
    expect(mock.spies.close).toHaveBeenCalledTimes(1);
  });

  it('exposes bilingual Tour and Sound toolbar pills in RooflineObservatoryStage with manual drag/wheel tour cancel', () => {
    const stageSrc = fs.readFileSync(
      path.join(SRC_ROOT, 'components', 'RooflineObservatoryStage.tsx'),
      'utf-8',
    );
    expect(stageSrc).toContain('data-testid="stage-tour-btn"');
    expect(stageSrc).toContain('data-testid="stage-sound-btn"');
    expect(stageSrc).toContain('Sound: OFF');
    expect(stageSrc).toContain('Sound: ON');
    expect(stageSrc).toContain('Âm Thanh: TẮT');
    expect(stageSrc).toContain('Âm Thanh: BẬT');
    expect(stageSrc).toContain('Tham Quan');
    expect(stageSrc).toContain('stopGuidedTourGracefully');
  });
});
