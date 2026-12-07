import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  ROOFLINE_ACTIVITY_PHASES,
  clampDirectorDelta,
  createRooflineDirectorState,
  getRooflineActivityPhase,
  nextRooflineActivityPhaseId,
  prevRooflineActivityPhaseId,
  selectRooflineActivityPhase,
  stepRooflineActivityDirector,
  toggleRooflineAutoCycle,
} from '../rooflineActivityDirector';

const THIS_DIR = path.dirname(fileURLToPath(import.meta.url));
const SRC_ROOT = path.resolve(THIS_DIR, '../..');

describe('Roofline Living World Activity Director', () => {
  it('defines 4 distinct bilingual GPU profiling phases with zero UI emojis', () => {
    expect(ROOFLINE_ACTIVITY_PHASES).toHaveLength(4);
    const ids = ROOFLINE_ACTIVITY_PHASES.map((p) => p.id);
    expect(ids).toEqual(['naive-gemm', 'sram-tiling', 'fp8-tensor', 'ridge-lock']);

    const emojiRe = /\p{Extended_Pictographic}/u;
    for (const p of ROOFLINE_ACTIVITY_PHASES) {
      expect(p.labelEn.trim().length).toBeGreaterThan(0);
      expect(p.labelVi.trim().length).toBeGreaterThan(0);
      expect(p.labelVi).not.toBe(p.labelEn);
      expect(p.summaryEn.trim().length).toBeGreaterThan(10);
      expect(p.summaryVi.trim().length).toBeGreaterThan(10);
      expect(emojiRe.test(p.labelEn + p.labelVi + p.summaryEn + p.summaryVi)).toBe(false);
    }

    expect(getRooflineActivityPhase('sram-tiling').labelEn).toContain('Tiling');
  });

  it('supports manual phase selection, cyclic prev/next navigation, and auto-cycle toggling', () => {
    const initial = createRooflineDirectorState('naive-gemm', true);
    expect(initial.activePhaseId).toBe('naive-gemm');
    expect(initial.autoCycle).toBe(true);

    expect(nextRooflineActivityPhaseId('naive-gemm')).toBe('sram-tiling');
    expect(nextRooflineActivityPhaseId('ridge-lock')).toBe('naive-gemm');
    expect(prevRooflineActivityPhaseId('naive-gemm')).toBe('ridge-lock');
    expect(prevRooflineActivityPhaseId('fp8-tensor')).toBe('sram-tiling');

    // Manual phase click switches immediately and disables auto-cycle by default
    const selected = selectRooflineActivityPhase(initial, 'fp8-tensor');
    expect(selected.activePhaseId).toBe('fp8-tensor');
    expect(selected.autoCycle).toBe(false);
    expect(selected.phaseElapsedSec).toBe(0);

    // Keep auto-cycle when requested
    const kept = selectRooflineActivityPhase(initial, 'sram-tiling', true);
    expect(kept.autoCycle).toBe(true);

    // Toggle auto-cycle on/off
    const toggled = toggleRooflineAutoCycle(selected);
    expect(toggled.autoCycle).toBe(true);
    expect(toggleRooflineAutoCycle(toggled).autoCycle).toBe(false);
  });

  it('clamps dt <= 0.05, pauses cleanly, and cycles through all 4 phases deterministically', () => {
    expect(clampDirectorDelta(-0.2)).toBe(0);
    expect(clampDirectorDelta(Number.NaN)).toBe(0);
    expect(clampDirectorDelta(0.016)).toBeCloseTo(0.016, 6);
    expect(clampDirectorDelta(1.25)).toBe(0.05);

    let state = createRooflineDirectorState('naive-gemm', true);
    const pausedRes = stepRooflineActivityDirector(state, 0.05, true);
    expect(pausedRes.phaseChanged).toBe(false);
    expect(pausedRes.state.phaseElapsedSec).toBe(0);

    const visited: string[] = [state.activePhaseId];
    // Step with 0.05s ticks across all 4 phases (4 * 7.5s = 30s -> 620 ticks)
    for (let i = 0; i < 620; i++) {
      const step = stepRooflineActivityDirector(state, 0.2, false); // clamped to 0.05
      state = step.state;
      if (step.phaseChanged) {
        visited.push(step.phase.id);
      }
    }

    expect(visited.slice(0, 5)).toEqual([
      'naive-gemm',
      'sram-tiling',
      'fp8-tensor',
      'ridge-lock',
      'naive-gemm',
    ]);
    expect(state.completedCycles).toBeGreaterThanOrEqual(1);
  });

  it('models physically consistent Memory-Wall stall -> SRAM Tiling -> FP8 Surge -> Ridge Lock progression', () => {
    const p1 = getRooflineActivityPhase('naive-gemm');
    const p2 = getRooflineActivityPhase('sram-tiling');
    const p3 = getRooflineActivityPhase('fp8-tensor');
    const p4 = getRooflineActivityPhase('ridge-lock');

    expect(p1.coupledAttention).toBe('naive');
    expect(p2.coupledAttention).toBe('flash3');
    expect(p3.coupledAttention).toBe('flash3');
    expect(p4.coupledAttention).toBe('flash3');

    // Memory wall drops dramatically after SRAM tiling activates
    expect(p1.rig.memoryWallPulse).toBeGreaterThan(0.8);
    expect(p2.rig.memoryWallPulse).toBeLessThan(0.25);
    expect(p2.rig.hbmSavingsMultiplier).toBeGreaterThanOrEqual(8.0);
    expect(p2.rig.tilingHaloIntensity).toBeGreaterThan(p1.rig.tilingHaloIntensity);

    // Occupancy rises monotonically toward peak efficiency
    expect(p2.rig.smOccupancyPct).toBeGreaterThan(p1.rig.smOccupancyPct);
    expect(p3.rig.smOccupancyPct).toBeGreaterThan(p2.rig.smOccupancyPct);
    expect(p4.rig.smOccupancyPct).toBeGreaterThanOrEqual(p3.rig.smOccupancyPct);

    // Ridge crown climbs and locks at peak in Phase 4
    expect(p4.rig.ridgeCrownIntensity).toBeGreaterThan(p1.rig.ridgeCrownIntensity);
    expect(p4.rig.ridgeCrownElevation).toBe(1.0);
    expect(p3.rig.tileSpeed).toBeGreaterThan(p2.rig.tileSpeed);

    // Non-human silicon-compute robotics: arm modes, cooling-fin flare & optical feed beam
    expect(ROOFLINE_ACTIVITY_PHASES.map((p) => p.rig.armMode)).toEqual([
      'stall-scan',
      'tile-transfer',
      'fp8-surge',
      'ridge-lock',
    ]);
    expect(p3.rig.coolingFinFlare).toBeGreaterThan(p1.rig.coolingFinFlare);
    expect(p2.rig.feedBeamIntensity).toBeGreaterThan(p1.rig.feedBeamIntensity);
    expect(p3.rig.feedBeamIntensity).toBeGreaterThan(p2.rig.feedBeamIntensity);
  });

  it('enforces Zero PointLights & Wave 21C Context-Authentic Non-Human Silicon Robotics invariants in livingRooflineActors.ts', () => {
    const actorSrc = fs.readFileSync(
      path.join(SRC_ROOT, 'scene', 'livingRooflineActors.ts'),
      'utf-8',
    );
    expect(actorSrc).not.toMatch(/new\s+THREE\.PointLight\b/);
    expect(actorSrc).not.toMatch(/new\s+THREE\.SpotLight\b/);

    // Zero cartoon human figure remnants
    for (const forbidden of ['engineerRoot', 'hairDome', 'glassesGroup', 'smileArc', 'skinMat']) {
      expect(actorSrc).not.toContain(forbidden);
    }

    // Articulated Warp-Scheduler Matrix Arm + HBM3e Optical-Bus Shuttles + SRAM Cooling-Fin Actuators
    expect(actorSrc).toContain('WarpSchedulerMatrixArm');
    expect(actorSrc).toContain('azimuthPivot');
    expect(actorSrc).toContain('shoulderPivot');
    expect(actorSrc).toContain('elbowPivot');
    expect(actorSrc).toContain('wristPivot');
    expect(actorSrc).toContain('armFeedBeam');
    expect(actorSrc).toContain('hbmRampCurve');
    expect(actorSrc).toContain('shuttleChassisMesh');
    expect(actorSrc).toContain('sramFinBodyMesh');
    expect(actorSrc).toContain('updateCoolingFins');
  });
});
