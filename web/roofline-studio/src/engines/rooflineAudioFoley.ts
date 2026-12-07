import type { AttentionMode } from './observatoryModel';
import type { RooflineActivityPhaseId } from './rooflineActivityDirector';

export interface RooflineFoleyTelemetry {
  readonly arithmeticIntensity: number;
  readonly ridgeAi: number;
  readonly attention: AttentionMode;
  readonly phaseId: RooflineActivityPhaseId;
  readonly smOccupancyPct: number;
}

export interface FoleyModulationSpec {
  readonly intensityRatio: number;
  readonly pulseHz: number;
  readonly clickFreqHz: number;
  readonly clickGain: number;
  readonly humCutoffHz: number;
  readonly humGain: number;
}

export interface RooflineAudioFoleyOptions {
  readonly createContext?: () => AudioContext | null;
  readonly autoBindLifecycle?: boolean;
}

/**
 * Pure deterministic acoustics mapper coupling GPU roofline arithmetic intensity,
 * FlashAttention-3 SRAM tiling, and SM occupancy to procedural Web Audio synthesis parameters.
 */
export function computeFoleyModulation(input: RooflineFoleyTelemetry): FoleyModulationSpec {
  const safeRidge = Math.max(1, input.ridgeAi);
  const safeAi = Math.max(0.1, input.arithmeticIntensity);
  const ratioRaw = safeAi / safeRidge;
  const intensityRatio = Math.max(0, Math.min(1, Math.log10(1 + ratioRaw * 9)));

  const occ01 = Math.max(0.1, Math.min(1, input.smOccupancyPct / 100));
  const isFlash = input.attention === 'flash3';
  const phaseBoost =
    input.phaseId === 'ridge-lock'
      ? 1.15
      : input.phaseId === 'fp8-tensor'
        ? 1.25
        : input.phaseId === 'sram-tiling'
          ? 0.95
          : 0.55;

  const pulseHz = Number(
    Math.max(1.8, Math.min(8.5, (2.1 + intensityRatio * 3.8 + (isFlash ? 1.1 : 0)) * phaseBoost)).toFixed(2),
  );
  const clickFreqHz = Math.round(
    (isFlash ? 820 : 390) + intensityRatio * 560 + occ01 * 240,
  );
  const clickGain = Number((0.018 + occ01 * 0.018).toFixed(4));
  const humCutoffHz = Math.round(145 + occ01 * 85 + intensityRatio * 30);
  const humGain = Number((0.022 + occ01 * 0.014).toFixed(4));

  return {
    intensityRatio,
    pulseHz,
    clickFreqHz,
    clickGain,
    humCutoffHz,
    humGain,
  };
}

function defaultCreateAudioContext(): AudioContext | null {
  if (typeof window === 'undefined') return null;
  const win = window as unknown as {
    AudioContext?: typeof AudioContext;
    webkitAudioContext?: typeof AudioContext;
  };
  const Ctor = win.AudioContext ?? win.webkitAudioContext;
  if (typeof Ctor !== 'function') return null;
  try {
    return new Ctor();
  } catch {
    return null;
  }
}

/**
 * Opt-in Procedural Web Audio GPU Tensor Roofline Observatory Foley.
 * - Muted by default: creates ZERO AudioContext until user explicitly toggles Sound ON.
 * - Zero external audio assets or CDN fetches ($0, strict CSP safe).
 * - Immediately silences on tvt:pause-bg-webgl, document.hidden, docs open, or dispose().
 */
export class RooflineAudioFoley {
  private readonly createContextFn: () => AudioContext | null;
  private readonly autoBindLifecycle: boolean;

  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private humGainNode: GainNode | null = null;
  private humFilter: BiquadFilterNode | null = null;
  private humOscA: OscillatorNode | null = null;
  private humOscB: OscillatorNode | null = null;

  private enabled = false;
  private modalPaused = false;
  private docHidden = false;
  private disposed = false;
  private lifecycleBound = false;

  private pulseAccumSec = 0;
  private stepToggle = 0;
  private lastTelemetry: RooflineFoleyTelemetry = {
    arithmeticIntensity: 64,
    ridgeAi: 250,
    attention: 'naive',
    phaseId: 'naive-gemm',
    smOccupancyPct: 28,
  };

  public constructor(options: RooflineAudioFoleyOptions = {}) {
    this.createContextFn = options.createContext ?? defaultCreateAudioContext;
    this.autoBindLifecycle = options.autoBindLifecycle ?? true;

    if (typeof document !== 'undefined') {
      this.docHidden = document.hidden;
    }
    if (this.autoBindLifecycle) {
      this.bindLifecycle();
    }
  }

  public get isEnabled(): boolean {
    return this.enabled;
  }

  public get hasAudioContext(): boolean {
    return this.ctx !== null;
  }

  public get isSilenced(): boolean {
    return this.disposed || !this.enabled || this.modalPaused || this.docHidden;
  }

  public get isDisposed(): boolean {
    return this.disposed;
  }

  public setEnabled(next: boolean): boolean {
    if (this.disposed) return false;
    if (next === this.enabled) return this.enabled;

    if (!next) {
      this.enabled = false;
      this.applySilenceState(true);
      return false;
    }

    if (!this.ensureAudioGraph()) {
      this.enabled = false;
      return false;
    }

    this.enabled = true;
    this.applySilenceState(false);
    this.updateTelemetry(this.lastTelemetry);
    return true;
  }

  public toggle(): boolean {
    return this.setEnabled(!this.enabled);
  }

  public setExternalPause(paused: boolean): void {
    if (this.disposed || this.modalPaused === paused) return;
    this.modalPaused = paused;
    this.applySilenceState(this.isSilenced);
  }

  public updateTelemetry(telemetry: RooflineFoleyTelemetry): void {
    this.lastTelemetry = telemetry;
    if (!this.ctx || !this.humFilter || !this.humGainNode || this.isSilenced) return;
    const mod = computeFoleyModulation(telemetry);
    const now = this.ctx.currentTime;
    try {
      this.humFilter.frequency.setTargetAtTime(mod.humCutoffHz, now, 0.14);
      this.humGainNode.gain.setTargetAtTime(mod.humGain, now, 0.14);
    } catch {
      // Safe no-op on stubbed contexts
    }
  }

  /**
   * Advances rhythmic warp-scheduler SRAM/HBM tile-burst clicks in sync with stage animation loop.
   */
  public tick(dtSec: number, stagePaused: boolean): void {
    if (this.isSilenced || stagePaused || !this.ctx || !this.masterGain) return;
    const dt = Number.isFinite(dtSec) && dtSec > 0 ? Math.min(0.05, dtSec) : 0;
    if (dt <= 0) return;

    const mod = computeFoleyModulation(this.lastTelemetry);
    const intervalSec = 1 / Math.max(0.5, mod.pulseHz);
    this.pulseAccumSec += dt;
    if (this.pulseAccumSec >= intervalSec) {
      this.pulseAccumSec %= intervalSec;
      this.triggerTileBurstClick(mod);
    }
  }

  /**
   * Synthesizes a domain-tailored harmonic chord on GPU choreography phase transition.
   */
  public playPhaseTransition(phaseId: RooflineActivityPhaseId, isComputeBound: boolean): void {
    if (this.isSilenced || !this.ctx || !this.masterGain) return;

    const notesHz: readonly number[] =
      phaseId === 'ridge-lock'
        ? [293.66, 440.0, 554.37, 659.25, 880.0]
        : phaseId === 'fp8-tensor'
          ? [392.0, 493.88, 587.33, 783.99]
          : phaseId === 'sram-tiling'
            ? [329.63, 440.0, 493.88]
            : [220.0, 233.08];

    const wave: OscillatorType =
      phaseId === 'naive-gemm' ? 'triangle' : isComputeBound ? 'sine' : 'triangle';
    const baseDecay = phaseId === 'ridge-lock' ? 0.52 : phaseId === 'naive-gemm' ? 0.2 : 0.34;
    const now = this.ctx.currentTime;

    notesHz.forEach((freq, idx) => {
      if (!this.ctx || !this.masterGain) return;
      try {
        const osc = this.ctx.createOscillator();
        const gain = this.ctx.createGain();
        osc.type = wave;
        osc.frequency.setValueAtTime(freq, now + idx * 0.032);

        const peakGain = (phaseId === 'ridge-lock' ? 0.028 : 0.022) / Math.max(1, Math.sqrt(notesHz.length));
        const startAt = now + idx * 0.032;
        gain.gain.setValueAtTime(0.0001, startAt);
        gain.gain.linearRampToValueAtTime(peakGain, startAt + 0.018);
        gain.gain.exponentialRampToValueAtTime(0.0001, startAt + baseDecay);

        osc.connect(gain);
        gain.connect(this.masterGain);
        osc.start(startAt);
        osc.stop(startAt + baseDecay + 0.03);
      } catch {
        // Ignore partial Web Audio mock limitations
      }
    });
  }

  /**
   * Subtle crystalline chime on Guided Camera Tour stop selection when Sound is ON.
   */
  public playTourStopChime(stopIndex: number): void {
    if (this.isSilenced || !this.ctx || !this.masterGain) return;
    const scale = [523.25, 587.33, 659.25, 783.99];
    const freq = scale[Math.abs(stopIndex) % scale.length];
    const now = this.ctx.currentTime;
    try {
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(freq, now);
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(0.022, now + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.26);
      osc.connect(gain);
      gain.connect(this.masterGain);
      osc.start(now);
      osc.stop(now + 0.28);
    } catch {
      // Safe fallback
    }
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.enabled = false;
    this.unbindLifecycle();

    try {
      this.humOscA?.stop();
      this.humOscB?.stop();
    } catch {
      // Already stopped
    }
    try {
      this.humOscA?.disconnect();
      this.humOscB?.disconnect();
      this.humFilter?.disconnect();
      this.humGainNode?.disconnect();
      this.masterGain?.disconnect();
    } catch {
      // Safe cleanup
    }

    const activeCtx = this.ctx;
    this.ctx = null;
    this.masterGain = null;
    this.humGainNode = null;
    this.humFilter = null;
    this.humOscA = null;
    this.humOscB = null;

    if (activeCtx && typeof activeCtx.close === 'function') {
      try {
        void Promise.resolve(activeCtx.close()).catch(() => undefined);
      } catch {
        // Safe cleanup
      }
    }
  }

  private ensureAudioGraph(): boolean {
    if (this.ctx) return true;
    const ctx = this.createContextFn();
    if (!ctx) return false;

    try {
      const masterGain = ctx.createGain();
      masterGain.gain.setValueAtTime(0.0001, ctx.currentTime);
      masterGain.connect(ctx.destination);

      const humFilter = ctx.createBiquadFilter();
      humFilter.type = 'lowpass';
      humFilter.frequency.setValueAtTime(175, ctx.currentTime);
      humFilter.Q.setValueAtTime(0.8, ctx.currentTime);

      const humGainNode = ctx.createGain();
      humGainNode.gain.setValueAtTime(0.024, ctx.currentTime);

      // Quiet liquid-cooled DGX/Blackwell compute bay hum (58 Hz + 116.4 Hz detuned pair)
      const humOscA = ctx.createOscillator();
      humOscA.type = 'sine';
      humOscA.frequency.setValueAtTime(58, ctx.currentTime);

      const humOscB = ctx.createOscillator();
      humOscB.type = 'triangle';
      humOscB.frequency.setValueAtTime(116.4, ctx.currentTime);

      humOscA.connect(humFilter);
      humOscB.connect(humFilter);
      humFilter.connect(humGainNode);
      humGainNode.connect(masterGain);

      humOscA.start();
      humOscB.start();

      this.ctx = ctx;
      this.masterGain = masterGain;
      this.humFilter = humFilter;
      this.humGainNode = humGainNode;
      this.humOscA = humOscA;
      this.humOscB = humOscB;
      return true;
    } catch {
      try {
        void Promise.resolve(ctx.close?.()).catch(() => undefined);
      } catch {
        // Ignore
      }
      return false;
    }
  }

  private triggerTileBurstClick(mod: FoleyModulationSpec): void {
    if (!this.ctx || !this.masterGain) return;
    const now = this.ctx.currentTime;
    this.stepToggle = (this.stepToggle + 1) % 4;
    const harmonicScale = this.stepToggle === 0 ? 1.0 : this.stepToggle === 2 ? 1.25 : 0.875;

    try {
      const osc = this.ctx.createOscillator();
      const filter = this.ctx.createBiquadFilter();
      const gain = this.ctx.createGain();

      osc.type = this.lastTelemetry.attention === 'flash3' ? 'sine' : 'triangle';
      osc.frequency.setValueAtTime(mod.clickFreqHz * harmonicScale, now);
      osc.frequency.exponentialRampToValueAtTime(
        Math.max(120, mod.clickFreqHz * harmonicScale * 0.62),
        now + 0.038,
      );

      filter.type = 'bandpass';
      filter.frequency.setValueAtTime(mod.clickFreqHz * harmonicScale, now);
      filter.Q.setValueAtTime(3.2, now);

      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(mod.clickGain, now + 0.004);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.045);

      osc.connect(filter);
      filter.connect(gain);
      gain.connect(this.masterGain);

      osc.start(now);
      osc.stop(now + 0.055);
    } catch {
      // Safe fallback
    }
  }

  private applySilenceState(silence: boolean): void {
    if (!this.ctx || !this.masterGain) return;
    const now = this.ctx.currentTime;
    try {
      if (silence) {
        this.masterGain.gain.cancelScheduledValues?.(now);
        this.masterGain.gain.setTargetAtTime(0.0001, now, 0.025);
        if (typeof this.ctx.suspend === 'function' && this.ctx.state !== 'suspended') {
          void Promise.resolve(this.ctx.suspend()).catch(() => undefined);
        }
      } else {
        if (typeof this.ctx.resume === 'function' && this.ctx.state === 'suspended') {
          void Promise.resolve(this.ctx.resume()).catch(() => undefined);
        }
        this.masterGain.gain.cancelScheduledValues?.(now);
        this.masterGain.gain.setTargetAtTime(0.85, now, 0.06);
      }
    } catch {
      // Safe fallback
    }
  }

  private readonly handleModalPause = (ev: Event): void => {
    const paused = Boolean((ev as CustomEvent<{ paused?: boolean }>).detail?.paused);
    this.setExternalPause(paused);
  };

  private readonly handleVisibilityChange = (): void => {
    if (typeof document === 'undefined') return;
    this.docHidden = document.hidden;
    this.applySilenceState(this.isSilenced);
  };

  private bindLifecycle(): void {
    if (this.lifecycleBound) return;
    this.lifecycleBound = true;
    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', this.handleVisibilityChange);
    }
    if (typeof window !== 'undefined') {
      window.addEventListener('tvt:pause-bg-webgl', this.handleModalPause);
    }
  }

  private unbindLifecycle(): void {
    if (!this.lifecycleBound) return;
    this.lifecycleBound = false;
    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', this.handleVisibilityChange);
    }
    if (typeof window !== 'undefined') {
      window.removeEventListener('tvt:pause-bg-webgl', this.handleModalPause);
    }
  }
}
