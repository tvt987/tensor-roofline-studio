import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { StudioStageRuntime, type RenderTier } from '../graphics';
import {
  HERO_ANCHOR,
  HERO_RADIUS,
  KV_GRID_COLS,
  OBSERVATORY_CAMERA_PRESETS,
  buildRooflineObservatory,
  type ObservatoryPick,
  type RooflineObservatoryController,
} from '../scene/buildRooflineObservatory';
import type {
  CameraPreset,
  LightingMode,
  ObservatorySnapshot,
} from '../engines/observatoryModel';
import {
  ROOFLINE_ACTIVITY_PHASES,
  createRooflineDirectorState,
  getRooflineActivityPhase,
  nextRooflineActivityPhaseId,
  stepRooflineActivityDirector,
  type RooflineActivityPhaseId,
  type RooflineDirectorState,
} from '../engines/rooflineActivityDirector';
import { RooflineAudioFoley } from '../engines/rooflineAudioFoley';
import {
  ROOFLINE_GUIDED_TOUR_STOPS,
  cancelGuidedTour,
  createIdleTourState,
  getRooflineTourStop,
  jumpToGuidedTourStop,
  startGuidedTour,
  stepGuidedTour,
  type GuidedTourRuntimeState,
} from '../engines/rooflineGuidedTour';
import type { Locale } from '../i18n/translations';

export interface RooflineObservatoryStageProps {
  locale: Locale;
  snapshot: ObservatorySnapshot;
  lighting: LightingMode;
  onLightingChange: (next: LightingMode) => void;
  cutaway: boolean;
  onToggleCutaway: (force?: boolean) => void;
  cameraPreset: CameraPreset;
  onCameraPresetChange: (preset: CameraPreset) => void;
  paused: boolean;
  onTogglePaused: () => void;
  cameraResetTick: number;
  onTogglePagedAttention: () => void;
  onToggleAttentionMode: () => void;
  activityPhase: RooflineActivityPhaseId;
  autoCycle: boolean;
  onSelectActivityPhase: (phaseId: RooflineActivityPhaseId, keepAutoCycle?: boolean) => void;
  onToggleAutoCycle: () => void;
  docsOpen?: boolean;
}

interface CameraFlight {
  active: boolean;
  startMs: number;
  durationMs: number;
  fromPos: THREE.Vector3;
  toPos: THREE.Vector3;
  fromTarget: THREE.Vector3;
  toTarget: THREE.Vector3;
}

const BLOCK_STATE_LABELS_EN = ['FREE SLOT', 'SHARED CoW PREFIX', 'ACTIVE KV PAGE', 'CONTIGUOUS WASTE'] as const;
const BLOCK_STATE_LABELS_VI = ['Ô TRỐNG', 'TIỀN TỐ CoW CHUNG', 'TRANG KV HOẠT ĐỘNG', 'PHÂN MẢNH LIÊN TỤC'] as const;

export const RooflineObservatoryStage: React.FC<RooflineObservatoryStageProps> = ({
  locale,
  snapshot,
  lighting,
  onLightingChange,
  cutaway,
  onToggleCutaway,
  cameraPreset,
  onCameraPresetChange,
  paused,
  onTogglePaused,
  cameraResetTick,
  onTogglePagedAttention,
  onToggleAttentionMode,
  activityPhase,
  autoCycle,
  onSelectActivityPhase,
  onToggleAutoCycle,
  docsOpen = false,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const fpsReadoutRef = useRef<HTMLSpanElement | null>(null);

  const [selectedBlock, setSelectedBlock] = useState<number | null>(null);
  const [hoveredPick, setHoveredPick] = useState<ObservatoryPick | null>(null);
  const [hoverCoords, setHoverCoords] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [webglError, setWebglError] = useState<string | null>(null);
  const [tourActive, setTourActive] = useState<boolean>(false);
  const [tourStopIndex, setTourStopIndex] = useState<number>(0);
  const [soundEnabled, setSoundEnabled] = useState<boolean>(false);

  const pausedRef = useRef(paused);
  pausedRef.current = paused;

  const runtimeRef = useRef<StudioStageRuntime | null>(null);
  const controllerRef = useRef<RooflineObservatoryController | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const foleyRef = useRef<RooflineAudioFoley | null>(null);
  const tourStateRef = useRef<GuidedTourRuntimeState>(createIdleTourState());
  const prevPhaseForAudioRef = useRef<RooflineActivityPhaseId>(activityPhase);

  const snapshotRef = useRef(snapshot);
  snapshotRef.current = snapshot;
  const lightingRef = useRef(lighting);
  lightingRef.current = lighting;
  const cutawayRef = useRef(cutaway);
  cutawayRef.current = cutaway;
  const selectedBlockRef = useRef(selectedBlock);
  selectedBlockRef.current = selectedBlock;
  const activityPhaseRef = useRef<RooflineActivityPhaseId>(activityPhase);
  activityPhaseRef.current = activityPhase;

  const directorStateRef = useRef<RooflineDirectorState>(
    createRooflineDirectorState(activityPhase, autoCycle),
  );
  useEffect(() => {
    directorStateRef.current = {
      ...directorStateRef.current,
      activePhaseId: activityPhase,
      autoCycle,
      phaseElapsedSec: 0,
    };
  }, [activityPhase, autoCycle]);

  const onToggleCutawayRef = useRef(onToggleCutaway);
  onToggleCutawayRef.current = onToggleCutaway;
  const onToggleAttentionRef = useRef(onToggleAttentionMode);
  onToggleAttentionRef.current = onToggleAttentionMode;
  const onCameraPresetChangeRef = useRef(onCameraPresetChange);
  onCameraPresetChangeRef.current = onCameraPresetChange;
  const onSelectActivityPhaseRef = useRef(onSelectActivityPhase);
  onSelectActivityPhaseRef.current = onSelectActivityPhase;

  const flightRef = useRef<CameraFlight>({
    active: false,
    startMs: 0,
    durationMs: 520,
    fromPos: new THREE.Vector3(),
    toPos: new THREE.Vector3(),
    fromTarget: new THREE.Vector3(),
    toTarget: new THREE.Vector3(),
  });

  const stopGuidedTourGracefully = useCallback(() => {
    if (!tourStateRef.current.active) return;
    tourStateRef.current = cancelGuidedTour(tourStateRef.current);
    setTourActive(false);
  }, []);

  const handleJumpTourStop = useCallback((stopIdx: number) => {
    const cam = cameraRef.current;
    const ctrl = controlsRef.current;
    if (!cam || !ctrl) return;
    flightRef.current.active = false;
    ctrl.autoRotate = false;
    onToggleCutawayRef.current(false);

    const stop = getRooflineTourStop(stopIdx);
    tourStateRef.current = jumpToGuidedTourStop(
      [cam.position.x, cam.position.y, cam.position.z],
      [ctrl.target.x, ctrl.target.y, ctrl.target.z],
      stop.index,
    );
    setTourActive(true);
    setTourStopIndex(stop.index);
    onSelectActivityPhaseRef.current(stop.coupledPhase, false);
    foleyRef.current?.playTourStopChime(stop.index);
    runtimeRef.current?.requestImmediateRender();
  }, []);

  const handleToggleGuidedTour = useCallback(() => {
    if (tourStateRef.current.active) {
      stopGuidedTourGracefully();
      return;
    }
    const cam = cameraRef.current;
    const ctrl = controlsRef.current;
    if (!cam || !ctrl) return;
    flightRef.current.active = false;
    ctrl.autoRotate = false;
    onToggleCutawayRef.current(false);

    const nextTour = startGuidedTour(
      [cam.position.x, cam.position.y, cam.position.z],
      [ctrl.target.x, ctrl.target.y, ctrl.target.z],
      0,
    );
    tourStateRef.current = nextTour;
    const stop = getRooflineTourStop(nextTour.stopIndex);
    setTourActive(true);
    setTourStopIndex(stop.index);
    onSelectActivityPhaseRef.current(stop.coupledPhase, false);
    foleyRef.current?.playTourStopChime(stop.index);
    runtimeRef.current?.requestImmediateRender();
  }, [stopGuidedTourGracefully]);

  const handleToggleSound = useCallback(() => {
    if (!foleyRef.current) {
      foleyRef.current = new RooflineAudioFoley();
    }
    const foley = foleyRef.current;
    const nextEnabled = foley.toggle();
    setSoundEnabled(nextEnabled);
    if (nextEnabled) {
      const spec = getRooflineActivityPhase(activityPhaseRef.current);
      foley.updateTelemetry({
        arithmeticIntensity: snapshotRef.current.decodeAi,
        ridgeAi: snapshotRef.current.ridgeAi,
        attention: snapshotRef.current.attention,
        phaseId: spec.id,
        smOccupancyPct: spec.rig.smOccupancyPct,
      });
      foley.playPhaseTransition(spec.id, snapshotRef.current.prefillBound === 'COMPUTE_BOUND');
    }
  }, []);

  const flyToPreset = useCallback((preset: CameraPreset) => {
    stopGuidedTourGracefully();
    onCameraPresetChangeRef.current(preset);
    const cam = cameraRef.current;
    const ctrl = controlsRef.current;
    const spec = OBSERVATORY_CAMERA_PRESETS[preset];
    if (!cam || !ctrl) return;

    if (runtimeRef.current?.renderTier === 'balanced-swiftshader') {
      flightRef.current.active = false;
      cam.position.set(spec.position[0], spec.position[1], spec.position[2]);
      ctrl.target.set(spec.target[0], spec.target[1], spec.target[2]);
      ctrl.autoRotate = preset === 'hero' && !pausedRef.current;
      ctrl.update();
      runtimeRef.current.requestImmediateRender();
      return;
    }

    flightRef.current = {
      active: true,
      startMs: performance.now(),
      durationMs: 460,
      fromPos: cam.position.clone(),
      toPos: new THREE.Vector3(spec.position[0], spec.position[1], spec.position[2]),
      fromTarget: ctrl.target.clone(),
      toTarget: new THREE.Vector3(spec.target[0], spec.target[1], spec.target[2]),
    };
    ctrl.autoRotate = preset === 'hero' && !pausedRef.current;
    runtimeRef.current?.requestImmediateRender();
  }, [stopGuidedTourGracefully]);

  const zoomCameraByFactor = useCallback((factor: number) => {
    const cam = cameraRef.current;
    const ctrl = controlsRef.current;
    if (!cam || !ctrl) return;
    stopGuidedTourGracefully();
    flightRef.current.active = false;
    const offset = cam.position.clone().sub(ctrl.target);
    const nextLen = Math.max(4.5, Math.min(26.0, offset.length() * factor));
    offset.setLength(nextLen);
    cam.position.copy(ctrl.target).add(offset);
    ctrl.update();
    runtimeRef.current?.requestImmediateRender();
  }, [stopGuidedTourGracefully]);

  const prevPresetRef = useRef<CameraPreset>(cameraPreset);
  useEffect(() => {
    if (prevPresetRef.current !== cameraPreset) {
      prevPresetRef.current = cameraPreset;
      flyToPreset(cameraPreset);
    }
  }, [cameraPreset, flyToPreset]);

  useEffect(() => {
    if (cameraResetTick > 0) {
      onToggleCutawayRef.current(false);
      flyToPreset('hero');
    }
  }, [cameraResetTick, flyToPreset]);

  useEffect(() => {
    if (controlsRef.current) {
      controlsRef.current.autoRotate = cameraPreset === 'hero' && !paused && !tourActive;
    }
  }, [paused, cameraPreset, tourActive]);

  useEffect(() => {
    foleyRef.current?.setExternalPause(docsOpen);
  }, [docsOpen]);

  useEffect(() => {
    return () => {
      foleyRef.current?.dispose();
      foleyRef.current = null;
    };
  }, []);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;
    container.replaceChildren();

    const width = Math.max(container.clientWidth, 320);
    const height = Math.max(container.clientHeight, 320);
    const heroCam = OBSERVATORY_CAMERA_PRESETS.hero;
    const camera = new THREE.PerspectiveCamera(40, width / height, 0.1, 120);
    camera.position.set(heroCam.position[0], heroCam.position[1], heroCam.position[2]);
    cameraRef.current = camera;

    let runtime: StudioStageRuntime;
    let controller: RooflineObservatoryController;
    const placeholderScene = new THREE.Scene();

    try {
      runtime = new StudioStageRuntime({
        container,
        scene: placeholderScene,
        camera,
        hasRaycast: true,
        heroAnchor: HERO_ANCHOR,
        heroRadius: HERO_RADIUS,
        swiftshaderMaxDpr: 1.0,
        swiftshaderMinFrameIntervalMs: 145,
        onTelemetrySample: (fpsClamped: number, cpuMs: number, tier: RenderTier) => {
          if (fpsReadoutRef.current) {
            const tag = tier === 'high-gpu' ? 'GPU' : 'SW';
            fpsReadoutRef.current.textContent = `${fpsClamped} FPS · ${cpuMs.toFixed(1)}ms | ${tag}`;
          }
        },
      });
      controller = buildRooflineObservatory(runtime.renderer, runtime.registry, runtime.renderTier);
      runtime.setScene(controller.scene);
    } catch {
      setWebglError('WebGL2 context unavailable in this browser.');
      return;
    }

    runtimeRef.current = runtime;
    controllerRef.current = controller;

    const canvas = runtime.renderer.domElement;
    const controls = new OrbitControls(camera, canvas);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.rotateSpeed = 0.72;
    controls.enableZoom = false;
    controls.enablePan = false;
    controls.minDistance = 4.5;
    controls.maxDistance = 26.0;
    controls.maxPolarAngle = Math.PI * 0.485;
    controls.target.set(heroCam.target[0], heroCam.target[1], heroCam.target[2]);
    controls.autoRotate = true;
    controls.autoRotateSpeed = 0.34;
    controlsRef.current = controls;

    const onControlStart = () => {
      flightRef.current.active = false;
      controls.autoRotate = false;
      stopGuidedTourGracefully();
    };
    controls.addEventListener('start', onControlStart);

    const onModifierWheel = (ev: WheelEvent) => {
      if (ev.ctrlKey || ev.metaKey || ev.altKey) {
        ev.preventDefault();
        stopGuidedTourGracefully();
        const factor = ev.deltaY > 0 ? 1.1 : 0.91;
        const offset = camera.position.clone().sub(controls.target);
        const nextLen = Math.max(4.5, Math.min(26.0, offset.length() * factor));
        offset.setLength(nextLen);
        camera.position.copy(controls.target).add(offset);
        controls.update();
        runtime.requestImmediateRender();
      }
    };
    canvas.addEventListener('wheel', onModifierWheel, { passive: false });

    const raycaster = runtime.scratch.raycaster;
    const pointerNdc = runtime.scratch.vec2A;
    let downX = 0;
    let downY = 0;
    let lastHoverKey = '';

    const pickScene = (clientX: number, clientY: number): ObservatoryPick | null => {
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      pointerNdc.set(
        ((clientX - rect.left) / rect.width) * 2 - 1,
        -((clientY - rect.top) / rect.height) * 2 + 1,
      );
      raycaster.setFromCamera(pointerNdc, camera);
      raycaster.near = 0.1;
      raycaster.far = 60;
      return controller.pick(raycaster);
    };

    const pickKey = (p: ObservatoryPick | null): string =>
      p ? (p.kind === 'block' ? `b:${p.index}` : p.kind) : '';

    const onPointerDown = (ev: PointerEvent) => {
      downX = ev.clientX;
      downY = ev.clientY;
    };

    const onPointerUp = (ev: PointerEvent) => {
      if (Math.hypot(ev.clientX - downX, ev.clientY - downY) > 7) return;
      const hit = pickScene(ev.clientX, ev.clientY);
      if (!hit) return;
      if (hit.kind === 'block') {
        setSelectedBlock((prev) => (prev === hit.index ? null : hit.index));
      } else if (hit.kind === 'tensor-core') {
        const nextCut = !cutawayRef.current;
        onToggleCutawayRef.current(nextCut);
        flyToPreset(nextCut ? 'cutaway' : 'hero');
      } else if (hit.kind === 'hbm') {
        onToggleAttentionRef.current();
      } else if (hit.kind === 'prefill' || hit.kind === 'decode') {
        flyToPreset('prefill-decode');
      } else if (hit.kind === 'console' || hit.kind === 'warp-arm') {
        const nextPhase = nextRooflineActivityPhaseId(activityPhaseRef.current);
        onSelectActivityPhaseRef.current(nextPhase, false);
      }
    };

    const onPointerMove = (ev: PointerEvent) => {
      const hit = pickScene(ev.clientX, ev.clientY);
      const nextKey = pickKey(hit);
      canvas.style.cursor = hit ? 'pointer' : 'grab';
      if (nextKey !== lastHoverKey) {
        lastHoverKey = nextKey;
        setHoveredPick(hit);
      }
      if (hit) {
        const rect = canvas.getBoundingClientRect();
        setHoverCoords({ x: ev.clientX - rect.left, y: ev.clientY - rect.top });
      }
    };

    const onPointerLeave = () => {
      if (lastHoverKey !== '') {
        lastHoverKey = '';
        setHoveredPick(null);
      }
    };

    canvas.addEventListener('pointerdown', onPointerDown);
    canvas.addEventListener('pointerup', onPointerUp);
    canvas.addEventListener('pointermove', onPointerMove);
    canvas.addEventListener('pointerleave', onPointerLeave);

    controller.syncState({
      snapshot: snapshotRef.current,
      lighting: lightingRef.current,
      cutaway: cutawayRef.current,
      selectedBlock: selectedBlockRef.current,
      activityPhase: activityPhaseRef.current,
    });

    let lastTourWallMs = performance.now();
    runtime.start((dt, elapsedSec) => {
      const nowMs = performance.now();
      const tourWallDt = Math.min(0.45, Math.max(0.001, (nowMs - lastTourWallMs) * 0.001));
      lastTourWallMs = nowMs;

      if (tourStateRef.current.active) {
        const steppedTour = stepGuidedTour(
          tourStateRef.current,
          tourWallDt,
          camera.position,
          controls.target,
          pausedRef.current,
        );
        tourStateRef.current = steppedTour.state;
        if (steppedTour.stopChanged) {
          setTourStopIndex(steppedTour.stop.index);
          onSelectActivityPhaseRef.current(steppedTour.stop.coupledPhase, false);
          foleyRef.current?.playTourStopChime(steppedTour.stop.index);
        }
      } else {
        const flight = flightRef.current;
        if (flight.active) {
          const tRaw = Math.min(1, (nowMs - flight.startMs) / flight.durationMs);
          const ease = 1 - Math.pow(1 - tRaw, 3);
          camera.position.lerpVectors(flight.fromPos, flight.toPos, ease);
          controls.target.lerpVectors(flight.fromTarget, flight.toTarget, ease);
          if (tRaw >= 1) flight.active = false;
        }
      }
      controls.update();
      const stepped = stepRooflineActivityDirector(
        directorStateRef.current,
        dt,
        pausedRef.current,
      );
      directorStateRef.current = stepped.state;
      if (stepped.phaseChanged) {
        onSelectActivityPhaseRef.current(stepped.phase.id, true);
      }
      foleyRef.current?.tick(dt, pausedRef.current);
      controller.updateFrame(dt, elapsedSec, pausedRef.current);
    });

    return () => {
      canvas.removeEventListener('wheel', onModifierWheel);
      canvas.removeEventListener('pointerdown', onPointerDown);
      canvas.removeEventListener('pointerup', onPointerUp);
      canvas.removeEventListener('pointermove', onPointerMove);
      canvas.removeEventListener('pointerleave', onPointerLeave);
      controls.removeEventListener('start', onControlStart);
      controls.dispose();
      controller.dispose();
      runtime.dispose();
      runtimeRef.current = null;
      controllerRef.current = null;
      cameraRef.current = null;
      controlsRef.current = null;
    };
  }, [flyToPreset, stopGuidedTourGracefully]);

  useEffect(() => {
    const controller = controllerRef.current;
    const runtime = runtimeRef.current;
    if (!controller || !runtime) return;
    controller.syncState({
      snapshot,
      lighting,
      cutaway,
      selectedBlock,
      activityPhase,
    });
    runtime.invalidateShadows();
    runtime.requestImmediateRender();
  }, [snapshot, lighting, cutaway, selectedBlock, activityPhase]);

  useEffect(() => {
    const foley = foleyRef.current;
    const spec = getRooflineActivityPhase(activityPhase);
    if (foley) {
      foley.updateTelemetry({
        arithmeticIntensity: snapshot.decodeAi,
        ridgeAi: snapshot.ridgeAi,
        attention: snapshot.attention,
        phaseId: spec.id,
        smOccupancyPct: spec.rig.smOccupancyPct,
      });
      if (prevPhaseForAudioRef.current !== activityPhase) {
        foley.playPhaseTransition(spec.id, snapshot.prefillBound === 'COMPUTE_BOUND');
      }
    }
    prevPhaseForAudioRef.current = activityPhase;
  }, [snapshot, activityPhase]);

  const activePhaseSpec = useMemo(
    () => getRooflineActivityPhase(activityPhase),
    [activityPhase],
  );

  const activeTourStop = useMemo(
    () => getRooflineTourStop(tourStopIndex),
    [tourStopIndex],
  );

  const activeCallout = useMemo(() => {
    const pick = hoveredPick ?? (selectedBlock !== null ? { kind: 'block' as const, index: selectedBlock } : null);
    if (!pick) return null;
    if (pick.kind === 'warp-arm') {
      return {
        badge: locale === 'vi' ? 'CÁNH TAY WARP-SCHEDULER FP8' : 'WARP-SCHEDULER MATRIX ARM',
        title:
          locale === 'vi'
            ? `Pha ${activePhaseSpec.stepCode}: ${activePhaseSpec.labelVi}`
            : `Phase ${activePhaseSpec.stepCode}: ${activePhaseSpec.labelEn}`,
        metrics: `SM Occ ${activePhaseSpec.rig.smOccupancyPct}% · SRAM Hit ${activePhaseSpec.rig.sramHitPct}% · HBM -${activePhaseSpec.rig.hbmSavingsMultiplier.toFixed(1)}x`,
        accent: activePhaseSpec.accentHex,
      };
    }
    if (pick.kind === 'console') {
      return {
        badge: 'BLACKWELL // CUDA TELEMETRY MONOLITH',
        title:
          locale === 'vi'
            ? 'Nhấp để chuyển pha hồ sơ nhân GPU kế tiếp'
            : 'Click monolith to step to next GPU kernel phase',
        metrics: `${activePhaseSpec.telemetryTagEn} · ${snapshot.gpuLabel} ${snapshot.peakTflops.toLocaleString()} TF`,
        accent: activePhaseSpec.accentHex,
      };
    }
    if (pick.kind === 'block') {
      const st = snapshot.blocks[pick.index] ?? 0;
      const row = Math.floor(pick.index / KV_GRID_COLS);
      const col = pick.index % KV_GRID_COLS;
      const labels = locale === 'vi' ? BLOCK_STATE_LABELS_VI : BLOCK_STATE_LABELS_EN;
      return {
        badge: `PAGE #${String(pick.index).padStart(3, '0')} [R${row}:C${col}]`,
        title: labels[st],
        metrics: `16 tok/blk · KV ${snapshot.kvGbPerGpu.toFixed(2)} GB/GPU · Waste ${snapshot.fragmentationPct}%`,
        accent: st === 3 ? '#f43f5e' : st === 2 ? '#10b981' : st === 1 ? '#3b82f6' : '#94a3b8',
      };
    }
    if (pick.kind === 'prefill') {
      return {
        badge: locale === 'vi' ? 'ĐỈNH PREFILL' : 'PREFILL BEACON',
        title: `${snapshot.prefillBound.replace('_', ' ')} (${snapshot.weightPrecision})`,
        metrics: `AI ${Math.round(snapshot.prefillAi).toLocaleString()} FLOP/B · ${Math.round(snapshot.prefillTflops).toLocaleString()} TFLOPS`,
        accent: '#f0a24a',
      };
    }
    if (pick.kind === 'decode') {
      return {
        badge: locale === 'vi' ? 'DỐC DECODE' : 'DECODE BEACON',
        title: `${snapshot.decodeBound.replace('_', ' ')} (B=${snapshot.batchSize})`,
        metrics: `AI ${snapshot.decodeAi.toFixed(1)} FLOP/B · ${Math.round(snapshot.decodeTflops).toLocaleString()} TFLOPS`,
        accent: '#19e3a1',
      };
    }
    if (pick.kind === 'tensor-core') {
      return {
        badge: 'TENSOR-CORE MMA 16x16',
        title: cutaway
          ? locale === 'vi'
            ? 'Mặt cắt mảng tâm thu MMA mở'
            : 'Systolic MMA Cutaway Active'
          : locale === 'vi'
            ? 'Nhấp để mở mặt cắt buồng SM'
            : 'Click to slice SM systolic die',
        metrics: `Peak ${snapshot.peakTflops.toLocaleString()} TFLOPS · SRAM 228 KiB/SM`,
        accent: '#f0a24a',
      };
    }
    return {
      badge: 'HBM3e 8-HI -> L2 -> SRAM',
      title:
        snapshot.attention === 'flash3'
          ? 'FlashAttention-3 SRAM Tile Bypass'
          : 'Naive Attention HBM N^2 Bottleneck',
      metrics: `BW ${snapshot.hbmBwTbs} TB/s · IO ${snapshot.flashSavings.toFixed(2)}x (${snapshot.flashHbmMb.toFixed(1)} vs ${snapshot.naiveHbmMb.toFixed(1)} MB)`,
      accent: snapshot.attention === 'flash3' ? '#19e3a1' : '#f43f5e',
    };
  }, [hoveredPick, selectedBlock, snapshot, cutaway, locale, activePhaseSpec]);

  const isCleanroom = lighting === 'cleanroom';
  const hudBg = isCleanroom ? 'rgba(246, 248, 251, 0.92)' : 'rgba(10, 13, 19, 0.90)';
  const hudBorder = isCleanroom ? 'rgba(30, 41, 59, 0.20)' : 'rgba(148, 163, 184, 0.24)';
  const hudText = isCleanroom ? '#0f172a' : '#f1f5f9';
  const hudMuted = isCleanroom ? '#475569' : '#94a3b8';

  const handleSelectPreset = (preset: CameraPreset) => {
    if (preset === 'cutaway') {
      onToggleCutaway(true);
    } else if (cutaway) {
      onToggleCutaway(false);
    }
    flyToPreset(preset);
  };

  const modeSummary = `${isCleanroom ? (locale === 'vi' ? 'PHÒNG SẠCH' : 'CLEANROOM') : 'BLACKWELL'} · ${
    cutaway
      ? 'CUTAWAY MMA'
      : cameraPreset === 'hbm-macro'
        ? 'HBM3e MATRIX'
        : cameraPreset === 'prefill-decode'
          ? 'PREFILL/DECODE'
          : cameraPreset === 'top-down'
            ? 'TOP-DOWN'
            : 'ROOFLINE 3D'
  } · ${snapshot.attention === 'flash3' ? 'FLASH-3' : 'NAIVE N2'} · ${
    snapshot.pagedAttention ? 'PAGED 0%' : `FRAG ${snapshot.fragmentationPct}%`
  }`;

  return (
    <div
      data-testid="roofline-observatory-stage"
      className="stage-viewport"
      style={{
        backgroundColor: isCleanroom ? '#e4e9ee' : '#0a0c10',
        color: hudText,
      }}
    >
      <div ref={mountRef} data-testid="roofline-canvas-host" className="stage-canvas-host" />

      {webglError && <div className="stage-webgl-fallback">{webglError}</div>}

      <div className="stage-hud-top">
        <div className="stage-hud-controls">
          <div
            className="stage-btn-group"
            style={{ backgroundColor: hudBg, borderColor: hudBorder }}
            role="group"
            aria-label="3D camera views"
          >
            {(
              [
                ['hero', locale === 'vi' ? 'Đỉnh 3D' : 'Ridge 3D'],
                ['hbm-macro', locale === 'vi' ? 'Khối HBM' : 'HBM Blocks'],
                ['prefill-decode', 'Prefill/Decode'],
                ['top-down', locale === 'vi' ? 'Mặt bằng' : 'Top-Down'],
                ['cutaway', locale === 'vi' ? 'Mặt cắt' : 'Cutaway'],
              ] as const
            ).map(([id, label]) => {
              const active = id === 'cutaway' ? cutaway : cameraPreset === id && !cutaway;
              return (
                <button
                  key={id}
                  type="button"
                  data-testid={`cam-preset-${id}`}
                  onClick={() => handleSelectPreset(id)}
                  className="stage-seg-btn"
                  style={{
                    backgroundColor: active ? '#e07a22' : 'transparent',
                    color: active ? '#080a0e' : hudText,
                  }}
                >
                  {label}
                </button>
              );
            })}
          </div>

          <div
            className="stage-btn-group"
            style={{ backgroundColor: hudBg, borderColor: hudBorder }}
            role="group"
            aria-label="Studio lighting mode"
          >
            <button
              type="button"
              data-testid="lighting-blackwell-btn"
              onClick={() => onLightingChange('blackwell')}
              className="stage-seg-btn"
              style={{
                backgroundColor: !isCleanroom ? '#10b981' : 'transparent',
                color: !isCleanroom ? '#04130d' : hudText,
              }}
            >
              {locale === 'vi' ? 'Lab Tối' : 'Blackwell'}
            </button>
            <button
              type="button"
              data-testid="lighting-cleanroom-btn"
              onClick={() => onLightingChange('cleanroom')}
              className="stage-seg-btn"
              style={{
                backgroundColor: isCleanroom ? '#0f172a' : 'transparent',
                color: isCleanroom ? '#ffffff' : hudText,
              }}
            >
              {locale === 'vi' ? 'Phòng sạch' : 'Light Mode'}
            </button>
          </div>

          <button
            type="button"
            data-testid="stage-tour-btn"
            onClick={handleToggleGuidedTour}
            aria-pressed={tourActive}
            className="stage-chip-btn stage-icon-pill"
            style={{
              backgroundColor: tourActive ? '#22d3ee' : hudBg,
              borderColor: tourActive ? '#22d3ee' : hudBorder,
              color: tourActive ? '#051018' : hudText,
            }}
            title={
              locale === 'vi'
                ? 'Chuyến tham quan camera 4 điểm dừng (kéo chuột để dừng)'
                : '4-Stop Guided Cinematic Camera Tour (drag canvas to cancel)'
            }
          >
            <svg
              className="stage-pill-svg"
              width="12"
              height="12"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <polygon points="3 11 22 2 13 21 11 13 3 11" />
            </svg>
            <span>
              {tourActive
                ? locale === 'vi'
                  ? `Tham Quan ${activeTourStop.index + 1}/4`
                  : `Tour ${activeTourStop.index + 1}/4`
                : locale === 'vi'
                  ? 'Tham Quan'
                  : 'Tour'}
            </span>
          </button>

          <button
            type="button"
            data-testid="stage-sound-btn"
            onClick={handleToggleSound}
            aria-pressed={soundEnabled}
            className="stage-chip-btn stage-icon-pill"
            style={{
              backgroundColor: soundEnabled ? 'rgba(6, 78, 59, 0.92)' : hudBg,
              borderColor: soundEnabled ? '#19e3a1' : hudBorder,
              color: soundEnabled ? '#a7f3d0' : hudText,
            }}
            title={
              locale === 'vi'
                ? 'Âm thanh tổng hợp Web Audio cho đài GPU (mặc định tắt)'
                : 'Opt-in Procedural Web Audio GPU Observatory Foley (muted by default)'
            }
          >
            <svg
              className="stage-pill-svg"
              width="12"
              height="12"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
              {soundEnabled ? (
                <>
                  <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
                  <path d="M19.07 4.93a10 10 0 0 1 0 14.14" />
                </>
              ) : (
                <>
                  <line x1="22" y1="9" x2="16" y2="15" />
                  <line x1="16" y1="9" x2="22" y2="15" />
                </>
              )}
            </svg>
            <span>
              {locale === 'vi'
                ? soundEnabled
                  ? 'Âm Thanh: BẬT'
                  : 'Âm Thanh: TẮT'
                : soundEnabled
                  ? 'Sound: ON'
                  : 'Sound: OFF'}
            </span>
          </button>

          <button
            type="button"
            data-testid="stage-attention-toggle"
            onClick={onToggleAttentionMode}
            className="stage-chip-btn"
            style={{
              backgroundColor: snapshot.attention === 'flash3' ? 'rgba(6, 78, 59, 0.92)' : 'rgba(136, 19, 55, 0.92)',
              borderColor: snapshot.attention === 'flash3' ? '#10b981' : '#f43f5e',
              color: '#ffffff',
            }}
          >
            {snapshot.attention === 'flash3'
              ? `Flash-3 SRAM (${snapshot.flashSavings.toFixed(1)}x)`
              : 'Naive HBM N^2'}
          </button>

          <button
            type="button"
            data-testid="stage-paged-toggle"
            onClick={onTogglePagedAttention}
            className="stage-chip-btn"
            style={{
              backgroundColor: snapshot.pagedAttention ? hudBg : 'rgba(136, 19, 55, 0.92)',
              borderColor: snapshot.pagedAttention ? hudBorder : '#f43f5e',
              color: snapshot.pagedAttention ? hudText : '#ffffff',
            }}
          >
            {snapshot.pagedAttention
              ? locale === 'vi'
                ? 'Paged KV: 0% Rác'
                : 'Paged KV: 0% Waste'
              : locale === 'vi'
                ? `Liên tục: ${snapshot.fragmentationPct}% Rác`
                : `Contiguous: ${snapshot.fragmentationPct}% Waste`}
          </button>
        </div>

        <div className="stage-hud-telemetry">
          <span
            data-testid="stage-mode-pill"
            className="stage-status-pill hide-mobile"
            style={{ backgroundColor: hudBg, borderColor: hudBorder, color: hudText }}
          >
            {modeSummary}
          </span>
          <span
            data-testid="fps-telemetry-pill"
            className="stage-fps-pill"
            style={{
              backgroundColor: 'rgba(10, 15, 24, 0.94)',
              borderColor: 'rgba(16, 185, 129, 0.48)',
              color: '#a7f3d0',
            }}
          >
            <span className="stage-fps-dot" />
            <span ref={fpsReadoutRef}>60 FPS · 1.8ms | SW</span>
          </span>
        </div>
      </div>

      {activeCallout && (
        <div
          data-testid="stage-hover-callout"
          className="stage-callout-card"
          style={{
            left: hoveredPick ? Math.min(Math.max(12, hoverCoords.x + 14), 680) : 14,
            top: hoveredPick ? Math.max(58, hoverCoords.y - 68) : 58,
            backgroundColor: hudBg,
            borderColor: activeCallout.accent,
            color: hudText,
          }}
        >
          <div className="stage-callout-head">
            <span style={{ color: activeCallout.accent }}>{activeCallout.badge}</span>
            {selectedBlock !== null && !hoveredPick && (
              <button
                type="button"
                onClick={() => setSelectedBlock(null)}
                className="stage-callout-close"
                style={{ color: hudMuted }}
              >
                x
              </button>
            )}
          </div>
          <div className="stage-callout-title">{activeCallout.title}</div>
          <div className="stage-callout-sub" style={{ color: hudMuted, borderColor: hudBorder }}>
            {activeCallout.metrics}
          </div>
        </div>
      )}

      <div
        data-testid="living-profiling-bar"
        className="stage-profiling-bar"
        style={{ backgroundColor: hudBg, borderColor: hudBorder, color: hudText }}
        role="region"
        aria-label={locale === 'vi' ? 'Thanh điều phối nhân GPU trực tiếp' : 'GPU Kernel Living Profiling Bar'}
      >
        <div className="stage-prof-header">
          <div className="stage-prof-title-wrap">
            <span
              className="stage-prof-dot"
              style={{ backgroundColor: activePhaseSpec.accentHex }}
            />
            <span className="stage-prof-title">
              {locale === 'vi' ? 'HỒ SƠ NHÂN GPU TRỰC TIẾP' : 'GPU KERNEL LIVING PROFILING'}
            </span>
            <span
              data-testid="living-telemetry-tag"
              className="stage-prof-tag hide-mobile"
              style={{
                borderColor: activePhaseSpec.accentHex,
                color: activePhaseSpec.accentHex,
              }}
            >
              {locale === 'vi' ? activePhaseSpec.telemetryTagVi : activePhaseSpec.telemetryTagEn}
            </span>
          </div>
          <button
            type="button"
            data-testid="living-autocycle-btn"
            onClick={onToggleAutoCycle}
            aria-pressed={autoCycle}
            className="stage-prof-auto-btn"
            style={{
              backgroundColor: autoCycle ? '#10b981' : 'transparent',
              borderColor: autoCycle ? '#10b981' : hudBorder,
              color: autoCycle ? '#04130d' : hudText,
            }}
          >
            {locale === 'vi'
              ? autoCycle
                ? 'Tự động: BẬT'
                : 'Tự động: TẮT'
              : autoCycle
                ? 'Auto-Cycle: ON'
                : 'Auto-Cycle: OFF'}
          </button>
        </div>

        <div className="stage-prof-phases" role="group" aria-label="GPU kernel choreography phases">
          {ROOFLINE_ACTIVITY_PHASES.map((phase) => {
            const isActive = phase.id === activityPhase;
            return (
              <button
                key={phase.id}
                type="button"
                data-testid={`living-phase-${phase.id}`}
                onClick={() => onSelectActivityPhase(phase.id, false)}
                aria-pressed={isActive}
                className="stage-prof-phase-btn"
                style={{
                  backgroundColor: isActive ? phase.accentHex : 'transparent',
                  borderColor: isActive ? phase.accentHex : hudBorder,
                  color: isActive ? '#060a10' : hudText,
                }}
              >
                <span className="stage-prof-step">{phase.stepCode}</span>
                <span>{locale === 'vi' ? phase.labelVi : phase.labelEn}</span>
              </button>
            );
          })}
        </div>

        <div
          data-testid="living-phase-caption"
          className="stage-prof-caption hide-mobile"
          style={{ color: hudMuted }}
        >
          {locale === 'vi' ? activePhaseSpec.summaryVi : activePhaseSpec.summaryEn}
        </div>
      </div>

      <div
        className="stage-legend-bar hide-mobile"
        style={{ backgroundColor: hudBg, borderColor: hudBorder, color: hudText }}
      >
        <span className="stage-legend-item">
          <span className="stage-swatch" style={{ backgroundColor: '#f0a24a' }} />
          <span>{locale === 'vi' ? 'Đỉnh Compute' : 'Compute Plateau'}</span>
        </span>
        <span className="stage-legend-item">
          <span className="stage-swatch" style={{ backgroundColor: '#19e3a1' }} />
          <span>{locale === 'vi' ? 'Dốc HBM / KV' : 'HBM Ramp / KV'}</span>
        </span>
        <span className="stage-legend-item">
          <span className="stage-swatch" style={{ backgroundColor: '#3b82f6' }} />
          <span>CoW / ZeRO</span>
        </span>
        <span className="stage-legend-item">
          <span className="stage-swatch" style={{ backgroundColor: '#f43f5e' }} />
          <span>{locale === 'vi' ? 'Phân mảnh' : 'Waste / N^2'}</span>
        </span>
        <span style={{ color: hudMuted }}>|</span>
        <span style={{ color: hudMuted }}>
          {snapshot.gpuLabel} · {locale === 'vi' ? 'Đỉnh' : 'Ridge'} {Math.round(snapshot.ridgeAi)} FLOP/B · ZeRO-{snapshot.zeroStage} {snapshot.zeroColumn.totalGb.toFixed(0)}G
        </span>
      </div>

      {tourActive && (
        <div
          data-testid="stage-tour-banner"
          className="stage-tour-banner hide-mobile"
          style={{ backgroundColor: hudBg, borderColor: '#22d3ee', color: hudText }}
          role="status"
          aria-live="polite"
        >
          <div className="stage-tour-head">
            <span className="stage-tour-badge">
              {locale === 'vi' ? `ĐIỂM DỪNG ${activeTourStop.code}/04` : `TOUR STOP ${activeTourStop.code}/04`}
            </span>
            <div className="stage-tour-dots" role="group" aria-label="Guided tour stops">
              {ROOFLINE_GUIDED_TOUR_STOPS.map((stop) => (
                <button
                  key={stop.id}
                  type="button"
                  data-testid={`stage-tour-stop-${stop.index}`}
                  onClick={() => handleJumpTourStop(stop.index)}
                  className={`stage-tour-dot-btn ${stop.index === activeTourStop.index ? 'active' : ''}`}
                  style={{
                    backgroundColor: stop.index === activeTourStop.index ? '#22d3ee' : 'transparent',
                    borderColor: stop.index === activeTourStop.index ? '#22d3ee' : hudBorder,
                    color: stop.index === activeTourStop.index ? '#051018' : hudText,
                  }}
                >
                  {stop.code}
                </button>
              ))}
            </div>
          </div>
          <div className="stage-tour-title">
            {locale === 'vi' ? activeTourStop.titleVi : activeTourStop.titleEn}
          </div>
          <div className="stage-tour-caption" style={{ color: hudMuted }}>
            {locale === 'vi' ? activeTourStop.captionVi : activeTourStop.captionEn}
          </div>
        </div>
      )}

      <div
        className="stage-zoom-bar"
        style={{ backgroundColor: hudBg, borderColor: hudBorder, color: hudText }}
      >
        <button
          type="button"
          data-testid="stage-zoom-in-btn"
          onClick={() => zoomCameraByFactor(0.84)}
          className="stage-icon-btn"
          style={{ borderColor: hudBorder, color: hudText }}
          aria-label="Zoom in"
        >
          +
        </button>
        <button
          type="button"
          data-testid="stage-zoom-out-btn"
          onClick={() => zoomCameraByFactor(1.18)}
          className="stage-icon-btn"
          style={{ borderColor: hudBorder, color: hudText }}
          aria-label="Zoom out"
        >
          -
        </button>
        <button
          type="button"
          data-testid="stage-pause-btn"
          onClick={onTogglePaused}
          className="stage-icon-btn"
          style={{ borderColor: hudBorder, color: hudText }}
        >
          {paused ? (locale === 'vi' ? 'Chạy' : 'Orbit') : locale === 'vi' ? 'Dừng' : 'Pause'}
        </button>
        <button
          type="button"
          data-testid="stage-reset-btn"
          onClick={() => handleSelectPreset('hero')}
          className="stage-icon-btn"
          style={{ borderColor: hudBorder, color: hudText }}
        >
          {locale === 'vi' ? 'Đặt lại' : 'Reset'}
        </button>
        <span className="stage-ctrl-hint hide-mobile" style={{ color: hudMuted }}>
          Ctrl+Scroll
        </span>
      </div>
    </div>
  );
};

export default RooflineObservatoryStage;
