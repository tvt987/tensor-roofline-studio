import React, { lazy, Suspense, useEffect, useMemo, useState } from 'react';
import { RooflineObservatoryStage } from './components/RooflineObservatoryStage';
import { SiliconSkeleton } from './components/SiliconSkeleton';
import {
  computeDisaggregatedCluster,
  computeQueueSlaAnalysis,
  computeRooflineAnalysis,
  GPU_CATALOG,
  MODEL_CATALOG,
  WORKLOAD_PRESETS,
  type GpuId,
  type InterconnectType,
  type KvPrecision,
  type ModelId,
  type RooflineParams,
  type WeightPrecision,
} from './engines/rooflineEngine';
import {
  computeObservatorySnapshot,
  type AttentionMode,
  type CameraPreset,
  type LightingMode,
  type ZeroStage,
} from './engines/observatoryModel';
import {
  getRooflineActivityPhase,
  type RooflineActivityPhaseId,
} from './engines/rooflineActivityDirector';
import type { WorkbenchModule } from './components/DeepWorkbench';
import { TRANSLATIONS, type Locale } from './i18n/translations';

const DeepWorkbench = lazy(() => import('./components/DeepWorkbench'));
const ProjectDocsDrawer = lazy(() => import('./components/ProjectDocsDrawer'));

const PRESET_SHORT_LABELS: Record<string, { en: string; vi: string }> = {
  'h100-qwen32b': { en: 'H100 · Qwen-32B', vi: 'H100 · Qwen-32B' },
  'b200-nvfp4-llama70b': { en: '2x B200 · Llama-70B', vi: '2x B200 · Llama-70B' },
  'b200-deepseek671b': { en: '8x B200 · R1-671B', vi: '8x B200 · R1-671B' },
  'h200-llama70b': { en: '2x H200 · 8k RAG', vi: '2x H200 · 8k RAG' },
};

export function App() {
  const [locale, setLocale] = useState<Locale>('en');
  const [params, setParams] = useState<RooflineParams>(WORKLOAD_PRESETS[1].params);
  const [activityPhase, setActivityPhase] = useState<RooflineActivityPhaseId>('naive-gemm');
  const [autoCycle, setAutoCycle] = useState<boolean>(true);
  const [attention, setAttention] = useState<AttentionMode>('naive');
  const [zeroStage, setZeroStage] = useState<ZeroStage>(3);
  const [lighting, setLighting] = useState<LightingMode>('blackwell');
  const [cutaway, setCutaway] = useState<boolean>(false);
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>('hero');
  const [stagePaused, setStagePaused] = useState<boolean>(false);
  const [cameraResetTick, setCameraResetTick] = useState<number>(0);
  const [showShortcuts, setShowShortcuts] = useState<boolean>(false);
  const [docsOpen, setDocsOpen] = useState<boolean>(false);
  const [activeModule, setActiveModule] = useState<WorkbenchModule>('roofline');

  const [workbenchReady, setWorkbenchReady] = useState<boolean>(false);
  useEffect(() => {
    const timer = window.setTimeout(() => setWorkbenchReady(true), 220);
    return () => window.clearTimeout(timer);
  }, []);

  const [totalClusterGpus, setTotalClusterGpus] = useState<number>(8);
  const [prefillGpus, setPrefillGpus] = useState<number>(3);
  const [interconnect, setInterconnect] = useState<InterconnectType>('NVLINK_5');

  const [arrivalRps, setArrivalRps] = useState<number>(12.0);
  const [ttftSlaMs, setTtftSlaMs] = useState<number>(500);
  const [tpotSlaMs, setTpotSlaMs] = useState<number>(35);
  const [serviceCv, setServiceCv] = useState<number>(0.85);

  const t = TRANSLATIONS[locale];
  const analysis = useMemo(() => computeRooflineAnalysis(params), [params]);

  const snapshot = useMemo(
    () => computeObservatorySnapshot({ params, attention, zeroStage }),
    [params, attention, zeroStage],
  );

  const safePrefillGpus = Math.max(1, Math.min(totalClusterGpus - 1, prefillGpus));

  const disaggParams = useMemo(
    () => ({
      gpuId: params.gpuId,
      modelId: params.modelId,
      totalGpus: totalClusterGpus,
      prefillGpus: safePrefillGpus,
      weightPrecision: params.weightPrecision,
      kvPrecision: params.kvPrecision,
      interconnect,
      batchSize: params.batchSize,
      promptTokens: params.promptTokens,
      outputTokens: params.outputTokens,
      prefixCacheRatio: params.prefixCacheRatio,
    }),
    [params, totalClusterGpus, safePrefillGpus, interconnect],
  );

  const disaggAnalysis = useMemo(
    () => computeDisaggregatedCluster(disaggParams),
    [disaggParams],
  );

  const queueParams = useMemo(
    () => ({
      gpuId: params.gpuId,
      modelId: params.modelId,
      tensorParallel: params.tensorParallel,
      weightPrecision: params.weightPrecision,
      kvPrecision: params.kvPrecision,
      arrivalRps,
      promptTokens: params.promptTokens,
      outputTokens: params.outputTokens,
      maxBatchSize: params.batchSize,
      pagedAttention: params.pagedAttention,
      prefixCacheRatio: params.prefixCacheRatio,
      speculativeK: params.speculativeK,
      speculativeAlpha: params.speculativeAlpha,
      ttftSlaMs,
      tpotSlaMs,
      serviceCv,
    }),
    [params, arrivalRps, ttftSlaMs, tpotSlaMs, serviceCv],
  );

  const queueAnalysis = useMemo(() => computeQueueSlaAnalysis(queueParams), [queueParams]);

  const handleChangeTotalGpus = (n: number) => {
    setTotalClusterGpus(n);
    setPrefillGpus((prev) => Math.max(1, Math.min(n - 1, prev)));
  };

  const handleToggleCutaway = (force?: boolean) => {
    setCutaway((prev) => (typeof force === 'boolean' ? force : !prev));
  };

  const handleSelectActivityPhase = (
    phaseId: RooflineActivityPhaseId,
    keepAutoCycle = false,
  ) => {
    const spec = getRooflineActivityPhase(phaseId);
    setActivityPhase(spec.id);
    setAttention(spec.coupledAttention);
    if (!keepAutoCycle) {
      setAutoCycle(false);
    }
  };

  const handleToggleAutoCycle = () => {
    setAutoCycle((prev) => !prev);
  };

  const handleToggleAttentionMode = () => {
    setAttention((prev) => {
      const next: AttentionMode = prev === 'flash3' ? 'naive' : 'flash3';
      setActivityPhase((cur) =>
        next === 'naive' ? 'naive-gemm' : cur === 'naive-gemm' ? 'sram-tiling' : cur,
      );
      return next;
    });
  };

  const handleJumpToWorkbench = () => {
    setWorkbenchReady(true);
    setCutaway(false);
    setCameraPreset('hero');
    setLighting('blackwell');
    setParams((p) => ({ ...p, pagedAttention: false }));
    window.scrollTo({ top: 470, behavior: 'instant' });
  };

  useEffect(() => {
    const MOD_ORDER: readonly WorkbenchModule[] = [
      'roofline',
      'speculative',
      'disaggregated',
      'queue',
      'finops',
    ];
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable)
      ) {
        return;
      }
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (docsOpen) {
        if (e.key === 'Escape') setDocsOpen(false);
        return;
      }

      if (e.key >= '1' && e.key <= '5') {
        const nextMod = MOD_ORDER[Number(e.key) - 1];
        if (nextMod) {
          setWorkbenchReady(true);
          setActiveModule(nextMod);
        }
      } else if (e.code === 'Space' || e.key === ' ') {
        e.preventDefault();
        setStagePaused((p) => !p);
      } else if (e.key === 'r' || e.key === 'R') {
        setCameraResetTick((c) => c + 1);
      } else if (e.key === 'l' || e.key === 'L') {
        setLocale((prev) => (prev === 'en' ? 'vi' : 'en'));
      } else if (e.key === '?') {
        setShowShortcuts((s) => !s);
      } else if (e.key === 'Escape') {
        setShowShortcuts(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [docsOpen]);

  return (
    <div className="studio-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand-lockup">
            <div className="brand-die">TR</div>
            <div className="brand-copy">
              <h1 className="brand-title">Tensor Roofline Studio</h1>
              <span className="brand-sub hide-tablet">
                {locale === 'vi'
                  ? 'Roofline 3D B200/H100 · FlashAttention-3 · Ma trận KV'
                  : 'B200/H100 3D Roofline · FlashAttention-3 · Paged KV'}
              </span>
            </div>
          </div>

          <div className="top-badges">
            <div className="lang-toggle" role="group" aria-label="Language toggle">
              <button
                type="button"
                data-testid="lang-en-btn"
                className={`lang-btn ${locale === 'en' ? 'active' : ''}`}
                onClick={() => setLocale('en')}
                aria-pressed={locale === 'en'}
              >
                EN
              </button>
              <button
                type="button"
                data-testid="lang-vi-btn"
                className={`lang-btn ${locale === 'vi' ? 'active' : ''}`}
                onClick={() => setLocale('vi')}
                aria-pressed={locale === 'vi'}
              >
                VI
              </button>
            </div>

            <span className="pill accent-copper hide-mobile">{t.badgeTwin}</span>

            <span className={`pill ${analysis.oom ? 'accent-crimson' : 'accent-emerald'}`}>
              {analysis.oom ? t.statusOom : t.statusFit}
            </span>

            <button
              type="button"
              data-testid="jump-workbench-btn"
              onClick={handleJumpToWorkbench}
              className="pill accent-cyan"
              style={{ cursor: 'pointer' }}
            >
              {locale === 'vi' ? 'Bàn Phân Tích ↓' : 'Coupled Workbench ↓'}
            </button>

            <button
              type="button"
              data-testid="project-docs-launcher"
              onClick={() => setDocsOpen(true)}
              aria-haspopup="dialog"
              aria-expanded={docsOpen}
              className="docs-launcher-pill"
              title={
                locale === 'vi'
                  ? 'Mở hồ sơ tài liệu kỹ thuật 4 chương (tạm dừng WebGL 0% GPU)'
                  : 'Open 4-chapter Engineering Docs & Tech Dossier (pauses background WebGL)'
              }
            >
              <svg
                className="docs-launcher-icon"
                width="13"
                height="13"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.1"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <path d="M2 4h6a4 4 0 0 1 4 4v13a3 3 0 0 0-3-3H2z" />
                <path d="M22 4h-6a4 4 0 0 0-4 4v13a3 3 0 0 1 3-3h7z" />
              </svg>
              <span>{locale === 'vi' ? 'Tài Liệu' : 'Docs & Tech'}</span>
            </button>

            <a
              className="pill hide-tablet"
              href="https://github.com/tvt987/tensor-roofline-studio"
              target="_blank"
              rel="noreferrer"
            >
              {t.githubRepo}
            </a>
            <a
              className="pill hide-tablet"
              href="https://tvt987.github.io/"
              target="_blank"
              rel="noreferrer"
            >
              {t.portfolioHub}
            </a>
            <button
              type="button"
              data-testid="shortcuts-toggle-btn"
              onClick={() => setShowShortcuts((s) => !s)}
              aria-expanded={showShortcuts}
              title={t.shortcutTitle}
              className={`pill ${showShortcuts ? 'accent-copper' : ''}`}
              style={{ cursor: 'pointer' }}
            >
              ?
            </button>
          </div>
        </div>
      </header>

      <main className="main-container">
        <section className="hero-stage-grid" aria-label="3D GPU Roofline Observatory and Controls">
          <RooflineObservatoryStage
            locale={locale}
            snapshot={snapshot}
            lighting={lighting}
            onLightingChange={setLighting}
            cutaway={cutaway}
            onToggleCutaway={handleToggleCutaway}
            cameraPreset={cameraPreset}
            onCameraPresetChange={setCameraPreset}
            paused={stagePaused}
            onTogglePaused={() => setStagePaused((p) => !p)}
            cameraResetTick={cameraResetTick}
            onTogglePagedAttention={() =>
              setParams((p) => ({ ...p, pagedAttention: !p.pagedAttention }))
            }
            onToggleAttentionMode={handleToggleAttentionMode}
            activityPhase={activityPhase}
            autoCycle={autoCycle}
            onSelectActivityPhase={handleSelectActivityPhase}
            onToggleAutoCycle={handleToggleAutoCycle}
          />

          <aside className="hero-control-rail" aria-label="Silicon and Kernel Controls">
            <div className="rail-header">
              <h2 className="rail-title">
                {locale === 'vi' ? 'Cấu Hình Silicon & Nhân' : 'Silicon & Kernel Studio'}
              </h2>
              <span className="rail-arch-tag">{GPU_CATALOG[params.gpuId].shortName}</span>
            </div>

            <div className="preset-grid" aria-label="Workload Presets">
              {WORKLOAD_PRESETS.slice(0, 4).map((preset) => {
                const short = PRESET_SHORT_LABELS[preset.id]?.[locale] ?? preset.label;
                const isSelected =
                  params.gpuId === preset.params.gpuId &&
                  params.modelId === preset.params.modelId &&
                  params.weightPrecision === preset.params.weightPrecision;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    className={`preset-chip ${isSelected ? 'active' : ''}`}
                    onClick={() => {
                      setParams(preset.params);
                      if (preset.id === 'b200-nvfp4-llama70b') setArrivalRps(12.0);
                    }}
                    title={preset.summary}
                  >
                    {short}
                  </button>
                );
              })}
            </div>

            <div className="rail-group">
              <label className="control-label" htmlFor="gpu-select">
                {t.ctrlGpuSku}
              </label>
              <select
                id="gpu-select"
                className="select-input"
                value={params.gpuId}
                onChange={(e) => setParams((p) => ({ ...p, gpuId: e.target.value as GpuId }))}
              >
                {Object.values(GPU_CATALOG).map((gpu) => (
                  <option key={gpu.gpuId} value={gpu.gpuId}>
                    {gpu.shortName} — {gpu.hbmBwTbS} TB/s (${gpu.hourlyUsd}/h)
                  </option>
                ))}
              </select>
            </div>

            <div className="rail-group">
              <label className="control-label" htmlFor="model-select">
                {t.ctrlModel}
              </label>
              <select
                id="model-select"
                className="select-input"
                value={params.modelId}
                onChange={(e) => setParams((p) => ({ ...p, modelId: e.target.value as ModelId }))}
              >
                {Object.values(MODEL_CATALOG).map((model) => (
                  <option key={model.modelId} value={model.modelId}>
                    {model.name}
                  </option>
                ))}
              </select>
            </div>

            <div className="rail-group">
              <div className="control-row">
                <span className="control-label">{t.ctrlTp}</span>
                <span className="control-val">
                  {params.tensorParallel}x ({analysis.totalVramGb} GB)
                </span>
              </div>
              <div className="seg-group seg-group-4">
                {[1, 2, 4, 8].map((tp) => (
                  <button
                    key={tp}
                    type="button"
                    className={`seg-btn ${params.tensorParallel === tp ? 'active' : ''}`}
                    onClick={() => setParams((p) => ({ ...p, tensorParallel: tp }))}
                  >
                    TP={tp}
                  </button>
                ))}
              </div>
            </div>

            <div className="rail-group">
              <div className="control-row">
                <span className="control-label">{t.ctrlWeightPrec}</span>
                <span className="control-val">{snapshot.peakTflops.toLocaleString()} TF</span>
              </div>
              <div className="seg-group seg-group-4">
                {(['FP16', 'FP8', 'INT4_AWQ', 'NVFP4'] as WeightPrecision[]).map((prec) => (
                  <button
                    key={prec}
                    type="button"
                    className={`seg-btn ${params.weightPrecision === prec ? 'active-copper' : ''}`}
                    onClick={() => setParams((p) => ({ ...p, weightPrecision: prec }))}
                  >
                    {prec === 'INT4_AWQ' ? 'INT4' : prec}
                  </button>
                ))}
              </div>
            </div>

            <div className="rail-group">
              <span className="control-label">
                {locale === 'vi' ? 'Bộ Nhớ KV & Nhân Attention' : 'KV Allocator & Attention'}
              </span>
              <div className="seg-group seg-group-2">
                <button
                  type="button"
                  className={`seg-btn ${params.pagedAttention ? 'active' : ''}`}
                  onClick={() => setParams((p) => ({ ...p, pagedAttention: true }))}
                >
                  Paged KV
                </button>
                <button
                  type="button"
                  className={`seg-btn ${!params.pagedAttention ? 'active-crimson' : ''}`}
                  onClick={() => setParams((p) => ({ ...p, pagedAttention: false }))}
                >
                  {locale === 'vi' ? 'Liên tục' : 'Contiguous'}
                </button>
              </div>
              <div className="seg-group seg-group-2">
                <button
                  type="button"
                  className={`seg-btn ${attention === 'flash3' ? 'active' : ''}`}
                  onClick={() => setAttention('flash3')}
                >
                  Flash-3
                </button>
                <button
                  type="button"
                  className={`seg-btn ${attention === 'naive' ? 'active-crimson' : ''}`}
                  onClick={() => setAttention('naive')}
                >
                  Naive N^2
                </button>
              </div>
              <div className="seg-group seg-group-2">
                {(['FP8_E4M3', 'FP16'] as KvPrecision[]).map((kv) => (
                  <button
                    key={kv}
                    type="button"
                    className={`seg-btn ${params.kvPrecision === kv ? 'active' : ''}`}
                    onClick={() => setParams((p) => ({ ...p, kvPrecision: kv }))}
                  >
                    {kv === 'FP8_E4M3' ? 'KV FP8' : 'KV FP16'}
                  </button>
                ))}
              </div>
            </div>

            <div className="rail-group">
              <div className="control-row">
                <span className="control-label">ZeRO Stage (70B · 8x)</span>
                <span className="control-val">{snapshot.zeroColumn.totalGb.toFixed(0)} GB/GPU</span>
              </div>
              <div className="seg-group seg-group-4">
                {([0, 1, 2, 3] as ZeroStage[]).map((zs) => (
                  <button
                    key={zs}
                    type="button"
                    className={`seg-btn ${zeroStage === zs ? 'active-copper' : ''}`}
                    onClick={() => setZeroStage(zs)}
                  >
                    Z-{zs}
                  </button>
                ))}
              </div>
            </div>

            <div className="rail-group">
              <div className="control-row">
                <label className="control-label" htmlFor="batch-slider">
                  {t.ctrlBatchSize}
                </label>
                <span className="control-val">
                  {params.batchSize} (max {analysis.maxBatchFit})
                </span>
              </div>
              <input
                id="batch-slider"
                type="range"
                min={1}
                max={256}
                step={1}
                value={params.batchSize}
                onChange={(e) => setParams((p) => ({ ...p, batchSize: Number(e.target.value) }))}
              />
            </div>

            <div className="rail-group">
              <div className="control-row">
                <label className="control-label" htmlFor="prompt-slider">
                  {t.ctrlPromptContext}
                </label>
                <span className="control-val">{params.promptTokens.toLocaleString()} tok</span>
              </div>
              <input
                id="prompt-slider"
                type="range"
                min={256}
                max={32768}
                step={256}
                value={params.promptTokens}
                onChange={(e) =>
                  setParams((p) => ({ ...p, promptTokens: Number(e.target.value) }))
                }
              />
            </div>

            <div className="rail-metrics-grid">
              <div className="rail-metric-box">
                <span className="rail-metric-lbl">{locale === 'vi' ? 'Đỉnh Ridge' : 'Ridge AI'}</span>
                <span className="rail-metric-val">{analysis.ridgePointFlopsPerByte} F/B</span>
              </div>
              <div className="rail-metric-box">
                <span className="rail-metric-lbl">{locale === 'vi' ? 'Thông lượng' : 'Throughput'}</span>
                <span className="rail-metric-val">{analysis.throughputTokS.toLocaleString()} t/s</span>
              </div>
              <div className="rail-metric-box">
                <span className="rail-metric-lbl">TTFT / TPOT</span>
                <span className="rail-metric-val">
                  {analysis.ttftMs}/{analysis.tpotMs}ms
                </span>
              </div>
              <div className="rail-metric-box">
                <span className="rail-metric-lbl">Flash IO</span>
                <span className="rail-metric-val">{snapshot.flashSavings.toFixed(2)}x</span>
              </div>
            </div>
          </aside>
        </section>

        {workbenchReady ? (
          <Suspense fallback={<SiliconSkeleton variant="tab" label={t.skeletonLoading} />}>
            <DeepWorkbench
              locale={locale}
              t={t}
              activeModule={activeModule}
              onChangeModule={setActiveModule}
              params={params}
              analysis={analysis}
              snapshot={snapshot}
              attention={attention}
              onChangeAttention={setAttention}
              zeroStage={zeroStage}
              onChangeZeroStage={setZeroStage}
              disaggParams={disaggParams}
              disaggAnalysis={disaggAnalysis}
              onChangeTotalGpus={handleChangeTotalGpus}
              onChangePrefillGpus={setPrefillGpus}
              onChangeInterconnect={setInterconnect}
              queueParams={queueParams}
              queueAnalysis={queueAnalysis}
              onChangeArrivalRps={setArrivalRps}
              onChangeTtftSla={setTtftSlaMs}
              onChangeTpotSla={setTpotSlaMs}
              onChangeServiceCv={setServiceCv}
              onSelectPrecision={(prec) => setParams((p) => ({ ...p, weightPrecision: prec }))}
            />
          </Suspense>
        ) : (
          <SiliconSkeleton variant="tab" label={t.skeletonLoading} />
        )}
      </main>

      <footer className="footer-strip">
        <span>{t.footerLeft}</span>
        <span>
          {t.footerRightPrefix}
          <a
            href="https://github.com/tvt987/tensor-roofline-studio"
            target="_blank"
            rel="noreferrer"
          >
            {t.footerSourceLink}
          </a>
        </span>
      </footer>

      {showShortcuts && (
        <aside
          data-testid="shortcut-legend-pill"
          className="shortcut-popover scroll-contain"
          aria-label={t.shortcutTitle}
        >
          <div className="panel-header" style={{ paddingBottom: 6 }}>
            <span style={{ fontWeight: 700, color: '#ff8547', fontSize: 10 }}>
              {t.shortcutTitle}
            </span>
            <button
              type="button"
              onClick={() => setShowShortcuts(false)}
              className="preset-chip"
              style={{ padding: '2px 6px', fontSize: 9 }}
            >
              {t.shortcutClose}
            </button>
          </div>
          <div className="shortcut-grid">
            <div className="shortcut-row">
              <span>{t.shortcutTabs}</span>
              <kbd className="shortcut-kbd">1-5</kbd>
            </div>
            <div className="shortcut-row">
              <span>{t.shortcutPlayPause}</span>
              <kbd className="shortcut-kbd">Space</kbd>
            </div>
            <div className="shortcut-row">
              <span>{t.shortcutResetCam}</span>
              <kbd className="shortcut-kbd">R</kbd>
            </div>
            <div className="shortcut-row">
              <span>{t.shortcutLang}</span>
              <kbd className="shortcut-kbd">L</kbd>
            </div>
            <div
              className="shortcut-row"
              style={{
                gridColumn: '1 / -1',
                borderTop: '1px solid var(--border-subtle)',
                paddingTop: 6,
              }}
            >
              <span>{t.shortcutLegend}</span>
              <kbd className="shortcut-kbd">?</kbd>
            </div>
          </div>
        </aside>
      )}

      {docsOpen && (
        <Suspense fallback={null}>
          <ProjectDocsDrawer
            open={docsOpen}
            onClose={() => setDocsOpen(false)}
            locale={locale}
          />
        </Suspense>
      )}
    </div>
  );
}

export default App;
