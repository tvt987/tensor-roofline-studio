import React, { lazy, Suspense, useEffect, useMemo, useState } from "react";
import { SiliconSkeleton } from "./components/SiliconSkeleton";
import {
  allocatePagedBlocks,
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
} from "./engines/rooflineEngine";
import { TRANSLATIONS, type Locale } from "./i18n/translations";

const HbmBlockMatrix3D = lazy(() => import("./components/HbmBlockMatrix3D"));
const RooflineChartCanvas = lazy(() => import("./components/RooflineChartCanvas"));
const SpeculativeLabTab = lazy(() => import("./components/SpeculativeLabTab"));
const FinOpsDeployTab = lazy(() => import("./components/FinOpsDeployTab"));
const DisaggregatedDistServeTab = lazy(() => import("./components/DisaggregatedDistServeTab"));
const QueueSlaNvfp4Tab = lazy(() => import("./components/QueueSlaNvfp4Tab"));

type StudioTab = "roofline" | "speculative" | "finops" | "disaggregated" | "queue";

export function App() {
  const [locale, setLocale] = useState<Locale>("en");
  const [params, setParams] = useState<RooflineParams>(WORKLOAD_PRESETS[0].params);
  const [activeTab, setActiveTab] = useState<StudioTab>("roofline");
  const [stagePaused, setStagePaused] = useState(false);
  const [cameraResetTick, setCameraResetTick] = useState(0);
  const [showShortcuts, setShowShortcuts] = useState(false);

  // Tab 04: Disaggregated Prefill-Decode (DistServe) controls
  const [totalClusterGpus, setTotalClusterGpus] = useState<number>(8);
  const [prefillGpus, setPrefillGpus] = useState<number>(3);
  const [interconnect, setInterconnect] = useState<InterconnectType>("NVLINK_5");

  // Tab 05: Continuous Batching M/G/1 Queueing SLA controls
  const [arrivalRps, setArrivalRps] = useState<number>(8.0);
  const [ttftSlaMs, setTtftSlaMs] = useState<number>(500);
  const [tpotSlaMs, setTpotSlaMs] = useState<number>(35);
  const [serviceCv, setServiceCv] = useState<number>(0.85);

  const t = TRANSLATIONS[locale];

  const analysis = useMemo(() => computeRooflineAnalysis(params), [params]);

  const blockAllocation = useMemo(() => {
    const seqsForMatrix = Math.max(4, Math.min(36, Math.round(params.batchSize / 2)));
    const effectiveTokens = Math.min(
      192,
      Math.max(48, Math.round((params.promptTokens + params.outputTokens) / 32))
    );
    const sharedBlocks = params.pagedAttention
      ? Math.max(2, Math.round(params.prefixCacheRatio * 14))
      : 0;
    return allocatePagedBlocks(
      128,
      seqsForMatrix,
      effectiveTokens,
      params.pagedAttention,
      sharedBlocks
    );
  }, [params]);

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
    [params, totalClusterGpus, safePrefillGpus, interconnect]
  );

  const disaggAnalysis = useMemo(
    () => computeDisaggregatedCluster(disaggParams),
    [disaggParams]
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
    [params, arrivalRps, ttftSlaMs, tpotSlaMs, serviceCv]
  );

  const queueAnalysis = useMemo(() => computeQueueSlaAnalysis(queueParams), [queueParams]);

  const handleChangeTotalGpus = (n: number) => {
    setTotalClusterGpus(n);
    setPrefillGpus((prev) => Math.max(1, Math.min(n - 1, prev)));
  };

  const weightsPct = Math.min(100, (analysis.weightsGb / analysis.totalVramGb) * 100);
  const kvPct = Math.min(100 - weightsPct, (analysis.kvPoolGb / analysis.totalVramGb) * 100);

  useEffect(() => {
    const TAB_ORDER: readonly StudioTab[] = ["roofline", "speculative", "finops", "disaggregated", "queue"];
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }
      if (e.metaKey || e.ctrlKey || e.altKey) return;

      if (e.key >= "1" && e.key <= "5") {
        const nextTab = TAB_ORDER[Number(e.key) - 1];
        if (nextTab) setActiveTab(nextTab);
      } else if (e.code === "Space" || e.key === " ") {
        e.preventDefault();
        setStagePaused((p) => !p);
      } else if (e.key === "r" || e.key === "R") {
        setCameraResetTick((c) => c + 1);
      } else if (e.key === "l" || e.key === "L") {
        setLocale((prev) => (prev === "en" ? "vi" : "en"));
      } else if (e.key === "?") {
        setShowShortcuts((s) => !s);
      } else if (e.key === "Escape") {
        setShowShortcuts(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  return (
    <div className="studio-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand-lockup">
            <div className="brand-die">TR</div>
            <div>
              <h1 className="brand-title">Tensor Roofline Studio</h1>
              <div className="brand-sub">{t.brandSub}</div>
            </div>
          </div>

          <div className="top-badges">
            <div className="lang-toggle" role="group" aria-label="Language toggle">
              <button
                type="button"
                className={`lang-btn ${locale === "en" ? "active" : ""}`}
                onClick={() => setLocale("en")}
                aria-pressed={locale === "en"}
              >
                EN
              </button>
              <button
                type="button"
                className={`lang-btn ${locale === "vi" ? "active" : ""}`}
                onClick={() => setLocale("vi")}
                aria-pressed={locale === "vi"}
              >
                VI
              </button>
            </div>
            <span className="pill accent-copper">{t.badgeTwin}</span>
            <span className={`pill ${analysis.oom ? "accent-crimson" : "accent-emerald"}`}>
              {analysis.oom ? t.statusOom : t.statusFit}
            </span>
            <a
              className="pill"
              href="https://github.com/tvt987/tensor-roofline-studio"
              target="_blank"
              rel="noreferrer"
            >
              {t.githubRepo}
            </a>
            <a
              className="pill accent-cyan"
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
              title={t.shortcutLegend}
              className={`pill ${showShortcuts ? "accent-copper" : ""}`}
              style={{ cursor: "pointer" }}
            >
              ?
            </button>
          </div>
        </div>
      </header>

      <main className="main-container">
        {/* Preset strip */}
        <section className="preset-row" aria-label="Architecture Presets">
          {WORKLOAD_PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              className="preset-chip"
              onClick={() => {
                setParams(preset.params);
                if (preset.id === "b200-nvfp4-llama70b") {
                  setArrivalRps(12.0);
                }
              }}
              title={preset.summary}
            >
              {preset.label}
            </button>
          ))}
        </section>

        {/* Live Telemetry KPI Ribbon */}
        <section className="kpi-ribbon" aria-label="Cluster Physics Metrics">
          <div className={`kpi-card ${analysis.oom ? "crimson" : "copper"}`}>
            <span className="kpi-label">{t.kpiHbmUtil}</span>
            <span className="kpi-value">{analysis.vramUtilizationPct}%</span>
            <span className="kpi-detail">
              {(analysis.weightsGb + analysis.kvPoolGb).toFixed(1)} / {analysis.totalVramGb} GB
            </span>
          </div>

          <div className="kpi-card cyan">
            <span className="kpi-label">{t.kpiThroughput}</span>
            <span className="kpi-value">{analysis.throughputTokS.toLocaleString()}</span>
            <span className="kpi-detail">
              {t.kpiTokPerSecBatch} {params.batchSize}
            </span>
          </div>

          <div className="kpi-card emerald">
            <span className="kpi-label">{t.kpiTtftTpot}</span>
            <span className="kpi-value">{analysis.tpotMs} ms</span>
            <span className="kpi-detail">TTFT {analysis.ttftMs} ms</span>
          </div>

          <div className="kpi-card">
            <span className="kpi-label">{t.kpiRidgePoint}</span>
            <span className="kpi-value">{analysis.ridgePointFlopsPerByte}</span>
            <span className="kpi-detail">{t.kpiFlopsPerByte}</span>
          </div>

          <div className="kpi-card cyan">
            <span className="kpi-label">{t.kpiSpecGain}</span>
            <span className="kpi-value">{analysis.speculativeSpeedup}x</span>
            <span className="kpi-detail">
              E[tok] = {analysis.expectedTokensPerStep} {t.kpiPerStep}
            </span>
          </div>

          <div className="kpi-card copper">
            <span className="kpi-label">{t.kpiFinopsCost}</span>
            <span className="kpi-value">${analysis.costPer1mTokensUsd.toFixed(3)}</span>
            <span className="kpi-detail">
              {t.kpiPer1mTok} (${analysis.clusterHourlyUsd}/hr)
            </span>
          </div>
        </section>

        {/* Primary View Tabs (5 Views) */}
        <nav className="tab-bar" aria-label="Studio Views">
          <button
            type="button"
            className={`tab-btn ${activeTab === "roofline" ? "active" : ""}`}
            onClick={() => setActiveTab("roofline")}
          >
            {t.tab01}
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === "speculative" ? "active" : ""}`}
            onClick={() => setActiveTab("speculative")}
          >
            {t.tab02}
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === "finops" ? "active" : ""}`}
            onClick={() => setActiveTab("finops")}
          >
            {t.tab03}
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === "disaggregated" ? "active" : ""}`}
            onClick={() => setActiveTab("disaggregated")}
          >
            {t.tab04}
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === "queue" ? "active" : ""}`}
            onClick={() => setActiveTab("queue")}
          >
            {t.tab05}
          </button>
        </nav>

        <section className="workspace-grid">
          {/* Left Silicon Parameter Controls */}
          <aside className="panel" aria-label="Hardware and Workload Controls">
            <div className="panel-header">
              <h2 className="panel-title">{t.ctrlTopologyTitle}</h2>
              <span className="pill">{GPU_CATALOG[params.gpuId].arch}</span>
            </div>

            <div className="control-group">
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
                    {gpu.name} — {gpu.hbmBwTbS} TB/s (${gpu.hourlyUsd}/hr)
                  </option>
                ))}
              </select>
            </div>

            <div className="control-group">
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
                    {model.name} ({model.architectureNote})
                  </option>
                ))}
              </select>
            </div>

            <div className="control-group">
              <div className="control-row">
                <span className="control-label">{t.ctrlTp}</span>
                <span className="control-val">
                  {params.tensorParallel}x GPU ({analysis.totalVramGb} GB HBM)
                </span>
              </div>
              <div className="seg-group">
                {[1, 2, 4, 8].map((tp) => (
                  <button
                    key={tp}
                    type="button"
                    className={`seg-btn ${params.tensorParallel === tp ? "active" : ""}`}
                    onClick={() => setParams((p) => ({ ...p, tensorParallel: tp }))}
                  >
                    TP={tp}
                  </button>
                ))}
              </div>
            </div>

            <div className="control-group">
              <div className="control-row">
                <span className="control-label">{t.ctrlWeightPrec}</span>
                {analysis.nvfp4Native && (
                  <span className="pill accent-copper" style={{ padding: "2px 6px", fontSize: 10 }}>
                    {t.ctrlNvfp4Badge}
                  </span>
                )}
              </div>
              <div className="seg-group seg-group-4">
                {(["FP16", "FP8", "INT4_AWQ", "NVFP4"] as WeightPrecision[]).map((prec) => (
                  <button
                    key={prec}
                    type="button"
                    className={`seg-btn ${params.weightPrecision === prec ? "active-copper" : ""}`}
                    onClick={() => setParams((p) => ({ ...p, weightPrecision: prec }))}
                  >
                    {prec === "INT4_AWQ" ? "INT4" : prec}
                  </button>
                ))}
              </div>
            </div>

            <div className="control-group">
              <span className="control-label">{t.ctrlKvAllocDtype}</span>
              <div className="seg-group">
                <button
                  type="button"
                  className={`seg-btn ${params.pagedAttention ? "active" : ""}`}
                  onClick={() => setParams((p) => ({ ...p, pagedAttention: true }))}
                >
                  {t.ctrlPagedBtn}
                </button>
                <button
                  type="button"
                  className={`seg-btn ${!params.pagedAttention ? "active-crimson" : ""}`}
                  onClick={() => setParams((p) => ({ ...p, pagedAttention: false }))}
                >
                  {t.ctrlContigBtn}
                </button>
              </div>
              <div className="seg-group">
                {(["FP8_E4M3", "FP16"] as KvPrecision[]).map((kv) => (
                  <button
                    key={kv}
                    type="button"
                    className={`seg-btn ${params.kvPrecision === kv ? "active" : ""}`}
                    onClick={() => setParams((p) => ({ ...p, kvPrecision: kv }))}
                  >
                    KV: {kv}
                  </button>
                ))}
              </div>
            </div>

            <div className="control-group">
              <div className="control-row">
                <label className="control-label" htmlFor="batch-slider">
                  {t.ctrlBatchSize}
                </label>
                <span className="control-val">
                  {params.batchSize} ({t.ctrlMaxFit}: {analysis.maxBatchFit})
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

            <div className="control-group">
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
                onChange={(e) => setParams((p) => ({ ...p, promptTokens: Number(e.target.value) }))}
              />
            </div>

            <div className="control-group">
              <div className="control-row">
                <label className="control-label" htmlFor="prefix-slider">
                  {t.ctrlCowPrefix}
                </label>
                <span className="control-val">{Math.round(params.prefixCacheRatio * 100)}%</span>
              </div>
              <input
                id="prefix-slider"
                type="range"
                min={0}
                max={80}
                step={5}
                disabled={!params.pagedAttention}
                value={Math.round(params.prefixCacheRatio * 100)}
                onChange={(e) =>
                  setParams((p) => ({ ...p, prefixCacheRatio: Number(e.target.value) / 100 }))
                }
              />
            </div>

            <div className="control-group">
              <div className="control-row">
                <label className="control-label" htmlFor="spec-k-slider">
                  {t.ctrlSpecDraft}
                </label>
                <span className="control-val">
                  K={params.speculativeK} (a={params.speculativeAlpha.toFixed(2)})
                </span>
              </div>
              <input
                id="spec-k-slider"
                type="range"
                min={0}
                max={8}
                step={1}
                value={params.speculativeK}
                onChange={(e) => setParams((p) => ({ ...p, speculativeK: Number(e.target.value) }))}
              />
              <input
                aria-label="Speculative Acceptance Alpha"
                type="range"
                min={30}
                max={94}
                step={2}
                value={Math.round(params.speculativeAlpha * 100)}
                onChange={(e) =>
                  setParams((p) => ({ ...p, speculativeAlpha: Number(e.target.value) / 100 }))
                }
              />
            </div>
          </aside>

          {/* Right Analytical Viewport */}
          <div style={{ display: "flex", flexDirection: "column", gap: 16, minWidth: 0 }}>
            {activeTab === "roofline" && (
              <>
                <div className="visual-stack">
                  <div className="panel">
                    <div className="panel-header">
                      <h2 className="panel-title">{t.panel3dHbmTitle}</h2>
                      <span className="pill">{t.panel3dHbmBadge}</span>
                    </div>
                    <Suspense fallback={<SiliconSkeleton variant="canvas" label={t.skeletonLoading} />}>
                      <HbmBlockMatrix3D
                        allocation={blockAllocation}
                        pagedAttention={params.pagedAttention}
                        oom={analysis.oom}
                        t={t}
                        paused={stagePaused}
                        cameraResetTick={cameraResetTick}
                        onTogglePause={() => setStagePaused((p) => !p)}
                      />
                    </Suspense>
                  </div>

                  <div className="panel">
                    <div className="panel-header">
                      <h2 className="panel-title">{t.panelRooflineTitle}</h2>
                      <span className="pill accent-copper">{analysis.gpuShort}</span>
                    </div>
                    <Suspense fallback={<SiliconSkeleton variant="canvas" label={t.skeletonLoading} />}>
                      <RooflineChartCanvas analysis={analysis} t={t} />
                    </Suspense>
                  </div>
                </div>

                {/* HBM Budget Breakdown Panel */}
                <div className="panel cv-auto">
                  <div className="panel-header">
                    <h2 className="panel-title">{t.panelMemoryTitle}</h2>
                    <span className={`pill ${analysis.oom ? "accent-crimson" : "accent-emerald"}`}>
                      {t.panelKvWasteBadge}: {analysis.kvWastePct}%
                    </span>
                  </div>

                  <div className="vram-bar-track" aria-label="HBM VRAM Partition Bar">
                    <div
                      className="vram-seg-weights"
                      style={{ width: `${weightsPct}%` }}
                      title={`${t.legendWeights}: ${analysis.weightsGb} GB`}
                    />
                    <div
                      className="vram-seg-kv"
                      style={{ width: `${kvPct}%` }}
                      title={`${t.legendKvPool}: ${analysis.kvPoolGb} GB`}
                    />
                    {analysis.oom && (
                      <div className="vram-seg-overflow" style={{ flex: 1 }} title="OOM Spill" />
                    )}
                  </div>

                  <div className="legend-row">
                    <span className="legend-item">
                      <span className="swatch" style={{ background: "#ff5500" }} />
                      {t.legendWeights}: {analysis.weightsGb} GB ({weightsPct.toFixed(1)}%)
                    </span>
                    <span className="legend-item">
                      <span className="swatch" style={{ background: "#00d8ff" }} />
                      {t.legendKvPool} ({params.kvPrecision}): {analysis.kvPoolGb} GB
                    </span>
                    <span className="legend-item">
                      <span className="swatch" style={{ background: "#1e293b" }} />
                      {t.legendTotalHbm}: {analysis.totalVramGb} GB (TP={analysis.tensorParallel})
                    </span>
                  </div>

                  <div className={`note-box ${analysis.oom ? "warn" : ""}`}>
                    {analysis.oom
                      ? `${t.oomAlertPrefix} (${(analysis.totalVramGb * 0.92).toFixed(1)} GB). ${t.oomAlertSuffix} ${analysis.maxBatchFit}.`
                      : `${t.diagPrefix} ${analysis.prefillOi} FLOPs/B (${analysis.prefillRegime.replace(/_/g, " ")}, TTFT ${analysis.ttftMs} ms). ${t.diagDecodePrefix} ${analysis.decodeOi} FLOPs/B (${analysis.decodeRegime.replace(/_/g, " ")}, TPOT ${analysis.tpotMs} ms @ ${analysis.speculativeSpeedup}x). ${t.diagMaxSafeBatch}: ${analysis.maxBatchFit}.`}
                  </div>
                </div>
              </>
            )}

            {activeTab === "speculative" && (
              <Suspense fallback={<SiliconSkeleton variant="tab" label={t.skeletonLoading} />}>
                <SpeculativeLabTab params={params} t={t} />
              </Suspense>
            )}

            {activeTab === "finops" && (
              <Suspense fallback={<SiliconSkeleton variant="tab" label={t.skeletonLoading} />}>
                <FinOpsDeployTab params={params} analysis={analysis} t={t} />
              </Suspense>
            )}

            {activeTab === "disaggregated" && (
              <Suspense fallback={<SiliconSkeleton variant="tab" label={t.skeletonLoading} />}>
                <DisaggregatedDistServeTab
                  disaggParams={disaggParams}
                  analysis={disaggAnalysis}
                  onChangeTotalGpus={handleChangeTotalGpus}
                  onChangePrefillGpus={setPrefillGpus}
                  onChangeInterconnect={setInterconnect}
                  t={t}
                />
              </Suspense>
            )}

            {activeTab === "queue" && (
              <Suspense fallback={<SiliconSkeleton variant="tab" label={t.skeletonLoading} />}>
                <QueueSlaNvfp4Tab
                  rooflineParams={params}
                  rooflineAnalysis={analysis}
                  disaggParams={disaggParams}
                  disaggAnalysis={disaggAnalysis}
                  queueParams={queueParams}
                  queueAnalysis={queueAnalysis}
                  onChangeArrivalRps={setArrivalRps}
                  onChangeTtftSla={setTtftSlaMs}
                  onChangeTpotSla={setTpotSlaMs}
                  onChangeServiceCv={setServiceCv}
                  onSelectPrecision={(prec) => setParams((p) => ({ ...p, weightPrecision: prec }))}
                  t={t}
                />
              </Suspense>
            )}
          </div>
        </section>
      </main>

      <footer className="footer-strip">
        <span>{t.footerLeft}</span>
        <span>
          {t.footerRightPrefix}
          <a href="https://github.com/tvt987/tensor-roofline-studio" target="_blank" rel="noreferrer">
            {t.footerSourceLink}
          </a>
        </span>
      </footer>

      {showShortcuts && (
        <aside
          data-testid="shortcut-legend-pill"
          className="shortcut-popover"
          aria-label={t.shortcutTitle}
        >
          <div className="panel-header" style={{ paddingBottom: 6 }}>
            <span style={{ fontWeight: 700, color: "#ff8547", fontSize: 10 }}>{t.shortcutTitle}</span>
            <button
              type="button"
              onClick={() => setShowShortcuts(false)}
              className="preset-chip"
              style={{ padding: "2px 6px", fontSize: 9 }}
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
            <div className="shortcut-row" style={{ gridColumn: "1 / -1", borderTop: "1px solid var(--border-subtle)", paddingTop: 6 }}>
              <span>{t.shortcutLegend}</span>
              <kbd className="shortcut-kbd">?</kbd>
            </div>
          </div>
        </aside>
      )}
    </div>
  );
}

export default App;
