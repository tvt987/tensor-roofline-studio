import React, { useMemo, useState } from 'react';
import { RooflineChartCanvas } from './RooflineChartCanvas';
import { SpeculativeLabTab } from './SpeculativeLabTab';
import { FinOpsDeployTab } from './FinOpsDeployTab';
import { DisaggregatedDistServeTab } from './DisaggregatedDistServeTab';
import { QueueSlaNvfp4Tab } from './QueueSlaNvfp4Tab';
import {
  buildArchitectureDossier,
  MODEL_CATALOG,
  type DisaggregatedClusterAnalysis,
  type DisaggregatedClusterParams,
  type InterconnectType,
  type QueueSlaAnalysis,
  type QueueSlaParams,
  type RooflineAnalysis,
  type RooflineParams,
  type WeightPrecision,
} from '../engines/rooflineEngine';
import {
  flashAttentionIo,
  moeFootprint,
  pagedAttentionWaste,
  tpPpWeightBytesPerGpu,
  zeroMemoryPerGpuBytes,
  type ZeroStage,
} from '../engines/tensorCorePhysics';
import {
  bytesPerParamFor,
  H100_SRAM_BYTES_PER_SM,
  ZERO_DATA_PARALLEL_GPUS,
  ZERO_TRAINING_PARAMS_B,
  type AttentionMode,
  type ObservatorySnapshot,
} from '../engines/observatoryModel';
import type { Locale, StudioTranslations } from '../i18n/translations';

export type WorkbenchModule =
  | 'roofline'
  | 'speculative'
  | 'disaggregated'
  | 'queue'
  | 'finops';

export interface DeepWorkbenchProps {
  locale: Locale;
  t: StudioTranslations;
  activeModule: WorkbenchModule;
  onChangeModule: (mod: WorkbenchModule) => void;
  params: RooflineParams;
  analysis: RooflineAnalysis;
  snapshot: ObservatorySnapshot;
  attention: AttentionMode;
  onChangeAttention: (next: AttentionMode) => void;
  zeroStage: ZeroStage;
  onChangeZeroStage: (next: ZeroStage) => void;
  disaggParams: DisaggregatedClusterParams;
  disaggAnalysis: DisaggregatedClusterAnalysis;
  onChangeTotalGpus: (n: number) => void;
  onChangePrefillGpus: (n: number) => void;
  onChangeInterconnect: (ic: InterconnectType) => void;
  queueParams: QueueSlaParams;
  queueAnalysis: QueueSlaAnalysis;
  onChangeArrivalRps: (rps: number) => void;
  onChangeTtftSla: (ms: number) => void;
  onChangeTpotSla: (ms: number) => void;
  onChangeServiceCv: (cv: number) => void;
  onSelectPrecision: (prec: WeightPrecision) => void;
}

const FLASH_SEQ_BENCHMARKS = [1024, 4096, 8192, 32768] as const;
const ZERO_STAGES: readonly ZeroStage[] = [0, 1, 2, 3];

export const DeepWorkbench: React.FC<DeepWorkbenchProps> = ({
  locale,
  t,
  activeModule,
  onChangeModule,
  params,
  analysis,
  snapshot,
  attention,
  onChangeAttention,
  zeroStage,
  onChangeZeroStage,
  disaggParams,
  disaggAnalysis,
  onChangeTotalGpus,
  onChangePrefillGpus,
  onChangeInterconnect,
  queueParams,
  queueAnalysis,
  onChangeArrivalRps,
  onChangeTtftSla,
  onChangeTpotSla,
  onChangeServiceCv,
  onSelectPrecision,
}) => {
  const [ppStages, setPpStages] = useState<number>(1);
  const model = MODEL_CATALOG[params.modelId];
  const bpp = bytesPerParamFor(params.weightPrecision);

  const flashRows = useMemo(
    () =>
      FLASH_SEQ_BENCHMARKS.map((seqLen) => {
        const io = flashAttentionIo({
          seqLen,
          dHead: model.headDim,
          sramBytes: H100_SRAM_BYTES_PER_SM,
          bytesPerElem: 2,
        });
        return {
          seqLen,
          naiveMb: io.naiveBytes / 1e6,
          flashMb: io.flashBytes / 1e6,
          savings: io.savingsRatio,
        };
      }),
    [model.headDim],
  );

  const zeroRows = useMemo(
    () =>
      ZERO_STAGES.map((st) => {
        const psi = ZERO_TRAINING_PARAMS_B * 1e9;
        const n = ZERO_DATA_PARALLEL_GPUS;
        const pGb = (st >= 3 ? (2 * psi) / n : 2 * psi) / 1e9;
        const gGb = (st >= 2 ? (2 * psi) / n : 2 * psi) / 1e9;
        const oGb = (st >= 1 ? (12 * psi) / n : 12 * psi) / 1e9;
        const totalGb =
          zeroMemoryPerGpuBytes({
            paramsB: ZERO_TRAINING_PARAMS_B,
            nGpus: ZERO_DATA_PARALLEL_GPUS,
            stage: st,
          }) / 1e9;
        return { stage: st, pGb, gGb, oGb, totalGb };
      }),
    [],
  );

  const activeMoe = useMemo(
    () =>
      moeFootprint({
        totalParamsB: model.totalParamsB,
        activeParamsB: model.activeParamsB,
        bytesPerParam: bpp,
      }),
    [model.totalParamsB, model.activeParamsB, bpp],
  );

  const deepSeekRef = useMemo(
    () =>
      moeFootprint({
        totalParamsB: 671,
        activeParamsB: 37,
        bytesPerParam: bpp,
      }),
    [bpp],
  );

  const canonicalWaste = useMemo(
    () =>
      pagedAttentionWaste({
        seqLens: [512, 1024, 768, 816],
        blockSize: 16,
        reservedMaxLen: 2048,
      }),
    [],
  );

  const tpPpShardGb = useMemo(
    () =>
      tpPpWeightBytesPerGpu({
        paramsB: model.totalParamsB,
        bytesPerParam: bpp,
        tp: params.tensorParallel,
        pp: ppStages,
      }) / 1e9,
    [model.totalParamsB, bpp, params.tensorParallel, ppStages],
  );

  const weightsPct = Math.min(100, (analysis.weightsGb / analysis.totalVramGb) * 100);
  const kvPct = Math.min(100 - weightsPct, (analysis.kvPoolGb / analysis.totalVramGb) * 100);

  const handleExportDossierJson = () => {
    const dossier = buildArchitectureDossier(
      params,
      analysis,
      disaggParams,
      disaggAnalysis,
      queueParams,
      queueAnalysis,
    );
    const blob = new Blob([JSON.stringify(dossier, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `tensor-roofline-dossier-${params.gpuId.toLowerCase()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handlePrintA4 = () => {
    if (typeof window !== 'undefined' && typeof window.print === 'function') {
      window.print();
    }
  };

  return (
    <section
      id="coupled-roofline-workbench"
      data-testid="coupled-roofline-workbench"
      className="workbench-section"
      aria-label="Coupled GPU Roofline & Distributed Memory Workbench"
    >
      {/* Compact KPI Telemetry Strip (below the fold, zero hero crowding) */}
      <div className="kpi-ribbon" aria-label="Cluster Physics Metrics">
        <div className={`kpi-card ${analysis.oom ? 'crimson' : 'copper'}`}>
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
      </div>

      {/* Persistent Workbench Module Switcher (3D Observatory stays mounted above!) */}
      <div className="workbench-header-bar">
        <nav className="tab-bar" aria-label="Workbench Modules">
          <button
            type="button"
            data-testid="wb-tab-roofline"
            className={`tab-btn ${activeModule === 'roofline' ? 'active' : ''}`}
            onClick={() => onChangeModule('roofline')}
          >
            {locale === 'vi' ? '01 // Roofline, Flash-3 & ZeRO' : '01 // Roofline, Flash-3 & ZeRO'}
          </button>
          <button
            type="button"
            data-testid="wb-tab-speculative"
            className={`tab-btn ${activeModule === 'speculative' ? 'active' : ''}`}
            onClick={() => onChangeModule('speculative')}
          >
            {t.tab02}
          </button>
          <button
            type="button"
            data-testid="wb-tab-disaggregated"
            className={`tab-btn ${activeModule === 'disaggregated' ? 'active' : ''}`}
            onClick={() => onChangeModule('disaggregated')}
          >
            {t.tab04}
          </button>
          <button
            type="button"
            data-testid="wb-tab-queue"
            className={`tab-btn ${activeModule === 'queue' ? 'active' : ''}`}
            onClick={() => onChangeModule('queue')}
          >
            {t.tab05}
          </button>
          <button
            type="button"
            data-testid="wb-tab-finops"
            className={`tab-btn ${activeModule === 'finops' ? 'active' : ''}`}
            onClick={() => onChangeModule('finops')}
          >
            {t.tab03}
          </button>
        </nav>

        <div className="workbench-export-actions">
          <button
            type="button"
            data-testid="export-dossier-json-btn"
            className="action-btn secondary"
            onClick={handleExportDossierJson}
          >
            {locale === 'vi' ? 'Xuất JSON' : 'JSON Dossier'}
          </button>
          <button
            type="button"
            data-testid="export-a4-pdf-btn"
            className="action-btn"
            onClick={handlePrintA4}
          >
            {locale === 'vi' ? 'Báo cáo A4 PDF' : 'A4 FinOps PDF'}
          </button>
        </div>
      </div>

      {activeModule === 'roofline' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16, minWidth: 0 }}>
          <div className="two-col-equal">
            {/* Left: 2D Log-Log Williams Roofline + HBM VRAM Partition + MoE Active-vs-Total */}
            <div className="panel">
              <div className="panel-header">
                <h2 className="panel-title">{t.panelRooflineTitle}</h2>
                <span className="pill accent-copper">{analysis.gpuShort}</span>
              </div>
              <RooflineChartCanvas analysis={analysis} t={t} />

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
                  <span className="swatch" style={{ background: '#ff5500' }} />
                  {t.legendWeights}: {analysis.weightsGb} GB ({weightsPct.toFixed(1)}%)
                </span>
                <span className="legend-item">
                  <span className="swatch" style={{ background: '#00d8ff' }} />
                  {t.legendKvPool} ({params.kvPrecision}): {analysis.kvPoolGb} GB
                </span>
                <span className="legend-item">
                  <span className="swatch" style={{ background: '#10b981' }} />
                  Paged Waste: {canonicalWaste.pagedWastePct.toFixed(1)}% vs Contig{' '}
                  {canonicalWaste.contiguousWastePct.toFixed(1)}%
                </span>
              </div>

              <div className="note-box ok">
                <strong>
                  {locale === 'vi'
                    ? 'MoE Hoạt động vs Tổng (DeepSeek-R1 671B / 37B): '
                    : 'MoE Active-vs-Total (DeepSeek-R1 671B / 37B): '}
                </strong>
                HBM = {(deepSeekRef.hbmWeightBytes / 1e9).toFixed(1)} GB ({params.weightPrecision}) ·
                Compute = {(deepSeekRef.flopsPerToken / 1e9).toFixed(0)} GFLOP/tok (
                {(deepSeekRef.activeRatio * 100).toFixed(2)}% active) | {model.name}:{' '}
                {(activeMoe.hbmWeightBytes / 1e9).toFixed(1)} GB ·{' '}
                {(activeMoe.flopsPerToken / 1e9).toFixed(1)} GFLOP/tok
              </div>
            </div>

            {/* Right: FlashAttention-3 SRAM Tiling IO + ZeRO-0/1/2/3 & TP/PP Memory Breakdown */}
            <div className="panel">
              <div className="panel-header">
                <h2 className="panel-title">
                  {locale === 'vi'
                    ? 'FlashAttention-3 SRAM IO & Phân Mảnh Bộ Nhớ ZeRO / TP / PP'
                    : 'FlashAttention-3 SRAM IO & TP / PP / ZeRO-3 Memory'}
                </h2>
                <div style={{ display: 'flex', gap: 6 }}>
                  <button
                    type="button"
                    className={`seg-btn ${attention === 'flash3' ? 'active' : ''}`}
                    onClick={() => onChangeAttention('flash3')}
                  >
                    Flash-3 SRAM
                  </button>
                  <button
                    type="button"
                    className={`seg-btn ${attention === 'naive' ? 'active-crimson' : ''}`}
                    onClick={() => onChangeAttention('naive')}
                  >
                    Naive HBM
                  </button>
                </div>
              </div>

              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Seq N (d={model.headDim})</th>
                      <th>Naive HBM IO</th>
                      <th>Flash-3 SRAM IO</th>
                      <th>IO Savings</th>
                    </tr>
                  </thead>
                  <tbody>
                    {flashRows.map((r) => (
                      <tr
                        key={r.seqLen}
                        className={r.seqLen === params.promptTokens ? 'selected-row' : ''}
                      >
                        <td>{r.seqLen.toLocaleString()} tok</td>
                        <td>{r.naiveMb.toFixed(2)} MB</td>
                        <td>{r.flashMb.toFixed(2)} MB</td>
                        <td style={{ color: '#34d399', fontWeight: 700 }}>{r.savings.toFixed(2)}x</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="control-row" style={{ marginTop: 4 }}>
                <span className="control-label">
                  {locale === 'vi'
                    ? `ZeRO Sharding (${ZERO_TRAINING_PARAMS_B}B · N=${ZERO_DATA_PARALLEL_GPUS} GPU)`
                    : `ZeRO Sharding (${ZERO_TRAINING_PARAMS_B}B · N=${ZERO_DATA_PARALLEL_GPUS} GPUs)`}
                </span>
                <div style={{ display: 'flex', gap: 4 }}>
                  {[1, 2, 4].map((pp) => (
                    <button
                      key={pp}
                      type="button"
                      className={`seg-btn ${ppStages === pp ? 'active-copper' : ''}`}
                      style={{ padding: '4px 8px' }}
                      onClick={() => setPpStages(pp)}
                    >
                      PP={pp}
                    </button>
                  ))}
                </div>
              </div>

              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Stage</th>
                      <th>Params</th>
                      <th>Grads</th>
                      <th>Optimizer</th>
                      <th>Per-GPU</th>
                    </tr>
                  </thead>
                  <tbody>
                    {zeroRows.map((zr) => (
                      <tr
                        key={zr.stage}
                        onClick={() => onChangeZeroStage(zr.stage)}
                        className={zr.stage === zeroStage ? 'selected-row' : ''}
                        style={{ cursor: 'pointer' }}
                      >
                        <td>ZeRO-{zr.stage}</td>
                        <td>{zr.pGb.toFixed(1)} GB</td>
                        <td>{zr.gGb.toFixed(1)} GB</td>
                        <td>{zr.oGb.toFixed(1)} GB</td>
                        <td style={{ color: '#ff8547', fontWeight: 700 }}>{zr.totalGb.toFixed(1)} GB</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="note-box">
                TP={params.tensorParallel} x PP={ppStages} Inference Weight Shard:{' '}
                <strong style={{ color: '#00d8ff' }}>{tpPpShardGb.toFixed(2)} GB/GPU</strong> | Live
                KV-Cache ({params.batchSize}x{params.promptTokens + params.outputTokens}):{' '}
                <strong style={{ color: '#34d399' }}>
                  {(snapshot.kvBytesTotal / 1e9).toFixed(2)} GB total ({snapshot.kvGbPerGpu.toFixed(2)} GB/GPU)
                </strong>
              </div>
            </div>
          </div>
        </div>
      )}

      {activeModule === 'speculative' && <SpeculativeLabTab params={params} t={t} />}

      {activeModule === 'disaggregated' && (
        <DisaggregatedDistServeTab
          disaggParams={disaggParams}
          analysis={disaggAnalysis}
          onChangeTotalGpus={onChangeTotalGpus}
          onChangePrefillGpus={onChangePrefillGpus}
          onChangeInterconnect={onChangeInterconnect}
          t={t}
        />
      )}

      {activeModule === 'queue' && (
        <QueueSlaNvfp4Tab
          rooflineParams={params}
          rooflineAnalysis={analysis}
          disaggParams={disaggParams}
          disaggAnalysis={disaggAnalysis}
          queueParams={queueParams}
          queueAnalysis={queueAnalysis}
          onChangeArrivalRps={onChangeArrivalRps}
          onChangeTtftSla={onChangeTtftSla}
          onChangeTpotSla={onChangeTpotSla}
          onChangeServiceCv={onChangeServiceCv}
          onSelectPrecision={onSelectPrecision}
          t={t}
        />
      )}

      {activeModule === 'finops' && <FinOpsDeployTab params={params} analysis={analysis} t={t} />}
    </section>
  );
};

export default DeepWorkbench;
