import React from "react";
import {
  INTERCONNECT_CATALOG,
  type DisaggregatedClusterAnalysis,
  type DisaggregatedClusterParams,
  type InterconnectType,
} from "../engines/rooflineEngine";
import type { StudioTranslations } from "../i18n/translations";

interface DisaggregatedDistServeTabProps {
  disaggParams: DisaggregatedClusterParams;
  analysis: DisaggregatedClusterAnalysis;
  onChangeTotalGpus: (n: number) => void;
  onChangePrefillGpus: (p: number) => void;
  onChangeInterconnect: (ic: InterconnectType) => void;
  t: StudioTranslations;
}

export const DisaggregatedDistServeTab: React.FC<DisaggregatedDistServeTabProps> = ({
  disaggParams,
  analysis,
  onChangeTotalGpus,
  onChangePrefillGpus,
  onChangeInterconnect,
  t,
}) => {
  // SVG 1: KV-Transfer Breakdown across all 4 interconnects
  const kvW = 620;
  const kvH = 264;
  const kvPadL = 114;
  const kvPadR = 148;
  const kvPadT = 26;
  const kvPlotW = kvW - kvPadL - kvPadR;
  const maxKvMs = Math.max(
    1.0,
    ...analysis.interconnectComparison.map((c) => c.totalKvTransferMs)
  );
  const kvX = (ms: number) => (Math.max(0, ms) / maxKvMs) * kvPlotW;

  // SVG 2: P99 TPOT Interference Elimination across P:D splits
  const spW = 620;
  const spH = 264;
  const spPadL = 56;
  const spPadR = 26;
  const spPadT = 32;
  const spPadB = 42;
  const spPlotW = spW - spPadL - spPadR;
  const spPlotH = spH - spPadT - spPadB;

  const sweep = analysis.splitSweep;
  const maxY = Math.max(
    analysis.colocatedP99TpotMs * 1.22,
    ...sweep.map((s) => Math.min(s.disaggP99TpotMs, analysis.colocatedP99TpotMs * 1.8))
  );
  const spX = (idx: number) =>
    sweep.length <= 1
      ? spPadL + spPlotW / 2
      : spPadL + (idx / (sweep.length - 1)) * spPlotW;
  const spY = (ms: number) => {
    const clamped = Math.max(0, Math.min(maxY, ms));
    return spPadT + spPlotH - (clamped / maxY) * spPlotH;
  };

  const colocLineY = spY(analysis.colocatedP99TpotMs);
  const disaggPolyline = sweep
    .map((s, idx) => `${spX(idx).toFixed(1)},${spY(s.disaggP99TpotMs).toFixed(1)}`)
    .join(" ");
  const savingsPolygon =
    sweep.length > 1
      ? `${spX(0).toFixed(1)},${colocLineY.toFixed(1)} ${spX(sweep.length - 1).toFixed(1)},${colocLineY.toFixed(1)} ${sweep
          .slice()
          .reverse()
          .map((s, revIdx) => {
            const idx = sweep.length - 1 - revIdx;
            return `${spX(idx).toFixed(1)},${spY(Math.min(s.disaggP99TpotMs, analysis.colocatedP99TpotMs)).toFixed(1)}`;
          })
          .join(" ")}`
      : "";

  const isOom = analysis.prefillPoolOom || analysis.decodePoolOom;
  const p99CutPositive = analysis.p99TpotReductionPct >= 0;

  return (
    <>
      {/* Disaggregation Controls + Headline Telemetry */}
      <div className="panel">
        <div className="panel-header">
          <h2 className="panel-title">{t.distTitle}</h2>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
            <span className="pill accent-cyan">{t.distSubBadge}</span>
            <span className={`pill ${isOom ? "accent-crimson" : "accent-emerald"}`}>
              {analysis.prefillGpus}P : {analysis.decodeGpus}D ({analysis.totalGpus}x GPU)
            </span>
          </div>
        </div>

        <div className="dist-controls-grid">
          <div className="control-group">
            <div className="control-row">
              <span className="control-label">{t.distTotalGpus}</span>
              <span className="control-val">
                {analysis.totalGpus}x (${analysis.clusterHourlyUsd}/hr)
              </span>
            </div>
            <div className="seg-group">
              {[4, 8, 16, 32].map((n) => (
                <button
                  key={n}
                  type="button"
                  className={`seg-btn ${disaggParams.totalGpus === n ? "active" : ""}`}
                  onClick={() => onChangeTotalGpus(n)}
                >
                  {n}x GPU
                </button>
              ))}
            </div>
          </div>

          <div className="control-group">
            <div className="control-row">
              <label className="control-label" htmlFor="dist-split-slider">
                {t.distSplitLabel}
              </label>
              <span className="control-val">
                {analysis.prefillGpus}P / {analysis.decodeGpus}D
              </span>
            </div>
            <input
              id="dist-split-slider"
              type="range"
              min={1}
              max={analysis.totalGpus - 1}
              step={1}
              value={analysis.prefillGpus}
              onChange={(e) => onChangePrefillGpus(Number(e.target.value))}
            />
            <div className="control-row">
              <span className="kpi-detail">
                {t.distLegendOptimal}: {analysis.optimalPrefillGpus}P : {analysis.optimalDecodeGpus}D
              </span>
              <button
                type="button"
                className="preset-chip"
                onClick={() => onChangePrefillGpus(analysis.optimalPrefillGpus)}
              >
                {t.distApplyOptimal}
              </button>
            </div>
          </div>

          <div className="control-group">
            <span className="control-label">{t.distInterconnectLabel}</span>
            <div className="seg-group">
              {(Object.keys(INTERCONNECT_CATALOG) as InterconnectType[]).map((icId) => (
                <button
                  key={icId}
                  type="button"
                  className={`seg-btn ${disaggParams.interconnect === icId ? "active-copper" : ""}`}
                  onClick={() => onChangeInterconnect(icId)}
                >
                  {INTERCONNECT_CATALOG[icId].shortName}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* 4-Card Summary Strip */}
        <div className="sub-kpi-grid">
          <div className={`kpi-card ${p99CutPositive ? "emerald" : "crimson"}`}>
            <span className="kpi-label">{t.distP99CutLabel}</span>
            <span className="kpi-value">
              {p99CutPositive ? `-${analysis.p99TpotReductionPct}%` : `+${Math.abs(analysis.p99TpotReductionPct)}%`}
            </span>
            <span className="kpi-detail">
              {analysis.colocatedP99TpotMs} ms -&gt; {analysis.disaggP99TpotMs} ms
            </span>
          </div>

          <div className="kpi-card cyan">
            <span className="kpi-label">{t.distKvTransferLabel}</span>
            <span className="kpi-value">{analysis.kvTransferMb} MB</span>
            <span className="kpi-detail">
              {t.distNv5Speedup}: {analysis.nvlink5VsIbSpeedup}x
            </span>
          </div>

          <div className="kpi-card copper">
            <span className="kpi-label">{t.distGoodputLabel}</span>
            <span className="kpi-value">{analysis.disaggGoodputRps} rps</span>
            <span className="kpi-detail">
              {analysis.goodputGainPct >= 0 ? "+" : ""}
              {analysis.goodputGainPct}% ({t.distSameBudgetNote})
            </span>
          </div>

          <div className={`kpi-card ${isOom ? "crimson" : "emerald"}`}>
            <span className="kpi-label">{t.distBottleneckLabel}</span>
            <span className="kpi-value" style={{ fontSize: 16 }}>
              {analysis.bottleneckPool.replace(/_/g, " ")}
            </span>
            <span className="kpi-detail">
              P: {analysis.prefillPoolRps} rps | D: {analysis.decodePoolRps} rps
            </span>
          </div>
        </div>
      </div>

      {/* Two Darkroom Engineering SVGs */}
      <div className="two-col-equal">
        <div className="panel">
          <div className="panel-header">
            <h2 className="panel-title">{t.distKvChartTitle}</h2>
            <span className="pill accent-copper">{t.distKvChartBadge}</span>
          </div>

          <div className="svg-chart-box">
            <svg
              viewBox={`0 0 ${kvW} ${kvH}`}
              style={{ width: "100%", height: "100%", display: "block" }}
              role="img"
              aria-label="NVLink vs InfiniBand KV-Transfer Latency Breakdown"
            >
              {analysis.interconnectComparison.map((item, idx) => {
                const y = kvPadT + idx * 56;
                const barH = 22;
                const wRdma = Math.max(2, kvX(item.rdmaSetupMs));
                const wSerial = Math.max(2, kvX(item.serializationMs));
                const wWire = Math.max(3, kvX(item.wireTransferMs));
                const totalW = Math.min(kvPlotW, wRdma + wSerial + wWire);
                const pipeX = kvPadL + Math.min(kvPlotW, Math.max(4, kvX(item.pipelinedKvOverheadMs)));
                const isSelected = item.interconnectId === disaggParams.interconnect;

                return (
                  <g key={item.interconnectId}>
                    {isSelected && (
                      <rect
                        x={6}
                        y={y - 6}
                        width={kvW - 12}
                        height={44}
                        fill="rgba(0, 216, 255, 0.08)"
                        stroke="rgba(0, 216, 255, 0.45)"
                        strokeWidth="1"
                      />
                    )}
                    <text
                      x={kvPadL - 10}
                      y={y + 12}
                      fill={isSelected ? "#00d8ff" : "#cbd5e1"}
                      fontSize="10.5"
                      fontFamily="JetBrains Mono, monospace"
                      fontWeight={isSelected ? "700" : "500"}
                      textAnchor="end"
                    >
                      {INTERCONNECT_CATALOG[item.interconnectId].shortName}
                    </text>
                    <text
                      x={kvPadL - 10}
                      y={y + 25}
                      fill="#64748b"
                      fontSize="9"
                      fontFamily="JetBrains Mono, monospace"
                      textAnchor="end"
                    >
                      {item.effectiveBwGbS} GB/s
                    </text>

                    {/* Track */}
                    <rect
                      x={kvPadL}
                      y={y + 3}
                      width={kvPlotW}
                      height={barH}
                      fill="#0c111c"
                      stroke="rgba(148,163,184,0.12)"
                    />
                    {/* RDMA setup */}
                    <rect x={kvPadL} y={y + 3} width={wRdma} height={barH} fill="#f59e0b" />
                    {/* Serialization */}
                    <rect
                      x={kvPadL + wRdma}
                      y={y + 3}
                      width={wSerial}
                      height={barH}
                      fill="#00d8ff"
                    />
                    {/* Wire transfer */}
                    <rect
                      x={kvPadL + wRdma + wSerial}
                      y={y + 3}
                      width={Math.max(2, totalW - wRdma - wSerial)}
                      height={barH}
                      fill="#ff5500"
                    />
                    {/* Pipelined overlap marker */}
                    <line
                      x1={pipeX}
                      y1={y}
                      x2={pipeX}
                      y2={y + barH + 6}
                      stroke="#10b981"
                      strokeWidth="2"
                      strokeDasharray="3 2"
                    />

                    <text
                      x={kvPadL + kvPlotW + 10}
                      y={y + 13}
                      fill="#f1f5f9"
                      fontSize="10.5"
                      fontFamily="JetBrains Mono, monospace"
                      fontWeight="700"
                      textAnchor="start"
                    >
                      {item.totalKvTransferMs.toFixed(2)} ms
                    </text>
                    <text
                      x={kvPadL + kvPlotW + 10}
                      y={y + 26}
                      fill="#34d399"
                      fontSize="9.5"
                      fontFamily="JetBrains Mono, monospace"
                      textAnchor="start"
                    >
                      pipe: {item.pipelinedKvOverheadMs.toFixed(2)} ms
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>

          <div className="legend-row">
            <span className="legend-item">
              <span className="swatch" style={{ background: "#f59e0b" }} />
              {t.distLegendRdma}
            </span>
            <span className="legend-item">
              <span className="swatch" style={{ background: "#00d8ff" }} />
              {t.distLegendSerial}
            </span>
            <span className="legend-item">
              <span className="swatch" style={{ background: "#ff5500" }} />
              {t.distLegendWire}
            </span>
            <span className="legend-item">
              <span className="swatch" style={{ background: "#10b981" }} />
              {t.distLegendPipelined}
            </span>
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <h2 className="panel-title">{t.distInterfChartTitle}</h2>
            <span className="pill accent-emerald">{t.distInterfChartBadge}</span>
          </div>

          <div className="svg-chart-box">
            <svg
              viewBox={`0 0 ${spW} ${spH}`}
              style={{ width: "100%", height: "100%", display: "block" }}
              role="img"
              aria-label="P99 TPOT Interference Elimination Chart"
            >
              <defs>
                <linearGradient id="p99SavingsFill" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#10b981" stopOpacity="0.22" />
                  <stop offset="100%" stopColor="#10b981" stopOpacity="0.03" />
                </linearGradient>
              </defs>

              {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
                const val = maxY * frac;
                const y = spY(val);
                return (
                  <g key={`gy-${frac}`}>
                    <line
                      x1={spPadL}
                      y1={y}
                      x2={spPadL + spPlotW}
                      y2={y}
                      stroke="rgba(148,163,184,0.14)"
                      strokeDasharray="3 4"
                    />
                    <text
                      x={spPadL - 8}
                      y={y + 3}
                      fill="#64748b"
                      fontSize="9.5"
                      fontFamily="JetBrains Mono, monospace"
                      textAnchor="end"
                    >
                      {val.toFixed(0)}ms
                    </text>
                  </g>
                );
              })}

              {/* Axes */}
              <line
                x1={spPadL}
                y1={spPadT}
                x2={spPadL}
                y2={spPadT + spPlotH}
                stroke="#475569"
                strokeWidth="1.2"
              />
              <line
                x1={spPadL}
                y1={spPadT + spPlotH}
                x2={spPadL + spPlotW}
                y2={spPadT + spPlotH}
                stroke="#475569"
                strokeWidth="1.2"
              />

              {/* Interference reduction zone */}
              {savingsPolygon && <polygon points={savingsPolygon} fill="url(#p99SavingsFill)" />}

              {/* Colocated P99 spike baseline */}
              <line
                x1={spPadL}
                y1={colocLineY}
                x2={spPadL + spPlotW}
                y2={colocLineY}
                stroke="#f43f5e"
                strokeWidth="2"
                strokeDasharray="6 4"
              />
              <text
                x={spPadL + spPlotW - 4}
                y={Math.max(spPadT + 12, colocLineY - 7)}
                fill="#fb7185"
                fontSize="10"
                fontFamily="JetBrains Mono, monospace"
                fontWeight="700"
                textAnchor="end"
              >
                COLOCATED P99: {analysis.colocatedP99TpotMs} ms
              </text>

              {/* Disaggregated P99 TPOT curve */}
              <polyline
                points={disaggPolyline}
                fill="none"
                stroke="#10b981"
                strokeWidth="2.5"
              />

              {sweep.map((pt, idx) => {
                const cx = spX(idx);
                const cy = spY(pt.disaggP99TpotMs);
                const isSelected = pt.prefillGpus === analysis.prefillGpus;
                const isOptimal = pt.prefillGpus === analysis.optimalPrefillGpus;
                const nearRight = cx > spPadL + spPlotW - 110;

                return (
                  <g key={`sp-${pt.prefillGpus}`}>
                    <text
                      x={cx}
                      y={spPadT + spPlotH + 18}
                      fill={isSelected ? "#00d8ff" : "#94a3b8"}
                      fontSize="9.5"
                      fontFamily="JetBrains Mono, monospace"
                      fontWeight={isSelected ? "700" : "400"}
                      textAnchor="middle"
                    >
                      {pt.prefillGpus}P:{pt.decodeGpus}D
                    </text>
                    {isOptimal && (
                      <circle
                        cx={cx}
                        cy={cy}
                        r="8.5"
                        fill="none"
                        stroke="#f59e0b"
                        strokeWidth="1.8"
                      />
                    )}
                    <circle
                      cx={cx}
                      cy={cy}
                      r={isSelected ? 5.5 : 3.5}
                      fill={pt.prefillPoolOom || pt.decodePoolOom ? "#f43f5e" : isSelected ? "#00d8ff" : "#10b981"}
                      stroke="#06070a"
                      strokeWidth="1.5"
                    />
                    {isSelected && (
                      <text
                        x={nearRight ? cx - 9 : cx + 9}
                        y={Math.min(spPadT + spPlotH - 10, cy + 4)}
                        fill="#00d8ff"
                        fontSize="10"
                        fontFamily="JetBrains Mono, monospace"
                        fontWeight="700"
                        textAnchor={nearRight ? "end" : "start"}
                      >
                        {pt.disaggP99TpotMs}ms (-{pt.p99TpotReductionPct}%)
                      </text>
                    )}
                  </g>
                );
              })}
            </svg>
          </div>

          <div className="legend-row">
            <span className="legend-item">
              <span className="swatch" style={{ background: "#f43f5e" }} />
              {t.distLegendColocP99}
            </span>
            <span className="legend-item">
              <span className="swatch" style={{ background: "#10b981" }} />
              {t.distLegendDisaggP99}
            </span>
            <span className="legend-item">
              <span className="swatch" style={{ background: "#f59e0b" }} />
              {t.distLegendOptimal} ({analysis.optimalPrefillGpus}P:{analysis.optimalDecodeGpus}D)
            </span>
          </div>
        </div>
      </div>

      {/* Colocated vs Disaggregated Comparison Table */}
      <div className="panel">
        <div className="panel-header">
          <h2 className="panel-title">{t.distCompareTitle}</h2>
          <span className="pill">{analysis.interconnectName}</span>
        </div>
        <div className="data-table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>{t.distMetricCol}</th>
                <th>{t.distColocatedCol}</th>
                <th>{t.distDisaggCol}</th>
                <th>{t.distDeltaCol}</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>{t.distRowGpuBudget}</td>
                <td>{analysis.totalGpus}x GPU (${analysis.clusterHourlyUsd}/hr)</td>
                <td>
                  {analysis.prefillGpus}P + {analysis.decodeGpus}D = {analysis.totalGpus}x GPU
                </td>
                <td>0 GPUs (IDENTICAL)</td>
              </tr>
              <tr>
                <td>{t.distRowTtft}</td>
                <td>{analysis.colocatedTtftMs} ms</td>
                <td>{analysis.disaggTtftMs} ms</td>
                <td>
                  {(analysis.disaggTtftMs - analysis.colocatedTtftMs).toFixed(1)} ms
                </td>
              </tr>
              <tr>
                <td>{t.distRowP50Tpot}</td>
                <td>{analysis.colocatedP50TpotMs} ms</td>
                <td>{analysis.disaggP50TpotMs} ms</td>
                <td>
                  {(analysis.disaggP50TpotMs - analysis.colocatedP50TpotMs).toFixed(2)} ms
                </td>
              </tr>
              <tr className="selected-row">
                <td>{t.distRowP99Tpot}</td>
                <td>{analysis.colocatedP99TpotMs} ms</td>
                <td>{analysis.disaggP99TpotMs} ms</td>
                <td style={{ color: p99CutPositive ? "#34d399" : "#fb7185", fontWeight: 700 }}>
                  {p99CutPositive ? `-${analysis.p99TpotReductionPct}%` : `+${Math.abs(analysis.p99TpotReductionPct)}%`}
                </td>
              </tr>
              <tr>
                <td>{t.distRowGoodput}</td>
                <td>{analysis.colocatedGoodputRps} req/s</td>
                <td>{analysis.disaggGoodputRps} req/s</td>
                <td style={{ color: analysis.goodputGainPct >= 0 ? "#34d399" : "#fb7185" }}>
                  {analysis.goodputGainPct >= 0 ? "+" : ""}
                  {analysis.goodputGainPct}%
                </td>
              </tr>
              <tr>
                <td>{t.distRowKvOverhead}</td>
                <td>0.00 ms (in-GPU)</td>
                <td>{analysis.kvTransferBreakdown.pipelinedKvOverheadMs.toFixed(2)} ms</td>
                <td>raw: {analysis.kvTransferBreakdown.totalKvTransferMs.toFixed(2)} ms</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
};

export default DisaggregatedDistServeTab;
