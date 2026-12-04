import React, { useState } from "react";
import {
  buildArchitectureDossier,
  type DisaggregatedClusterAnalysis,
  type DisaggregatedClusterParams,
  type QueueAlarmState,
  type QueueSlaAnalysis,
  type QueueSlaParams,
  type RooflineAnalysis,
  type RooflineParams,
  type WeightPrecision,
} from "../engines/rooflineEngine";
import type { StudioTranslations } from "../i18n/translations";

interface QueueSlaNvfp4TabProps {
  rooflineParams: RooflineParams;
  rooflineAnalysis: RooflineAnalysis;
  disaggParams: DisaggregatedClusterParams;
  disaggAnalysis: DisaggregatedClusterAnalysis;
  queueParams: QueueSlaParams;
  queueAnalysis: QueueSlaAnalysis;
  onChangeArrivalRps: (rps: number) => void;
  onChangeTtftSla: (ms: number) => void;
  onChangeTpotSla: (ms: number) => void;
  onChangeServiceCv: (cv: number) => void;
  onSelectPrecision: (prec: WeightPrecision) => void;
  t: StudioTranslations;
}

export const QueueSlaNvfp4Tab: React.FC<QueueSlaNvfp4TabProps> = ({
  rooflineParams,
  rooflineAnalysis,
  disaggParams,
  disaggAnalysis,
  queueParams,
  queueAnalysis,
  onChangeArrivalRps,
  onChangeTtftSla,
  onChangeTpotSla,
  onChangeServiceCv,
  onSelectPrecision,
  t,
}) => {
  const [exportStatus, setExportStatus] = useState<"downloaded" | "copied" | null>(null);

  const alarmMessage = (state: QueueAlarmState): string => {
    switch (state) {
      case "HEALTHY":
        return t.alarmHealthy;
      case "ELEVATED_LOAD":
        return t.alarmElevated;
      case "NEAR_SATURATION":
        return t.alarmNearSat;
      case "SLA_BREACH":
        return t.alarmSlaBreach;
      case "QUEUE_SATURATION":
        return t.alarmSaturation;
      case "OOM_COLLAPSE":
        return t.alarmOom;
    }
  };

  const isAlarmWarn =
    queueAnalysis.alarmState === "SLA_BREACH" ||
    queueAnalysis.alarmState === "QUEUE_SATURATION" ||
    queueAnalysis.alarmState === "OOM_COLLAPSE";

  const isAlarmCaution =
    queueAnalysis.alarmState === "ELEVATED_LOAD" ||
    queueAnalysis.alarmState === "NEAR_SATURATION";

  const maxSliderRps = Math.max(
    15,
    Math.ceil(Math.max(queueAnalysis.serviceRateMu * 1.25, queueParams.arrivalRps + 4))
  );

  const generateDossierJson = () => {
    const dossier = buildArchitectureDossier(
      rooflineParams,
      rooflineAnalysis,
      disaggParams,
      disaggAnalysis,
      queueParams,
      queueAnalysis
    );
    return JSON.stringify(dossier, null, 2);
  };

  const handleDownloadJson = () => {
    const json = generateDossierJson();
    try {
      const blob = new Blob([json], { type: "application/json;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `tensor-roofline-dossier-${rooflineParams.gpuId.toLowerCase()}-${rooflineParams.modelId.toLowerCase()}-v3.json`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    } catch {
      // Fallback safe no-op in constrained headless environments
    }
    setExportStatus("downloaded");
    window.setTimeout(() => setExportStatus(null), 2000);
  };

  const handleCopyJson = async () => {
    const json = generateDossierJson();
    try {
      await navigator.clipboard.writeText(json);
    } catch {
      // Clipboard API may be blocked in headless environments
    }
    setExportStatus("copied");
    window.setTimeout(() => setExportStatus(null), 2000);
  };

  // M/G/1 Hockey-Stick SVG coordinates
  const w = 680;
  const h = 300;
  const padL = 62;
  const padR = 26;
  const padT = 28;
  const padB = 46;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const curve = queueAnalysis.hockeyStickCurve;
  const maxX = Math.max(
    1.0,
    queueAnalysis.serviceRateMu * 1.08,
    queueParams.arrivalRps * 1.05
  );
  const yCeiling = Math.max(queueParams.ttftSlaMs * 2.8, 1200);

  const xScale = (rps: number) => padL + (Math.max(0, Math.min(maxX, rps)) / maxX) * plotW;
  const yScale = (ms: number) => {
    const clamped = Math.max(0, Math.min(yCeiling, ms));
    return padT + plotH - (clamped / yCeiling) * plotH;
  };

  const p50Points = curve
    .map((pt) => `${xScale(pt.arrivalRps).toFixed(1)},${yScale(pt.p50TtftMs).toFixed(1)}`)
    .join(" ");
  const p95Points = curve
    .map((pt) => `${xScale(pt.arrivalRps).toFixed(1)},${yScale(pt.p95TtftMs).toFixed(1)}`)
    .join(" ");
  const p99Points = curve
    .map((pt) => `${xScale(pt.arrivalRps).toFixed(1)},${yScale(pt.p99TtftMs).toFixed(1)}`)
    .join(" ");

  const slaY = yScale(queueParams.ttftSlaMs);
  const muX = xScale(queueAnalysis.serviceRateMu);
  const opX = xScale(queueParams.arrivalRps);
  const opY = yScale(queueAnalysis.p99TtftMs);
  const opNearRight = opX > padL + plotW - 155;

  const maxMatrixMu = Math.max(
    1,
    ...queueAnalysis.precisionMatrix.map((r) => r.serviceRateMu)
  );

  return (
    <>
      {/* Queueing Controls + Dossier Export */}
      <div className="panel">
        <div className="panel-header">
          <h2 className="panel-title">{t.queueTitle}</h2>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center" }}>
            <span className="pill accent-copper">{t.queueSubBadge}</span>
            <button type="button" className="action-btn" onClick={handleDownloadJson}>
              {exportStatus === "downloaded" ? t.queueExportedJson : t.queueExportJson}
            </button>
            <button type="button" className="action-btn secondary" onClick={handleCopyJson}>
              {exportStatus === "copied" ? t.queueCopiedJson : t.queueCopyJson}
            </button>
          </div>
        </div>

        {/* SLA Saturation Alarm Banner */}
        <div
          className={`note-box ${isAlarmWarn ? "warn" : isAlarmCaution ? "caution" : "ok"}`}
          role="status"
        >
          <strong>{alarmMessage(queueAnalysis.alarmState)}</strong> —{" "}
          rho = {queueAnalysis.rho.toFixed(3)} ({queueAnalysis.arrivalRps} /{" "}
          {queueAnalysis.serviceRateMu} req/s) | P95 TTFT: {queueAnalysis.p95TtftMs} ms (SLA{" "}
          &lt;= {queueAnalysis.ttftSlaMs} ms) | P95 TPOT: {queueAnalysis.p95TpotMs} ms (SLA &lt;={" "}
          {queueAnalysis.tpotSlaMs} ms)
        </div>

        <div className="dist-controls-grid">
          <div className="control-group">
            <div className="control-row">
              <label className="control-label" htmlFor="arrival-rps-slider">
                {t.queueArrivalLabel}
              </label>
              <span className="control-val">
                {queueParams.arrivalRps.toFixed(1)} req/s
              </span>
            </div>
            <input
              id="arrival-rps-slider"
              type="range"
              min={0.5}
              max={maxSliderRps}
              step={0.5}
              value={Math.min(maxSliderRps, queueParams.arrivalRps)}
              onChange={(e) => onChangeArrivalRps(Number(e.target.value))}
            />
            <div className="control-row">
              <span className="kpi-detail">
                {t.queueMaxSustainLabel}: {queueAnalysis.maxSustainableRps} req/s
              </span>
              <span className="kpi-detail">mu = {queueAnalysis.serviceRateMu} req/s</span>
            </div>
          </div>

          <div className="control-group">
            <span className="control-label">
              {t.queueTtftSlaLabel} / {t.queueTpotSlaLabel}
            </span>
            <div className="seg-group">
              {[250, 500, 1000, 2000].map((ms) => (
                <button
                  key={`ttft-${ms}`}
                  type="button"
                  className={`seg-btn ${queueParams.ttftSlaMs === ms ? "active" : ""}`}
                  onClick={() => onChangeTtftSla(ms)}
                >
                  {ms}ms
                </button>
              ))}
            </div>
            <div className="seg-group">
              {[20, 35, 50, 80].map((ms) => (
                <button
                  key={`tpot-${ms}`}
                  type="button"
                  className={`seg-btn ${queueParams.tpotSlaMs === ms ? "active-copper" : ""}`}
                  onClick={() => onChangeTpotSla(ms)}
                >
                  TPOT {ms}ms
                </button>
              ))}
            </div>
          </div>

          <div className="control-group">
            <div className="control-row">
              <label className="control-label" htmlFor="service-cv-slider">
                {t.queueCvLabel}
              </label>
              <span className="control-val">Cs = {queueParams.serviceCv.toFixed(2)}</span>
            </div>
            <input
              id="service-cv-slider"
              type="range"
              min={0.15}
              max={2.0}
              step={0.05}
              value={queueParams.serviceCv}
              onChange={(e) => onChangeServiceCv(Number(e.target.value))}
            />
            <span className="kpi-detail">
              P50 / P95 / P99 Wait: {queueAnalysis.p50QueueWaitMs} /{" "}
              {queueAnalysis.p95QueueWaitMs} / {queueAnalysis.p99QueueWaitMs} ms
            </span>
          </div>
        </div>

        {/* 4-Card Queue Telemetry Strip */}
        <div className="sub-kpi-grid">
          <div className="kpi-card cyan">
            <span className="kpi-label">{t.queueMuLabel}</span>
            <span className="kpi-value">{queueAnalysis.serviceRateMu} rps</span>
            <span className="kpi-detail">
              E[S] = {queueAnalysis.meanServiceTimeMs} ms | batch {queueAnalysis.effectiveBatchSize}
            </span>
          </div>

          <div
            className={`kpi-card ${queueAnalysis.rho >= 0.85 ? "crimson" : queueAnalysis.rho >= 0.7 ? "copper" : "emerald"}`}
          >
            <span className="kpi-label">{t.queueRhoLabel}</span>
            <span className="kpi-value">{(queueAnalysis.rho * 100).toFixed(1)}%</span>
            <span className="kpi-detail">
              {queueAnalysis.stable ? "M/G/1 STABLE (rho < 1)" : "SATURATED (rho >= 1)"}
            </span>
          </div>

          <div className={`kpi-card ${queueAnalysis.slaPass ? "emerald" : "crimson"}`}>
            <span className="kpi-label">{t.queueSlaAttainLabel}</span>
            <span className="kpi-value">{queueAnalysis.overallSlaAttainmentPct}%</span>
            <span className="kpi-detail">
              TTFT {queueAnalysis.ttftSlaAttainmentPct}% | TPOT {queueAnalysis.tpotSlaAttainmentPct}%
            </span>
          </div>

          <div className="kpi-card copper">
            <span className="kpi-label">P99 TTFT / TPOT</span>
            <span className="kpi-value">
              {queueAnalysis.saturated ? "SATURATED" : `${queueAnalysis.p99TtftMs} ms`}
            </span>
            <span className="kpi-detail">P99 TPOT: {queueAnalysis.p99TpotMs} ms</span>
          </div>
        </div>
      </div>

      {/* M/G/1 Hockey-Stick Latency Curve SVG */}
      <div className="panel">
        <div className="panel-header">
          <h2 className="panel-title">{t.queueHockeyTitle}</h2>
          <span className="pill accent-crimson">{t.queueHockeyBadge}</span>
        </div>

        <div className="svg-chart-box" style={{ height: 300 }}>
          <svg
            viewBox={`0 0 ${w} ${h}`}
            style={{ width: "100%", height: "100%", display: "block" }}
            role="img"
            aria-label="Continuous Batching M/G/1 Hockey-Stick Latency Curve"
          >
            <defs>
              <linearGradient id="hockeyArea" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#ff5500" stopOpacity="0.24" />
                <stop offset="100%" stopColor="#ff5500" stopOpacity="0.02" />
              </linearGradient>
            </defs>

            {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
              const val = yCeiling * frac;
              const y = yScale(val);
              return (
                <g key={`hy-${frac}`}>
                  <line
                    x1={padL}
                    y1={y}
                    x2={padL + plotW}
                    y2={y}
                    stroke="rgba(148,163,184,0.13)"
                    strokeDasharray="3 4"
                  />
                  <text
                    x={padL - 8}
                    y={y + 3}
                    fill="#64748b"
                    fontSize="9.5"
                    fontFamily="JetBrains Mono, monospace"
                    textAnchor="end"
                  >
                    {val >= 1000 ? `${(val / 1000).toFixed(1)}s` : `${val.toFixed(0)}ms`}
                  </text>
                </g>
              );
            })}

            {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
              const rps = maxX * frac;
              const x = xScale(rps);
              return (
                <g key={`hx-${frac}`}>
                  <line
                    x1={x}
                    y1={padT}
                    x2={x}
                    y2={padT + plotH}
                    stroke="rgba(148,163,184,0.12)"
                    strokeDasharray="3 4"
                  />
                  <text
                    x={x}
                    y={padT + plotH + 17}
                    fill="#64748b"
                    fontSize="9.5"
                    fontFamily="JetBrains Mono, monospace"
                    textAnchor="middle"
                  >
                    {rps.toFixed(1)}
                  </text>
                </g>
              );
            })}

            <line
              x1={padL}
              y1={padT}
              x2={padL}
              y2={padT + plotH}
              stroke="#475569"
              strokeWidth="1.2"
            />
            <line
              x1={padL}
              y1={padT + plotH}
              x2={padL + plotW}
              y2={padT + plotH}
              stroke="#475569"
              strokeWidth="1.2"
            />

            {/* TTFT SLA horizontal line */}
            <line
              x1={padL}
              y1={slaY}
              x2={padL + plotW}
              y2={slaY}
              stroke="#f59e0b"
              strokeWidth="1.6"
              strokeDasharray="6 4"
            />
            <text
              x={padL + 8}
              y={Math.max(padT + 12, slaY - 6)}
              fill="#fbbf24"
              fontSize="10"
              fontFamily="JetBrains Mono, monospace"
              fontWeight="700"
            >
              TTFT SLA &lt;= {queueParams.ttftSlaMs} ms
            </text>

            {/* Saturation cliff asymptote at mu */}
            {queueAnalysis.serviceRateMu > 0 && (
              <>
                <line
                  x1={muX}
                  y1={padT}
                  x2={muX}
                  y2={padT + plotH}
                  stroke="#f43f5e"
                  strokeWidth="1.8"
                  strokeDasharray="5 4"
                />
                <text
                  x={muX > padL + plotW - 95 ? muX - 6 : muX + 6}
                  y={padT + 14}
                  fill="#fb7185"
                  fontSize="10"
                  fontFamily="JetBrains Mono, monospace"
                  fontWeight="700"
                  textAnchor={muX > padL + plotW - 95 ? "end" : "start"}
                >
                  CLIFF mu={queueAnalysis.serviceRateMu}
                </text>
              </>
            )}

            {/* Shaded area under P99 curve */}
            {curve.length > 1 && (
              <polygon
                points={`${xScale(curve[0].arrivalRps).toFixed(1)},${padT + plotH} ${p99Points} ${xScale(curve[curve.length - 1].arrivalRps).toFixed(1)},${padT + plotH}`}
                fill="url(#hockeyArea)"
              />
            )}

            {/* Curves */}
            {curve.length > 1 && (
              <>
                <polyline points={p50Points} fill="none" stroke="#00d8ff" strokeWidth="1.8" />
                <polyline points={p95Points} fill="none" stroke="#10b981" strokeWidth="2.1" />
                <polyline points={p99Points} fill="none" stroke="#ff5500" strokeWidth="2.8" />
              </>
            )}

            {/* Live operating marker */}
            <circle
              cx={opX}
              cy={opY}
              r="10"
              fill={queueAnalysis.slaPass ? "rgba(16,185,129,0.25)" : "rgba(244,63,94,0.3)"}
            />
            <circle
              cx={opX}
              cy={opY}
              r="5"
              fill={queueAnalysis.slaPass ? "#10b981" : "#f43f5e"}
              stroke="#06070a"
              strokeWidth="1.5"
            />
            <text
              x={opNearRight ? opX - 10 : opX + 10}
              y={Math.max(padT + 26, Math.min(padT + plotH - 12, opY + 4))}
              fill={queueAnalysis.slaPass ? "#34d399" : "#fb7185"}
              fontSize="10.5"
              fontFamily="JetBrains Mono, monospace"
              fontWeight="700"
              textAnchor={opNearRight ? "end" : "start"}
            >
              {queueAnalysis.saturated
                ? `SATURATED (${queueParams.arrivalRps.toFixed(1)} rps)`
                : `NOW: P99 ${queueAnalysis.p99TtftMs}ms`}
            </text>

            {/* Axis Labels */}
            <text
              x={padL + plotW / 2}
              y={h - 8}
              fill="#94a3b8"
              fontSize="10"
              fontFamily="JetBrains Mono, monospace"
              textAnchor="middle"
            >
              {t.queueAxisRps}
            </text>
            <text
              x={16}
              y={padT + plotH / 2}
              fill="#94a3b8"
              fontSize="10"
              fontFamily="JetBrains Mono, monospace"
              textAnchor="middle"
              transform={`rotate(-90 16 ${padT + plotH / 2})`}
            >
              {t.queueAxisLatency}
            </text>
          </svg>
        </div>

        <div className="legend-row">
          <span className="legend-item">
            <span className="swatch" style={{ background: "#00d8ff" }} />
            {t.queueLegendP50}
          </span>
          <span className="legend-item">
            <span className="swatch" style={{ background: "#10b981" }} />
            {t.queueLegendP95}
          </span>
          <span className="legend-item">
            <span className="swatch" style={{ background: "#ff5500" }} />
            {t.queueLegendP99}
          </span>
          <span className="legend-item">
            <span className="swatch" style={{ background: "#f59e0b" }} />
            {t.queueLegendSla}
          </span>
          <span className="legend-item">
            <span className="swatch" style={{ background: "#f43f5e" }} />
            {t.queueLegendAsymptote}
          </span>
        </div>
      </div>

      {/* Blackwell NVFP4 4-Way Precision Matrix */}
      <div className="panel">
        <div className="panel-header">
          <h2 className="panel-title">{t.queueMatrixTitle}</h2>
          <span className="pill accent-cyan">{t.queueMatrixBadge}</span>
        </div>

        <div className="data-table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>{t.colPrecision}</th>
                <th>{t.colBytesParam}</th>
                <th>{t.colWeightsGb}</th>
                <th>{t.colEffTflops}</th>
                <th>{t.colMuRps}</th>
                <th>{t.colRho}</th>
                <th>{t.colP99Ttft}</th>
                <th>{t.colSlaState}</th>
                <th>{t.colCost1m}</th>
                <th>{t.colAction}</th>
              </tr>
            </thead>
            <tbody>
              {queueAnalysis.precisionMatrix.map((row) => {
                const isSelected = row.weightPrecision === rooflineParams.weightPrecision;
                const barWidthPct = Math.round((row.serviceRateMu / maxMatrixMu) * 100);
                return (
                  <tr
                    key={row.weightPrecision}
                    className={isSelected ? "selected-row" : row.oom ? "oom-row" : ""}
                  >
                    <td>
                      <strong>{row.weightPrecision}</strong>
                      {row.nvfp4Native && (
                        <span
                          className="pill accent-copper"
                          style={{ marginLeft: 6, padding: "1px 6px", fontSize: 9 }}
                        >
                          2X B200
                        </span>
                      )}
                    </td>
                    <td>{row.bytesPerParam.toFixed(2)} B</td>
                    <td>{row.weightsGb} GB</td>
                    <td>{row.effTflops.toLocaleString()}</td>
                    <td>
                      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                        <span>{row.serviceRateMu}</span>
                        <span className="micro-bar-track">
                          <span
                            className="micro-bar-fill"
                            style={{ width: `${barWidthPct}%` }}
                          />
                        </span>
                      </div>
                    </td>
                    <td>{row.oom ? "OOM" : `${(row.rho * 100).toFixed(0)}%`}</td>
                    <td>{row.oom || row.rho >= 0.995 ? "SATURATED" : `${row.p99TtftMs} ms`}</td>
                    <td style={{ color: row.slaPass ? "#34d399" : "#fb7185", fontWeight: 700 }}>
                      {row.oom ? "OOM" : row.slaPass ? "PASS" : "BREACH"}
                    </td>
                    <td>${row.costPer1mTokensUsd.toFixed(4)}</td>
                    <td>
                      <button
                        type="button"
                        className={`seg-btn ${isSelected ? "active-copper" : ""}`}
                        style={{ padding: "4px 8px" }}
                        onClick={() => onSelectPrecision(row.weightPrecision)}
                      >
                        {isSelected ? t.btnActivePrec : t.btnApplyPrec}
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
};

export default QueueSlaNvfp4Tab;
