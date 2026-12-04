import React from "react";
import type { RooflineAnalysis } from "../engines/rooflineEngine";

interface RooflineChartCanvasProps {
  analysis: RooflineAnalysis;
}

export const RooflineChartCanvas: React.FC<RooflineChartCanvasProps> = ({ analysis }) => {
  const width = 620;
  const height = 360;
  const padL = 66;
  const padR = 26;
  const padT = 30;
  const padB = 50;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const minOi = 0.5;
  const maxOi = 4096;
  const minTf = 1;
  const maxTf = Math.max(4096, Math.pow(2, Math.ceil(Math.log2(analysis.effTflops * 1.8))));

  const xScale = (oi: number) => {
    const clamped = Math.max(minOi, Math.min(maxOi, oi));
    const ratio = (Math.log10(clamped) - Math.log10(minOi)) / (Math.log10(maxOi) - Math.log10(minOi));
    return padL + ratio * plotW;
  };

  const yScale = (tf: number) => {
    const clamped = Math.max(minTf, Math.min(maxTf, tf));
    const ratio = (Math.log10(clamped) - Math.log10(minTf)) / (Math.log10(maxTf) - Math.log10(minTf));
    return padT + plotH - ratio * plotH;
  };

  // Roofline polyline across log-spaced operational intensities
  const roofPoints: string[] = [];
  const samples = 48;
  for (let i = 0; i <= samples; i++) {
    const logOi =
      Math.log10(minOi) + (i / samples) * (Math.log10(maxOi) - Math.log10(minOi));
    const oi = 10 ** logOi;
    const achieved = Math.min(analysis.effTflops, oi * analysis.effBwTbS);
    roofPoints.push(`${xScale(oi).toFixed(1)},${yScale(achieved).toFixed(1)}`);
  }

  const ridgeX = xScale(analysis.ridgePointFlopsPerByte);
  const ceilingY = yScale(analysis.effTflops);
  const prefillX = xScale(analysis.prefillOi);
  const prefillY = yScale(analysis.prefillAchievedTflops);
  const decodeX = xScale(analysis.decodeOi);
  const decodeY = yScale(analysis.decodeAchievedTflops);

  const oiTicks = [1, 10, 100, 1000];
  const tfTicks = [10, 100, 1000, 4000].filter((v) => v <= maxTf);

  const formatOi = (v: number) => (v >= 1000 ? `${(v / 1000).toFixed(1)}k` : `${v}`);
  const ridgeNearRight = ridgeX > padL + plotW - 140;
  const prefillNearRight = prefillX > padL + plotW - 140;
  const decodeNearRight = decodeX > padL + plotW - 140;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      <div className="canvas-frame" style={{ display: "flex", alignItems: "center", justifyContent: "center" }}>
        <svg
          viewBox={`0 0 ${width} ${height}`}
          style={{ width: "100%", height: "100%", display: "block" }}
          role="img"
          aria-label="Log-Log GPU Roofline Chart"
        >
          <defs>
            <linearGradient id="roofFill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#ff5500" stopOpacity="0.22" />
              <stop offset="100%" stopColor="#ff5500" stopOpacity="0.01" />
            </linearGradient>
          </defs>

          {/* Background grid */}
          {oiTicks.map((tick) => {
            const x = xScale(tick);
            return (
              <g key={`oi-${tick}`}>
                <line
                  x1={x}
                  y1={padT}
                  x2={x}
                  y2={padT + plotH}
                  stroke="rgba(148,163,184,0.14)"
                  strokeDasharray="3 4"
                />
                <text
                  x={x}
                  y={padT + plotH + 18}
                  fill="#64748b"
                  fontSize="10"
                  fontFamily="JetBrains Mono, monospace"
                  textAnchor="middle"
                >
                  {tick}
                </text>
              </g>
            );
          })}

          {tfTicks.map((tick) => {
            const y = yScale(tick);
            return (
              <g key={`tf-${tick}`}>
                <line
                  x1={padL}
                  y1={y}
                  x2={padL + plotW}
                  y2={y}
                  stroke="rgba(148,163,184,0.14)"
                  strokeDasharray="3 4"
                />
                <text
                  x={padL - 8}
                  y={y + 3}
                  fill="#64748b"
                  fontSize="10"
                  fontFamily="JetBrains Mono, monospace"
                  textAnchor="end"
                >
                  {tick >= 1000 ? `${(tick / 1000).toFixed(0)}k` : tick}
                </text>
              </g>
            );
          })}

          {/* Axes */}
          <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} stroke="#475569" strokeWidth="1.2" />
          <line
            x1={padL}
            y1={padT + plotH}
            x2={padL + plotW}
            y2={padT + plotH}
            stroke="#475569"
            strokeWidth="1.2"
          />

          {/* Shaded feasible region under roofline */}
          <polygon
            points={`${padL},${padT + plotH} ${roofPoints.join(" ")} ${padL + plotW},${padT + plotH}`}
            fill="url(#roofFill)"
          />

          {/* Roofline curve */}
          <polyline
            points={roofPoints.join(" ")}
            fill="none"
            stroke="#ff5500"
            strokeWidth="2.6"
          />

          {/* Ridge point vertical drop line */}
          <line
            x1={ridgeX}
            y1={ceilingY}
            x2={ridgeX}
            y2={padT + plotH}
            stroke="#f59e0b"
            strokeWidth="1.2"
            strokeDasharray="4 4"
          />
          <circle cx={ridgeX} cy={ceilingY} r="4.5" fill="#f59e0b" />
          <text
            x={ridgeNearRight ? ridgeX - 8 : ridgeX + 8}
            y={Math.max(padT + 14, ceilingY - 10)}
            fill="#fbbf24"
            fontSize="10"
            fontFamily="JetBrains Mono, monospace"
            fontWeight="700"
            textAnchor={ridgeNearRight ? "end" : "start"}
          >
            RIDGE {formatOi(analysis.ridgePointFlopsPerByte)} F/B
          </text>

          {/* Decode operating point (Memory-BW bound typically) */}
          <circle cx={decodeX} cy={decodeY} r="10" fill="rgba(0, 216, 255, 0.22)" />
          <circle cx={decodeX} cy={decodeY} r="5" fill="#00d8ff" stroke="#06070a" strokeWidth="1.5" />
          <text
            x={decodeNearRight ? decodeX - 10 : decodeX + 10}
            y={Math.min(padT + plotH - 12, decodeY + 4)}
            fill="#00d8ff"
            fontSize="10.5"
            fontFamily="JetBrains Mono, monospace"
            fontWeight="700"
            textAnchor={decodeNearRight ? "end" : "start"}
          >
            DECODE ({formatOi(analysis.decodeOi)} F/B)
          </text>

          {/* Prefill operating point (Compute bound typically) */}
          <circle cx={prefillX} cy={prefillY} r="10" fill="rgba(16, 185, 129, 0.24)" />
          <circle cx={prefillX} cy={prefillY} r="5" fill="#10b981" stroke="#06070a" strokeWidth="1.5" />
          <text
            x={prefillNearRight ? prefillX - 10 : prefillX + 10}
            y={Math.min(padT + plotH - 22, prefillY + 20)}
            fill="#34d399"
            fontSize="10.5"
            fontFamily="JetBrains Mono, monospace"
            fontWeight="700"
            textAnchor={prefillNearRight ? "end" : "start"}
          >
            PREFILL ({formatOi(analysis.prefillOi)} F/B)
          </text>

          {/* Axis labels */}
          <text
            x={padL + plotW / 2}
            y={height - 10}
            fill="#94a3b8"
            fontSize="10.5"
            fontFamily="JetBrains Mono, monospace"
            textAnchor="middle"
          >
            OPERATIONAL INTENSITY (FLOPs / HBM BYTE) — LOG SCALE
          </text>
          <text
            x={18}
            y={padT + plotH / 2}
            fill="#94a3b8"
            fontSize="10.5"
            fontFamily="JetBrains Mono, monospace"
            textAnchor="middle"
            transform={`rotate(-90 18 ${padT + plotH / 2})`}
          >
            ACHIEVED TFLOPS (LOG)
          </text>
        </svg>
      </div>

      <div className="legend-row">
        <span className="legend-item">
          <span className="swatch" style={{ background: "#ff5500" }} />
          Effective Ceiling: {analysis.effTflops} TFLOPS / {analysis.effBwTbS} TB/s HBM
        </span>
        <span className="legend-item">
          <span className="swatch" style={{ background: "#10b981" }} />
          Prefill: {analysis.prefillRegime.replace(/_/g, " ")}
        </span>
        <span className="legend-item">
          <span className="swatch" style={{ background: "#00d8ff" }} />
          Decode: {analysis.decodeRegime.replace(/_/g, " ")}
        </span>
      </div>
    </div>
  );
};
