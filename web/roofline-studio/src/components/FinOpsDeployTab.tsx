import React, { useMemo, useState } from "react";
import {
  compareFleetAcrossGpus,
  MODEL_CATALOG,
  type RooflineAnalysis,
  type RooflineParams,
} from "../engines/rooflineEngine";
import type { StudioTranslations } from "../i18n/translations";

interface FinOpsDeployTabProps {
  params: RooflineParams;
  analysis: RooflineAnalysis;
  t: StudioTranslations;
}

export const FinOpsDeployTab: React.FC<FinOpsDeployTabProps> = ({ params, analysis, t }) => {
  const [copiedTarget, setCopiedTarget] = useState<"vllm" | "k8s" | null>(null);
  const fleetRows = useMemo(() => compareFleetAcrossGpus(params), [params]);

  const copyText = async (text: string, target: "vllm" | "k8s") => {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      // Clipboard API may be restricted in headless contexts
    }
    setCopiedTarget(target);
    window.setTimeout(() => setCopiedTarget(null), 1800);
  };

  return (
    <>
      <div className="panel">
        <div className="panel-header">
          <h2 className="panel-title">
            {t.finopsFleetTitle} ({MODEL_CATALOG[params.modelId].name})
          </h2>
          <span className="pill accent-cyan">{t.finopsAutoTpBadge}</span>
        </div>
        <div className="data-table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>{t.colGpuSku}</th>
                <th>{t.colTp}</th>
                <th>{t.colHbmUsed}</th>
                <th>TTFT</th>
                <th>TPOT</th>
                <th>{t.colThroughput}</th>
                <th>{t.colHourly}</th>
                <th>{t.colCost1m}</th>
                <th>{t.colFit}</th>
              </tr>
            </thead>
            <tbody>
              {fleetRows.map((row) => (
                <tr
                  key={row.gpuId}
                  className={
                    row.gpuId === params.gpuId
                      ? "selected-row"
                      : row.analysis.oom
                        ? "oom-row"
                        : ""
                  }
                >
                  <td>{row.gpuName}</td>
                  <td>{row.recommendedTp}x</td>
                  <td>{row.analysis.vramUtilizationPct}%</td>
                  <td>{row.analysis.ttftMs} ms</td>
                  <td>{row.analysis.tpotMs} ms</td>
                  <td>{row.analysis.throughputTokS.toLocaleString()} tok/s</td>
                  <td>${row.analysis.clusterHourlyUsd.toFixed(2)}</td>
                  <td>${row.analysis.costPer1mTokensUsd.toFixed(4)}</td>
                  <td>{row.analysis.oom ? "OOM" : "FIT"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="two-col-equal">
        <div className="panel">
          <div className="panel-header">
            <h2 className="panel-title">{t.vllmLaunchTitle}</h2>
            <button
              type="button"
              className="action-btn"
              onClick={() => copyText(analysis.vllmCommand, "vllm")}
            >
              {copiedTarget === "vllm" ? t.copiedCli : t.copyVllmCli}
            </button>
          </div>
          <pre className="code-block">{analysis.vllmCommand}</pre>
        </div>

        <div className="panel">
          <div className="panel-header">
            <h2 className="panel-title">{t.k8sManifestTitle}</h2>
            <button
              type="button"
              className="action-btn secondary"
              onClick={() => copyText(analysis.k8sYaml, "k8s")}
            >
              {copiedTarget === "k8s" ? t.copiedYaml : t.copyK8sYaml}
            </button>
          </div>
          <pre className="code-block">{analysis.k8sYaml}</pre>
        </div>
      </div>
    </>
  );
};

export default FinOpsDeployTab;
