import React, { useMemo, useState } from "react";
import { HbmBlockMatrix3D } from "./components/HbmBlockMatrix3D";
import { RooflineChartCanvas } from "./components/RooflineChartCanvas";
import {
  allocatePagedBlocks,
  compareFleetAcrossGpus,
  computeRooflineAnalysis,
  GPU_CATALOG,
  MODEL_CATALOG,
  WORKLOAD_PRESETS,
  type GpuId,
  type KvPrecision,
  type ModelId,
  type RooflineParams,
  type WeightPrecision,
} from "./engines/rooflineEngine";

type StudioTab = "roofline" | "speculative" | "finops";

export function App() {
  const [params, setParams] = useState<RooflineParams>(WORKLOAD_PRESETS[0].params);
  const [activeTab, setActiveTab] = useState<StudioTab>("roofline");
  const [copiedTarget, setCopiedTarget] = useState<"vllm" | "k8s" | null>(null);

  const analysis = useMemo(() => computeRooflineAnalysis(params), [params]);

  const blockAllocation = useMemo(() => {
    const seqsForMatrix = Math.max(4, Math.min(36, Math.round(params.batchSize / 2)));
    const effectiveTokens = Math.min(192, Math.max(48, Math.round((params.promptTokens + params.outputTokens) / 32)));
    const sharedBlocks = params.pagedAttention ? Math.max(2, Math.round(params.prefixCacheRatio * 14)) : 0;
    return allocatePagedBlocks(128, seqsForMatrix, effectiveTokens, params.pagedAttention, sharedBlocks);
  }, [params]);

  const fleetRows = useMemo(() => compareFleetAcrossGpus(params), [params]);

  // Sensitivity curve for Speculative Decoding (K = 0..8)
  const specSweep = useMemo(() => {
    return [0, 1, 2, 3, 4, 5, 6, 8].map((k) => {
      const res = computeRooflineAnalysis({ ...params, speculativeK: k });
      return {
        k,
        speedup: res.speculativeSpeedup,
        expectedTokens: res.expectedTokensPerStep,
        tpotMs: res.tpotMs,
        throughputTokS: res.throughputTokS,
        costPer1m: res.costPer1mTokensUsd,
      };
    });
  }, [params]);

  // KV precision comparison (FP16 vs FP8_E4M3)
  const kvCompare = useMemo(() => {
    const fp16 = computeRooflineAnalysis({ ...params, kvPrecision: "FP16" });
    const fp8 = computeRooflineAnalysis({ ...params, kvPrecision: "FP8_E4M3" });
    const naive = computeRooflineAnalysis({ ...params, pagedAttention: false });
    const paged = computeRooflineAnalysis({ ...params, pagedAttention: true });
    return { fp16, fp8, naive, paged };
  }, [params]);

  const copyText = async (text: string, target: "vllm" | "k8s") => {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      // Clipboard API may be blocked in non-secure/headless contexts
    }
    setCopiedTarget(target);
    window.setTimeout(() => setCopiedTarget(null), 1800);
  };

  const weightsPct = Math.min(100, (analysis.weightsGb / analysis.totalVramGb) * 100);
  const kvPct = Math.min(100 - weightsPct, (analysis.kvPoolGb / analysis.totalVramGb) * 100);

  return (
    <div className="studio-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand-lockup">
            <div className="brand-die">TR</div>
            <div>
              <h1 className="brand-title">Tensor Roofline Studio</h1>
              <div className="brand-sub">
                GPU Inference Physics // PagedAttention 3D // vLLM &amp; Speculative FinOps
              </div>
            </div>
          </div>

          <div className="top-badges">
            <span className="pill accent-copper">FASTAPI + THREE.JS TWIN</span>
            <span className={`pill ${analysis.oom ? "accent-crimson" : "accent-emerald"}`}>
              {analysis.oom ? "STATUS: HBM OOM" : "STATUS: CLUSTER FIT"}
            </span>
            <a
              className="pill"
              href="https://github.com/tvt987/tensor-roofline-studio"
              target="_blank"
              rel="noreferrer"
            >
              GITHUB REPO
            </a>
            <a
              className="pill accent-cyan"
              href="https://tvt987.github.io/"
              target="_blank"
              rel="noreferrer"
            >
              PORTFOLIO HUB
            </a>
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
              onClick={() => setParams(preset.params)}
              title={preset.summary}
            >
              {preset.label}
            </button>
          ))}
        </section>

        {/* Live Telemetry KPI Ribbon */}
        <section className="kpi-ribbon" aria-label="Cluster Physics Metrics">
          <div className={`kpi-card ${analysis.oom ? "crimson" : "copper"}`}>
            <span className="kpi-label">HBM Utilization</span>
            <span className="kpi-value">{analysis.vramUtilizationPct}%</span>
            <span className="kpi-detail">
              {(analysis.weightsGb + analysis.kvPoolGb).toFixed(1)} / {analysis.totalVramGb} GB
            </span>
          </div>

          <div className="kpi-card cyan">
            <span className="kpi-label">Throughput</span>
            <span className="kpi-value">{analysis.throughputTokS.toLocaleString()}</span>
            <span className="kpi-detail">tok/s @ batch {params.batchSize}</span>
          </div>

          <div className="kpi-card emerald">
            <span className="kpi-label">TTFT / TPOT</span>
            <span className="kpi-value">{analysis.tpotMs} ms</span>
            <span className="kpi-detail">TTFT {analysis.ttftMs} ms</span>
          </div>

          <div className="kpi-card">
            <span className="kpi-label">Ridge Point</span>
            <span className="kpi-value">{analysis.ridgePointFlopsPerByte}</span>
            <span className="kpi-detail">FLOPs / HBM Byte</span>
          </div>

          <div className="kpi-card cyan">
            <span className="kpi-label">Speculative Gain</span>
            <span className="kpi-value">{analysis.speculativeSpeedup}x</span>
            <span className="kpi-detail">E[tok] = {analysis.expectedTokensPerStep} / step</span>
          </div>

          <div className="kpi-card copper">
            <span className="kpi-label">FinOps Unit Cost</span>
            <span className="kpi-value">${analysis.costPer1mTokensUsd.toFixed(3)}</span>
            <span className="kpi-detail">per 1M tok (${analysis.clusterHourlyUsd}/hr)</span>
          </div>
        </section>

        {/* Primary View Tabs */}
        <nav className="tab-bar" aria-label="Studio Views">
          <button
            type="button"
            className={`tab-btn ${activeTab === "roofline" ? "active" : ""}`}
            onClick={() => setActiveTab("roofline")}
          >
            01 // 3D HBM PAGEDATTENTION &amp; ROOFLINE
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === "speculative" ? "active" : ""}`}
            onClick={() => setActiveTab("speculative")}
          >
            02 // SPECULATIVE DECODING &amp; KV QUANTIZATION LAB
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === "finops" ? "active" : ""}`}
            onClick={() => setActiveTab("finops")}
          >
            03 // CLUSTER FINOPS &amp; VLLM DEPLOY YAML
          </button>
        </nav>

        <section className="workspace-grid">
          {/* Left Silicon Parameter Controls */}
          <aside className="panel" aria-label="Hardware and Workload Controls">
            <div className="panel-header">
              <h2 className="panel-title">Silicon &amp; Model Topology</h2>
              <span className="pill">{GPU_CATALOG[params.gpuId].arch}</span>
            </div>

            <div className="control-group">
              <label className="control-label" htmlFor="gpu-select">
                Accelerator SKU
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
                Foundation Model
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
                <span className="control-label">Tensor Parallel (TP)</span>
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
              <span className="control-label">Weight Precision</span>
              <div className="seg-group">
                {(["FP16", "FP8", "INT4_AWQ"] as WeightPrecision[]).map((prec) => (
                  <button
                    key={prec}
                    type="button"
                    className={`seg-btn ${params.weightPrecision === prec ? "active-copper" : ""}`}
                    onClick={() => setParams((p) => ({ ...p, weightPrecision: prec }))}
                  >
                    {prec}
                  </button>
                ))}
              </div>
            </div>

            <div className="control-group">
              <span className="control-label">KV-Cache Allocator &amp; Dtype</span>
              <div className="seg-group">
                <button
                  type="button"
                  className={`seg-btn ${params.pagedAttention ? "active" : ""}`}
                  onClick={() => setParams((p) => ({ ...p, pagedAttention: true }))}
                >
                  PAGEDATTENTION
                </button>
                <button
                  type="button"
                  className={`seg-btn ${!params.pagedAttention ? "active-crimson" : ""}`}
                  onClick={() => setParams((p) => ({ ...p, pagedAttention: false }))}
                >
                  CONTIGUOUS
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
                  Concurrent Batch Size
                </label>
                <span className="control-val">
                  {params.batchSize} seqs (max fit: {analysis.maxBatchFit})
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
                  Prompt Context Tokens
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
                  CoW Shared Prefix Cache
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
                  Speculative Draft Lookahead (K)
                </label>
                <span className="control-val">
                  K={params.speculativeK} (alpha={params.speculativeAlpha.toFixed(2)})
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
          <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            {activeTab === "roofline" && (
              <>
                <div className="visual-stack">
                  <div className="panel">
                    <div className="panel-header">
                      <h2 className="panel-title">3D HBM VRAM Block Matrix (128 Physical Pages)</h2>
                      <span className="pill">16 TOK / BLOCK</span>
                    </div>
                    <HbmBlockMatrix3D
                      allocation={blockAllocation}
                      pagedAttention={params.pagedAttention}
                      oom={analysis.oom}
                    />
                  </div>

                  <div className="panel">
                    <div className="panel-header">
                      <h2 className="panel-title">Log-Log GPU Roofline (Prefill vs Decode)</h2>
                      <span className="pill accent-copper">{analysis.gpuShort}</span>
                    </div>
                    <RooflineChartCanvas analysis={analysis} />
                  </div>
                </div>

                {/* HBM Budget Breakdown Panel */}
                <div className="panel">
                  <div className="panel-header">
                    <h2 className="panel-title">HBM Memory Partitioning &amp; Bottleneck Diagnosis</h2>
                    <span className={`pill ${analysis.oom ? "accent-crimson" : "accent-emerald"}`}>
                      KV FRAGMENTATION WASTE: {analysis.kvWastePct}%
                    </span>
                  </div>

                  <div className="vram-bar-track" aria-label="HBM VRAM Partition Bar">
                    <div
                      className="vram-seg-weights"
                      style={{ width: `${weightsPct}%` }}
                      title={`Model Weights: ${analysis.weightsGb} GB`}
                    />
                    <div
                      className="vram-seg-kv"
                      style={{ width: `${kvPct}%` }}
                      title={`KV Cache Pool: ${analysis.kvPoolGb} GB`}
                    />
                    {analysis.oom && (
                      <div className="vram-seg-overflow" style={{ flex: 1 }} title="OOM Spill" />
                    )}
                  </div>

                  <div className="legend-row">
                    <span className="legend-item">
                      <span className="swatch" style={{ background: "#ff5500" }} />
                      Weights + Activations: {analysis.weightsGb} GB ({weightsPct.toFixed(1)}%)
                    </span>
                    <span className="legend-item">
                      <span className="swatch" style={{ background: "#00d8ff" }} />
                      KV Cache Pool ({params.kvPrecision}): {analysis.kvPoolGb} GB
                    </span>
                    <span className="legend-item">
                      <span className="swatch" style={{ background: "#1e293b" }} />
                      Total HBM Capacity: {analysis.totalVramGb} GB (TP={analysis.tensorParallel})
                    </span>
                  </div>

                  <div className={`note-box ${analysis.oom ? "warn" : ""}`}>
                    {analysis.oom
                      ? `OOM ALERT: Requested weights (${analysis.weightsGb} GB) + KV pool (${analysis.kvPoolGb} GB) exceed 92% HBM safety envelope (${(analysis.totalVramGb * 0.92).toFixed(1)} GB). Increase TP, enable PagedAttention + FP8_E4M3 KV cache, or lower batch <= ${analysis.maxBatchFit}.`
                      : `BOTTLENECK DIAGNOSIS: Prefill sits at ${analysis.prefillOi} FLOPs/Byte (${analysis.prefillRegime.replace(/_/g, " ")}, TTFT ${analysis.ttftMs} ms). Decode sits at ${analysis.decodeOi} FLOPs/Byte (${analysis.decodeRegime.replace(/_/g, " ")}, TPOT ${analysis.tpotMs} ms after ${analysis.speculativeSpeedup}x speculative decoding). Max safe batch on current cluster: ${analysis.maxBatchFit} concurrent sequences.`}
                  </div>
                </div>
              </>
            )}

            {activeTab === "speculative" && (
              <>
                <div className="two-col-equal">
                  <div className="panel">
                    <div className="panel-header">
                      <h2 className="panel-title">KV-Cache Quantization Impact (FP16 vs FP8_E4M3)</h2>
                      <span className="pill accent-cyan">2.0X KV DENSITY</span>
                    </div>
                    <div className="data-table-wrap">
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>KV Dtype</th>
                            <th>KV Pool</th>
                            <th>Max Batch</th>
                            <th>Decode TPOT</th>
                            <th>$/1M Tok</th>
                          </tr>
                        </thead>
                        <tbody>
                          <tr className={params.kvPrecision === "FP16" ? "selected-row" : ""}>
                            <td>FP16 (2B)</td>
                            <td>{kvCompare.fp16.kvPoolGb} GB</td>
                            <td>{kvCompare.fp16.maxBatchFit}</td>
                            <td>{kvCompare.fp16.tpotMs} ms</td>
                            <td>${kvCompare.fp16.costPer1mTokensUsd.toFixed(4)}</td>
                          </tr>
                          <tr className={params.kvPrecision === "FP8_E4M3" ? "selected-row" : ""}>
                            <td>FP8_E4M3 (1B)</td>
                            <td>{kvCompare.fp8.kvPoolGb} GB</td>
                            <td>{kvCompare.fp8.maxBatchFit}</td>
                            <td>{kvCompare.fp8.tpotMs} ms</td>
                            <td>${kvCompare.fp8.costPer1mTokensUsd.toFixed(4)}</td>
                          </tr>
                        </tbody>
                      </table>
                    </div>
                  </div>

                  <div className="panel">
                    <div className="panel-header">
                      <h2 className="panel-title">Allocator Impact (PagedAttention vs Contiguous)</h2>
                      <span className="pill accent-emerald">-58.4% WASTE</span>
                    </div>
                    <div className="data-table-wrap">
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>Allocator</th>
                            <th>Waste %</th>
                            <th>KV Needed</th>
                            <th>Max Batch</th>
                            <th>Status</th>
                          </tr>
                        </thead>
                        <tbody>
                          <tr className={params.pagedAttention ? "selected-row" : ""}>
                            <td>PagedAttention + CoW</td>
                            <td>{kvCompare.paged.kvWastePct}%</td>
                            <td>{kvCompare.paged.kvPoolGb} GB</td>
                            <td>{kvCompare.paged.maxBatchFit}</td>
                            <td>{kvCompare.paged.oom ? "OOM" : "FIT"}</td>
                          </tr>
                          <tr className={!params.pagedAttention ? "selected-row" : ""}>
                            <td>Contiguous Static</td>
                            <td>{kvCompare.naive.kvWastePct}%</td>
                            <td>{kvCompare.naive.kvPoolGb} GB</td>
                            <td>{kvCompare.naive.maxBatchFit}</td>
                            <td>{kvCompare.naive.oom ? "OOM" : "FIT"}</td>
                          </tr>
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>

                <div className="panel">
                  <div className="panel-header">
                    <h2 className="panel-title">
                      Speculative Decoding Sweep (alpha = {params.speculativeAlpha.toFixed(2)})
                    </h2>
                    <span className="pill accent-copper">E[accepted] = (1 - a^(K+1)) / (1 - a)</span>
                  </div>
                  <div className="data-table-wrap">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Draft Tokens (K)</th>
                          <th>Expected Accepted / Step</th>
                          <th>Net Speedup</th>
                          <th>Effective TPOT</th>
                          <th>Cluster Throughput</th>
                          <th>Cost / 1M Tokens</th>
                        </tr>
                      </thead>
                      <tbody>
                        {specSweep.map((row) => (
                          <tr
                            key={row.k}
                            className={row.k === params.speculativeK ? "selected-row" : ""}
                          >
                            <td>K = {row.k}</td>
                            <td>{row.expectedTokens.toFixed(2)} tok</td>
                            <td>{row.speedup.toFixed(2)}x</td>
                            <td>{row.tpotMs.toFixed(2)} ms</td>
                            <td>{row.throughputTokS.toLocaleString()} tok/s</td>
                            <td>${row.costPer1m.toFixed(4)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </>
            )}

            {activeTab === "finops" && (
              <>
                <div className="panel">
                  <div className="panel-header">
                    <h2 className="panel-title">
                      Multi-GPU Fleet FinOps Benchmark ({MODEL_CATALOG[params.modelId].name})
                    </h2>
                    <span className="pill accent-cyan">AUTO-SIZED MIN-OOM TP</span>
                  </div>
                  <div className="data-table-wrap">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>GPU SKU</th>
                          <th>TP</th>
                          <th>HBM Used</th>
                          <th>TTFT</th>
                          <th>TPOT</th>
                          <th>Throughput</th>
                          <th>$/hr</th>
                          <th>$/1M Tok</th>
                          <th>Fit</th>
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
                      <h2 className="panel-title">Production vLLM Launch Command</h2>
                      <button
                        type="button"
                        className="action-btn"
                        onClick={() => copyText(analysis.vllmCommand, "vllm")}
                      >
                        {copiedTarget === "vllm" ? "COPIED CLI" : "COPY VLLM CLI"}
                      </button>
                    </div>
                    <pre className="code-block">{analysis.vllmCommand}</pre>
                  </div>

                  <div className="panel">
                    <div className="panel-header">
                      <h2 className="panel-title">Kubernetes GPU Deployment Manifest</h2>
                      <button
                        type="button"
                        className="action-btn secondary"
                        onClick={() => copyText(analysis.k8sYaml, "k8s")}
                      >
                        {copiedTarget === "k8s" ? "COPIED YAML" : "COPY K8S YAML"}
                      </button>
                    </div>
                    <pre className="code-block">{analysis.k8sYaml}</pre>
                  </div>
                </div>
              </>
            )}
          </div>
        </section>
      </main>

      <footer className="footer-strip">
        <span>
          TENSOR ROOFLINE STUDIO // DETERMINISTIC LLM SERVING PHYSICS ENGINE BY TRUONG VAN TINH
        </span>
        <span>
          BACKEND: PYTHON 3.12 FASTAPI + PYTEST // FRONTEND: REACT 18 + THREE.JS + VITEST //{" "}
          <a href="https://github.com/tvt987/tensor-roofline-studio" target="_blank" rel="noreferrer">
            SOURCE &amp; ADR-001
          </a>
        </span>
      </footer>
    </div>
  );
}

export default App;
