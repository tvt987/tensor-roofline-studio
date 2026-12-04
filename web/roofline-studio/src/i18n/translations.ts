export type Locale = "en" | "vi";

export interface StudioTranslations {
  brandSub: string;
  badgeTwin: string;
  statusOom: string;
  statusFit: string;
  githubRepo: string;
  portfolioHub: string;
  kpiHbmUtil: string;
  kpiThroughput: string;
  kpiTokPerSecBatch: string;
  kpiTtftTpot: string;
  kpiRidgePoint: string;
  kpiFlopsPerByte: string;
  kpiSpecGain: string;
  kpiPerStep: string;
  kpiFinopsCost: string;
  kpiPer1mTok: string;
  tab01: string;
  tab02: string;
  tab03: string;
  tab04: string;
  tab05: string;
  ctrlTopologyTitle: string;
  ctrlGpuSku: string;
  ctrlModel: string;
  ctrlTp: string;
  ctrlWeightPrec: string;
  ctrlNvfp4Badge: string;
  ctrlKvAllocDtype: string;
  ctrlPagedBtn: string;
  ctrlContigBtn: string;
  ctrlBatchSize: string;
  ctrlMaxFit: string;
  ctrlPromptContext: string;
  ctrlCowPrefix: string;
  ctrlSpecDraft: string;
  panel3dHbmTitle: string;
  panel3dHbmBadge: string;
  panelRooflineTitle: string;
  panelMemoryTitle: string;
  panelKvWasteBadge: string;
  legendWeights: string;
  legendKvPool: string;
  legendTotalHbm: string;
  legendSharedCow: string;
  legendActiveKv: string;
  legendWastedFrag: string;
  legendFreePages: string;
  legendCeiling: string;
  legendPrefill: string;
  legendDecode: string;
  canvasPagedTag: string;
  canvasContigTag: string;
  canvasOomTag: string;
  canvasCamIso: string;
  canvasCamTop: string;
  canvasCamEdge: string;
  canvasSeqsPlaced: string;
  canvasUtilization: string;
  canvasFragWaste: string;
  axisOperationalIntensity: string;
  axisAchievedTflops: string;
  oomAlertPrefix: string;
  oomAlertSuffix: string;
  diagPrefix: string;
  diagDecodePrefix: string;
  diagMaxSafeBatch: string;
  specKvQuantTitle: string;
  specKvDensityBadge: string;
  specAllocTitle: string;
  specWasteCutBadge: string;
  specSweepTitle: string;
  colKvDtype: string;
  colKvPool: string;
  colMaxBatch: string;
  colDecodeTpot: string;
  colCost1m: string;
  colAllocator: string;
  colWastePct: string;
  colKvNeeded: string;
  colStatus: string;
  colDraftK: string;
  colExpectedAcc: string;
  colNetSpeedup: string;
  colEffTpot: string;
  colClusterTokS: string;
  finopsFleetTitle: string;
  finopsAutoTpBadge: string;
  colGpuSku: string;
  colTp: string;
  colHbmUsed: string;
  colThroughput: string;
  colHourly: string;
  colFit: string;
  vllmLaunchTitle: string;
  copyVllmCli: string;
  copiedCli: string;
  k8sManifestTitle: string;
  copyK8sYaml: string;
  copiedYaml: string;
  distTitle: string;
  distSubBadge: string;
  distTotalGpus: string;
  distSplitLabel: string;
  distApplyOptimal: string;
  distInterconnectLabel: string;
  distP99CutLabel: string;
  distSameBudgetNote: string;
  distKvTransferLabel: string;
  distNv5Speedup: string;
  distGoodputLabel: string;
  distBottleneckLabel: string;
  distKvChartTitle: string;
  distKvChartBadge: string;
  distInterfChartTitle: string;
  distInterfChartBadge: string;
  distLegendRdma: string;
  distLegendSerial: string;
  distLegendWire: string;
  distLegendPipelined: string;
  distLegendColocP99: string;
  distLegendDisaggP99: string;
  distLegendOptimal: string;
  distCompareTitle: string;
  distMetricCol: string;
  distColocatedCol: string;
  distDisaggCol: string;
  distDeltaCol: string;
  distRowGpuBudget: string;
  distRowTtft: string;
  distRowP50Tpot: string;
  distRowP99Tpot: string;
  distRowGoodput: string;
  distRowKvOverhead: string;
  queueTitle: string;
  queueSubBadge: string;
  queueArrivalLabel: string;
  queueTtftSlaLabel: string;
  queueTpotSlaLabel: string;
  queueCvLabel: string;
  queueExportJson: string;
  queueExportedJson: string;
  queueCopyJson: string;
  queueCopiedJson: string;
  queueMuLabel: string;
  queueMaxSustainLabel: string;
  queueRhoLabel: string;
  queueSlaAttainLabel: string;
  queueHockeyTitle: string;
  queueHockeyBadge: string;
  queueAxisRps: string;
  queueAxisLatency: string;
  queueLegendP50: string;
  queueLegendP95: string;
  queueLegendP99: string;
  queueLegendSla: string;
  queueLegendAsymptote: string;
  queueMatrixTitle: string;
  queueMatrixBadge: string;
  colPrecision: string;
  colBytesParam: string;
  colWeightsGb: string;
  colEffTflops: string;
  colMuRps: string;
  colRho: string;
  colP99Ttft: string;
  colSlaState: string;
  colAction: string;
  btnApplyPrec: string;
  btnActivePrec: string;
  alarmHealthy: string;
  alarmElevated: string;
  alarmNearSat: string;
  alarmSlaBreach: string;
  alarmSaturation: string;
  alarmOom: string;
  skeletonLoading: string;
  footerLeft: string;
  footerRightPrefix: string;
  footerSourceLink: string;
  shortcutTitle: string;
  shortcutTabs: string;
  shortcutPlayPause: string;
  shortcutResetCam: string;
  shortcutLang: string;
  shortcutLegend: string;
  shortcutClose: string;
}

export const TRANSLATIONS: Record<Locale, StudioTranslations> = {
  en: {
    brandSub: "GPU Inference Physics // PagedAttention 3D // DistServe & NVFP4 SLA",
    badgeTwin: "V3.0 FASTAPI + THREE.JS TWIN",
    statusOom: "STATUS: HBM OOM",
    statusFit: "STATUS: CLUSTER FIT",
    githubRepo: "GITHUB REPO",
    portfolioHub: "PORTFOLIO HUB",
    kpiHbmUtil: "HBM Utilization",
    kpiThroughput: "Throughput",
    kpiTokPerSecBatch: "tok/s @ batch",
    kpiTtftTpot: "TTFT / TPOT",
    kpiRidgePoint: "Ridge Point",
    kpiFlopsPerByte: "FLOPs / HBM Byte",
    kpiSpecGain: "Speculative Gain",
    kpiPerStep: "/ step",
    kpiFinopsCost: "FinOps Unit Cost",
    kpiPer1mTok: "per 1M tok",
    tab01: "01 // 3D HBM PAGEDATTENTION & ROOFLINE",
    tab02: "02 // SPECULATIVE DECODING & KV QUANT LAB",
    tab03: "03 // CLUSTER FINOPS & VLLM DEPLOY YAML",
    tab04: "04 // DISAGGREGATED PREFILL-DECODE (DISTSERVE)",
    tab05: "05 // CONTINUOUS BATCHING QUEUE SLA & NVFP4",
    ctrlTopologyTitle: "Silicon & Model Topology",
    ctrlGpuSku: "Accelerator SKU",
    ctrlModel: "Foundation Model",
    ctrlTp: "Tensor Parallel (TP)",
    ctrlWeightPrec: "Weight Precision",
    ctrlNvfp4Badge: "2X B200 NATIVE",
    ctrlKvAllocDtype: "KV-Cache Allocator & Dtype",
    ctrlPagedBtn: "PAGEDATTENTION",
    ctrlContigBtn: "CONTIGUOUS",
    ctrlBatchSize: "Concurrent Batch Size",
    ctrlMaxFit: "max fit",
    ctrlPromptContext: "Prompt Context Tokens",
    ctrlCowPrefix: "CoW Shared Prefix Cache",
    ctrlSpecDraft: "Speculative Draft Lookahead (K)",
    panel3dHbmTitle: "3D HBM VRAM Block Matrix (128 Physical Pages)",
    panel3dHbmBadge: "16 TOK / BLOCK",
    panelRooflineTitle: "Log-Log GPU Roofline (Prefill vs Decode)",
    panelMemoryTitle: "HBM Memory Partitioning & Bottleneck Diagnosis",
    panelKvWasteBadge: "KV FRAGMENTATION WASTE",
    legendWeights: "Weights + Activations",
    legendKvPool: "KV Cache Pool",
    legendTotalHbm: "Total HBM Capacity",
    legendSharedCow: "Shared CoW Prefix",
    legendActiveKv: "Active KV Pages",
    legendWastedFrag: "Wasted Contiguous Fragmentation",
    legendFreePages: "Free HBM Pages",
    legendCeiling: "Effective Ceiling",
    legendPrefill: "Prefill",
    legendDecode: "Decode",
    canvasPagedTag: "PAGEDATTENTION 16-TOK BLOCKS",
    canvasContigTag: "NAIVE CONTIGUOUS PRE-ALLOC",
    canvasOomTag: "HBM OOM OVERFLOW",
    canvasCamIso: "CAM: ISOMETRIC",
    canvasCamTop: "CAM: DIE TOP",
    canvasCamEdge: "CAM: EDGE SLAB",
    canvasSeqsPlaced: "SEQS PLACED",
    canvasUtilization: "UTILIZATION",
    canvasFragWaste: "FRAG WASTE",
    axisOperationalIntensity: "OPERATIONAL INTENSITY (FLOPs / HBM BYTE) — LOG SCALE",
    axisAchievedTflops: "ACHIEVED TFLOPS (LOG)",
    oomAlertPrefix: "OOM ALERT: Weights + KV pool exceed 92% HBM safety envelope",
    oomAlertSuffix: "Increase TP, switch to NVFP4/FP8 + PagedAttention, or lower batch <=",
    diagPrefix: "BOTTLENECK DIAGNOSIS: Prefill sits at",
    diagDecodePrefix: "Decode sits at",
    diagMaxSafeBatch: "Max safe concurrent batch",
    specKvQuantTitle: "KV-Cache Quantization Impact (FP16 vs FP8_E4M3)",
    specKvDensityBadge: "2.0X KV DENSITY",
    specAllocTitle: "Allocator Impact (PagedAttention vs Contiguous)",
    specWasteCutBadge: "-58.4% WASTE",
    specSweepTitle: "Speculative Decoding Sweep",
    colKvDtype: "KV Dtype",
    colKvPool: "KV Pool",
    colMaxBatch: "Max Batch",
    colDecodeTpot: "Decode TPOT",
    colCost1m: "$/1M Tok",
    colAllocator: "Allocator",
    colWastePct: "Waste %",
    colKvNeeded: "KV Needed",
    colStatus: "Status",
    colDraftK: "Draft (K)",
    colExpectedAcc: "Expected / Step",
    colNetSpeedup: "Net Speedup",
    colEffTpot: "Eff. TPOT",
    colClusterTokS: "Cluster tok/s",
    finopsFleetTitle: "Multi-GPU Fleet FinOps Benchmark",
    finopsAutoTpBadge: "AUTO-SIZED MIN-OOM TP",
    colGpuSku: "GPU SKU",
    colTp: "TP",
    colHbmUsed: "HBM Used",
    colThroughput: "Throughput",
    colHourly: "$/hr",
    colFit: "Fit",
    vllmLaunchTitle: "Production vLLM Launch Command",
    copyVllmCli: "COPY VLLM CLI",
    copiedCli: "COPIED CLI",
    k8sManifestTitle: "Kubernetes GPU Deployment Manifest",
    copyK8sYaml: "COPY K8S YAML",
    copiedYaml: "COPIED YAML",
    distTitle: "Disaggregated Prefill-Decode Cluster (DistServe / Splitwise)",
    distSubBadge: "IDENTICAL GPU BUDGET",
    distTotalGpus: "Cluster GPU Budget",
    distSplitLabel: "Prefill vs Decode Pool Split",
    distApplyOptimal: "APPLY OPTIMAL SPLIT",
    distInterconnectLabel: "KV-Cache Interconnect Fabric",
    distP99CutLabel: "P99 TPOT Interference Cut",
    distSameBudgetNote: "vs colocated @ identical budget",
    distKvTransferLabel: "KV-Cache Transfer Payload",
    distNv5Speedup: "NVLink 5 vs IB NDR",
    distGoodputLabel: "SLA Goodput Capacity",
    distBottleneckLabel: "Cluster Regime",
    distKvChartTitle: "NVLink vs InfiniBand KV-Cache Transfer Breakdown (ms)",
    distKvChartBadge: "LAYER-WISE PIPELINED KV",
    distInterfChartTitle: "P99 TPOT Interference Elimination Across P:D Splits",
    distInterfChartBadge: "COLOCATED SPIKE VS DISTSERVE",
    distLegendRdma: "RDMA / Fabric Setup",
    distLegendSerial: "HBM Gather/Scatter",
    distLegendWire: "Wire Transfer",
    distLegendPipelined: "Pipelined Effective Overhead",
    distLegendColocP99: "Colocated P99 TPOT Spike",
    distLegendDisaggP99: "Disaggregated P99 TPOT",
    distLegendOptimal: "Optimal P:D Split",
    distCompareTitle: "Colocated Monolithic vs Disaggregated Telemetry",
    distMetricCol: "Cluster Metric",
    distColocatedCol: "Colocated Pool",
    distDisaggCol: "DistServe Split",
    distDeltaCol: "Delta",
    distRowGpuBudget: "Total GPU Budget",
    distRowTtft: "Prefill TTFT (incl. KV xfer)",
    distRowP50Tpot: "Median Decode TPOT (P50)",
    distRowP99Tpot: "Tail Decode TPOT (P99)",
    distRowGoodput: "Effective SLA Goodput",
    distRowKvOverhead: "Pipelined KV Transfer Overhead",
    queueTitle: "Continuous Batching M/G/1 Queueing SLA & Blackwell NVFP4",
    queueSubBadge: "POLLACZEK-KHINCHINE ENGINE",
    queueArrivalLabel: "Arrival Rate lambda (req/s)",
    queueTtftSlaLabel: "TTFT SLA Ceiling",
    queueTpotSlaLabel: "TPOT SLA Ceiling",
    queueCvLabel: "Length Variability (Cs)",
    queueExportJson: "EXPORT JSON DOSSIER",
    queueExportedJson: "DOSSIER DOWNLOADED",
    queueCopyJson: "COPY DOSSIER JSON",
    queueCopiedJson: "COPIED JSON",
    queueMuLabel: "Service Capacity mu",
    queueMaxSustainLabel: "85% Safe Ceiling",
    queueRhoLabel: "Traffic Intensity rho",
    queueSlaAttainLabel: "Overall SLA Attainment",
    queueHockeyTitle: "M/G/1 Hockey-Stick Latency Curve (Arrival RPS vs TTFT)",
    queueHockeyBadge: "ASYMPTOTE AT RHO = 1.0",
    queueAxisRps: "ARRIVAL RATE LAMBDA (REQ / SEC)",
    queueAxisLatency: "TTFT + QUEUE DELAY (MS)",
    queueLegendP50: "P50 TTFT",
    queueLegendP95: "P95 TTFT",
    queueLegendP99: "P99 TTFT (Hockey-Stick)",
    queueLegendSla: "TTFT SLA Target",
    queueLegendAsymptote: "Saturation Cliff (mu)",
    queueMatrixTitle: "Blackwell NVFP4 vs FP8 / INT4_AWQ / FP16 Precision Matrix",
    queueMatrixBadge: "0.52 B/PARAM // 2X B200 TFLOPS",
    colPrecision: "Precision",
    colBytesParam: "B / Param",
    colWeightsGb: "Weights",
    colEffTflops: "Eff. TFLOPS",
    colMuRps: "Cap. mu",
    colRho: "Load rho",
    colP99Ttft: "P99 TTFT",
    colSlaState: "SLA",
    colAction: "Select",
    btnApplyPrec: "USE",
    btnActivePrec: "ACTIVE",
    alarmHealthy: "HEALTHY // SLA COMPLIANT WITH QUEUE HEADROOM",
    alarmElevated: "ELEVATED LOAD // RHO >= 0.70 — MONITOR TAIL LATENCY",
    alarmNearSat: "NEAR SATURATION // RHO >= 0.85 — SCALE HORIZONTALLY",
    alarmSlaBreach: "SLA BREACH // TAIL LATENCY EXCEEDS TARGET BUDGET",
    alarmSaturation: "QUEUE SATURATION ALARM // LAMBDA >= MU — UNBOUNDED WAIT",
    alarmOom: "HBM OOM COLLAPSE // CLUSTER CANNOT HOLD MODEL WEIGHTS",
    skeletonLoading: "PHOTOLITHOGRAPHY ENGINE HYDRATING MODULE...",
    footerLeft: "TENSOR ROOFLINE STUDIO V3.0 // DETERMINISTIC LLM SERVING PHYSICS BY TRUONG VAN TINH",
    footerRightPrefix: "BACKEND: PYTHON 3.12 FASTAPI + PYTEST // FRONTEND: REACT 19 + THREE.JS + VITEST // ",
    footerSourceLink: "SOURCE & ADR 001-003",
    shortcutTitle: "STUDIO KEYBOARD SHORTCUTS",
    shortcutTabs: "Switch Tabs",
    shortcutPlayPause: "Play / Pause 3D",
    shortcutResetCam: "Reset Camera",
    shortcutLang: "Toggle EN / VI",
    shortcutLegend: "Shortcut Legend",
    shortcutClose: "ESC",
  },
  vi: {
    brandSub: "Vật lý suy luận GPU // PagedAttention 3D // DistServe & NVFP4 SLA",
    badgeTwin: "V3.0 FASTAPI + THREE.JS TWIN",
    statusOom: "TRẠNG THÁI: TRÀN HBM OOM",
    statusFit: "TRẠNG THÁI: ĐẠT CHUẨN CỤM",
    githubRepo: "MÃ NGUỒN GITHUB",
    portfolioHub: "TRUNG TÂM HỒ SƠ",
    kpiHbmUtil: "Mức dùng HBM",
    kpiThroughput: "Thông lượng",
    kpiTokPerSecBatch: "tok/s @ lô",
    kpiTtftTpot: "TTFT / TPOT",
    kpiRidgePoint: "Điểm Ridge",
    kpiFlopsPerByte: "FLOPs / Byte HBM",
    kpiSpecGain: "Tăng tốc suy đoán",
    kpiPerStep: "/ bước",
    kpiFinopsCost: "Chi phí FinOps",
    kpiPer1mTok: "mỗi 1M tok",
    tab01: "01 // 3D HBM PAGEDATTENTION & ROOFLINE",
    tab02: "02 // SUY ĐOÁN NHANH & LƯỢNG TỬ HÓA KV",
    tab03: "03 // FINOPS ĐA GPU & VLLM DEPLOY YAML",
    tab04: "04 // TÁCH PREFILL-DECODE (DISTSERVE)",
    tab05: "05 // HÀNG ĐỢI M/G/1 SLA & NVFP4 BLACKWELL",
    ctrlTopologyTitle: "Cấu hình Silicon & Mô hình",
    ctrlGpuSku: "Dòng GPU tăng tốc",
    ctrlModel: "Mô hình nền tảng",
    ctrlTp: "Song song Tensor (TP)",
    ctrlWeightPrec: "Độ chính xác trọng số",
    ctrlNvfp4Badge: "2X B200 GỐC",
    ctrlKvAllocDtype: "Cấp phát KV-Cache & Kiểu số",
    ctrlPagedBtn: "PAGEDATTENTION",
    ctrlContigBtn: "LIÊN TỤC (CŨ)",
    ctrlBatchSize: "Kích thước lô đồng thời",
    ctrlMaxFit: "tối đa",
    ctrlPromptContext: "Độ dài ngữ cảnh Prompt",
    ctrlCowPrefix: "Tỷ lệ chia sẻ Prefix CoW",
    ctrlSpecDraft: "Số token nháp suy đoán (K)",
    panel3dHbmTitle: "Ma trận khối HBM 3D (128 trang vật lý)",
    panel3dHbmBadge: "16 TOK / KHỐI",
    panelRooflineTitle: "Biểu đồ Roofline Log-Log (Prefill vs Decode)",
    panelMemoryTitle: "Phân bổ bộ nhớ HBM & Chẩn đoán nghẽn cổ chai",
    panelKvWasteBadge: "LÃNG PHÍ PHÂN MẢNH KV",
    legendWeights: "Trọng số + Kích hoạt",
    legendKvPool: "Vùng đệm KV Cache",
    legendTotalHbm: "Tổng dung lượng HBM",
    legendSharedCow: "Prefix chia sẻ CoW",
    legendActiveKv: "Trang KV đang dùng",
    legendWastedFrag: "Lãng phí phân mảnh",
    legendFreePages: "Trang HBM trống",
    legendCeiling: "Trần hiệu dụng",
    legendPrefill: "Prefill",
    legendDecode: "Decode",
    canvasPagedTag: "PAGEDATTENTION KHỐI 16-TOK",
    canvasContigTag: "CẤP PHÁT LIÊN TỤC CỔ ĐIỂN",
    canvasOomTag: "TRÀN BỘ NHỚ HBM OOM",
    canvasCamIso: "GÓC: PHỐI CẢNH 3D",
    canvasCamTop: "GÓC: MẶT TRÊN DIE",
    canvasCamEdge: "GÓC: CẠNH TẦNG HBM",
    canvasSeqsPlaced: "CHUỖI ĐÃ NẠP",
    canvasUtilization: "HIỆU SUẤT",
    canvasFragWaste: "PHÂN MẢNH",
    axisOperationalIntensity: "CƯỜNG ĐỘ TÍNH TOÁN (FLOPs / BYTE HBM) — THANG LOG",
    axisAchievedTflops: "TFLOPS ĐẠT ĐƯỢC (LOG)",
    oomAlertPrefix: "CẢNH BÁO OOM: Trọng số + KV vượt ngưỡng an toàn 92% HBM",
    oomAlertSuffix: "Tăng TP, bật NVFP4/FP8 + PagedAttention hoặc giảm lô <=",
    diagPrefix: "CHẨN ĐOÁN NGHẼN CỔ CHAI: Prefill ở mức",
    diagDecodePrefix: "Decode ở mức",
    diagMaxSafeBatch: "Lô đồng thời an toàn tối đa",
    specKvQuantTitle: "Tác động lượng tử hóa KV-Cache (FP16 vs FP8_E4M3)",
    specKvDensityBadge: "MẬT ĐỘ KV 2.0X",
    specAllocTitle: "Tác động bộ cấp phát (PagedAttention vs Liên tục)",
    specWasteCutBadge: "GIẢM 58.4% LÃNG PHÍ",
    specSweepTitle: "Quét độ nhạy Speculative Decoding",
    colKvDtype: "Kiểu KV",
    colKvPool: "Vùng KV",
    colMaxBatch: "Lô tối đa",
    colDecodeTpot: "Decode TPOT",
    colCost1m: "$/1M Tok",
    colAllocator: "Bộ cấp phát",
    colWastePct: "Lãng phí %",
    colKvNeeded: "KV cần dùng",
    colStatus: "Trạng thái",
    colDraftK: "Nháp (K)",
    colExpectedAcc: "Kỳ vọng / Bước",
    colNetSpeedup: "Tăng tốc thực",
    colEffTpot: "TPOT thực",
    colClusterTokS: "Thông lượng",
    finopsFleetTitle: "Đối sánh FinOps đa GPU",
    finopsAutoTpBadge: "TỰ ĐỘNG CHỌN TP CHỐNG OOM",
    colGpuSku: "Dòng GPU",
    colTp: "TP",
    colHbmUsed: "HBM dùng",
    colThroughput: "Thông lượng",
    colHourly: "$/giờ",
    colFit: "Khớp",
    vllmLaunchTitle: "Lệnh khởi chạy vLLM Production",
    copyVllmCli: "SAO CHÉP VLLM CLI",
    copiedCli: "ĐÃ SAO CHÉP CLI",
    k8sManifestTitle: "Cấu hình Kubernetes GPU Deployment",
    copyK8sYaml: "SAO CHÉP K8S YAML",
    copiedYaml: "ĐÃ SAO CHÉP YAML",
    distTitle: "Cụm tách Prefill-Decode (DistServe / Splitwise)",
    distSubBadge: "CÙNG NGÂN SÁCH GPU",
    distTotalGpus: "Tổng số GPU của cụm",
    distSplitLabel: "Chia cụm Prefill vs Decode",
    distApplyOptimal: "ÁP DỤNG TỶ LỆ TỐI ƯU",
    distInterconnectLabel: "Mạng truyền KV-Cache",
    distP99CutLabel: "Giảm nhiễu P99 TPOT",
    distSameBudgetNote: "so với gộp chung cùng số GPU",
    distKvTransferLabel: "Dung lượng KV truyền đi",
    distNv5Speedup: "NVLink 5 so với IB NDR",
    distGoodputLabel: "Thông lượng đạt chuẩn SLA",
    distBottleneckLabel: "Chế độ tải cụm",
    distKvChartTitle: "Phân tách độ trễ truyền KV: NVLink vs InfiniBand (ms)",
    distKvChartBadge: "TRUYỀN KV PIPELINE THEO TẦNG",
    distInterfChartTitle: "Triệt tiêu đột biến P99 TPOT theo tỷ lệ chia P:D",
    distInterfChartBadge: "ĐỘT BIẾN GỘP CHUNG VS DISTSERVE",
    distLegendRdma: "Thiết lập RDMA / Fabric",
    distLegendSerial: "Gom / tách trên HBM",
    distLegendWire: "Truyền qua dây mạng",
    distLegendPipelined: "Độ trễ hiệu dụng sau Pipeline",
    distLegendColocP99: "Đột biến P99 TPOT khi gộp chung",
    distLegendDisaggP99: "P99 TPOT sau khi tách DistServe",
    distLegendOptimal: "Tỷ lệ P:D tối ưu",
    distCompareTitle: "So sánh chi tiết: Gộp chung vs Tách DistServe",
    distMetricCol: "Chỉ số cụm",
    distColocatedCol: "Cụm gộp chung",
    distDisaggCol: "Cụm tách DistServe",
    distDeltaCol: "Chênh lệch",
    distRowGpuBudget: "Tổng số GPU",
    distRowTtft: "Prefill TTFT (gồm truyền KV)",
    distRowP50Tpot: "TPOT trung vị (P50)",
    distRowP99Tpot: "TPOT đuôi tải (P99)",
    distRowGoodput: "Goodput đạt SLA",
    distRowKvOverhead: "Độ trễ truyền KV Pipeline",
    queueTitle: "Hàng đợi Continuous Batching M/G/1 SLA & Blackwell NVFP4",
    queueSubBadge: "MÔ HÌNH POLLACZEK-KHINCHINE",
    queueArrivalLabel: "Tần suất đến lambda (req/s)",
    queueTtftSlaLabel: "Trần SLA TTFT",
    queueTpotSlaLabel: "Trần SLA TPOT",
    queueCvLabel: "Độ biến động độ dài (Cs)",
    queueExportJson: "XUẤT HỒ SƠ JSON",
    queueExportedJson: "ĐÃ TẢI HỒ SƠ JSON",
    queueCopyJson: "SAO CHÉP JSON",
    queueCopiedJson: "ĐÃ SAO CHÉP JSON",
    queueMuLabel: "Năng lực phục vụ mu",
    queueMaxSustainLabel: "Ngưỡng an toàn 85%",
    queueRhoLabel: "Cường độ tải rho",
    queueSlaAttainLabel: "Tỷ lệ đạt SLA tổng",
    queueHockeyTitle: "Đường cong gãy khúc M/G/1 (Tần suất đến vs TTFT)",
    queueHockeyBadge: "TIỆM CẬN TẠI RHO = 1.0",
    queueAxisRps: "TẦN SUẤT ĐẾN LAMBDA (REQ / GIÂY)",
    queueAxisLatency: "TTFT + CHỜ HÀNG ĐỢI (MS)",
    queueLegendP50: "P50 TTFT",
    queueLegendP95: "P95 TTFT",
    queueLegendP99: "P99 TTFT (Bùng nổ)",
    queueLegendSla: "Ngưỡng SLA TTFT",
    queueLegendAsymptote: "Vách bão hòa (mu)",
    queueMatrixTitle: "Ma trận độ chính xác Blackwell NVFP4 vs FP8 / INT4_AWQ / FP16",
    queueMatrixBadge: "0.52 B/THAM SỐ // 2X TFLOPS B200",
    colPrecision: "Độ chính xác",
    colBytesParam: "Byte/TS",
    colWeightsGb: "Trọng số",
    colEffTflops: "TFLOPS thực",
    colMuRps: "Tải mu",
    colRho: "Hệ số rho",
    colP99Ttft: "P99 TTFT",
    colSlaState: "SLA",
    colAction: "Chọn",
    btnApplyPrec: "DÙNG",
    btnActivePrec: "ĐANG DÙNG",
    alarmHealthy: "ỔN ĐỊNH // ĐẠT CHUẨN SLA VÀ CÒN DƯ ĐỊA HÀNG ĐỢI",
    alarmElevated: "TẢI CAO // RHO >= 0.70 — THEO DÕI ĐỘ TRỄ ĐUÔI",
    alarmNearSat: "GẦN BÃO HÒA // RHO >= 0.85 — CẦN MỞ RỘNG CỤM",
    alarmSlaBreach: "VI PHẠM SLA // ĐỘ TRỄ ĐUÔI VƯỢT NGƯỠNG CAM KẾT",
    alarmSaturation: "BÁO ĐỘNG BÃO HÒA HÀNG ĐỢI // LAMBDA >= MU",
    alarmOom: "SẬP TRÀN HBM OOM // CỤM KHÔNG ĐỦ CHỨA TRỌNG SỐ",
    skeletonLoading: "ĐANG NẠP MÔ-ĐUN QUANG KHẮC SILICON...",
    footerLeft: "TENSOR ROOFLINE STUDIO V3.0 // ĐỘNG CƠ VẬT LÝ LLM BỞI TRƯƠNG VĂN TÌNH",
    footerRightPrefix: "BACKEND: PYTHON 3.12 FASTAPI + PYTEST // FRONTEND: REACT 19 + THREE.JS + VITEST // ",
    footerSourceLink: "MÃ NGUỒN & ADR 001-003",
    shortcutTitle: "PHÍM TẮT STUDIO PRO",
    shortcutTabs: "Chuyển Tab",
    shortcutPlayPause: "Chạy / Dừng 3D",
    shortcutResetCam: "Đặt lại Camera",
    shortcutLang: "Đổi EN / VI",
    shortcutLegend: "Bảng phím tắt",
    shortcutClose: "ESC",
  },
};
