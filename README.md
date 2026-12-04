# Tensor Roofline Studio v3.0

**GPU Inference Physics, 3D HBM PagedAttention, Disaggregated Prefill-Decode (DistServe), M/G/1 Queueing SLA & Blackwell NVFP4 Capacity Planner**

[![Live Interactive Studio](https://img.shields.io/badge/LIVE_DEMO-GitHub_Pages-ff5500?style=for-the-badge)](https://tvt987.github.io/tensor-roofline-studio/)
[![CI & Deploy](https://github.com/tvt987/tensor-roofline-studio/actions/workflows/ci-and-deploy.yml/badge.svg)](https://github.com/tvt987/tensor-roofline-studio/actions/workflows/ci-and-deploy.yml)

Tensor Roofline Studio v3.0 models production LLM serving physics across 6 NVIDIA accelerators (**RTX 4090, L40S, A100 80GB, H100 80GB, H200 141GB HBM3e, B200 192GB HBM3e**) and 5 frontier models (**Qwen-3 32B, Llama-3.3 70B, Mistral-Small-3 24B, Gemma-3 27B, DeepSeek-R1 671B MoE**) with 1:1 mathematical parity between Python FastAPI and browser TypeScript engines.

## Key Engineering Capabilities (v3.0)

1. **Log-Log GPU Roofline Physics & Blackwell NVFP4 (`Prefill` vs `Decode`):**
   - Computes hardware Ridge Point (`Effective TFLOPS / Effective HBM Bandwidth`) separating compute-bound prefill (`TTFT`) from HBM-bandwidth-bound decode (`TPOT`).
   - Supports **Blackwell NVFP4** (`0.52 B/param`, native `2x` B200 tensor throughput = `9,000 TFLOPS/GPU`, `--quantization modelopt_fp4`) alongside `FP16`, `FP8`, and `INT4_AWQ`.
   - Accounts for Sparse MoE total-vs-active parameters (DeepSeek-R1 `671B` weights vs `37B` active FLOPs).
2. **3D HBM VRAM Block Matrix (`Three.js`):**
   - Visualizes 128 physical 16-token KV-cache pages comparing **vLLM PagedAttention + Copy-on-Write shared prefix caching** (`3.6%` internal waste) against **Naive Contiguous pre-allocation** (`62%` fragmentation collapse).
3. **Speculative Decoding & KV-Cache Quantization Lab:**
   - Closed-form expected accepted tokens `E[accepted] = (1 - alpha^(K+1)) / (1 - alpha)` and side-by-side **FP16 vs FP8_E4M3 KV-cache** density analysis.
4. **Disaggregated Prefill-Decode Cluster Simulator (`POST /api/v1/cluster/disaggregated`):**
   - Models **DistServe / Splitwise** separation of compute-bound Prefill GPUs from HBM-bandwidth-bound Decode GPUs over **NVLink 5 (`1.8 TB/s`)**, **NVLink 4 (`900 GB/s`)**, **InfiniBand NDR (`400 Gbps`)**, and **RoCEv2 400GbE**.
   - Proves elimination of Prefill-Decode interference tail-latency spikes (`P99 TPOT` cut `-45% -> -65%` at identical GPU budget) with interactive `P:D` split sweeping and optimal split discovery.
5. **Continuous Batching M/G/1 Queueing SLA & 1-Click JSON Architecture Dossier (`POST /api/v1/cluster/queue-sla`):**
   - Models Pollaczek-Khinchine arrival rate `lambda` vs service rate `mu`, `P50/P95/P99` queueing wait, TTFT (`<= 500 ms`) & TPOT (`<= 35 ms`) SLA attainment, hockey-stick asymptote curve, saturation alarm, 4-way precision rescue matrix, and 1-click RFC-8259 JSON Cluster Architecture Dossier export.
6. **Hardened Web Studio (`EN / VI` Bilingual, Lazy Code Splitting, Strict OWASP CSP):**
   - `React.lazy` + `Suspense` silicon photolithography skeleton loaders with Vite `manualChunks` (`three`, `react`), strict OWASP Content-Security-Policy (zero `unsafe-eval`, `object-src 'none'`), zero SAST hits, and zero UI emojis.

## Monorepo Layout

```text
tensor-roofline-studio/
├── services/roofline-engine-python/   # Python 3.12 FastAPI v3.0 physics engine + Dockerfile + 70 pytest tests
├── web/roofline-studio/               # React 19 + TS + Three.js + 5 Tabs + EN/VI + 60 Vitest tests
├── openapi/openapi.yaml               # OpenAPI 3.1.0 specification (version 3.0.0)
├── docker-compose.yml                 # Containerized FastAPI engine orchestration
├── docs/
│   ├── ADR-001-GPU-Roofline-PagedAttention.md
│   ├── ADR-002-Disaggregated-Prefill-Decode-DistServe.md
│   └── ADR-003-Continuous-Batching-Queue-SLA-And-NVFP4.md
└── .github/workflows/ci-and-deploy.yml
```

## Quick Verification

```bash
# Python FastAPI physics kernel (70 pytest tests)
cd services/roofline-engine-python
PYTHONPATH=. pytest -v

# Browser physics twin + Three.js studio (60 Vitest tests + production build)
cd web/roofline-studio
npm ci && npm test && npm run build
```

Built by **Truong Van Tinh** — Solution Architect ([tvt987.github.io](https://tvt987.github.io/)).
