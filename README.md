# Tensor Roofline Studio

**GPU Inference Physics, 3D HBM PagedAttention Allocator & vLLM FinOps Capacity Planner**

[![Live Interactive Studio](https://img.shields.io/badge/LIVE_DEMO-GitHub_Pages-ff5500?style=for-the-badge)](https://tvt987.github.io/tensor-roofline-studio/)
[![CI & Deploy](https://github.com/tvt987/tensor-roofline-studio/actions/workflows/ci-and-deploy.yml/badge.svg)](https://github.com/tvt987/tensor-roofline-studio/actions/workflows/ci-and-deploy.yml)

Tensor Roofline Studio models real-world LLM serving physics across 6 production NVIDIA accelerators (**RTX 4090, L40S, A100 80GB, H100 80GB, H200 141GB HBM3e, B200 192GB HBM3e**) and 5 frontier foundation models (**Qwen-3 32B, Llama-3.3 70B, Mistral-Small-3 24B, Gemma-3 27B, DeepSeek-R1 671B MoE**).

## Key Engineering Capabilities

1. **Log-Log GPU Roofline Physics (`Prefill` vs `Decode`):**
   - Computes hardware Ridge Point (`Effective TFLOPS / Effective HBM Bandwidth`) and separates compute-bound prefill (`TTFT`) from memory-bandwidth-bound autoregressive decode (`TPOT`).
   - Supports Sparse MoE active-vs-total parameter accounting (e.g. DeepSeek-R1 `671B` total weights in HBM vs `37B` active FLOPs per token).
2. **3D HBM VRAM Block Matrix (`Three.js`):**
   - Visualizes 128 physical 16-token KV-cache pages comparing **vLLM PagedAttention + Copy-on-Write shared prefix caching** (`3.6%` internal waste) against **Naive Contiguous pre-allocation** (`62%` fragmentation collapse).
3. **Speculative Decoding & KV-Cache Quantization Lab:**
   - Closed-form expected accepted tokens per verification step `E[accepted] = (1 - alpha^(K+1)) / (1 - alpha)` with draft/verify overhead modeling.
   - Side-by-side **FP16 vs FP8_E4M3 KV-cache** density and max-batch headroom calculation.
4. **Multi-GPU Fleet FinOps & 1-Click Production Export:**
   - Auto-sizes minimum non-OOM Tensor Parallelism (`TP=1..8`) across all 6 GPU SKUs to compare `$/hr` and `$/1M tokens`.
   - Exports ready-to-run `vllm serve` CLI commands and Kubernetes GPU Deployment manifests.

## Monorepo Layout

```text
tensor-roofline-studio/
├── services/roofline-engine-python/   # Python 3.12 FastAPI Roofline & PagedAttention engine + pytest
├── web/roofline-studio/               # React 18 + TypeScript + Three.js + SVG Roofline + Vitest
├── docs/ADR-001-GPU-Roofline-PagedAttention.md
└── .github/workflows/ci-and-deploy.yml
```

## Quick Verification

```bash
# Python FastAPI physics kernel
cd services/roofline-engine-python
PYTHONPATH=. pytest -v

# Browser physics twin + Three.js studio
cd web/roofline-studio
npm ci && npm test && npm run build
```

Built by **Truong Van Tinh** — Solution Architect ([tvt987.github.io](https://tvt987.github.io/)).
