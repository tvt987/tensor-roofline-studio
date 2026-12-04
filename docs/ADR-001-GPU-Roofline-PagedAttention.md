# ADR-001: Deterministic GPU Roofline, PagedAttention Block Allocator & Speculative FinOps Modeling

- **Status:** Accepted
- **Author:** Truong Van Tinh (`tvt987`)
- **Date:** 2026-12-04

## Context

Enterprise teams deploying open-weight 24B–671B LLMs routinely over-provision GPU fleets by 2x–4x or trigger production OOM cascades during context spikes because naive sizing spreadsheets only divide `model_weights_gb` by `vram_gb`. They miss three decisive physical realities of LLM inference:

1. **Dual Roofline Regimes:** Prefill is compute-bound (high operational intensity across `batch * prompt_tokens`), whereas autoregressive decode at modest batch sizes is strictly HBM memory-bandwidth-bound.
2. **KV-Cache Fragmentation:** Pre-allocating contiguous maximum-context KV buffers wastes ~62% of HBM; vLLM PagedAttention breaks KV state into non-contiguous 16-token physical pages and shares common system prefixes via Copy-on-Write (`CoW`).
3. **Sparse MoE & Quantization Asymmetry:** Mixture-of-Experts models (e.g. DeepSeek-R1 671B) must hold *all* parameters in HBM (`total_params_b`), while compute and decode bandwidth scale primarily with *active* parameters (`active_params_b = 37B`) plus active KV-cache reads.

## Decision

We implement a dual-runtime deterministic physics engine (`services/roofline-engine-python/app/physics.py` for FastAPI CI/API workloads and an exact TypeScript twin in `web/roofline-studio/src/engines/rooflineEngine.ts` for zero-backend browser interactivity):

- **Effective Roofline Envelope:** Applies realistic production efficiency factors (`68%` MFU for Tensor Cores, `82%` effective HBM streaming bandwidth) to derive the exact Ridge Point (`FLOPs/Byte`).
- **Physical 16-Token Block Allocator:** Simulates 128 physical HBM slots across 4 deterministic states (`FREE`, `SHARED_PREFIX_COW`, `ACTIVE_KV`, `WASTED_FRAGMENTATION`) rendered directly in Three.js.
- **Speculative Decoding Speedup:** Evaluates geometric acceptance expectation `E[accepted] = (1 - alpha^(K+1)) / (1 - alpha)` adjusted for draft generation and parallel target verification cost.
- **Production Artifacts:** Generates deterministic `vllm serve` CLI flags and Kubernetes `apps/v1` Deployment manifests synchronized with the chosen quantization, KV dtype, prefix caching, and TP topology.

## Consequences

- Both Python (`pytest`) and TypeScript (`vitest`) run in GitHub Actions CI on every push, locking mathematical parity between API and browser engines.
- Static GitHub Pages hosting delivers instant zero-cold-start interactive sizing while the FastAPI microservice remains container-ready for programmatic FinOps pipelines.
