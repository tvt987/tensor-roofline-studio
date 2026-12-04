# ADR-003: Continuous Batching M/G/1 Queueing SLA & Blackwell NVFP4 Quantization Matrix

- **Status:** Accepted
- **Author:** Truong Van Tinh (`tvt987`)
- **Date:** 2026-12-04

## Context

Static throughput metrics (`tok/s` at fixed batch size) conceal real-world SLA failures under stochastic production traffic. Because LLM prompt and generation lengths follow heavy-tailed distributions ($C_s \approx 0.85$), continuous batching queues experience non-linear Pollaczek-Khinchine latency explosions as arrival rate $\lambda$ approaches service capacity $\mu$ ($\rho = \lambda / \mu \to 1^-$). Simultaneously, NVIDIA Blackwell (`B200 192GB HBM3e`) introduces native 5th-generation **NVFP4** Tensor Cores (`0.52 B/param` including E4M3 micro-scaling block factors, `2x` FP8 dense tensor throughput = `9000 TFLOPS`), dramatically shifting both HBM capacity and queue saturation cliffs.

## Decision

We extend both Python (`services/roofline-engine-python/app/physics.py`) and TypeScript (`web/roofline-studio/src/engines/rooflineEngine.ts`) with:

1. **Blackwell NVFP4 Precision Support (`0.52 B/param`):**
   - Extends `WeightPrecision` to `["FP16", "FP8", "INT4_AWQ", "NVFP4"]`.
   - Models native `2x` Blackwell Tensor Core throughput (`9000 TFLOPS` on `B200_192`, `nvfp4_native: true`), while older architectures (Hopper/Ada/Ampere) receive the `0.52 B/param` HBM footprint reduction with FP8/FP16 dequantization compute ceilings.
   - Emits production vLLM `--quantization modelopt_fp4` flags automatically.
2. **Pollaczek-Khinchine M/G/1 Continuous Batching Queue Engine (`POST /api/v1/cluster/queue-sla`):**
   - Computes continuous-batching service rate $\mu$ from amortized single-request prefill time plus steady-state decode completion time within HBM-safe `effective_batch_size`.
   - Evaluates traffic intensity $\rho = \lambda / \mu$, enforces stability guard ($\rho < 0.995$, finite bounded telemetry on saturation/OOM), and derives exact mean wait $W_q = \frac{\rho (1 + C_s^2)}{2 (1 - \rho)} E[S]$ alongside `P50 / P95 / P99` queueing wait, TTFT, and TPOT distributions.
   - Scores strict production SLA attainment (`<= 500 ms` TTFT and `<= 35 ms` TPOT defaults), triggers deterministic saturation alarms (`HEALTHY`, `ELEVATED_LOAD`, `NEAR_SATURATION`, `SLA_BREACH`, `QUEUE_SATURATION`, `OOM_COLLAPSE`), and exports a 14-point hockey-stick asymptote curve plus 4-way precision matrix.
3. **1-Click Cluster Architecture Dossier Export:**
   - Serializes the full Roofline, DistServe, Queue SLA, NVFP4 Precision Matrix, vLLM CLI, and Kubernetes manifest into a deterministic RFC-8259 JSON architecture artifact.

## Consequences

- Capacity engineers can pinpoint the exact `max_sustainable_rps` (`0.85 * mu`) before tail latency breaches SLA, and verify quantitatively how moving from `FP8` to Blackwell `NVFP4` rescues saturated clusters (`rho >= 0.88` down to `< 0.50`).
- Zero `Infinity` or `NaN` values ever leak across JSON/OpenAPI boundaries even under extreme overload or OOM collapse.
