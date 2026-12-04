# ADR-002: Disaggregated Prefill-Decode Cluster Architecture (DistServe / Splitwise)

- **Status:** Accepted
- **Author:** Truong Van Tinh (`tvt987`)
- **Date:** 2026-12-04

## Context

Monolithic (colocated) LLM serving places compute-bound prompt prefill and HBM-bandwidth-bound autoregressive decode onto the exact same GPU instances. Whenever a long-context prompt (e.g. `4096–16384` tokens) arrives on a colocated GPU, even with chunked prefill (`512`-token chunks), Tensor Core saturation stalls ongoing decode batches. In production, this Prefill-Decode Interference drives catastrophic `P99 TPOT` tail-latency spikes (`2.5x–4x` above base decode latency) and forces operators to over-provision GPU fleets solely to protect streaming UX SLAs.

## Decision

We model Disaggregated Prefill-Decode serving (following DistServe OSDI '24 and Splitwise ISCA '24) across an identical total GPU budget (`prefill_gpus + decode_gpus == total_gpus`) via `POST /api/v1/cluster/disaggregated` and an exact browser TypeScript twin:

1. **Dedicated Compute vs Bandwidth Pools:**
   - **Prefill Pool (`prefill_gpus`):** Optimized purely for prompt MFU (`74%` Tensor Core efficiency) without decode batch interruptions.
   - **Decode Pool (`decode_gpus`):** Dedicated to HBM streaming (`86%` effective bandwidth efficiency) with zero prefill chunk stalls, reducing `P99 TPOT` by **45% to 65%** at identical GPU budget.
2. **Interconnect KV-Cache Transfer Physics:**
   - Quantifies uncached prompt KV-cache payload (`kv_bytes_per_token * prompt_tokens * (1 - prefix_cache_ratio)`) transferred from Prefill to Decode across 4 fabrics:
     - **NVLink 5 Switch (`1800 GB/s`, `0.04 ms` handshake)**
     - **NVLink 4 Switch (`900 GB/s`, `0.06 ms` handshake)**
     - **InfiniBand NDR (`400 Gbps / 50 GB/s`, `0.45 ms` RDMA setup)**
     - **RoCEv2 400GbE (`400 Gbps / 50 GB/s`, `0.85 ms` fabric setup)**
   - Breaks latency into RDMA/fabric setup, HBM gather/scatter serialization, and wire transfer, and models layer-wise pipelined KV streaming overlap (`50%–55%` hidden wire transfer).
3. **Automated Optimal P:D Split Discovery:**
   - Sweeps valid `prefill_gpus` ratios (`1 .. N-1`), flags `PREFILL_OOM` / `DECODE_OOM` / `PREFILL_BOUND` / `DECODE_BOUND` / `BALANCED` regimes, and identifies the goodput-maximizing `P:D` topology.

## Consequences

- Teams can directly prove when NVLink domain disaggregation (`< 0.5 ms` KV transfer) vs cross-node InfiniBand NDR (`~5–11 ms` KV transfer) justifies separating Prefill and Decode pools without purchasing additional GPUs.
- Both Python FastAPI and TypeScript UI share identical physics invariants verified in CI parity tests.
