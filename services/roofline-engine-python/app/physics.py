from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

WeightPrecision = Literal["FP16", "FP8", "INT4_AWQ", "NVFP4"]
KvPrecision = Literal["FP16", "FP8_E4M3"]
InterconnectType = Literal["NVLINK_5", "NVLINK_4", "INFINIBAND_NDR", "ROCE_400G"]


@dataclass(frozen=True)
class GpuSpec:
    gpu_id: str
    name: str
    vram_gb: float
    hbm_bw_tb_s: float
    fp16_tflops: float
    fp8_tflops: float
    nvfp4_tflops: float
    nvfp4_native: bool
    hourly_usd: float


@dataclass(frozen=True)
class LlmModelSpec:
    model_id: str
    name: str
    total_params_b: float
    active_params_b: float
    num_layers: int
    num_kv_heads: int
    head_dim: int
    default_context: int


@dataclass(frozen=True)
class InterconnectSpec:
    interconnect_id: InterconnectType
    name: str
    raw_bw_gb_s: float
    efficiency: float
    rdma_setup_ms: float
    pipelined_overlap_factor: float


GPU_CATALOG: dict[str, GpuSpec] = {
    "RTX_4090": GpuSpec("RTX_4090", "NVIDIA RTX 4090 24GB", 24.0, 1.008, 330.0, 660.0, 660.0, False, 0.45),
    "L40S": GpuSpec("L40S", "NVIDIA L40S 48GB", 48.0, 0.864, 362.0, 733.0, 733.0, False, 1.15),
    "A100_80": GpuSpec("A100_80", "NVIDIA A100 80GB SXM", 80.0, 2.039, 312.0, 312.0, 312.0, False, 1.85),
    "H100_80": GpuSpec("H100_80", "NVIDIA H100 80GB SXM", 80.0, 3.35, 989.0, 1979.0, 1979.0, False, 2.95),
    "H200_141": GpuSpec("H200_141", "NVIDIA H200 141GB HBM3e", 141.0, 4.80, 989.0, 1979.0, 1979.0, False, 3.85),
    "B200_192": GpuSpec("B200_192", "NVIDIA B200 192GB HBM3e", 192.0, 8.00, 2250.0, 4500.0, 9000.0, True, 6.20),
}

MODEL_CATALOG: dict[str, LlmModelSpec] = {
    "QWEN3_32B": LlmModelSpec("QWEN3_32B", "Qwen-3 32B Instruct", 32.5, 32.5, 64, 8, 128, 32768),
    "LLAMA33_70B": LlmModelSpec("LLAMA33_70B", "Llama-3.3 70B Instruct", 70.6, 70.6, 80, 8, 128, 32768),
    "MISTRAL_24B": LlmModelSpec("MISTRAL_24B", "Mistral-Small-3 24B", 24.0, 24.0, 40, 8, 128, 32768),
    "GEMMA3_27B": LlmModelSpec("GEMMA3_27B", "Gemma-3 27B IT", 27.4, 27.4, 62, 16, 128, 32768),
    "DEEPSEEK_R1_671B": LlmModelSpec("DEEPSEEK_R1_671B", "DeepSeek-R1 671B MoE (37B Active)", 671.0, 37.0, 61, 8, 128, 65536),
}

INTERCONNECT_CATALOG: dict[InterconnectType, InterconnectSpec] = {
    "NVLINK_5": InterconnectSpec("NVLINK_5", "NVLink 5 Switch (1.8 TB/s)", 1800.0, 0.85, 0.04, 0.55),
    "NVLINK_4": InterconnectSpec("NVLINK_4", "NVLink 4 Switch (900 GB/s)", 900.0, 0.84, 0.06, 0.55),
    "INFINIBAND_NDR": InterconnectSpec("INFINIBAND_NDR", "InfiniBand NDR (400 Gbps RDMA)", 50.0, 0.82, 0.45, 0.55),
    "ROCE_400G": InterconnectSpec("ROCE_400G", "RoCEv2 400GbE Lossless", 50.0, 0.74, 0.85, 0.50),
}

_WEIGHT_BYTES: dict[WeightPrecision, float] = {
    "FP16": 2.0,
    "FP8": 1.0,
    "INT4_AWQ": 0.56,  # 4-bit weights + group scales/zero-points overhead
    "NVFP4": 0.52,  # Blackwell 4-bit E2M1 + E4M3 micro-scaling block factor
}

_KV_BYTES: dict[KvPrecision, float] = {
    "FP16": 2.0,
    "FP8_E4M3": 1.0,
}

_PRECISION_ORDER: tuple[WeightPrecision, ...] = ("FP16", "FP8", "INT4_AWQ", "NVFP4")


def _peak_tflops_for_precision(gpu: GpuSpec, weight_precision: WeightPrecision) -> float:
    if weight_precision == "NVFP4":
        return gpu.nvfp4_tflops
    if weight_precision in ("FP8", "INT4_AWQ"):
        return gpu.fp8_tflops
    return gpu.fp16_tflops


def compute_roofline_analysis(
    gpu_id: str,
    model_id: str,
    tensor_parallel: int = 1,
    weight_precision: WeightPrecision = "FP8",
    kv_precision: KvPrecision = "FP8_E4M3",
    batch_size: int = 32,
    prompt_tokens: int = 2048,
    output_tokens: int = 512,
    paged_attention: bool = True,
    prefix_cache_ratio: float = 0.35,
    speculative_k: int = 4,
    speculative_alpha: float = 0.72,
) -> dict:
    if gpu_id not in GPU_CATALOG:
        raise ValueError(f"Unknown GPU: {gpu_id}")
    if model_id not in MODEL_CATALOG:
        raise ValueError(f"Unknown model: {model_id}")
    if weight_precision not in _WEIGHT_BYTES:
        raise ValueError(f"Unknown weight precision: {weight_precision}")
    if kv_precision not in _KV_BYTES:
        raise ValueError(f"Unknown KV precision: {kv_precision}")

    gpu = GPU_CATALOG[gpu_id]
    model = MODEL_CATALOG[model_id]
    tp = max(1, min(8, int(tensor_parallel)))
    batch = max(1, min(512, int(batch_size)))
    prompt_len = max(64, min(131072, int(prompt_tokens)))
    gen_len = max(16, min(16384, int(output_tokens)))
    seq_len = prompt_len + gen_len
    prefix_ratio = max(0.0, min(0.85, float(prefix_cache_ratio)))

    # 1) Memory budget
    total_vram_gb = gpu.vram_gb * tp
    weights_gb = (model.total_params_b * _WEIGHT_BYTES[weight_precision]) * 1.04  # 4% runtime activation/NCCL reserve
    kv_bytes_per_token = 2.0 * model.num_layers * model.num_kv_heads * model.head_dim * _KV_BYTES[kv_precision]
    raw_kv_per_seq_gb = (kv_bytes_per_token * seq_len) / (1024 ** 3)

    if paged_attention:
        # PagedAttention 16-token blocks: 3.6% internal waste + Copy-on-Write shared system prefix
        effective_ratio = (1.0 - prefix_ratio) + (prefix_ratio / max(1, batch))
        waste_pct = 3.6
        kv_pool_needed_gb = raw_kv_per_seq_gb * batch * effective_ratio * (1.0 + waste_pct / 100.0)
    else:
        # Naive contiguous pre-allocation to max context -> 62% fragmentation/over-reservation waste
        waste_pct = 62.0
        kv_pool_needed_gb = raw_kv_per_seq_gb * batch * (1.0 / (1.0 - waste_pct / 100.0))

    available_kv_gb = max(0.0, total_vram_gb * 0.90 - weights_gb)
    oom = (weights_gb + kv_pool_needed_gb) > (total_vram_gb * 0.92)
    max_batch_fit = int(available_kv_gb / max(1e-6, kv_pool_needed_gb / batch)) if available_kv_gb > 0 else 0

    # 2) GPU Roofline Physics: Prefill (Compute-Bound) vs Decode (Memory-Bandwidth-Bound)
    peak_tflops_per_gpu = _peak_tflops_for_precision(gpu, weight_precision)
    # Practical tensor-core MFU ~68% for prefill, effective HBM bw efficiency ~82%
    eff_tflops = peak_tflops_per_gpu * tp * 0.68
    eff_bw_tb_s = gpu.hbm_bw_tb_s * tp * 0.82
    ridge_point_flops_per_byte = (eff_tflops * 1e12) / (eff_bw_tb_s * 1e12)

    active_weight_bytes = model.active_params_b * 1e9 * _WEIGHT_BYTES[weight_precision]
    # Prefill operational intensity: 2 * active_params * (batch * prompt_len) FLOPs over weights + activations
    prefill_flops = 2.0 * (model.active_params_b * 1e9) * (batch * prompt_len)
    prefill_bytes = active_weight_bytes + (kv_bytes_per_token * batch * prompt_len)
    prefill_oi = prefill_flops / max(1.0, prefill_bytes)
    prefill_achieved_tflops = min(eff_tflops, prefill_oi * eff_bw_tb_s)
    ttft_ms = (prefill_flops / (prefill_achieved_tflops * 1e12)) * 1000.0

    # Decode operational intensity: 2 * active_params * batch FLOPs over (active weights + total KV cache read)
    decode_flops = 2.0 * (model.active_params_b * 1e9) * batch
    decode_bytes = active_weight_bytes + (kv_pool_needed_gb * (1024 ** 3))
    decode_oi = decode_flops / max(1.0, decode_bytes)
    decode_achieved_tflops = min(eff_tflops, decode_oi * eff_bw_tb_s)
    base_tpot_ms = (decode_flops / (decode_achieved_tflops * 1e12)) * 1000.0

    # 3) Speculative Decoding Expected Speedup: E[accepted] = (1 - alpha^(K+1)) / (1 - alpha)
    alpha = max(0.0, min(0.96, float(speculative_alpha)))
    k_draft = max(0, min(8, int(speculative_k)))
    if k_draft == 0 or alpha <= 0.05:
        expected_tokens_per_step = 1.0
        spec_speedup = 1.0
    else:
        expected_tokens_per_step = (1.0 - (alpha ** (k_draft + 1))) / max(1e-6, (1.0 - alpha))
        # Draft overhead ~7% per draft token + parallel target verify ~12% extra compute
        step_cost = 1.0 + 0.07 * k_draft + 0.12
        spec_speedup = max(1.0, expected_tokens_per_step / step_cost)

    tpot_ms = base_tpot_ms / spec_speedup
    throughput_tok_s = (batch * 1000.0) / max(0.1, tpot_ms)
    cluster_hourly_usd = gpu.hourly_usd * tp
    cost_per_1m_tokens_usd = (cluster_hourly_usd / 3600.0) / max(1.0, throughput_tok_s) * 1_000_000.0

    # 4) Build vLLM production launch command
    kv_flag = "--kv-cache-dtype fp8" if kv_precision == "FP8_E4M3" else "--kv-cache-dtype auto"
    if weight_precision == "NVFP4":
        quant_flag = "--quantization modelopt_fp4"
    elif weight_precision == "INT4_AWQ":
        quant_flag = "--quantization awq_marlin"
    elif weight_precision == "FP8":
        quant_flag = "--quantization fp8"
    else:
        quant_flag = ""
    prefix_flag = "--enable-prefix-caching" if paged_attention and prefix_ratio > 0 else ""
    spec_flag = f"--num-speculative-tokens {k_draft}" if k_draft > 0 else ""
    vllm_cmd = " ".join(
        p
        for p in [
            "vllm serve",
            model.model_id.lower().replace("_", "-"),
            f"--tensor-parallel-size {tp}",
            quant_flag,
            kv_flag,
            prefix_flag,
            spec_flag,
            f"--max-num-seqs {max(batch, min(256, max_batch_fit))}",
            "--gpu-memory-utilization 0.92",
        ]
        if p
    )

    return {
        "gpu": gpu.name,
        "model": model.name,
        "weight_precision": weight_precision,
        "nvfp4_native": bool(weight_precision == "NVFP4" and gpu.nvfp4_native),
        "tensor_parallel": tp,
        "oom": oom,
        "total_vram_gb": round(total_vram_gb, 1),
        "weights_gb": round(weights_gb, 2),
        "kv_pool_gb": round(kv_pool_needed_gb, 2),
        "vram_utilization_pct": round(min(150.0, ((weights_gb + kv_pool_needed_gb) / total_vram_gb) * 100.0), 1),
        "kv_waste_pct": waste_pct,
        "max_batch_fit": max_batch_fit,
        "eff_tflops": round(eff_tflops, 1),
        "eff_bw_tb_s": round(eff_bw_tb_s, 2),
        "ridge_point_flops_per_byte": round(ridge_point_flops_per_byte, 1),
        "prefill_oi": round(prefill_oi, 1),
        "decode_oi": round(decode_oi, 2),
        "prefill_regime": "COMPUTE_BOUND" if prefill_oi >= ridge_point_flops_per_byte else "MEMORY_BANDWIDTH_BOUND",
        "decode_regime": "COMPUTE_BOUND" if decode_oi >= ridge_point_flops_per_byte else "MEMORY_BANDWIDTH_BOUND",
        "ttft_ms": round(ttft_ms, 1),
        "tpot_ms": round(tpot_ms, 2),
        "speculative_speedup": round(spec_speedup, 2),
        "expected_tokens_per_step": round(expected_tokens_per_step, 2),
        "throughput_tok_s": round(throughput_tok_s, 1),
        "cluster_hourly_usd": round(cluster_hourly_usd, 2),
        "cost_per_1m_tokens_usd": round(cost_per_1m_tokens_usd, 4),
        "vllm_command": vllm_cmd,
    }


def allocate_paged_blocks(
    total_blocks: int,
    active_sequences: int,
    tokens_per_seq: int,
    paged_attention: bool,
    prefix_shared_blocks: int = 2,
) -> dict:
    """Deterministic 16-token physical HBM block allocator comparing PagedAttention vs Contiguous pre-alloc."""
    block_size = 16
    used_blocks_per_seq = max(1, math.ceil(tokens_per_seq / block_size))
    max_seq_blocks = max(used_blocks_per_seq + 3, int(used_blocks_per_seq * 2.2))

    # States: 0=FREE, 1=SHARED_PREFIX_COW, 2=ACTIVE_KV, 3=WASTED_FRAGMENTATION
    blocks = [0] * total_blocks
    placed_seqs = 0
    cursor = 0

    if paged_attention:
        shared = min(prefix_shared_blocks, total_blocks)
        for i in range(shared):
            blocks[i] = 1
        cursor = shared
        private_needed = max(1, used_blocks_per_seq - shared)
        for _ in range(active_sequences):
            if cursor + private_needed > total_blocks:
                break
            for _j in range(private_needed):
                blocks[cursor] = 2
                cursor += 1
            placed_seqs += 1
    else:
        for _ in range(active_sequences):
            if cursor + max_seq_blocks > total_blocks:
                break
            for j in range(max_seq_blocks):
                blocks[cursor] = 2 if j < used_blocks_per_seq else 3
                cursor += 1
            placed_seqs += 1

    active_cnt = sum(1 for b in blocks if b in (1, 2))
    waste_cnt = sum(1 for b in blocks if b == 3)
    free_cnt = sum(1 for b in blocks if b == 0)
    return {
        "total_blocks": total_blocks,
        "placed_sequences": placed_seqs,
        "requested_sequences": active_sequences,
        "active_blocks": active_cnt,
        "wasted_blocks": waste_cnt,
        "free_blocks": free_cnt,
        "utilization_pct": round((active_cnt / max(1, total_blocks)) * 100.0, 1),
        "fragmentation_pct": round((waste_cnt / max(1, total_blocks)) * 100.0, 1),
        "blocks": blocks,
    }


def _compute_kv_transfer_breakdown(
    gpu: GpuSpec,
    ic: InterconnectSpec,
    kv_transfer_gb: float,
) -> dict:
    eff_bw_gb_s = ic.raw_bw_gb_s * ic.efficiency
    rdma_setup_ms = ic.rdma_setup_ms
    serialization_ms = (kv_transfer_gb / (gpu.hbm_bw_tb_s * 1000.0 * 0.65)) * 1000.0
    wire_transfer_ms = (kv_transfer_gb / eff_bw_gb_s) * 1000.0
    total_kv_transfer_ms = rdma_setup_ms + serialization_ms + wire_transfer_ms
    pipelined_kv_overhead_ms = (
        rdma_setup_ms
        + serialization_ms * 0.50
        + wire_transfer_ms * (1.0 - ic.pipelined_overlap_factor)
    )
    return {
        "interconnect_id": ic.interconnect_id,
        "name": ic.name,
        "raw_bw_gb_s": round(ic.raw_bw_gb_s, 1),
        "effective_bw_gb_s": round(eff_bw_gb_s, 1),
        "rdma_setup_ms": round(rdma_setup_ms, 3),
        "serialization_ms": round(serialization_ms, 3),
        "wire_transfer_ms": round(wire_transfer_ms, 3),
        "total_kv_transfer_ms": round(total_kv_transfer_ms, 3),
        "pipelined_kv_overhead_ms": round(pipelined_kv_overhead_ms, 3),
    }


def _eval_disaggregated_split(
    gpu: GpuSpec,
    model: LlmModelSpec,
    total_gpus: int,
    prefill_gpus: int,
    weight_precision: WeightPrecision,
    kv_precision: KvPrecision,
    ic: InterconnectSpec,
    batch: int,
    prompt_len: int,
    gen_len: int,
    prefix_ratio: float,
    kv_breakdown: dict,
    coloc_metrics: dict,
) -> dict:
    decode_gpus = total_gpus - prefill_gpus
    weights_gb = (model.total_params_b * _WEIGHT_BYTES[weight_precision]) * 1.04
    kv_bytes_per_token = 2.0 * model.num_layers * model.num_kv_heads * model.head_dim * _KV_BYTES[kv_precision]
    seq_len = prompt_len + gen_len
    effective_ratio = (1.0 - prefix_ratio) + (prefix_ratio / max(1, batch))
    kv_per_seq_bytes = kv_bytes_per_token * seq_len * effective_ratio * 1.036
    kv_pool_decode_gb = (kv_per_seq_bytes * batch) / (1024 ** 3)

    min_tp_fit = max(1, math.ceil(weights_gb / (gpu.vram_gb * 0.85)))
    eff_replica_tp = min(total_gpus, min_tp_fit)

    prefill_pool_oom = (prefill_gpus * gpu.vram_gb * 0.92) < weights_gb
    decode_pool_oom = (decode_gpus * gpu.vram_gb * 0.92) < (weights_gb + kv_pool_decode_gb)

    peak_tflops_per_gpu = _peak_tflops_for_precision(gpu, weight_precision)
    active_weight_bytes = model.active_params_b * 1e9 * _WEIGHT_BYTES[weight_precision]

    # Dedicated Prefill pool (0% decode contention -> 74% MFU)
    p_tp = min(prefill_gpus, eff_replica_tp)
    p_replicas = prefill_gpus / max(1, p_tp)
    p_rep_tflops = peak_tflops_per_gpu * p_tp * 0.74
    p_rep_bw_tb_s = gpu.hbm_bw_tb_s * p_tp * 0.82

    single_prefill_flops = 2.0 * (model.active_params_b * 1e9) * prompt_len
    single_prefill_bytes = active_weight_bytes + kv_bytes_per_token * prompt_len
    single_prefill_oi = single_prefill_flops / max(1.0, single_prefill_bytes)
    p_achieved_tflops = min(p_rep_tflops, single_prefill_oi * p_rep_bw_tb_s)
    disagg_prefill_compute_ms = (single_prefill_flops / (p_achieved_tflops * 1e12)) * 1000.0

    prefill_share = prefill_gpus / total_gpus
    starvation_penalty = 1.0 + max(0.0, 0.20 - prefill_share) * 2.5
    disagg_ttft_ms = disagg_prefill_compute_ms * starvation_penalty + kv_breakdown["pipelined_kv_overhead_ms"]
    prefill_pool_rps = p_replicas * (1000.0 / max(0.5, disagg_prefill_compute_ms))

    # Dedicated Decode pool (0% prefill interference -> 86% effective HBM BW)
    d_tp = min(decode_gpus, eff_replica_tp)
    d_replicas = decode_gpus / max(1, d_tp)
    d_batch_per_rep = batch / max(0.5, d_replicas)
    d_decode_bytes = active_weight_bytes + kv_per_seq_bytes * d_batch_per_rep
    d_decode_flops = 2.0 * (model.active_params_b * 1e9) * d_batch_per_rep
    d_decode_oi = d_decode_flops / max(1.0, d_decode_bytes)
    d_rep_tflops = peak_tflops_per_gpu * d_tp * 0.68
    d_rep_bw_tb_s = gpu.hbm_bw_tb_s * d_tp * 0.86
    d_achieved_tflops = min(d_rep_tflops, d_decode_oi * d_rep_bw_tb_s)
    disagg_p50_tpot_ms = (d_decode_flops / (d_achieved_tflops * 1e12)) * 1000.0
    # Zero prefill chunk stall! Only tiny 14% page-table jitter + RDMA receive notification
    disagg_p99_tpot_ms = disagg_p50_tpot_ms * 1.14 + ic.rdma_setup_ms

    decode_pool_rps = d_replicas * (d_batch_per_rep * 1000.0 / max(0.5, disagg_p50_tpot_ms * gen_len))
    disagg_goodput_rps = 0.0 if (prefill_pool_oom or decode_pool_oom) else min(prefill_pool_rps, decode_pool_rps)

    coloc_p99 = coloc_metrics["colocated_p99_tpot_ms"]
    p99_tpot_reduction_pct = ((coloc_p99 - disagg_p99_tpot_ms) / max(0.01, coloc_p99)) * 100.0
    goodput_gain_pct = (
        ((disagg_goodput_rps - coloc_metrics["colocated_goodput_rps"]) / max(1e-6, coloc_metrics["colocated_goodput_rps"]))
        * 100.0
    )

    if prefill_pool_oom:
        bottleneck = "PREFILL_OOM"
    elif decode_pool_oom:
        bottleneck = "DECODE_OOM"
    elif prefill_pool_rps < decode_pool_rps * 0.85:
        bottleneck = "PREFILL_BOUND"
    elif decode_pool_rps < prefill_pool_rps * 0.85:
        bottleneck = "DECODE_BOUND"
    else:
        bottleneck = "BALANCED"

    return {
        "prefill_gpus": prefill_gpus,
        "decode_gpus": decode_gpus,
        "prefill_pool_oom": prefill_pool_oom,
        "decode_pool_oom": decode_pool_oom,
        "disagg_ttft_ms": round(disagg_ttft_ms, 1),
        "disagg_prefill_compute_ms": round(disagg_prefill_compute_ms, 1),
        "disagg_p50_tpot_ms": round(disagg_p50_tpot_ms, 2),
        "disagg_p99_tpot_ms": round(disagg_p99_tpot_ms, 2),
        "p99_tpot_reduction_pct": round(p99_tpot_reduction_pct, 1),
        "prefill_pool_rps": round(prefill_pool_rps, 2),
        "decode_pool_rps": round(decode_pool_rps, 2),
        "disagg_goodput_rps": round(disagg_goodput_rps, 2),
        "goodput_gain_pct": round(goodput_gain_pct, 1),
        "bottleneck_pool": bottleneck,
    }


def compute_disaggregated_cluster(
    gpu_id: str = "H100_80",
    model_id: str = "LLAMA33_70B",
    total_gpus: int = 8,
    prefill_gpus: int = 3,
    weight_precision: WeightPrecision = "FP8",
    kv_precision: KvPrecision = "FP8_E4M3",
    interconnect: InterconnectType = "NVLINK_5",
    batch_size: int = 32,
    prompt_tokens: int = 4096,
    output_tokens: int = 512,
    prefix_cache_ratio: float = 0.35,
) -> dict:
    """Disaggregated Prefill-Decode (DistServe / Splitwise) Multi-Node Cluster Simulator."""
    if gpu_id not in GPU_CATALOG:
        raise ValueError(f"Unknown GPU: {gpu_id}")
    if model_id not in MODEL_CATALOG:
        raise ValueError(f"Unknown model: {model_id}")
    if weight_precision not in _WEIGHT_BYTES:
        raise ValueError(f"Unknown weight precision: {weight_precision}")
    if kv_precision not in _KV_BYTES:
        raise ValueError(f"Unknown KV precision: {kv_precision}")
    if interconnect not in INTERCONNECT_CATALOG:
        raise ValueError(f"Unknown interconnect: {interconnect}")

    n_gpus = int(total_gpus)
    p_gpus = int(prefill_gpus)
    if n_gpus < 2 or n_gpus > 64:
        raise ValueError("total_gpus must be between 2 and 64")
    if p_gpus < 1 or p_gpus >= n_gpus:
        raise ValueError("prefill_gpus must be >= 1 and strictly less than total_gpus")

    gpu = GPU_CATALOG[gpu_id]
    model = MODEL_CATALOG[model_id]
    ic = INTERCONNECT_CATALOG[interconnect]
    batch = max(1, min(512, int(batch_size)))
    prompt_len = max(64, min(131072, int(prompt_tokens)))
    gen_len = max(16, min(16384, int(output_tokens)))
    prefix_ratio = max(0.0, min(0.85, float(prefix_cache_ratio)))

    weights_gb = (model.total_params_b * _WEIGHT_BYTES[weight_precision]) * 1.04
    kv_bytes_per_token = 2.0 * model.num_layers * model.num_kv_heads * model.head_dim * _KV_BYTES[kv_precision]
    seq_len = prompt_len + gen_len
    effective_ratio = (1.0 - prefix_ratio) + (prefix_ratio / max(1, batch))
    kv_per_seq_bytes = kv_bytes_per_token * seq_len * effective_ratio * 1.036

    # KV payload transferred per request from Prefill pool to Decode pool (uncached prompt tokens)
    kv_transfer_bytes = kv_bytes_per_token * prompt_len * (1.0 - prefix_ratio)
    kv_transfer_mb = kv_transfer_bytes / (1024 ** 2)
    kv_transfer_gb = kv_transfer_bytes / (1024 ** 3)

    interconnect_comparison = [
        _compute_kv_transfer_breakdown(gpu, spec, kv_transfer_gb)
        for spec in INTERCONNECT_CATALOG.values()
    ]
    active_kv_breakdown = next(x for x in interconnect_comparison if x["interconnect_id"] == interconnect)
    nvlink5_item = next(x for x in interconnect_comparison if x["interconnect_id"] == "NVLINK_5")
    ib_item = next(x for x in interconnect_comparison if x["interconnect_id"] == "INFINIBAND_NDR")
    nvlink5_vs_ib_speedup = ib_item["total_kv_transfer_ms"] / max(1e-4, nvlink5_item["total_kv_transfer_ms"])

    # Colocated monolithic cluster baseline at identical GPU budget (total_gpus)
    min_tp_fit = max(1, math.ceil(weights_gb / (gpu.vram_gb * 0.85)))
    eff_replica_tp = min(n_gpus, min_tp_fit)
    coloc_replicas = n_gpus / max(1, eff_replica_tp)

    peak_tflops_per_gpu = _peak_tflops_for_precision(gpu, weight_precision)
    active_weight_bytes = model.active_params_b * 1e9 * _WEIGHT_BYTES[weight_precision]

    rep_tflops = peak_tflops_per_gpu * eff_replica_tp * 0.68
    rep_bw_prefill = gpu.hbm_bw_tb_s * eff_replica_tp * 0.82
    rep_bw_coloc_decode = gpu.hbm_bw_tb_s * eff_replica_tp * 0.78

    single_prefill_flops = 2.0 * (model.active_params_b * 1e9) * prompt_len
    single_prefill_bytes = active_weight_bytes + kv_bytes_per_token * prompt_len
    single_prefill_oi = single_prefill_flops / max(1.0, single_prefill_bytes)
    single_prefill_tflops = min(rep_tflops, single_prefill_oi * rep_bw_prefill)
    single_req_prefill_ms = (single_prefill_flops / (single_prefill_tflops * 1e12)) * 1000.0

    batch_per_rep = batch / max(0.5, coloc_replicas)
    coloc_decode_bytes = active_weight_bytes + kv_per_seq_bytes * batch_per_rep
    coloc_decode_flops = 2.0 * (model.active_params_b * 1e9) * batch_per_rep
    coloc_decode_oi = coloc_decode_flops / max(1.0, coloc_decode_bytes)
    coloc_decode_tflops = min(rep_tflops, coloc_decode_oi * rep_bw_coloc_decode)
    coloc_base_tpot_ms = (coloc_decode_flops / (coloc_decode_tflops * 1e12)) * 1000.0

    # Prefill-Decode Interference: chunked prefill (512-tok chunk) stalls ongoing decode iterations
    prefill_chunk_tokens = min(float(prompt_len), 512.0)
    chunk_stall_ms = single_req_prefill_ms * (prefill_chunk_tokens / max(1.0, float(prompt_len)))
    colocated_p50_tpot_ms = coloc_base_tpot_ms + chunk_stall_ms * 0.25
    colocated_p99_tpot_ms = coloc_base_tpot_ms * 1.18 + chunk_stall_ms * 0.85
    colocated_ttft_ms = single_req_prefill_ms * (1.0 + 0.22 * min(2.0, batch / 32.0))

    coloc_prefill_rps = coloc_replicas * (1000.0 / max(0.5, single_req_prefill_ms))
    coloc_decode_rps = coloc_replicas * (batch_per_rep * 1000.0 / max(0.5, colocated_p50_tpot_ms * gen_len))
    colocated_raw_rps = 1.0 / (1.0 / max(1e-6, coloc_prefill_rps) + 1.0 / max(1e-6, coloc_decode_rps))
    interference_penalty = max(0.45, min(0.95, coloc_base_tpot_ms / max(0.1, colocated_p99_tpot_ms) * 1.45))
    colocated_goodput_rps = colocated_raw_rps * interference_penalty

    coloc_metrics = {
        "colocated_ttft_ms": round(colocated_ttft_ms, 1),
        "colocated_p50_tpot_ms": round(colocated_p50_tpot_ms, 2),
        "colocated_p99_tpot_ms": round(colocated_p99_tpot_ms, 2),
        "colocated_prefill_stall_ms": round(chunk_stall_ms * 0.85, 2),
        "colocated_goodput_rps": round(colocated_goodput_rps, 2),
    }

    # Evaluate selected split + full sweep across valid splits
    if n_gpus <= 16:
        sweep_candidates = list(range(1, n_gpus))
    else:
        step = max(1, n_gpus // 12)
        sweep_set = set(range(1, n_gpus, step))
        sweep_set.add(p_gpus)
        sweep_set.add(n_gpus - 1)
        sweep_candidates = sorted(sweep_set)

    split_sweep = [
        _eval_disaggregated_split(
            gpu, model, n_gpus, p, weight_precision, kv_precision, ic,
            batch, prompt_len, gen_len, prefix_ratio, active_kv_breakdown, coloc_metrics,
        )
        for p in sweep_candidates
    ]
    selected = next(s for s in split_sweep if s["prefill_gpus"] == p_gpus)

    valid_splits = [s for s in split_sweep if not s["prefill_pool_oom"] and not s["decode_pool_oom"]]
    best_split = max(valid_splits, key=lambda s: s["disagg_goodput_rps"]) if valid_splits else selected

    return {
        "gpu": gpu.name,
        "model": model.name,
        "weight_precision": weight_precision,
        "kv_precision": kv_precision,
        "interconnect": interconnect,
        "interconnect_name": ic.name,
        "total_gpus": n_gpus,
        "prefill_gpus": p_gpus,
        "decode_gpus": n_gpus - p_gpus,
        "optimal_prefill_gpus": best_split["prefill_gpus"],
        "optimal_decode_gpus": best_split["decode_gpus"],
        "cluster_hourly_usd": round(gpu.hourly_usd * n_gpus, 2),
        "kv_transfer_mb": round(kv_transfer_mb, 2),
        "kv_transfer_breakdown": active_kv_breakdown,
        "nvlink5_vs_ib_speedup": round(nvlink5_vs_ib_speedup, 1),
        "interconnect_comparison": interconnect_comparison,
        **coloc_metrics,
        "disagg_ttft_ms": selected["disagg_ttft_ms"],
        "disagg_prefill_compute_ms": selected["disagg_prefill_compute_ms"],
        "disagg_p50_tpot_ms": selected["disagg_p50_tpot_ms"],
        "disagg_p99_tpot_ms": selected["disagg_p99_tpot_ms"],
        "p99_tpot_reduction_pct": selected["p99_tpot_reduction_pct"],
        "prefill_pool_rps": selected["prefill_pool_rps"],
        "decode_pool_rps": selected["decode_pool_rps"],
        "disagg_goodput_rps": selected["disagg_goodput_rps"],
        "goodput_gain_pct": selected["goodput_gain_pct"],
        "prefill_pool_oom": selected["prefill_pool_oom"],
        "decode_pool_oom": selected["decode_pool_oom"],
        "bottleneck_pool": selected["bottleneck_pool"],
        "split_sweep": split_sweep,
    }


def _eval_mg1_operating_point(
    arrival_rps: float,
    service_rate_mu: float,
    mean_service_time_s: float,
    single_prefill_ms: float,
    base_tpot_ms: float,
    cv: float,
    ttft_sla_ms: float,
    tpot_sla_ms: float,
    oom_collapse: bool,
) -> dict:
    if oom_collapse or service_rate_mu <= 0.0:
        return {
            "arrival_rps": round(arrival_rps, 2),
            "rho": 9.99,
            "stable": False,
            "saturated": True,
            "mean_queue_wait_ms": 12000.0,
            "p50_queue_wait_ms": 9999.0,
            "p95_queue_wait_ms": 19999.0,
            "p99_queue_wait_ms": 29999.0,
            "p50_ttft_ms": round(single_prefill_ms + 9999.0, 1),
            "p95_ttft_ms": round(single_prefill_ms + 19999.0, 1),
            "p99_ttft_ms": round(single_prefill_ms + 29999.0, 1),
            "p50_tpot_ms": round(base_tpot_ms * 1.8, 2),
            "p95_tpot_ms": round(base_tpot_ms * 2.4, 2),
            "p99_tpot_ms": round(base_tpot_ms * 3.0, 2),
            "ttft_sla_attainment_pct": 0.0,
            "tpot_sla_attainment_pct": 0.0,
            "overall_sla_attainment_pct": 0.0,
            "sla_pass": False,
            "alarm_state": "OOM_COLLAPSE",
        }

    rho = arrival_rps / service_rate_mu
    if rho >= 0.995:
        return {
            "arrival_rps": round(arrival_rps, 2),
            "rho": round(min(9.99, rho), 3),
            "stable": False,
            "saturated": True,
            "mean_queue_wait_ms": 12000.0,
            "p50_queue_wait_ms": 9999.0,
            "p95_queue_wait_ms": 19999.0,
            "p99_queue_wait_ms": 29999.0,
            "p50_ttft_ms": round(single_prefill_ms * 1.5 + 9999.0, 1),
            "p95_ttft_ms": round(single_prefill_ms * 1.5 + 19999.0, 1),
            "p99_ttft_ms": round(single_prefill_ms * 1.5 + 29999.0, 1),
            "p50_tpot_ms": round(base_tpot_ms * 1.6, 2),
            "p95_tpot_ms": round(base_tpot_ms * 2.1, 2),
            "p99_tpot_ms": round(base_tpot_ms * 2.8, 2),
            "ttft_sla_attainment_pct": 0.0,
            "tpot_sla_attainment_pct": 0.0,
            "overall_sla_attainment_pct": 0.0,
            "sla_pass": False,
            "alarm_state": "QUEUE_SATURATION",
        }

    # Pollaczek-Khinchine M/G/1 exact mean wait + exponential heavy-traffic tail quantiles
    pk_factor = (1.0 + cv * cv) / (2.0 * (1.0 - rho))
    mean_queue_wait_ms = rho * pk_factor * mean_service_time_s * 1000.0
    cond_wait_ms = pk_factor * mean_service_time_s * 1000.0

    p50_queue_wait_ms = cond_wait_ms * math.log(rho / 0.50) if rho > 0.50 else 0.0
    p95_queue_wait_ms = cond_wait_ms * math.log(rho / 0.05) if rho > 0.05 else 0.0
    p99_queue_wait_ms = cond_wait_ms * math.log(rho / 0.01) if rho > 0.01 else 0.0

    exec_ttft_ms = single_prefill_ms * (1.0 + 0.15 * rho)
    p50_ttft_ms = exec_ttft_ms + p50_queue_wait_ms
    p95_ttft_ms = exec_ttft_ms * 1.12 + p95_queue_wait_ms
    p99_ttft_ms = exec_ttft_ms * 1.25 + p99_queue_wait_ms

    load_tpot_ms = base_tpot_ms * (0.70 + 0.30 * rho)
    p50_tpot_ms = load_tpot_ms
    p95_tpot_ms = load_tpot_ms * (1.0 + 0.22 * rho)
    p99_tpot_ms = load_tpot_ms * (1.0 + 0.48 * rho)

    budget_ms = ttft_sla_ms - exec_ttft_ms
    if budget_ms < 0.0:
        ttft_sla_attainment_pct = 0.0
    else:
        ttft_sla_attainment_pct = max(
            0.0,
            min(100.0, (1.0 - rho * math.exp(-budget_ms / max(0.01, cond_wait_ms))) * 100.0),
        )

    if p99_tpot_ms <= tpot_sla_ms:
        tpot_sla_attainment_pct = 99.6
    elif p95_tpot_ms <= tpot_sla_ms:
        frac = (tpot_sla_ms - p95_tpot_ms) / max(0.01, p99_tpot_ms - p95_tpot_ms)
        tpot_sla_attainment_pct = 95.0 + 4.0 * frac
    elif p50_tpot_ms <= tpot_sla_ms:
        frac = (tpot_sla_ms - p50_tpot_ms) / max(0.01, p95_tpot_ms - p50_tpot_ms)
        tpot_sla_attainment_pct = 50.0 + 45.0 * frac
    else:
        tpot_sla_attainment_pct = max(0.0, 50.0 * ((tpot_sla_ms / max(0.01, p50_tpot_ms)) ** 2))

    overall_sla_attainment_pct = min(ttft_sla_attainment_pct, tpot_sla_attainment_pct)
    sla_pass = (p95_ttft_ms <= ttft_sla_ms) and (p95_tpot_ms <= tpot_sla_ms)

    if not sla_pass:
        alarm_state = "SLA_BREACH"
    elif rho >= 0.85:
        alarm_state = "NEAR_SATURATION"
    elif rho >= 0.70:
        alarm_state = "ELEVATED_LOAD"
    else:
        alarm_state = "HEALTHY"

    return {
        "arrival_rps": round(arrival_rps, 2),
        "rho": round(rho, 3),
        "stable": True,
        "saturated": False,
        "mean_queue_wait_ms": round(mean_queue_wait_ms, 1),
        "p50_queue_wait_ms": round(p50_queue_wait_ms, 1),
        "p95_queue_wait_ms": round(p95_queue_wait_ms, 1),
        "p99_queue_wait_ms": round(p99_queue_wait_ms, 1),
        "p50_ttft_ms": round(p50_ttft_ms, 1),
        "p95_ttft_ms": round(p95_ttft_ms, 1),
        "p99_ttft_ms": round(p99_ttft_ms, 1),
        "p50_tpot_ms": round(p50_tpot_ms, 2),
        "p95_tpot_ms": round(p95_tpot_ms, 2),
        "p99_tpot_ms": round(p99_tpot_ms, 2),
        "ttft_sla_attainment_pct": round(ttft_sla_attainment_pct, 1),
        "tpot_sla_attainment_pct": round(tpot_sla_attainment_pct, 1),
        "overall_sla_attainment_pct": round(overall_sla_attainment_pct, 1),
        "sla_pass": sla_pass,
        "alarm_state": alarm_state,
    }


def _compute_single_precision_queue_core(
    gpu_id: str,
    model_id: str,
    tensor_parallel: int,
    weight_precision: WeightPrecision,
    kv_precision: KvPrecision,
    arrival_rps: float,
    prompt_tokens: int,
    output_tokens: int,
    max_batch_size: int,
    paged_attention: bool,
    prefix_cache_ratio: float,
    speculative_k: int,
    speculative_alpha: float,
    ttft_sla_ms: float,
    tpot_sla_ms: float,
    service_cv: float,
) -> tuple[dict, dict, float, float, float, float, bool]:
    probe = compute_roofline_analysis(
        gpu_id=gpu_id,
        model_id=model_id,
        tensor_parallel=tensor_parallel,
        weight_precision=weight_precision,
        kv_precision=kv_precision,
        batch_size=max_batch_size,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        paged_attention=paged_attention,
        prefix_cache_ratio=prefix_cache_ratio,
        speculative_k=speculative_k,
        speculative_alpha=speculative_alpha,
    )
    oom_collapse = probe["max_batch_fit"] == 0
    eff_batch = max(1, min(max_batch_size, probe["max_batch_fit"])) if not oom_collapse else 1
    roof = (
        compute_roofline_analysis(
            gpu_id=gpu_id,
            model_id=model_id,
            tensor_parallel=tensor_parallel,
            weight_precision=weight_precision,
            kv_precision=kv_precision,
            batch_size=eff_batch,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            paged_attention=paged_attention,
            prefix_cache_ratio=prefix_cache_ratio,
            speculative_k=speculative_k,
            speculative_alpha=speculative_alpha,
        )
        if (not oom_collapse and eff_batch != max_batch_size)
        else probe
    )

    gpu = GPU_CATALOG[gpu_id]
    model = MODEL_CATALOG[model_id]
    tp = max(1, min(8, int(tensor_parallel)))
    prompt_len = max(64, min(131072, int(prompt_tokens)))
    gen_len = max(16, min(16384, int(output_tokens)))

    peak_tflops_per_gpu = _peak_tflops_for_precision(gpu, weight_precision)
    eff_tflops = peak_tflops_per_gpu * tp * 0.68
    eff_bw_tb_s = gpu.hbm_bw_tb_s * tp * 0.82
    active_weight_bytes = model.active_params_b * 1e9 * _WEIGHT_BYTES[weight_precision]
    kv_bytes_per_token = 2.0 * model.num_layers * model.num_kv_heads * model.head_dim * _KV_BYTES[kv_precision]

    single_prefill_flops = 2.0 * (model.active_params_b * 1e9) * prompt_len
    single_prefill_bytes = active_weight_bytes + kv_bytes_per_token * prompt_len
    single_prefill_oi = single_prefill_flops / max(1.0, single_prefill_bytes)
    single_prefill_tflops = min(eff_tflops, single_prefill_oi * eff_bw_tb_s)
    single_prefill_s = single_prefill_flops / (single_prefill_tflops * 1e12)
    single_prefill_ms = single_prefill_s * 1000.0

    decode_service_s = gen_len / max(1.0, roof["throughput_tok_s"])
    mean_service_time_s = single_prefill_s + decode_service_s
    service_rate_mu = 0.0 if oom_collapse else (1.0 / max(1e-6, mean_service_time_s))

    op = _eval_mg1_operating_point(
        arrival_rps=arrival_rps,
        service_rate_mu=service_rate_mu,
        mean_service_time_s=mean_service_time_s,
        single_prefill_ms=single_prefill_ms,
        base_tpot_ms=roof["tpot_ms"],
        cv=service_cv,
        ttft_sla_ms=ttft_sla_ms,
        tpot_sla_ms=tpot_sla_ms,
        oom_collapse=oom_collapse,
    )
    return roof, op, service_rate_mu, mean_service_time_s, single_prefill_ms, float(eff_batch), oom_collapse


def compute_queue_sla_analysis(
    gpu_id: str = "B200_192",
    model_id: str = "LLAMA33_70B",
    tensor_parallel: int = 2,
    weight_precision: WeightPrecision = "NVFP4",
    kv_precision: KvPrecision = "FP8_E4M3",
    arrival_rps: float = 12.0,
    prompt_tokens: int = 2048,
    output_tokens: int = 512,
    max_batch_size: int = 64,
    paged_attention: bool = True,
    prefix_cache_ratio: float = 0.35,
    speculative_k: int = 4,
    speculative_alpha: float = 0.72,
    ttft_sla_ms: float = 500.0,
    tpot_sla_ms: float = 35.0,
    service_cv: float = 0.85,
) -> dict:
    """Continuous Batching M/G/1 Queueing SLA & Blackwell NVFP4 Quantization Engine."""
    if gpu_id not in GPU_CATALOG:
        raise ValueError(f"Unknown GPU: {gpu_id}")
    if model_id not in MODEL_CATALOG:
        raise ValueError(f"Unknown model: {model_id}")
    if weight_precision not in _WEIGHT_BYTES:
        raise ValueError(f"Unknown weight precision: {weight_precision}")
    if kv_precision not in _KV_BYTES:
        raise ValueError(f"Unknown KV precision: {kv_precision}")
    if arrival_rps <= 0.0:
        raise ValueError("arrival_rps must be strictly positive")
    if ttft_sla_ms <= 0.0 or tpot_sla_ms <= 0.0:
        raise ValueError("SLA thresholds must be strictly positive")

    cv = max(0.1, min(2.5, float(service_cv)))
    roof, op, mu, mean_s, single_prefill_ms, eff_batch, oom_collapse = _compute_single_precision_queue_core(
        gpu_id, model_id, tensor_parallel, weight_precision, kv_precision,
        float(arrival_rps), prompt_tokens, output_tokens, max_batch_size,
        paged_attention, prefix_cache_ratio, speculative_k, speculative_alpha,
        float(ttft_sla_ms), float(tpot_sla_ms), cv,
    )

    curve_rhos = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.78, 0.84, 0.88, 0.92, 0.95, 0.97, 0.985]
    hockey_stick_curve = []
    if not oom_collapse and mu > 0.0:
        for r in curve_rhos:
            pt = _eval_mg1_operating_point(
                arrival_rps=r * mu,
                service_rate_mu=mu,
                mean_service_time_s=mean_s,
                single_prefill_ms=single_prefill_ms,
                base_tpot_ms=roof["tpot_ms"],
                cv=cv,
                ttft_sla_ms=float(ttft_sla_ms),
                tpot_sla_ms=float(tpot_sla_ms),
                oom_collapse=False,
            )
            hockey_stick_curve.append({
                "arrival_rps": pt["arrival_rps"],
                "rho": pt["rho"],
                "p50_ttft_ms": pt["p50_ttft_ms"],
                "p95_ttft_ms": pt["p95_ttft_ms"],
                "p99_ttft_ms": pt["p99_ttft_ms"],
                "p99_queue_wait_ms": pt["p99_queue_wait_ms"],
                "overall_sla_attainment_pct": pt["overall_sla_attainment_pct"],
            })

    precision_matrix = []
    for prec in _PRECISION_ORDER:
        p_roof, p_op, p_mu, _ms, _sp, _eb, p_oom = _compute_single_precision_queue_core(
            gpu_id, model_id, tensor_parallel, prec, kv_precision,
            float(arrival_rps), prompt_tokens, output_tokens, max_batch_size,
            paged_attention, prefix_cache_ratio, speculative_k, speculative_alpha,
            float(ttft_sla_ms), float(tpot_sla_ms), cv,
        )
        precision_matrix.append({
            "weight_precision": prec,
            "bytes_per_param": _WEIGHT_BYTES[prec],
            "nvfp4_native": p_roof["nvfp4_native"],
            "weights_gb": p_roof["weights_gb"],
            "oom": p_oom,
            "eff_tflops": p_roof["eff_tflops"],
            "throughput_tok_s": p_roof["throughput_tok_s"],
            "service_rate_mu": round(p_mu, 2),
            "rho": p_op["rho"],
            "p99_ttft_ms": p_op["p99_ttft_ms"],
            "p95_tpot_ms": p_op["p95_tpot_ms"],
            "overall_sla_attainment_pct": p_op["overall_sla_attainment_pct"],
            "sla_pass": p_op["sla_pass"],
            "cost_per_1m_tokens_usd": p_roof["cost_per_1m_tokens_usd"],
        })

    return {
        "gpu": roof["gpu"],
        "model": roof["model"],
        "weight_precision": weight_precision,
        "kv_precision": kv_precision,
        "nvfp4_native": roof["nvfp4_native"],
        "tensor_parallel": roof["tensor_parallel"],
        "effective_batch_size": int(eff_batch),
        "service_cv": round(cv, 2),
        "ttft_sla_ms": round(float(ttft_sla_ms), 1),
        "tpot_sla_ms": round(float(tpot_sla_ms), 1),
        "service_rate_mu": round(mu, 2),
        "max_sustainable_rps": round(mu * 0.85, 2),
        "mean_service_time_ms": round(mean_s * 1000.0, 1),
        "throughput_tok_s": roof["throughput_tok_s"],
        "weights_gb": roof["weights_gb"],
        "cost_per_1m_tokens_usd": roof["cost_per_1m_tokens_usd"],
        **op,
        "hockey_stick_curve": hockey_stick_curve,
        "precision_matrix": precision_matrix,
    }
