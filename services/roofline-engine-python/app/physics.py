from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

WeightPrecision = Literal["FP16", "FP8", "INT4_AWQ"]
KvPrecision = Literal["FP16", "FP8_E4M3"]


@dataclass(frozen=True)
class GpuSpec:
    gpu_id: str
    name: str
    vram_gb: float
    hbm_bw_tb_s: float
    fp16_tflops: float
    fp8_tflops: float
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


GPU_CATALOG: dict[str, GpuSpec] = {
    "RTX_4090": GpuSpec("RTX_4090", "NVIDIA RTX 4090 24GB", 24.0, 1.008, 330.0, 660.0, 0.45),
    "L40S": GpuSpec("L40S", "NVIDIA L40S 48GB", 48.0, 0.864, 362.0, 733.0, 1.15),
    "A100_80": GpuSpec("A100_80", "NVIDIA A100 80GB SXM", 80.0, 2.039, 312.0, 312.0, 1.85),
    "H100_80": GpuSpec("H100_80", "NVIDIA H100 80GB SXM", 80.0, 3.35, 989.0, 1979.0, 2.95),
    "H200_141": GpuSpec("H200_141", "NVIDIA H200 141GB HBM3e", 141.0, 4.80, 989.0, 1979.0, 3.85),
    "B200_192": GpuSpec("B200_192", "NVIDIA B200 192GB HBM3e", 192.0, 8.00, 2250.0, 4500.0, 6.20),
}

MODEL_CATALOG: dict[str, LlmModelSpec] = {
    "QWEN3_32B": LlmModelSpec("QWEN3_32B", "Qwen-3 32B Instruct", 32.5, 32.5, 64, 8, 128, 32768),
    "LLAMA33_70B": LlmModelSpec("LLAMA33_70B", "Llama-3.3 70B Instruct", 70.6, 70.6, 80, 8, 128, 32768),
    "MISTRAL_24B": LlmModelSpec("MISTRAL_24B", "Mistral-Small-3 24B", 24.0, 24.0, 40, 8, 128, 32768),
    "GEMMA3_27B": LlmModelSpec("GEMMA3_27B", "Gemma-3 27B IT", 27.4, 27.4, 62, 16, 128, 32768),
    "DEEPSEEK_R1_671B": LlmModelSpec("DEEPSEEK_R1_671B", "DeepSeek-R1 671B MoE (37B Active)", 671.0, 37.0, 61, 8, 128, 65536),
}

_WEIGHT_BYTES: dict[WeightPrecision, float] = {
    "FP16": 2.0,
    "FP8": 1.0,
    "INT4_AWQ": 0.56,  # 4-bit weights + group scales/zero-points overhead
}

_KV_BYTES: dict[KvPrecision, float] = {
    "FP16": 2.0,
    "FP8_E4M3": 1.0,
}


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
        # PagedAttention 16-token blocks: <3.8% internal waste + Copy-on-Write shared system prefix
        effective_ratio = (1.0 - prefix_ratio) + (prefix_ratio / max(1, batch))
        waste_pct = 3.6
        kv_pool_needed_gb = raw_kv_per_seq_gb * batch * effective_ratio * (1.0 + waste_pct / 100.0)
    else:
        # Naive contiguous pre-allocation to max context -> ~62% fragmentation/over-reservation waste
        waste_pct = 62.0
        kv_pool_needed_gb = raw_kv_per_seq_gb * batch * (1.0 / (1.0 - waste_pct / 100.0))

    available_kv_gb = max(0.0, total_vram_gb * 0.90 - weights_gb)
    oom = (weights_gb + kv_pool_needed_gb) > (total_vram_gb * 0.92)
    max_batch_fit = int(available_kv_gb / max(1e-6, kv_pool_needed_gb / batch)) if available_kv_gb > 0 else 0

    # 2) GPU Roofline Physics: Prefill (Compute-Bound) vs Decode (Memory-Bandwidth-Bound)
    peak_tflops_per_gpu = gpu.fp8_tflops if weight_precision in ("FP8", "INT4_AWQ") else gpu.fp16_tflops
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
    quant_flag = "--quantization awq_marlin" if weight_precision == "INT4_AWQ" else ("--quantization fp8" if weight_precision == "FP8" else "")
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
        "tensor_parallel": tp,
        "oom": oom,
        "total_vram_gb": round(total_vram_gb, 1),
        "weights_gb": round(weights_gb, 2),
        "kv_pool_gb": round(kv_pool_needed_gb, 2),
        "vram_utilization_pct": round(min(150.0, ((weights_gb + kv_pool_needed_gb) / total_vram_gb) * 100.0), 1),
        "kv_waste_pct": waste_pct,
        "max_batch_fit": max_batch_fit,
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
