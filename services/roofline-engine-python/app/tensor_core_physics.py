"""Tensor-core and distributed-inference physics primitives (pure functions).

This module is the reference implementation for ``tests/golden_vectors.json``.
The TypeScript mirror lives in ``web/roofline-studio/src/engines/tensorCorePhysics.ts``
and must evaluate every expression in the same operation order so that both
runtimes agree to within 1e-9 relative tolerance.

Units
-----
* Throughput: TFLOP/s; bandwidth: TB/s; arithmetic intensity: FLOP/Byte.
* Parameter counts are given in billions (``params_b``); 1 B = 1e9.
* Memory results are returned in bytes (SI, not GiB) unless stated otherwise.

References
----------
* Williams, Waterman, Patterson - Roofline model (CACM 2009).
* Dao et al. - FlashAttention (NeurIPS 2022), Theorem 2 IO complexity.
* Rajbhandari et al. - ZeRO (SC 2020), Figure 1 memory table.
* Kwon et al. - vLLM PagedAttention (SOSP 2023).
* Leviathan et al. - Speculative decoding (ICML 2023), expected tokens per step.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

__all__ = [
    "TENSOR_GPU_SPECS",
    "ridge_point",
    "attainable_tflops",
    "roofline_regime",
    "prefill_intensity",
    "decode_intensity",
    "kv_cache_bytes",
    "flash_attention_io",
    "zero_memory_per_gpu_bytes",
    "tp_pp_weight_bytes_per_gpu",
    "moe_footprint",
    "paged_attention_waste",
    "speculative_expected_tokens",
    "cost_per_million_tokens_usd",
]

TENSOR_GPU_SPECS: Dict[str, Dict[str, Optional[float]]] = {
    "H100_SXM": {
        "peakTflopsFp16": 989,
        "peakTflopsFp8": 1979,
        "peakTflopsFp4": None,
        "hbmBwTbs": 3.35,
        "hbmGb": 80,
        "sramKibPerSm": 228,
        "sms": 132,
    },
    "B200": {
        "peakTflopsFp16": 2250,
        "peakTflopsFp8": 4500,
        "peakTflopsFp4": 9000,
        "hbmBwTbs": 8.0,
        "hbmGb": 192,
        "sramKibPerSm": 228,
        "sms": 148,
    },
}


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #
def _num(name: str, value: Any, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite")
    if v < 0:
        raise ValueError(f"{name} must be non-negative")
    if positive and v <= 0:
        raise ValueError(f"{name} must be positive")
    return v


def _int(name: str, value: Any, *, minimum: int = 0) -> float:
    v = _num(name, value)
    if v != math.floor(v):
        raise ValueError(f"{name} must be an integer")
    if v < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return v


# --------------------------------------------------------------------------- #
# Roofline
# --------------------------------------------------------------------------- #
def ridge_point(peak_tflops: float, peak_bw_tbs: float) -> float:
    """Ridge arithmetic intensity (FLOP/Byte) where memory and compute roofs meet."""
    p = _num("peak_tflops", peak_tflops, positive=True)
    b = _num("peak_bw_tbs", peak_bw_tbs, positive=True)
    return p / b


def attainable_tflops(ai: float, peak_tflops: float, peak_bw_tbs: float) -> float:
    """Williams roofline: min(peak compute, AI * peak bandwidth)."""
    a = _num("ai", ai)
    p = _num("peak_tflops", peak_tflops, positive=True)
    b = _num("peak_bw_tbs", peak_bw_tbs, positive=True)
    return min(p, a * b)


def roofline_regime(ai: float, peak_tflops: float, peak_bw_tbs: float) -> str:
    a = _num("ai", ai)
    ridge = ridge_point(peak_tflops, peak_bw_tbs)
    return "MEMORY_BOUND" if a < ridge else "COMPUTE_BOUND"


def prefill_intensity(batch: float, prompt_tokens: float, bytes_per_param: float) -> float:
    """GEMM intensity of the prefill phase: 2 * B * T FLOPs per weight byte."""
    bt = _int("batch", batch, minimum=1)
    t = _int("prompt_tokens", prompt_tokens, minimum=1)
    bp = _num("bytes_per_param", bytes_per_param, positive=True)
    return 2 * bt * t / bp


def decode_intensity(batch: float, bytes_per_param: float) -> float:
    """GEMV-like intensity of the decode phase: 2 * B FLOPs per weight byte."""
    bt = _int("batch", batch, minimum=1)
    bp = _num("bytes_per_param", bytes_per_param, positive=True)
    return 2 * bt / bp


# --------------------------------------------------------------------------- #
# Memory footprints
# --------------------------------------------------------------------------- #
def kv_cache_bytes(
    *,
    n_layers: float,
    n_kv_heads: float,
    d_head: float,
    seq_len: float,
    batch: float,
    bytes_per_elem: float,
) -> float:
    """K and V tensors: 2 * L * H_kv * d * S * B * bytes."""
    l = _int("n_layers", n_layers, minimum=1)
    h = _int("n_kv_heads", n_kv_heads, minimum=1)
    d = _int("d_head", d_head, minimum=1)
    s = _int("seq_len", seq_len)
    b = _int("batch", batch, minimum=1)
    e = _num("bytes_per_elem", bytes_per_elem, positive=True)
    return 2 * l * h * d * s * b * e


def flash_attention_io(
    *, seq_len: float, d_head: float, sram_bytes: float, bytes_per_elem: float
) -> Dict[str, float]:
    """HBM traffic of standard attention vs FlashAttention (Dao 2022, Thm. 2).

    naive elements = 4*N*d + 4*N*N (read Q,K,V write O; write+read S and P).
    FlashAttention: Br = max(1, floor(M / (4 d))) with M = SRAM elements;
    K,V loaded once (2*N*d), Q,O streamed once per KV block: ceil(N/Br)*2*N*d.
    """
    n = _int("seq_len", seq_len, minimum=1)
    d = _int("d_head", d_head, minimum=1)
    sram = _num("sram_bytes", sram_bytes, positive=True)
    e = _num("bytes_per_elem", bytes_per_elem, positive=True)
    m_el = math.floor(sram / e)
    br = max(1, math.floor(m_el / (4 * d)))
    naive_elems = 4 * n * d + 4 * n * n
    flash_elems = 2 * n * d + math.ceil(n / br) * 2 * n * d
    naive_bytes = naive_elems * e
    flash_bytes = flash_elems * e
    return {
        "naiveBytes": float(naive_bytes),
        "flashBytes": float(flash_bytes),
        "savingsRatio": naive_bytes / flash_bytes,
    }


def zero_memory_per_gpu_bytes(
    *, params_b: float, n_gpus: float, stage: int, optimizer_k: float = 12
) -> float:
    """Model-state bytes per GPU under ZeRO stage 0..3 (mixed-precision Adam, K=12)."""
    psi = _num("params_b", params_b) * 1e9
    n = _int("n_gpus", n_gpus, minimum=1)
    k = _num("optimizer_k", optimizer_k)
    if isinstance(stage, bool) or stage not in (0, 1, 2, 3):
        raise ValueError("stage must be 0, 1, 2 or 3")
    if stage == 0:
        return (4 + k) * psi
    if stage == 1:
        return 4 * psi + k * psi / n
    if stage == 2:
        return 2 * psi + (2 + k) * psi / n
    return (4 + k) * psi / n


def tp_pp_weight_bytes_per_gpu(
    *, params_b: float, bytes_per_param: float, tp: float, pp: float
) -> float:
    p = _num("params_b", params_b)
    bp = _num("bytes_per_param", bytes_per_param, positive=True)
    t = _int("tp", tp, minimum=1)
    q = _int("pp", pp, minimum=1)
    return p * 1e9 * bp / (t * q)


def moe_footprint(
    *, total_params_b: float, active_params_b: float, bytes_per_param: float
) -> Dict[str, float]:
    total = _num("total_params_b", total_params_b, positive=True)
    active = _num("active_params_b", active_params_b)
    bp = _num("bytes_per_param", bytes_per_param, positive=True)
    if active > total:
        raise ValueError("active_params_b must not exceed total_params_b")
    return {
        "hbmWeightBytes": total * 1e9 * bp,
        "flopsPerToken": 2 * active * 1e9,
        "activeRatio": active / total,
    }


def paged_attention_waste(
    *, seq_lens: Sequence[float], block_size: float = 16, reserved_max_len: float
) -> Dict[str, float]:
    """Internal fragmentation of paged KV blocks vs contiguous max-length reservation."""
    if not isinstance(seq_lens, (list, tuple)) or len(seq_lens) == 0:
        raise ValueError("seq_lens must be a non-empty list")
    bs = _int("block_size", block_size, minimum=1)
    reserved = _int("reserved_max_len", reserved_max_len, minimum=1)
    lens: List[float] = [_int("seq_lens[i]", x) for x in seq_lens]
    total_len = 0.0
    total_alloc = 0.0
    for length in lens:
        if length > reserved:
            raise ValueError("seq_lens must not exceed reserved_max_len")
        alloc = math.ceil(length / bs) * bs
        total_alloc += alloc
        total_len += length
    paged = 0.0 if total_alloc == 0 else 100 * (total_alloc - total_len) / total_alloc
    contiguous = 100 * (1 - total_len / (len(lens) * reserved))
    return {"pagedWastePct": paged, "contiguousWastePct": contiguous}


def speculative_expected_tokens(alpha: float, k: float) -> float:
    """Expected tokens emitted per target forward pass: (1 - a^(k+1)) / (1 - a)."""
    a = _num("alpha", alpha)
    if a > 1:
        raise ValueError("alpha must be in [0, 1]")
    kk = _int("k", k)
    if a == 1:
        return kk + 1
    return (1 - a ** (kk + 1)) / (1 - a)


def cost_per_million_tokens_usd(
    gpu_hourly_usd: float, n_gpus: float, tokens_per_sec: float
) -> float:
    price = _num("gpu_hourly_usd", gpu_hourly_usd)
    n = _int("n_gpus", n_gpus, minimum=1)
    tps = _num("tokens_per_sec", tokens_per_sec, positive=True)
    return price * n / (tps * 3600) * 1e6


# --------------------------------------------------------------------------- #
# Golden-vector dispatch (camelCase JSON args -> snake_case functions)
# --------------------------------------------------------------------------- #
def evaluate_golden(fn: str, args: Mapping[str, Any]) -> Any:
    """Evaluate one golden vector given its camelCase function name and args."""
    a = dict(args)
    if fn == "ridgePoint":
        return ridge_point(a["peakTflops"], a["peakBwTbs"])
    if fn == "attainableTflops":
        return attainable_tflops(a["ai"], a["peakTflops"], a["peakBwTbs"])
    if fn == "rooflineRegime":
        return roofline_regime(a["ai"], a["peakTflops"], a["peakBwTbs"])
    if fn == "prefillIntensity":
        return prefill_intensity(a["batch"], a["promptTokens"], a["bytesPerParam"])
    if fn == "decodeIntensity":
        return decode_intensity(a["batch"], a["bytesPerParam"])
    if fn == "kvCacheBytes":
        return kv_cache_bytes(
            n_layers=a["nLayers"],
            n_kv_heads=a["nKvHeads"],
            d_head=a["dHead"],
            seq_len=a["seqLen"],
            batch=a["batch"],
            bytes_per_elem=a["bytesPerElem"],
        )
    if fn == "flashAttentionIo":
        return flash_attention_io(
            seq_len=a["seqLen"],
            d_head=a["dHead"],
            sram_bytes=a["sramBytes"],
            bytes_per_elem=a["bytesPerElem"],
        )
    if fn == "zeroMemoryPerGpuBytes":
        return zero_memory_per_gpu_bytes(
            params_b=a["paramsB"],
            n_gpus=a["nGpus"],
            stage=a["stage"],
            optimizer_k=a.get("optimizerK", 12),
        )
    if fn == "tpPpWeightBytesPerGpu":
        return tp_pp_weight_bytes_per_gpu(
            params_b=a["paramsB"], bytes_per_param=a["bytesPerParam"], tp=a["tp"], pp=a["pp"]
        )
    if fn == "moeFootprint":
        return moe_footprint(
            total_params_b=a["totalParamsB"],
            active_params_b=a["activeParamsB"],
            bytes_per_param=a["bytesPerParam"],
        )
    if fn == "pagedAttentionWaste":
        return paged_attention_waste(
            seq_lens=a["seqLens"],
            block_size=a.get("blockSize", 16),
            reserved_max_len=a["reservedMaxLen"],
        )
    if fn == "speculativeExpectedTokens":
        return speculative_expected_tokens(a["alpha"], a["k"])
    if fn == "costPerMillionTokensUsd":
        return cost_per_million_tokens_usd(a["gpuHourlyUsd"], a["nGpus"], a["tokensPerSec"])
    raise KeyError(f"unknown golden function: {fn}")
