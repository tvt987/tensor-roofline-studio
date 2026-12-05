"""Generate tests/golden_vectors.json from the Python reference implementation.

Run from anywhere:
    python tests/generate_golden_vectors.py

The JSON is the single source of truth consumed by both the pytest suite
(services/roofline-engine-python/tests/test_golden_vectors_parity.py) and the
Vitest suite (web/roofline-studio/src/engines/__tests__/goldenVectorsParity.test.ts).
Output is UTF-8 without BOM, LF line endings.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = REPO_ROOT / "services" / "roofline-engine-python"
sys.path.insert(0, str(ENGINE_DIR))

from app.tensor_core_physics import TENSOR_GPU_SPECS, evaluate_golden  # noqa: E402

OUT_PATH = REPO_ROOT / "tests" / "golden_vectors.json"

H100 = TENSOR_GPU_SPECS["H100_SXM"]
B200 = TENSOR_GPU_SPECS["B200"]
H100_SRAM_BYTES = 228 * 1024

vectors: List[Dict[str, Any]] = []


def add(vid: str, fn: str, args: Dict[str, Any], note: str = "") -> None:
    entry: Dict[str, Any] = {"id": vid, "fn": fn, "args": args}
    if note:
        entry["note"] = note
    entry["expected"] = evaluate_golden(fn, args)
    vectors.append(entry)


def add_error(vid: str, fn: str, args: Dict[str, Any], note: str = "") -> None:
    try:
        evaluate_golden(fn, args)
    except ValueError:
        entry: Dict[str, Any] = {"id": vid, "fn": fn, "args": args, "expectError": True}
        if note:
            entry["note"] = note
        vectors.append(entry)
        return
    raise AssertionError(f"{vid}: expected ValueError")


# ---------------------------------------------------------------- roofline --
gpu_precisions = [
    ("h100_fp16", H100["peakTflopsFp16"], H100["hbmBwTbs"]),
    ("h100_fp8", H100["peakTflopsFp8"], H100["hbmBwTbs"]),
    ("b200_fp16", B200["peakTflopsFp16"], B200["hbmBwTbs"]),
    ("b200_fp8", B200["peakTflopsFp8"], B200["hbmBwTbs"]),
    ("b200_fp4", B200["peakTflopsFp4"], B200["hbmBwTbs"]),
]
for tag, peak, bw in gpu_precisions:
    add(f"ridge_{tag}", "ridgePoint", {"peakTflops": peak, "peakBwTbs": bw})

for tag, peak, bw in gpu_precisions:
    for ai in (1, 2, 64, 295.5, 562.5, 1000, 4096):
        add(
            f"attainable_{tag}_ai{ai}",
            "attainableTflops",
            {"ai": ai, "peakTflops": peak, "peakBwTbs": bw},
        )

for tag, peak, bw in gpu_precisions[:3]:
    for ai in (0, 2, 128, 1024):
        add(f"regime_{tag}_ai{ai}", "rooflineRegime", {"ai": ai, "peakTflops": peak, "peakBwTbs": bw})
add(
    "regime_exact_ridge_is_compute_bound",
    "rooflineRegime",
    {"ai": 250, "peakTflops": 1000, "peakBwTbs": 4},
    "ai == ridge resolves to COMPUTE_BOUND",
)

# -------------------------------------------------------------- intensities --
for batch, tokens, bpp in [(1, 512, 2), (1, 2048, 2), (8, 1024, 2), (4, 4096, 1), (1, 128, 0.5)]:
    add(
        f"prefill_b{batch}_t{tokens}_bpp{bpp}",
        "prefillIntensity",
        {"batch": batch, "promptTokens": tokens, "bytesPerParam": bpp},
    )
for batch, bpp in [(1, 2), (1, 1), (1, 0.5), (32, 2), (64, 1), (256, 2), (512, 0.5)]:
    add(f"decode_b{batch}_bpp{bpp}", "decodeIntensity", {"batch": batch, "bytesPerParam": bpp})

# ----------------------------------------------------------------- KV cache --
kv_models = {
    "llama3_70b": {"nLayers": 80, "nKvHeads": 8, "dHead": 128},
    "llama3_8b": {"nLayers": 32, "nKvHeads": 8, "dHead": 128},
    "deepseek_r1_distill_llama_8b": {"nLayers": 32, "nKvHeads": 8, "dHead": 128},
    "llama2_7b_mha": {"nLayers": 32, "nKvHeads": 32, "dHead": 128},
}
for name, shape in kv_models.items():
    for seq_len, batch, bpe in [(4096, 1, 2), (8192, 8, 2), (131072, 1, 1), (32768, 4, 0.5)]:
        args = dict(shape, seqLen=seq_len, batch=batch, bytesPerElem=bpe)
        add(f"kv_{name}_s{seq_len}_b{batch}_e{bpe}", "kvCacheBytes", args)

# ---------------------------------------------------------- FlashAttention --
for n in (512, 1024, 2048, 4096, 8192, 16384, 131072):
    for d in (64, 128):
        add(
            f"flash_h100_n{n}_d{d}_fp16",
            "flashAttentionIo",
            {"seqLen": n, "dHead": d, "sramBytes": H100_SRAM_BYTES, "bytesPerElem": 2},
        )
add(
    "flash_h100_n4096_d128_fp8",
    "flashAttentionIo",
    {"seqLen": 4096, "dHead": 128, "sramBytes": H100_SRAM_BYTES, "bytesPerElem": 1},
)
add(
    "flash_tiny_sram_br_clamped_to_1",
    "flashAttentionIo",
    {"seqLen": 256, "dHead": 128, "sramBytes": 1024, "bytesPerElem": 2},
    "Mel/(4d) < 1 so Br = 1",
)

# --------------------------------------------------------------------- ZeRO --
for stage in (0, 1, 2, 3):
    add(
        f"zero_paper_psi7p5b_n64_stage{stage}",
        "zeroMemoryPerGpuBytes",
        {"paramsB": 7.5, "nGpus": 64, "stage": stage, "optimizerK": 12},
        "ZeRO paper Figure 1: 120 / 31.4 / 16.6 / 1.875 GB",
    )
for params_b, n in [(70, 8), (175, 1024), (1.5, 4)]:
    for stage in (0, 1, 2, 3):
        add(
            f"zero_psi{params_b}b_n{n}_stage{stage}",
            "zeroMemoryPerGpuBytes",
            {"paramsB": params_b, "nGpus": n, "stage": stage},
        )

# ---------------------------------------------------------------- TP x PP --
for params_b, bpp, tp, pp in [
    (70, 2, 8, 1),
    (70, 1, 4, 1),
    (405, 2, 8, 2),
    (671, 1, 8, 2),
    (8, 2, 1, 1),
    (175, 2, 8, 8),
]:
    add(
        f"tppp_{params_b}b_bpp{bpp}_tp{tp}_pp{pp}",
        "tpPpWeightBytesPerGpu",
        {"paramsB": params_b, "bytesPerParam": bpp, "tp": tp, "pp": pp},
    )

# --------------------------------------------------------------------- MoE --
for name, total, active, bpp in [
    ("deepseek_r1_fp8", 671, 37, 1),
    ("deepseek_r1_fp4", 671, 37, 0.5),
    ("mixtral_8x7b_fp16", 46.7, 12.9, 2),
    ("dense_70b_fp16", 70, 70, 2),
]:
    add(
        f"moe_{name}",
        "moeFootprint",
        {"totalParamsB": total, "activeParamsB": active, "bytesPerParam": bpp},
    )

# ----------------------------------------------------------- PagedAttention --
add(
    "paged_canonical_zero_waste_vs_contiguous_62pct",
    "pagedAttentionWaste",
    {"seqLens": [512, 1024, 768, 816], "blockSize": 16, "reservedMaxLen": 2048},
    "block-aligned lengths: paged 0%, contiguous ~61.9%",
)
add(
    "paged_ragged_lengths",
    "pagedAttentionWaste",
    {"seqLens": [1, 17, 100, 333, 2047], "blockSize": 16, "reservedMaxLen": 2048},
)
add(
    "paged_block32",
    "pagedAttentionWaste",
    {"seqLens": [10, 50, 90], "blockSize": 32, "reservedMaxLen": 4096},
)
add(
    "paged_default_block_size",
    "pagedAttentionWaste",
    {"seqLens": [15, 31, 47], "reservedMaxLen": 64},
    "blockSize omitted -> 16",
)
add(
    "paged_full_reservation",
    "pagedAttentionWaste",
    {"seqLens": [2048, 2048], "blockSize": 16, "reservedMaxLen": 2048},
)

# ------------------------------------------------------ Speculative decoding --
for alpha in (0, 0.5, 0.6, 0.7, 0.8, 0.9, 1):
    for k in (1, 4, 8):
        add(f"spec_a{alpha}_k{k}", "speculativeExpectedTokens", {"alpha": alpha, "k": k})

# --------------------------------------------------------------------- Cost --
for hourly, n, tps in [(2.49, 1, 2500), (2.49, 8, 12000), (5.5, 8, 30000), (1.2, 1, 450), (3.99, 4, 0.5)]:
    add(
        f"cost_h{hourly}_n{n}_tps{tps}",
        "costPerMillionTokensUsd",
        {"gpuHourlyUsd": hourly, "nGpus": n, "tokensPerSec": tps},
    )

# ----------------------------------------------------------- Validation --
add_error("err_ridge_negative_peak", "ridgePoint", {"peakTflops": -1, "peakBwTbs": 3.35})
add_error("err_ridge_zero_bw", "ridgePoint", {"peakTflops": 989, "peakBwTbs": 0})
add_error("err_attainable_negative_ai", "attainableTflops", {"ai": -5, "peakTflops": 989, "peakBwTbs": 3.35})
add_error("err_decode_zero_batch", "decodeIntensity", {"batch": 0, "bytesPerParam": 2})
add_error("err_prefill_fractional_tokens", "prefillIntensity", {"batch": 1, "promptTokens": 10.5, "bytesPerParam": 2})
add_error(
    "err_kv_negative_seq",
    "kvCacheBytes",
    {"nLayers": 80, "nKvHeads": 8, "dHead": 128, "seqLen": -1, "batch": 1, "bytesPerElem": 2},
)
add_error("err_zero_bad_stage", "zeroMemoryPerGpuBytes", {"paramsB": 7.5, "nGpus": 64, "stage": 4})
add_error("err_tppp_zero_tp", "tpPpWeightBytesPerGpu", {"paramsB": 70, "bytesPerParam": 2, "tp": 0, "pp": 1})
add_error("err_moe_active_gt_total", "moeFootprint", {"totalParamsB": 37, "activeParamsB": 671, "bytesPerParam": 1})
add_error("err_paged_empty", "pagedAttentionWaste", {"seqLens": [], "blockSize": 16, "reservedMaxLen": 2048})
add_error("err_paged_exceeds_reserved", "pagedAttentionWaste", {"seqLens": [4096], "blockSize": 16, "reservedMaxLen": 2048})
add_error("err_spec_alpha_gt_1", "speculativeExpectedTokens", {"alpha": 1.5, "k": 4})
add_error("err_cost_zero_tps", "costPerMillionTokensUsd", {"gpuHourlyUsd": 2.49, "nGpus": 1, "tokensPerSec": 0})

ids = [v["id"] for v in vectors]
dupes = {i for i in ids if ids.count(i) > 1}
if dupes:
    raise AssertionError(f"duplicate vector ids: {sorted(dupes)}")

payload = {
    "schemaVersion": 1,
    "generator": "tests/generate_golden_vectors.py",
    "source": "services/roofline-engine-python/app/tensor_core_physics.py",
    "tolerance": {"relative": 1e-9, "absolute": 1e-12},
    "gpuSpecs": TENSOR_GPU_SPECS,
    "vectors": vectors,
}

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
text = json.dumps(payload, indent=2, allow_nan=False, ensure_ascii=True) + "\n"
OUT_PATH.write_bytes(text.encode("utf-8"))
print(f"wrote {len(vectors)} vectors to {OUT_PATH}")
