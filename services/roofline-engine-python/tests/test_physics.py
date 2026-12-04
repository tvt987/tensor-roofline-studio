import pytest

from app.physics import (
    GPU_CATALOG,
    MODEL_CATALOG,
    allocate_paged_blocks,
    compute_roofline_analysis,
)


def test_h100_fp8_kv_doubles_capacity_vs_fp16():
    fp16 = compute_roofline_analysis(
        "H100_80", "LLAMA33_70B", tensor_parallel=2, weight_precision="FP8", kv_precision="FP16", batch_size=32
    )
    fp8 = compute_roofline_analysis(
        "H100_80", "LLAMA33_70B", tensor_parallel=2, weight_precision="FP8", kv_precision="FP8_E4M3", batch_size=32
    )
    assert fp8["kv_pool_gb"] < fp16["kv_pool_gb"] * 0.55
    assert fp8["max_batch_fit"] >= fp16["max_batch_fit"] * 1.9


def test_paged_attention_slashes_fragmentation_and_increases_concurrency():
    naive = allocate_paged_blocks(128, active_sequences=20, tokens_per_seq=80, paged_attention=False)
    paged = allocate_paged_blocks(128, active_sequences=20, tokens_per_seq=80, paged_attention=True)
    assert naive["fragmentation_pct"] > 30.0
    assert paged["fragmentation_pct"] == 0.0
    assert paged["placed_sequences"] > naive["placed_sequences"]


def test_prefill_is_compute_bound_and_small_batch_decode_is_bandwidth_bound():
    res = compute_roofline_analysis("H100_80", "QWEN3_32B", tensor_parallel=1, weight_precision="FP8", batch_size=8, prompt_tokens=2048)
    assert res["prefill_regime"] == "COMPUTE_BOUND"
    assert res["decode_regime"] == "MEMORY_BANDWIDTH_BOUND"
    assert res["prefill_oi"] > res["ridge_point_flops_per_byte"]
    assert res["decode_oi"] < res["ridge_point_flops_per_byte"]


def test_speculative_decoding_speeds_up_tpot_and_lowers_cost():
    base = compute_roofline_analysis("H100_80", "QWEN3_32B", speculative_k=0)
    spec = compute_roofline_analysis("H100_80", "QWEN3_32B", speculative_k=5, speculative_alpha=0.80)
    assert spec["speculative_speedup"] > 1.5
    assert spec["tpot_ms"] < base["tpot_ms"]
    assert spec["cost_per_1m_tokens_usd"] < base["cost_per_1m_tokens_usd"]


def test_oom_detected_when_70b_fp16_put_on_single_4090():
    res = compute_roofline_analysis("RTX_4090", "LLAMA33_70B", tensor_parallel=1, weight_precision="FP16")
    assert res["oom"] is True
    assert res["max_batch_fit"] == 0


def test_b200_beats_a100_throughput_and_generates_vllm_command():
    a100 = compute_roofline_analysis("A100_80", "QWEN3_32B", tensor_parallel=1, weight_precision="INT4_AWQ")
    b200 = compute_roofline_analysis("B200_192", "QWEN3_32B", tensor_parallel=1, weight_precision="FP8")
    assert b200["throughput_tok_s"] > a100["throughput_tok_s"] * 2.0
    assert "vllm serve" in b200["vllm_command"]
    assert "--kv-cache-dtype fp8" in b200["vllm_command"]


def test_nvfp4_weight_footprint_uses_052_bytes_per_param():
    fp16 = compute_roofline_analysis("B200_192", "LLAMA33_70B", tensor_parallel=2, weight_precision="FP16")
    fp8 = compute_roofline_analysis("B200_192", "LLAMA33_70B", tensor_parallel=2, weight_precision="FP8")
    awq = compute_roofline_analysis("B200_192", "LLAMA33_70B", tensor_parallel=2, weight_precision="INT4_AWQ")
    nv4 = compute_roofline_analysis("B200_192", "LLAMA33_70B", tensor_parallel=2, weight_precision="NVFP4")

    assert nv4["weights_gb"] == round(70.6 * 0.52 * 1.04, 2)
    assert nv4["weights_gb"] < awq["weights_gb"] < fp8["weights_gb"] < fp16["weights_gb"]


def test_b200_nvfp4_doubles_tensor_throughput_and_halves_compute_bound_ttft():
    fp8 = compute_roofline_analysis("B200_192", "LLAMA33_70B", tensor_parallel=2, weight_precision="FP8", batch_size=32, prompt_tokens=2048)
    nv4 = compute_roofline_analysis("B200_192", "LLAMA33_70B", tensor_parallel=2, weight_precision="NVFP4", batch_size=32, prompt_tokens=2048)

    assert nv4["nvfp4_native"] is True
    assert nv4["eff_tflops"] == pytest.approx(fp8["eff_tflops"] * 2.0, rel=1e-4)
    assert nv4["ridge_point_flops_per_byte"] == pytest.approx(fp8["ridge_point_flops_per_byte"] * 2.0, rel=1e-2)
    assert nv4["ttft_ms"] == pytest.approx(fp8["ttft_ms"] * 0.5, rel=1e-2)
    assert nv4["tpot_ms"] < fp8["tpot_ms"]


def test_non_blackwell_gpu_nvfp4_saves_vram_without_native_2x_compute():
    fp8 = compute_roofline_analysis("H100_80", "QWEN3_32B", tensor_parallel=1, weight_precision="FP8")
    nv4 = compute_roofline_analysis("H100_80", "QWEN3_32B", tensor_parallel=1, weight_precision="NVFP4")

    assert nv4["nvfp4_native"] is False
    assert nv4["eff_tflops"] == fp8["eff_tflops"]
    assert nv4["weights_gb"] < fp8["weights_gb"] * 0.55
    assert nv4["max_batch_fit"] > fp8["max_batch_fit"]


def test_nvfp4_emits_modelopt_fp4_vllm_flag():
    nv4 = compute_roofline_analysis("B200_192", "LLAMA33_70B", tensor_parallel=1, weight_precision="NVFP4")
    assert "--quantization modelopt_fp4" in nv4["vllm_command"]


def test_sparse_moe_deepseek_weights_use_total_params_while_compute_uses_active():
    res = compute_roofline_analysis("B200_192", "DEEPSEEK_R1_671B", tensor_parallel=8, weight_precision="FP8", batch_size=32)
    assert res["weights_gb"] == round(671.0 * 1.0 * 1.04, 2)
    assert res["oom"] is False
    # Active params (37B) keeps decode fast even though total weights are 671B
    assert res["tpot_ms"] < 5.0


def test_prefix_cache_ratio_reduces_kv_pool_monotonically_under_paged_attention():
    no_cache = compute_roofline_analysis("H100_80", "QWEN3_32B", paged_attention=True, prefix_cache_ratio=0.0, batch_size=32)
    mid_cache = compute_roofline_analysis("H100_80", "QWEN3_32B", paged_attention=True, prefix_cache_ratio=0.40, batch_size=32)
    high_cache = compute_roofline_analysis("H100_80", "QWEN3_32B", paged_attention=True, prefix_cache_ratio=0.80, batch_size=32)
    assert high_cache["kv_pool_gb"] < mid_cache["kv_pool_gb"] < no_cache["kv_pool_gb"]


def test_contiguous_allocator_incurs_62_pct_waste_regardless_of_prefix_ratio():
    c0 = compute_roofline_analysis("H200_141", "QWEN3_32B", paged_attention=False, prefix_cache_ratio=0.0)
    c8 = compute_roofline_analysis("H200_141", "QWEN3_32B", paged_attention=False, prefix_cache_ratio=0.8)
    assert c0["kv_waste_pct"] == 62.0
    assert c8["kv_waste_pct"] == 62.0
    assert c0["kv_pool_gb"] == c8["kv_pool_gb"]


def test_roofline_clamps_extreme_parameters_safely():
    res = compute_roofline_analysis(
        "H100_80",
        "MISTRAL_24B",
        tensor_parallel=99,
        batch_size=0,
        prompt_tokens=1,
        output_tokens=1,
        prefix_cache_ratio=9.9,
        speculative_k=99,
        speculative_alpha=9.9,
    )
    assert res["tensor_parallel"] == 8
    assert res["throughput_tok_s"] > 0
    assert res["speculative_speedup"] >= 1.0


def test_unknown_gpu_raises_value_error():
    with pytest.raises(ValueError, match="Unknown GPU"):
        compute_roofline_analysis("FAKE_GPU_9000", "QWEN3_32B")


def test_unknown_model_raises_value_error():
    with pytest.raises(ValueError, match="Unknown model"):
        compute_roofline_analysis("H100_80", "FAKE_LLM_999B")


def test_catalog_contains_six_gpus_and_five_models():
    assert len(GPU_CATALOG) == 6
    assert len(MODEL_CATALOG) == 5
    assert GPU_CATALOG["B200_192"].nvfp4_tflops == 9000.0
    assert GPU_CATALOG["B200_192"].nvfp4_native is True


def test_paged_block_allocator_conserves_total_blocks():
    for paged in (True, False):
        alloc = allocate_paged_blocks(128, active_sequences=30, tokens_per_seq=112, paged_attention=paged, prefix_shared_blocks=4)
        assert alloc["active_blocks"] + alloc["wasted_blocks"] + alloc["free_blocks"] == 128
        assert len(alloc["blocks"]) == 128
        assert 0.0 <= alloc["utilization_pct"] <= 100.0
        assert 0.0 <= alloc["fragmentation_pct"] <= 100.0
