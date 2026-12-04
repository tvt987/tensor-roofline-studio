from fastapi.testclient import TestClient

from app.main import app
from app.physics import allocate_paged_blocks, compute_roofline_analysis


def test_h100_fp8_kv_doubles_capacity_vs_fp16():
    fp16 = compute_roofline_analysis("H100_80", "LLAMA33_70B", tensor_parallel=2, weight_precision="FP8", kv_precision="FP16", batch_size=32)
    fp8 = compute_roofline_analysis("H100_80", "LLAMA33_70B", tensor_parallel=2, weight_precision="FP8", kv_precision="FP8_E4M3", batch_size=32)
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


def test_fastapi_endpoints():
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    r = client.post("/api/v1/roofline", json={"gpu_id": "H200_141", "model_id": "LLAMA33_70B", "tensor_parallel": 1})
    assert r.status_code == 200
    body = r.json()
    assert body["oom"] is False
    assert body["throughput_tok_s"] > 0

    rb = client.get("/api/v1/paged-blocks?total_blocks=128&active_sequences=18&paged_attention=true")
    assert rb.status_code == 200
    assert rb.json()["placed_sequences"] == 18
