import pytest

from app.physics import INTERCONNECT_CATALOG, compute_disaggregated_cluster


def test_disaggregated_conserves_identical_gpu_budget():
    res = compute_disaggregated_cluster(
        gpu_id="H100_80", model_id="LLAMA33_70B", total_gpus=8, prefill_gpus=3, interconnect="NVLINK_5"
    )
    assert res["total_gpus"] == 8
    assert res["prefill_gpus"] == 3
    assert res["decode_gpus"] == 5
    assert res["prefill_gpus"] + res["decode_gpus"] == res["total_gpus"]
    assert res["cluster_hourly_usd"] == round(2.95 * 8, 2)


def test_distserve_h100_llama70b_cuts_p99_tpot_45_to_65_pct():
    res = compute_disaggregated_cluster(
        gpu_id="H100_80",
        model_id="LLAMA33_70B",
        total_gpus=8,
        prefill_gpus=3,
        weight_precision="FP8",
        kv_precision="FP8_E4M3",
        interconnect="NVLINK_5",
        batch_size=32,
        prompt_tokens=4096,
    )
    assert 45.0 <= res["p99_tpot_reduction_pct"] <= 65.0
    assert res["disagg_p99_tpot_ms"] < res["colocated_p99_tpot_ms"]
    assert res["prefill_pool_oom"] is False
    assert res["decode_pool_oom"] is False


def test_distserve_b200_nvfp4_cuts_p99_tpot_45_to_65_pct():
    res = compute_disaggregated_cluster(
        gpu_id="B200_192",
        model_id="LLAMA33_70B",
        total_gpus=8,
        prefill_gpus=2,
        weight_precision="NVFP4",
        kv_precision="FP8_E4M3",
        interconnect="NVLINK_5",
        batch_size=48,
        prompt_tokens=2048,
    )
    assert 45.0 <= res["p99_tpot_reduction_pct"] <= 65.0
    assert res["disagg_p99_tpot_ms"] < res["colocated_p99_tpot_ms"]


def test_distserve_qwen32b_h100_cuts_p99_tpot_45_to_65_pct():
    res = compute_disaggregated_cluster(
        gpu_id="H100_80",
        model_id="QWEN3_32B",
        total_gpus=8,
        prefill_gpus=3,
        weight_precision="FP8",
        kv_precision="FP8_E4M3",
        interconnect="NVLINK_5",
        batch_size=32,
        prompt_tokens=2048,
    )
    assert 45.0 <= res["p99_tpot_reduction_pct"] <= 65.0


def test_nvlink5_kv_transfer_beats_infiniband_ndr_by_over_15x():
    nv5 = compute_disaggregated_cluster(
        gpu_id="H100_80", model_id="LLAMA33_70B", total_gpus=8, prefill_gpus=3, interconnect="NVLINK_5", prompt_tokens=4096
    )
    ib = compute_disaggregated_cluster(
        gpu_id="H100_80", model_id="LLAMA33_70B", total_gpus=8, prefill_gpus=3, interconnect="INFINIBAND_NDR", prompt_tokens=4096
    )
    assert nv5["nvlink5_vs_ib_speedup"] > 15.0
    assert nv5["kv_transfer_breakdown"]["total_kv_transfer_ms"] < 1.0
    assert ib["kv_transfer_breakdown"]["total_kv_transfer_ms"] > 5.0
    assert nv5["disagg_ttft_ms"] < ib["disagg_ttft_ms"]


def test_interconnect_latency_strict_ordering():
    res = compute_disaggregated_cluster("H100_80", "LLAMA33_70B", total_gpus=8, prefill_gpus=3, prompt_tokens=4096)
    by_id = {x["interconnect_id"]: x["total_kv_transfer_ms"] for x in res["interconnect_comparison"]}
    assert set(by_id.keys()) == set(INTERCONNECT_CATALOG.keys())
    assert by_id["NVLINK_5"] < by_id["NVLINK_4"] < by_id["INFINIBAND_NDR"] < by_id["ROCE_400G"]


def test_pipelined_kv_streaming_overhead_is_strictly_below_non_pipelined():
    res = compute_disaggregated_cluster("H100_80", "LLAMA33_70B", total_gpus=8, prefill_gpus=3, interconnect="INFINIBAND_NDR")
    for ic in res["interconnect_comparison"]:
        assert ic["pipelined_kv_overhead_ms"] < ic["total_kv_transfer_ms"]
        assert ic["rdma_setup_ms"] > 0


def test_longer_prompt_increases_kv_payload_and_transfer_latency():
    short_p = compute_disaggregated_cluster("H100_80", "LLAMA33_70B", total_gpus=8, prefill_gpus=3, interconnect="INFINIBAND_NDR", prompt_tokens=1024)
    long_p = compute_disaggregated_cluster("H100_80", "LLAMA33_70B", total_gpus=8, prefill_gpus=3, interconnect="INFINIBAND_NDR", prompt_tokens=8192)
    assert long_p["kv_transfer_mb"] == pytest.approx(short_p["kv_transfer_mb"] * 8.0, rel=1e-2)
    assert long_p["kv_transfer_breakdown"]["wire_transfer_ms"] > short_p["kv_transfer_breakdown"]["wire_transfer_ms"] * 7.5


def test_higher_prefix_cache_reduces_kv_transfer_payload():
    cold = compute_disaggregated_cluster("H100_80", "LLAMA33_70B", total_gpus=8, prefill_gpus=3, prefix_cache_ratio=0.0)
    warm = compute_disaggregated_cluster("H100_80", "LLAMA33_70B", total_gpus=8, prefill_gpus=3, prefix_cache_ratio=0.50)
    assert warm["kv_transfer_mb"] == pytest.approx(cold["kv_transfer_mb"] * 0.5, rel=1e-2)


def test_fp8_kv_precision_halves_kv_transfer_payload_vs_fp16():
    fp16 = compute_disaggregated_cluster("H100_80", "LLAMA33_70B", total_gpus=8, prefill_gpus=3, kv_precision="FP16")
    fp8 = compute_disaggregated_cluster("H100_80", "LLAMA33_70B", total_gpus=8, prefill_gpus=3, kv_precision="FP8_E4M3")
    assert fp8["kv_transfer_mb"] == pytest.approx(fp16["kv_transfer_mb"] * 0.5, rel=1e-2)


def test_split_sweep_covers_every_valid_split_for_8_gpus():
    res = compute_disaggregated_cluster("H100_80", "QWEN3_32B", total_gpus=8, prefill_gpus=3)
    assert len(res["split_sweep"]) == 7
    assert [s["prefill_gpus"] for s in res["split_sweep"]] == [1, 2, 3, 4, 5, 6, 7]
    assert all(s["prefill_gpus"] + s["decode_gpus"] == 8 for s in res["split_sweep"])


def test_large_cluster_32_gpus_sweep_contains_selected_and_optimal_split():
    res = compute_disaggregated_cluster("H200_141", "DEEPSEEK_R1_671B", total_gpus=32, prefill_gpus=10, weight_precision="FP8")
    p_values = [s["prefill_gpus"] for s in res["split_sweep"]]
    assert 10 in p_values
    assert res["optimal_prefill_gpus"] in p_values
    assert res["optimal_prefill_gpus"] + res["optimal_decode_gpus"] == 32


def test_optimal_split_maximizes_goodput_among_non_oom_splits():
    res = compute_disaggregated_cluster("H100_80", "QWEN3_32B", total_gpus=8, prefill_gpus=1)
    valid = [s for s in res["split_sweep"] if not s["prefill_pool_oom"] and not s["decode_pool_oom"]]
    best = max(valid, key=lambda s: s["disagg_goodput_rps"])
    assert res["optimal_prefill_gpus"] == best["prefill_gpus"]
    assert res["optimal_decode_gpus"] == best["decode_gpus"]


def test_undersized_prefill_pool_flags_prefill_oom():
    # DeepSeek-R1 671B FP8 requires ~698 GB weights -> 1x H100 (80GB) prefill pool is strictly OOM
    res = compute_disaggregated_cluster("H100_80", "DEEPSEEK_R1_671B", total_gpus=16, prefill_gpus=1, weight_precision="FP8")
    assert res["prefill_pool_oom"] is True
    assert res["bottleneck_pool"] == "PREFILL_OOM"
    assert res["disagg_goodput_rps"] == 0.0


def test_extreme_splits_shift_bottleneck_between_prefill_and_decode():
    prefill_heavy = compute_disaggregated_cluster("H100_80", "QWEN3_32B", total_gpus=8, prefill_gpus=7, prompt_tokens=1024, output_tokens=1024)
    decode_heavy = compute_disaggregated_cluster("H100_80", "QWEN3_32B", total_gpus=8, prefill_gpus=1, prompt_tokens=8192, output_tokens=128)
    assert prefill_heavy["bottleneck_pool"] == "DECODE_BOUND"
    assert decode_heavy["bottleneck_pool"] == "PREFILL_BOUND"


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"total_gpus": 1, "prefill_gpus": 1}, "total_gpus"),
        ({"total_gpus": 8, "prefill_gpus": 0}, "prefill_gpus"),
        ({"total_gpus": 8, "prefill_gpus": 8}, "prefill_gpus"),
        ({"gpu_id": "BAD_GPU"}, "Unknown GPU"),
        ({"model_id": "BAD_MODEL"}, "Unknown model"),
        ({"interconnect": "PCIe_GEN2"}, "Unknown interconnect"),
    ],
)
def test_disaggregated_validation_rejects_invalid_inputs(kwargs, match):
    with pytest.raises(ValueError, match=match):
        compute_disaggregated_cluster(**kwargs)
