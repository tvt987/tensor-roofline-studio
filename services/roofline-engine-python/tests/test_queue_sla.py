import pytest

from app.physics import compute_queue_sla_analysis


def test_b200_nvfp4_stable_healthy_under_12_rps():
    res = compute_queue_sla_analysis(
        gpu_id="B200_192",
        model_id="LLAMA33_70B",
        tensor_parallel=2,
        weight_precision="NVFP4",
        arrival_rps=12.0,
        ttft_sla_ms=500.0,
        tpot_sla_ms=35.0,
    )
    assert res["stable"] is True
    assert res["saturated"] is False
    assert res["rho"] < 0.70
    assert res["sla_pass"] is True
    assert res["alarm_state"] == "HEALTHY"
    assert res["nvfp4_native"] is True


def test_queue_wait_percentiles_are_monotonically_non_decreasing():
    res = compute_queue_sla_analysis(
        gpu_id="B200_192", model_id="LLAMA33_70B", tensor_parallel=2, weight_precision="NVFP4", arrival_rps=18.0
    )
    assert res["stable"] is True
    assert 0.0 <= res["p50_queue_wait_ms"] <= res["p95_queue_wait_ms"] <= res["p99_queue_wait_ms"]


def test_ttft_and_tpot_percentiles_are_strictly_ordered():
    res = compute_queue_sla_analysis(
        gpu_id="H100_80", model_id="QWEN3_32B", tensor_parallel=2, weight_precision="FP8", arrival_rps=6.0
    )
    assert res["stable"] is True
    assert res["p50_ttft_ms"] <= res["p95_ttft_ms"] <= res["p99_ttft_ms"]
    assert res["p50_tpot_ms"] <= res["p95_tpot_ms"] <= res["p99_tpot_ms"]


def test_pollaczek_khinchine_wait_grows_monotonically_with_arrival_rps():
    low = compute_queue_sla_analysis("B200_192", "LLAMA33_70B", tensor_parallel=2, weight_precision="NVFP4", arrival_rps=4.0)
    mid = compute_queue_sla_analysis("B200_192", "LLAMA33_70B", tensor_parallel=2, weight_precision="NVFP4", arrival_rps=14.0)
    high = compute_queue_sla_analysis("B200_192", "LLAMA33_70B", tensor_parallel=2, weight_precision="NVFP4", arrival_rps=22.0)

    assert low["rho"] < mid["rho"] < high["rho"] < 1.0
    assert low["mean_queue_wait_ms"] < mid["mean_queue_wait_ms"] < high["mean_queue_wait_ms"]
    assert low["p99_ttft_ms"] < mid["p99_ttft_ms"] < high["p99_ttft_ms"]


def test_queue_saturation_when_arrival_exceeds_service_rate():
    base = compute_queue_sla_analysis("H100_80", "QWEN3_32B", tensor_parallel=1, weight_precision="FP8", arrival_rps=2.0)
    overload = compute_queue_sla_analysis(
        "H100_80", "QWEN3_32B", tensor_parallel=1, weight_precision="FP8", arrival_rps=base["service_rate_mu"] * 1.25
    )
    assert overload["stable"] is False
    assert overload["saturated"] is True
    assert overload["rho"] >= 1.0
    assert overload["sla_pass"] is False
    assert overload["overall_sla_attainment_pct"] == 0.0
    assert overload["alarm_state"] == "QUEUE_SATURATION"
    assert overload["p99_ttft_ms"] < 1e6  # Strictly finite JSON-safe value


def test_oom_collapse_returns_deterministic_alarm_and_zero_mu():
    res = compute_queue_sla_analysis(
        gpu_id="RTX_4090", model_id="LLAMA33_70B", tensor_parallel=1, weight_precision="FP16", arrival_rps=1.0
    )
    assert res["alarm_state"] == "OOM_COLLAPSE"
    assert res["service_rate_mu"] == 0.0
    assert res["stable"] is False
    assert res["sla_pass"] is False


def test_higher_service_cv_increases_queueing_delay():
    det = compute_queue_sla_analysis("B200_192", "LLAMA33_70B", tensor_parallel=2, weight_precision="NVFP4", arrival_rps=16.0, service_cv=0.15)
    bursty = compute_queue_sla_analysis("B200_192", "LLAMA33_70B", tensor_parallel=2, weight_precision="NVFP4", arrival_rps=16.0, service_cv=1.80)
    assert bursty["mean_queue_wait_ms"] > det["mean_queue_wait_ms"] * 2.5
    assert bursty["p99_queue_wait_ms"] > det["p99_queue_wait_ms"] * 2.5


def test_median_queue_wait_zero_below_half_utilization_and_positive_above():
    low = compute_queue_sla_analysis("B200_192", "LLAMA33_70B", tensor_parallel=2, weight_precision="NVFP4", arrival_rps=8.0)
    high = compute_queue_sla_analysis("B200_192", "LLAMA33_70B", tensor_parallel=2, weight_precision="NVFP4", arrival_rps=18.0)
    assert low["rho"] < 0.50
    assert low["p50_queue_wait_ms"] == 0.0
    assert high["rho"] > 0.50
    assert high["p50_queue_wait_ms"] > 0.0


def test_ttft_sla_attainment_increases_with_looser_sla_budget():
    tight = compute_queue_sla_analysis("B200_192", "LLAMA33_70B", tensor_parallel=2, weight_precision="NVFP4", arrival_rps=21.0, ttft_sla_ms=250.0)
    loose = compute_queue_sla_analysis("B200_192", "LLAMA33_70B", tensor_parallel=2, weight_precision="NVFP4", arrival_rps=21.0, ttft_sla_ms=3000.0)
    assert loose["ttft_sla_attainment_pct"] >= tight["ttft_sla_attainment_pct"]


def test_tpot_sla_breach_detected_on_low_bandwidth_gpu():
    res = compute_queue_sla_analysis(
        gpu_id="L40S",
        model_id="QWEN3_32B",
        tensor_parallel=1,
        weight_precision="FP8",
        arrival_rps=0.5,
        speculative_k=0,
        tpot_sla_ms=20.0,
    )
    assert res["p95_tpot_ms"] > 20.0
    assert res["sla_pass"] is False
    assert res["alarm_state"] == "SLA_BREACH"


def test_max_sustainable_rps_equals_85_percent_of_mu():
    res = compute_queue_sla_analysis("B200_192", "LLAMA33_70B", tensor_parallel=2, weight_precision="NVFP4", arrival_rps=10.0)
    assert res["max_sustainable_rps"] == pytest.approx(res["service_rate_mu"] * 0.85, abs=0.02)


def test_hockey_stick_curve_has_14_monotonic_asymptote_points():
    res = compute_queue_sla_analysis("B200_192", "LLAMA33_70B", tensor_parallel=2, weight_precision="NVFP4", arrival_rps=12.0)
    curve = res["hockey_stick_curve"]
    assert len(curve) == 14
    for i in range(1, len(curve)):
        assert curve[i]["rho"] > curve[i - 1]["rho"]
        assert curve[i]["arrival_rps"] > curve[i - 1]["arrival_rps"]
        assert curve[i]["p99_ttft_ms"] >= curve[i - 1]["p99_ttft_ms"]
    # Hockey stick blow-up near rho=0.985 vs rho=0.10
    assert curve[-1]["p99_ttft_ms"] > curve[0]["p99_ttft_ms"] * 10.0


def test_precision_matrix_contains_all_four_precisions_in_canonical_order():
    res = compute_queue_sla_analysis("B200_192", "LLAMA33_70B", tensor_parallel=2, weight_precision="NVFP4", arrival_rps=12.0)
    precs = [row["weight_precision"] for row in res["precision_matrix"]]
    assert precs == ["FP16", "FP8", "INT4_AWQ", "NVFP4"]
    bytes_map = {row["weight_precision"]: row["bytes_per_param"] for row in res["precision_matrix"]}
    assert bytes_map == {"FP16": 2.0, "FP8": 1.0, "INT4_AWQ": 0.56, "NVFP4": 0.52}


def test_blackwell_nvfp4_rescues_saturated_fp16_and_fp8_queue():
    res = compute_queue_sla_analysis(
        gpu_id="B200_192", model_id="LLAMA33_70B", tensor_parallel=2, weight_precision="NVFP4", arrival_rps=12.0
    )
    by_prec = {row["weight_precision"]: row for row in res["precision_matrix"]}
    assert by_prec["NVFP4"]["service_rate_mu"] > by_prec["FP8"]["service_rate_mu"] > by_prec["FP16"]["service_rate_mu"]
    assert by_prec["FP16"]["sla_pass"] is False
    assert by_prec["FP8"]["sla_pass"] is False
    assert by_prec["NVFP4"]["sla_pass"] is True
    assert by_prec["NVFP4"]["nvfp4_native"] is True


def test_speculative_decoding_increases_service_rate_mu_and_lowers_rho():
    no_spec = compute_queue_sla_analysis("H200_141", "QWEN3_32B", tensor_parallel=1, weight_precision="FP8", arrival_rps=4.0, speculative_k=0)
    with_spec = compute_queue_sla_analysis("H200_141", "QWEN3_32B", tensor_parallel=1, weight_precision="FP8", arrival_rps=4.0, speculative_k=5, speculative_alpha=0.80)
    assert with_spec["service_rate_mu"] > no_spec["service_rate_mu"]
    assert with_spec["rho"] < no_spec["rho"]


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"arrival_rps": 0.0}, "arrival_rps"),
        ({"arrival_rps": -5.0}, "arrival_rps"),
        ({"ttft_sla_ms": 0.0}, "SLA"),
        ({"tpot_sla_ms": -1.0}, "SLA"),
        ({"gpu_id": "NO_GPU"}, "Unknown GPU"),
        ({"model_id": "NO_MODEL"}, "Unknown model"),
    ],
)
def test_queue_sla_validation_rejects_invalid_inputs(kwargs, match):
    with pytest.raises(ValueError, match=match):
        compute_queue_sla_analysis(**kwargs)
