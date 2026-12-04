from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
REPO_ROOT = Path(__file__).resolve().parents[3]


def test_health_endpoint_v3():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["version"] == "3.0.0"
    assert len(body["gpus"]) == 6
    assert len(body["models"]) == 5
    assert "NVFP4" in body["weight_precisions"]
    assert "NVLINK_5" in body["interconnects"]


def test_roofline_endpoint_h200_and_b200_nvfp4():
    r1 = client.post("/api/v1/roofline", json={"gpu_id": "H200_141", "model_id": "LLAMA33_70B", "tensor_parallel": 1})
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["oom"] is False
    assert b1["throughput_tok_s"] > 0

    r2 = client.post(
        "/api/v1/roofline",
        json={"gpu_id": "B200_192", "model_id": "LLAMA33_70B", "tensor_parallel": 2, "weight_precision": "NVFP4"},
    )
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["nvfp4_native"] is True
    assert "--quantization modelopt_fp4" in b2["vllm_command"]


def test_roofline_endpoint_error_handling():
    r_bad_gpu = client.post("/api/v1/roofline", json={"gpu_id": "NON_EXISTENT", "model_id": "QWEN3_32B"})
    assert r_bad_gpu.status_code == 400

    r_bad_tp = client.post("/api/v1/roofline", json={"gpu_id": "H100_80", "model_id": "QWEN3_32B", "tensor_parallel": 16})
    assert r_bad_tp.status_code == 422


def test_paged_blocks_endpoint_both_modes():
    r_paged = client.get("/api/v1/paged-blocks?total_blocks=128&active_sequences=18&paged_attention=true")
    assert r_paged.status_code == 200
    assert r_paged.json()["placed_sequences"] == 18
    assert r_paged.json()["fragmentation_pct"] == 0.0

    r_naive = client.get("/api/v1/paged-blocks?total_blocks=128&active_sequences=18&paged_attention=false")
    assert r_naive.status_code == 200
    assert r_naive.json()["fragmentation_pct"] > 30.0


def test_disaggregated_cluster_endpoint_happy_path():
    r = client.post(
        "/api/v1/cluster/disaggregated",
        json={
            "gpu_id": "H100_80",
            "model_id": "LLAMA33_70B",
            "total_gpus": 8,
            "prefill_gpus": 3,
            "interconnect": "NVLINK_5",
            "prompt_tokens": 4096,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["decode_gpus"] == 5
    assert 45.0 <= body["p99_tpot_reduction_pct"] <= 65.0
    assert body["nvlink5_vs_ib_speedup"] > 15.0
    assert len(body["interconnect_comparison"]) == 4
    assert len(body["split_sweep"]) == 7


def test_disaggregated_cluster_endpoint_rejects_invalid_split():
    r = client.post(
        "/api/v1/cluster/disaggregated",
        json={"gpu_id": "H100_80", "model_id": "LLAMA33_70B", "total_gpus": 8, "prefill_gpus": 8},
    )
    assert r.status_code == 400


def test_queue_sla_endpoint_happy_path():
    r = client.post(
        "/api/v1/cluster/queue-sla",
        json={
            "gpu_id": "B200_192",
            "model_id": "LLAMA33_70B",
            "tensor_parallel": 2,
            "weight_precision": "NVFP4",
            "arrival_rps": 12.0,
            "ttft_sla_ms": 500.0,
            "tpot_sla_ms": 35.0,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["stable"] is True
    assert body["sla_pass"] is True
    assert body["alarm_state"] == "HEALTHY"
    assert len(body["hockey_stick_curve"]) == 14
    assert len(body["precision_matrix"]) == 4


def test_queue_sla_endpoint_rejects_bad_inputs():
    r_zero = client.post("/api/v1/cluster/queue-sla", json={"arrival_rps": 0.0})
    assert r_zero.status_code == 422

    r_model = client.post("/api/v1/cluster/queue-sla", json={"model_id": "UNKNOWN_MODEL", "arrival_rps": 5.0})
    assert r_model.status_code == 400


def test_fastapi_openapi_schema_exposes_all_v3_routes():
    schema = app.openapi()
    assert schema["info"]["version"] == "3.0.0"
    paths = set(schema["paths"].keys())
    assert {
        "/health",
        "/api/v1/roofline",
        "/api/v1/paged-blocks",
        "/api/v1/cluster/disaggregated",
        "/api/v1/cluster/queue-sla",
    }.issubset(paths)


def test_repo_openapi_and_docker_artifacts_exist():
    openapi_file = REPO_ROOT / "openapi" / "openapi.yaml"
    compose_file = REPO_ROOT / "docker-compose.yml"
    dockerfile = REPO_ROOT / "services" / "roofline-engine-python" / "Dockerfile"
    assert openapi_file.exists()
    assert compose_file.exists()
    assert dockerfile.exists()

    spec_text = openapi_file.read_text(encoding="utf-8")
    assert "openapi: 3.1.0" in spec_text
    assert "version: 3.0.0" in spec_text
    assert "/api/v1/cluster/disaggregated:" in spec_text
    assert "/api/v1/cluster/queue-sla:" in spec_text
