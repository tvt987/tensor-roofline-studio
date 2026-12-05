"""API tests for app/tensor_core_router.py (mounted on an isolated FastAPI app)."""

from __future__ import annotations

import math

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.tensor_core_physics import TENSOR_GPU_SPECS
from app.tensor_core_router import router

_app = FastAPI()
_app.include_router(router)
client = TestClient(_app)
BASE = "/api/v1/tensor-core"


def test_gpu_specs() -> None:
    r = client.get(f"{BASE}/gpu-specs")
    assert r.status_code == 200
    assert r.json() == TENSOR_GPU_SPECS


def test_roofline_memory_bound_decode_on_h100() -> None:
    r = client.post(f"{BASE}/roofline", json={"ai": 1, "peak_tflops": 989, "peak_bw_tbs": 3.35})
    assert r.status_code == 200
    body = r.json()
    assert body["regime"] == "MEMORY_BOUND"
    assert math.isclose(body["attainable_tflops"], 3.35)


def test_zero_memory_reproduces_paper_table() -> None:
    r = client.post(f"{BASE}/zero-memory", json={"params_b": 7.5, "n_gpus": 64})
    assert r.status_code == 200
    stages = r.json()["bytes_per_gpu_by_stage"]
    got = [stages[str(s)] / 1e9 for s in range(4)]
    assert got == [120.0, 31.40625, 16.640625, 1.875]


def test_kv_cache_llama3_70b() -> None:
    payload = {"n_layers": 80, "n_kv_heads": 8, "d_head": 128, "seq_len": 8192, "batch": 1, "bytes_per_elem": 2}
    r = client.post(f"{BASE}/kv-cache", json=payload)
    assert r.status_code == 200
    assert r.json()["kv_cache_bytes"] == 327680 * 8192


def test_flash_attention_defaults_to_h100_sram() -> None:
    r = client.post(f"{BASE}/flash-attention-io", json={"seq_len": 4096, "d_head": 128})
    assert r.status_code == 200
    assert r.json()["savingsRatio"] > 3


def test_paged_waste_canonical() -> None:
    r = client.post(f"{BASE}/paged-waste", json={"seq_lens": [512, 1024, 768, 816], "reserved_max_len": 2048})
    assert r.status_code == 200
    assert r.json()["pagedWastePct"] == 0.0


def test_moe_and_tp_pp() -> None:
    r = client.post(f"{BASE}/moe-footprint", json={"total_params_b": 671, "active_params_b": 37, "bytes_per_param": 1})
    assert r.status_code == 200
    assert r.json()["flopsPerToken"] == 74e9
    r = client.post(f"{BASE}/tp-pp-weights", json={"params_b": 70, "bytes_per_param": 2, "tp": 8})
    assert r.status_code == 200
    assert r.json()["weight_bytes_per_gpu"] == 17.5e9


def test_speculative_cost_reduces_cost() -> None:
    payload = {"alpha": 0.8, "k": 4, "gpu_hourly_usd": 2.49, "n_gpus": 1, "tokens_per_sec": 2500}
    r = client.post(f"{BASE}/speculative-cost", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["speculative_cost_per_million_usd"] < body["baseline_cost_per_million_usd"]


def test_invalid_inputs_return_422() -> None:
    assert client.post(f"{BASE}/roofline", json={"ai": -1, "peak_tflops": 989, "peak_bw_tbs": 3.35}).status_code == 422
    r = client.post(f"{BASE}/paged-waste", json={"seq_lens": [4096], "reserved_max_len": 2048})
    assert r.status_code == 422
    r = client.post(f"{BASE}/moe-footprint", json={"total_params_b": 37, "active_params_b": 671, "bytes_per_param": 1})
    assert r.status_code == 422
