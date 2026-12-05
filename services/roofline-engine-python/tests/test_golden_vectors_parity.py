"""Golden-vector parity: Python reference vs tests/golden_vectors.json.

The same JSON drives the Vitest suite in
web/roofline-studio/src/engines/__tests__/goldenVectorsParity.test.ts, which
guarantees 1:1 numerical parity between the two runtimes.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from app.tensor_core_physics import (
    TENSOR_GPU_SPECS,
    cost_per_million_tokens_usd,
    evaluate_golden,
    flash_attention_io,
    kv_cache_bytes,
    paged_attention_waste,
    speculative_expected_tokens,
    zero_memory_per_gpu_bytes,
)

GOLDEN_PATH = (Path(__file__).resolve().parent / "../../../tests/golden_vectors.json").resolve()
GOLDEN = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
REL_TOL = GOLDEN["tolerance"]["relative"]
ABS_TOL = GOLDEN["tolerance"]["absolute"]
VECTORS = GOLDEN["vectors"]
VALUE_VECTORS = [v for v in VECTORS if not v.get("expectError")]
ERROR_VECTORS = [v for v in VECTORS if v.get("expectError")]


def _assert_close(actual: Any, expected: Any, path: str) -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: expected object"
        assert set(actual) == set(expected), f"{path}: key mismatch {set(actual) ^ set(expected)}"
        for key in expected:
            _assert_close(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, str):
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"
    else:
        assert isinstance(actual, (int, float)) and not isinstance(actual, bool), f"{path}: not numeric"
        assert math.isfinite(actual), f"{path}: non-finite"
        assert math.isclose(actual, expected, rel_tol=REL_TOL, abs_tol=ABS_TOL), (
            f"{path}: {actual!r} != {expected!r}"
        )


def test_golden_file_is_utf8_without_bom() -> None:
    raw = GOLDEN_PATH.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    raw.decode("utf-8")


def test_golden_vector_count_and_unique_ids() -> None:
    ids = [v["id"] for v in VECTORS]
    assert len(ids) >= 100
    assert len(ids) == len(set(ids))


def test_gpu_specs_match_golden_json() -> None:
    assert GOLDEN["gpuSpecs"] == TENSOR_GPU_SPECS
    assert TENSOR_GPU_SPECS["H100_SXM"]["peakTflopsFp4"] is None
    assert TENSOR_GPU_SPECS["B200"]["peakTflopsFp4"] == 9000


@pytest.mark.parametrize("vector", VALUE_VECTORS, ids=[v["id"] for v in VALUE_VECTORS])
def test_golden_vector_value(vector: dict) -> None:
    actual = evaluate_golden(vector["fn"], vector["args"])
    _assert_close(actual, vector["expected"], vector["id"])


@pytest.mark.parametrize("vector", ERROR_VECTORS, ids=[v["id"] for v in ERROR_VECTORS])
def test_golden_vector_rejects_invalid_input(vector: dict) -> None:
    with pytest.raises(ValueError):
        evaluate_golden(vector["fn"], vector["args"])


# ---------------------------------------------------------------------------
# Paper anchors (independent of the generator, guard against silent drift)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "stage,expected_gb",
    [(0, 120.0), (1, 31.40625), (2, 16.640625), (3, 1.875)],
)
def test_zero_paper_table(stage: int, expected_gb: float) -> None:
    got = zero_memory_per_gpu_bytes(params_b=7.5, n_gpus=64, stage=stage) / 1e9
    assert math.isclose(got, expected_gb, rel_tol=1e-12)


def test_llama3_70b_kv_cache_per_token_is_320_kib_fp16() -> None:
    per_token = kv_cache_bytes(n_layers=80, n_kv_heads=8, d_head=128, seq_len=1, batch=1, bytes_per_elem=2)
    assert per_token == 327680


def test_paged_attention_canonical_case() -> None:
    out = paged_attention_waste(seq_lens=[512, 1024, 768, 816], block_size=16, reserved_max_len=2048)
    assert out["pagedWastePct"] == 0.0
    assert 61.0 < out["contiguousWastePct"] < 63.0


def test_flash_attention_saves_io_on_h100() -> None:
    out = flash_attention_io(seq_len=4096, d_head=128, sram_bytes=228 * 1024, bytes_per_elem=2)
    assert out["flashBytes"] < out["naiveBytes"]
    assert out["savingsRatio"] > 3


def test_speculative_alpha_one_and_zero() -> None:
    assert speculative_expected_tokens(1, 4) == 5
    assert speculative_expected_tokens(0, 4) == 1


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0, True, "3"])
def test_cost_rejects_non_finite_and_negative(bad: Any) -> None:
    with pytest.raises(ValueError):
        cost_per_million_tokens_usd(bad, 1, 1000)
