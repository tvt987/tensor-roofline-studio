"""FastAPI router exposing tensor-core physics primitives.

Wire into app/main.py with:
    from app.tensor_core_router import router as tensor_core_router
    app.include_router(tensor_core_router)
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.tensor_core_physics import (
    TENSOR_GPU_SPECS,
    attainable_tflops,
    cost_per_million_tokens_usd,
    flash_attention_io,
    kv_cache_bytes,
    moe_footprint,
    paged_attention_waste,
    ridge_point,
    roofline_regime,
    speculative_expected_tokens,
    tp_pp_weight_bytes_per_gpu,
    zero_memory_per_gpu_bytes,
)

router = APIRouter(prefix="/api/v1/tensor-core", tags=["tensor-core"])


def _guard(fn: Callable[[], Any]) -> Any:
    try:
        return fn()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


class RooflinePointRequest(BaseModel):
    ai: float = Field(..., ge=0)
    peak_tflops: float = Field(..., gt=0)
    peak_bw_tbs: float = Field(..., gt=0)


class KvCacheRequest(BaseModel):
    n_layers: int = Field(..., ge=1)
    n_kv_heads: int = Field(..., ge=1)
    d_head: int = Field(..., ge=1)
    seq_len: int = Field(..., ge=0)
    batch: int = Field(..., ge=1)
    bytes_per_elem: float = Field(..., gt=0)


class FlashAttentionRequest(BaseModel):
    seq_len: int = Field(..., ge=1)
    d_head: int = Field(..., ge=1)
    sram_bytes: float = Field(228 * 1024, gt=0)
    bytes_per_elem: float = Field(2, gt=0)


class ZeroRequest(BaseModel):
    params_b: float = Field(..., ge=0)
    n_gpus: int = Field(..., ge=1)
    optimizer_k: float = Field(12, ge=0)


class TpPpRequest(BaseModel):
    params_b: float = Field(..., ge=0)
    bytes_per_param: float = Field(..., gt=0)
    tp: int = Field(1, ge=1)
    pp: int = Field(1, ge=1)


class MoeRequest(BaseModel):
    total_params_b: float = Field(..., gt=0)
    active_params_b: float = Field(..., ge=0)
    bytes_per_param: float = Field(..., gt=0)


class PagedWasteRequest(BaseModel):
    seq_lens: List[int] = Field(..., min_length=1)
    block_size: int = Field(16, ge=1)
    reserved_max_len: int = Field(..., ge=1)


class SpeculativeCostRequest(BaseModel):
    alpha: float = Field(..., ge=0, le=1)
    k: int = Field(..., ge=0)
    gpu_hourly_usd: float = Field(..., ge=0)
    n_gpus: int = Field(1, ge=1)
    tokens_per_sec: float = Field(..., gt=0)


@router.get("/gpu-specs")
def gpu_specs() -> Dict[str, Any]:
    return TENSOR_GPU_SPECS


@router.post("/roofline")
def roofline_point(req: RooflinePointRequest) -> Dict[str, Any]:
    return _guard(
        lambda: {
            "ridge_point": ridge_point(req.peak_tflops, req.peak_bw_tbs),
            "attainable_tflops": attainable_tflops(req.ai, req.peak_tflops, req.peak_bw_tbs),
            "regime": roofline_regime(req.ai, req.peak_tflops, req.peak_bw_tbs),
        }
    )


@router.post("/kv-cache")
def kv_cache(req: KvCacheRequest) -> Dict[str, float]:
    return _guard(lambda: {"kv_cache_bytes": kv_cache_bytes(**req.model_dump())})


@router.post("/flash-attention-io")
def flash_io(req: FlashAttentionRequest) -> Dict[str, float]:
    return _guard(lambda: flash_attention_io(**req.model_dump()))


@router.post("/zero-memory")
def zero_memory(req: ZeroRequest) -> Dict[str, Any]:
    def run() -> Dict[str, Any]:
        stages = {
            str(s): zero_memory_per_gpu_bytes(
                params_b=req.params_b, n_gpus=req.n_gpus, stage=s, optimizer_k=req.optimizer_k
            )
            for s in (0, 1, 2, 3)
        }
        return {"bytes_per_gpu_by_stage": stages}

    return _guard(run)


@router.post("/tp-pp-weights")
def tp_pp(req: TpPpRequest) -> Dict[str, float]:
    return _guard(lambda: {"weight_bytes_per_gpu": tp_pp_weight_bytes_per_gpu(**req.model_dump())})


@router.post("/moe-footprint")
def moe(req: MoeRequest) -> Dict[str, float]:
    return _guard(lambda: moe_footprint(**req.model_dump()))


@router.post("/paged-waste")
def paged_waste(req: PagedWasteRequest) -> Dict[str, float]:
    return _guard(lambda: paged_attention_waste(**req.model_dump()))


@router.post("/speculative-cost")
def speculative_cost(req: SpeculativeCostRequest) -> Dict[str, float]:
    def run() -> Dict[str, float]:
        expected = speculative_expected_tokens(req.alpha, req.k)
        effective_tps = req.tokens_per_sec * expected
        return {
            "expected_tokens_per_step": expected,
            "effective_tokens_per_sec": effective_tps,
            "baseline_cost_per_million_usd": cost_per_million_tokens_usd(
                req.gpu_hourly_usd, req.n_gpus, req.tokens_per_sec
            ),
            "speculative_cost_per_million_usd": cost_per_million_tokens_usd(
                req.gpu_hourly_usd, req.n_gpus, effective_tps
            ),
        }

    return _guard(run)
