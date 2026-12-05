from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.physics import (
    GPU_CATALOG,
    INTERCONNECT_CATALOG,
    MODEL_CATALOG,
    InterconnectType,
    KvPrecision,
    WeightPrecision,
    allocate_paged_blocks,
    compute_disaggregated_cluster,
    compute_queue_sla_analysis,
    compute_roofline_analysis,
)
from app.tensor_core_router import router as tensor_core_router

app = FastAPI(
    title="Tensor Roofline Studio API",
    version="3.0.0",
    description=(
        "vLLM PagedAttention, FlashAttention-3 SRAM Tiling, ZeRO-1/2/3 Memory, Speculative Decoding, "
        "Disaggregated Prefill-Decode (DistServe / Splitwise), Continuous Batching M/G/1 Queueing SLA & Blackwell NVFP4 GPU Roofline Physics Engine"
    ),
)
app.include_router(tensor_core_router)


class RooflineRequest(BaseModel):
    gpu_id: str = "H100_80"
    model_id: str = "LLAMA33_70B"
    tensor_parallel: int = Field(default=2, ge=1, le=8)
    weight_precision: WeightPrecision = "FP8"
    kv_precision: KvPrecision = "FP8_E4M3"
    batch_size: int = Field(default=32, ge=1, le=512)
    prompt_tokens: int = Field(default=2048, ge=64, le=131072)
    output_tokens: int = Field(default=512, ge=16, le=16384)
    paged_attention: bool = True
    prefix_cache_ratio: float = Field(default=0.35, ge=0.0, le=0.85)
    speculative_k: int = Field(default=4, ge=0, le=8)
    speculative_alpha: float = Field(default=0.72, ge=0.0, le=0.96)


class DisaggregatedClusterRequest(BaseModel):
    gpu_id: str = "H100_80"
    model_id: str = "LLAMA33_70B"
    total_gpus: int = Field(default=8, ge=2, le=64)
    prefill_gpus: int = Field(default=3, ge=1, le=63)
    weight_precision: WeightPrecision = "FP8"
    kv_precision: KvPrecision = "FP8_E4M3"
    interconnect: InterconnectType = "NVLINK_5"
    batch_size: int = Field(default=32, ge=1, le=512)
    prompt_tokens: int = Field(default=4096, ge=64, le=131072)
    output_tokens: int = Field(default=512, ge=16, le=16384)
    prefix_cache_ratio: float = Field(default=0.35, ge=0.0, le=0.85)


class QueueSlaRequest(BaseModel):
    gpu_id: str = "B200_192"
    model_id: str = "LLAMA33_70B"
    tensor_parallel: int = Field(default=2, ge=1, le=8)
    weight_precision: WeightPrecision = "NVFP4"
    kv_precision: KvPrecision = "FP8_E4M3"
    arrival_rps: float = Field(default=12.0, gt=0.0, le=500.0)
    prompt_tokens: int = Field(default=2048, ge=64, le=131072)
    output_tokens: int = Field(default=512, ge=16, le=16384)
    max_batch_size: int = Field(default=64, ge=1, le=512)
    paged_attention: bool = True
    prefix_cache_ratio: float = Field(default=0.35, ge=0.0, le=0.85)
    speculative_k: int = Field(default=4, ge=0, le=8)
    speculative_alpha: float = Field(default=0.72, ge=0.0, le=0.96)
    ttft_sla_ms: float = Field(default=500.0, gt=10.0, le=30000.0)
    tpot_sla_ms: float = Field(default=35.0, gt=1.0, le=500.0)
    service_cv: float = Field(default=0.85, ge=0.1, le=2.5)


@app.get("/health")
def health() -> dict:
    return {
        "service": "tensor-roofline-studio",
        "version": "3.0.0",
        "status": "ok",
        "gpus": list(GPU_CATALOG.keys()),
        "models": list(MODEL_CATALOG.keys()),
        "interconnects": list(INTERCONNECT_CATALOG.keys()),
        "weight_precisions": ["FP16", "FP8", "INT4_AWQ", "NVFP4"],
    }


@app.post("/api/v1/roofline")
def roofline(req: RooflineRequest) -> dict:
    try:
        return compute_roofline_analysis(**req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/v1/paged-blocks")
def paged_blocks(
    total_blocks: int = 128,
    active_sequences: int = 16,
    tokens_per_seq: int = 96,
    paged_attention: bool = True,
) -> dict:
    return allocate_paged_blocks(total_blocks, active_sequences, tokens_per_seq, paged_attention)


@app.post("/api/v1/cluster/disaggregated")
def cluster_disaggregated(req: DisaggregatedClusterRequest) -> dict:
    try:
        return compute_disaggregated_cluster(**req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/cluster/queue-sla")
def cluster_queue_sla(req: QueueSlaRequest) -> dict:
    try:
        return compute_queue_sla_analysis(**req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
