from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.physics import (
    GPU_CATALOG,
    MODEL_CATALOG,
    KvPrecision,
    WeightPrecision,
    allocate_paged_blocks,
    compute_roofline_analysis,
)

app = FastAPI(
    title="Tensor Roofline Studio API",
    version="1.0.0",
    description="vLLM PagedAttention, Speculative Decoding, FP8/AWQ KV-Cache & GPU Roofline Physics Engine",
)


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


@app.get("/health")
def health() -> dict:
    return {
        "service": "tensor-roofline-studio",
        "status": "ok",
        "gpus": list(GPU_CATALOG.keys()),
        "models": list(MODEL_CATALOG.keys()),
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
