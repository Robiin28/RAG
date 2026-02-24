from __future__ import annotations

from datetime import date
from typing import Any, Dict

from fastapi import FastAPI

from .config import settings
from .router import ModelRouter
from .schemas import (
    EvidenceCheckRequest,
    EvidenceCheckResponse,
    FastAnalyzeRequest,
    FastAnalyzeResponse,
    GenerateRequest,
    GenerateResponse,
)


app = FastAPI(title="Insurance Gateway B - LLM Service", version="1.0.0")
router = ModelRouter()


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok", "service": "gateway_b", "date": str(date.today())}


@app.get("/models")
async def models() -> Dict[str, str]:
    return {
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "llm_base_url": settings.llm_base_url,
        "fast_model": router.fast_model,
        "strong_model": router.strong_model,
    }


@app.post("/fast/analyze", response_model=FastAnalyzeResponse)
async def fast_analyze(payload: FastAnalyzeRequest) -> Any:
    return router.analyze(payload.question, payload.context)


@app.post("/fast/evidence", response_model=EvidenceCheckResponse)
async def fast_evidence(payload: EvidenceCheckRequest) -> Any:
    return router.evidence_check(payload.question, payload.context)


@app.post("/generate", response_model=GenerateResponse)
async def generate(payload: GenerateRequest) -> Any:
    return {"answer": router.generate(payload)}
