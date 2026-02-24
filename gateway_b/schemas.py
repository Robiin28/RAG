from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class FastAnalyzeRequest(BaseModel):
    question: str
    context: Dict[str, Any] = Field(default_factory=dict)


class FastAnalyzeResponse(BaseModel):
    intent: Literal["policy_qa", "claim_process", "claim_status", "eligibility_check", "general_insurance", "ambiguous"]
    entities: Dict[str, Any]
    duration_hours: Optional[int] = None
    cleaned_question: str
    expanded_queries: List[str]
    keywords: List[str]
    risk_level: Literal["low", "medium", "high"]
    topic: Optional[str] = None
    action: Optional[str] = None


class EvidenceCheckRequest(BaseModel):
    question: str
    context: str


class EvidenceCheckResponse(BaseModel):
    sufficient: bool
    reason: str


class GenerateRequest(BaseModel):
    mode: Literal["grounded", "general", "hybrid", "escalate"]
    question: str
    context: str = ""
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    rule_results: List[Dict[str, Any]] = Field(default_factory=list)
    actions_summary: List[Dict[str, Any]] = Field(default_factory=list)
    chat_history: List[Dict[str, str]] = Field(default_factory=list)
    normalized_query: Dict[str, Any] = Field(default_factory=dict)
    guidance: Optional[str] = None
    prompt_type: Optional[str] = None
    today: Optional[str] = None


class GenerateResponse(BaseModel):
    answer: str
