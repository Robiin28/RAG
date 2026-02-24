from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


ModeLiteral = Literal["grounded", "general", "hybrid", "escalate"]
RiskLiteral = Literal["low", "medium", "high"]


class AskContext(BaseModel):
    claim_id: Optional[str] = None
    policy_id: Optional[str] = None
    channel: Literal["chat", "email", "call"] = "chat"


class AskFilters(BaseModel):
    department: Literal["claims", "underwriting", "support"] = "claims"
    access_level: Literal["public", "internal", "restricted"] = "public"


class AskRequest(BaseModel):
    user_id: Optional[str] = None
    question: str
    context: AskContext = Field(default_factory=AskContext)
    filters: AskFilters = Field(default_factory=AskFilters)


class Citation(BaseModel):
    chunk_id: str
    source: str
    section: Optional[str] = None
    page: int = 0


class ActionTaken(BaseModel):
    type: Literal["tool_call", "rule_eval", "security", "retrieval", "rerank", "mode_decision"]
    name: str
    input: Dict[str, Any] = Field(default_factory=dict)
    result_summary: str


class AskResponse(BaseModel):
    mode: ModeLiteral
    answer: str
    citations: List[Citation]
    actions_taken: List[ActionTaken]
    confidence: float
    risk_level: RiskLiteral
    used_models: Dict[str, str]
    trace_id: str


class FeedbackRequest(BaseModel):
    trace_id: str
    user_id: Optional[str] = None
    verdict: Literal["correct", "incorrect", "partially_correct"]
    notes: Optional[str] = None


class ChatMessageRequest(BaseModel):
    session_id: Optional[str] = None
    user_id: Optional[str] = None
    message: str
    context: AskContext = Field(default_factory=AskContext)
    filters: AskFilters = Field(default_factory=AskFilters)


class ChatMessageResponse(BaseModel):
    session_id: str
    trace_id: str
    mode: ModeLiteral
    answer: str
    citations: List[Citation]
    confidence: float
    risk_level: RiskLiteral
    actions_taken: List[ActionTaken]
    follow_up_questions: List[str] = Field(default_factory=list)


class ReindexResponse(BaseModel):
    status: Literal["ok"]
    indexed_chunks: int
    index_path: str
