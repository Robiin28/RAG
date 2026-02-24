from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel


class PolicyResponse(BaseModel):
    policy_id: str
    policy_status: str
    start_date: str
    end_date: str
    premium_status: str
    coverage_limits: Dict[str, float]
    deductible: float
    waiting_period_days: int
    exclusions: List[str]
    version: int
    effective_date: str


class ClaimResponse(BaseModel):
    claim_id: str
    policy_id: str
    claim_status: str
    incident_date: str
    reported_date: str
    assigned_agent: str
    notes_summary: str
    incident_type: str


class CustomerPoliciesResponse(BaseModel):
    user_id: str
    policies: List[PolicyResponse]


class AccessCheckResponse(BaseModel):
    allowed: bool
    reason: str

