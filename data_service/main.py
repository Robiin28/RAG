from __future__ import annotations

from datetime import date
from typing import Dict, Optional

from fastapi import FastAPI, HTTPException, Query

from .db import check_access, get_claim, get_customer_policies, get_policy, init_db
from .schemas import AccessCheckResponse, ClaimResponse, CustomerPoliciesResponse, PolicyResponse
from .seed import seed_if_empty


app = FastAPI(title="Insurance Policy/Claims Data Service", version="1.0.0")


@app.on_event("startup")
def startup() -> None:
    init_db()
    seed_if_empty()


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok", "service": "data_service", "date": str(date.today())}


@app.get("/policy/{policy_id}", response_model=PolicyResponse)
async def policy(policy_id: str):
    row = get_policy(policy_id)
    if not row:
        raise HTTPException(status_code=404, detail="Policy not found.")
    return row


@app.get("/claim/{claim_id}", response_model=ClaimResponse)
async def claim(claim_id: str):
    row = get_claim(claim_id)
    if not row:
        raise HTTPException(status_code=404, detail="Claim not found.")
    return row


@app.get("/customer/{user_id}/policies", response_model=CustomerPoliciesResponse)
async def customer_policies(user_id: str):
    return {"user_id": user_id, "policies": get_customer_policies(user_id)}


@app.get("/auth/access", response_model=AccessCheckResponse)
async def auth_access(
    user_id: str = Query(...),
    policy_id: Optional[str] = Query(default=None),
    claim_id: Optional[str] = Query(default=None),
):
    return check_access(user_id=user_id, policy_id=policy_id, claim_id=claim_id)

