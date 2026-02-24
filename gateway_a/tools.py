from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import httpx


class DataServiceClient:
    def __init__(self, base_url: str, timeout: float = 8.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    async def _get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        url = f"{self.base_url}{path}"
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.get(url, params=params)
            if resp.status_code != 200:
                return None
            return resp.json()
        except Exception:
            return None

    async def get_policy(self, policy_id: str) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        data = await self._get(f"/policy/{policy_id}")
        summary = "not found" if not data else f"status={data.get('policy_status')} premium={data.get('premium_status')}"
        return data, {
            "type": "tool_call",
            "name": "get_policy",
            "input": {"policy_id": policy_id},
            "result_summary": summary,
        }

    async def get_claim(self, claim_id: str) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        data = await self._get(f"/claim/{claim_id}")
        summary = "not found" if not data else f"status={data.get('claim_status')} assigned={data.get('assigned_agent')}"
        return data, {
            "type": "tool_call",
            "name": "get_claim",
            "input": {"claim_id": claim_id},
            "result_summary": summary,
        }

    async def get_customer_policies(self, user_id: str) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        data = await self._get(f"/customer/{user_id}/policies")
        count = len(data.get("policies", [])) if data else 0
        return data, {
            "type": "tool_call",
            "name": "get_customer_policies",
            "input": {"user_id": user_id},
            "result_summary": f"found={count}",
        }

    async def check_access(self, user_id: str, policy_id: Optional[str], claim_id: Optional[str]) -> Tuple[bool, Dict[str, Any]]:
        payload = {"user_id": user_id, "policy_id": policy_id, "claim_id": claim_id}
        data = await self._get("/auth/access", params=payload)
        allowed = bool(data and data.get("allowed"))
        reason = "allowed" if allowed else (data.get("reason") if data else "auth service unavailable")
        return allowed, {
            "type": "tool_call",
            "name": "check_access",
            "input": payload,
            "result_summary": reason,
        }

