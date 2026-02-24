from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


def _utc_now() -> str:
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"


class AuditLogger:
    def __init__(self, audit_path: Path, escalation_path: Path, feedback_path: Path):
        self.audit_path = audit_path
        self.escalation_path = escalation_path
        self.feedback_path = feedback_path
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def log_audit(self, payload: Dict[str, Any]) -> None:
        row = {"timestamp": _utc_now(), **payload}
        with self._lock:
            with self.audit_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=True) + "\n")

    def log_feedback(self, payload: Dict[str, Any]) -> None:
        row = {"timestamp": _utc_now(), **payload}
        with self._lock:
            with self.feedback_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=True) + "\n")

    def create_escalation_ticket(
        self,
        trace_id: str,
        summary: str,
        evidence: Dict[str, Any],
        missing_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        ticket = {
            "trace_id": trace_id,
            "created_at": _utc_now(),
            "summary": summary,
            "evidence": evidence,
            "missing_info": missing_info,
            "status": "open",
        }
        with self._lock:
            with self.escalation_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(ticket, ensure_ascii=True) + "\n")
        return ticket


class MetricsTracker:
    def __init__(self):
        self.started_at = time.time()
        self._lock = threading.Lock()
        self.requests_total = 0
        self.by_mode: Dict[str, int] = {}
        self.by_intent: Dict[str, int] = {}
        self.errors_total = 0
        self.total_latency_ms = 0.0

    def mark_request(self, intent: str, mode: str, latency_ms: float, errored: bool = False) -> None:
        with self._lock:
            self.requests_total += 1
            self.by_mode[mode] = self.by_mode.get(mode, 0) + 1
            self.by_intent[intent] = self.by_intent.get(intent, 0) + 1
            self.total_latency_ms += latency_ms
            if errored:
                self.errors_total += 1

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            avg_latency = self.total_latency_ms / max(1, self.requests_total)
            return {
                "uptime_seconds": int(time.time() - self.started_at),
                "requests_total": self.requests_total,
                "errors_total": self.errors_total,
                "avg_latency_ms": round(avg_latency, 2),
                "by_mode": dict(self.by_mode),
                "by_intent": dict(self.by_intent),
            }


class SessionMemory:
    """Stores only non-sensitive state so users do not repeat context."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._state: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            self._state = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            self._state = {}

    def _persist(self) -> None:
        self.path.write_text(json.dumps(self._state, ensure_ascii=True, indent=2), encoding="utf-8")

    def get(self, user_id: Optional[str]) -> Dict[str, Any]:
        if not user_id:
            return {}
        with self._lock:
            return dict(self._state.get(user_id, {}))

    def update(self, user_id: Optional[str], values: Dict[str, Any]) -> None:
        if not user_id:
            return
        allowed: Dict[str, Any] = {}
        for key in ["claim_id", "policy_id", "incident_type", "last_intent"]:
            if key not in values:
                continue
            val = values.get(key)
            if val is None:
                continue
            if isinstance(val, str) and not val.strip():
                continue
            allowed[key] = val
        if not allowed:
            return
        with self._lock:
            current = self._state.get(user_id, {})
            current.update(allowed)
            self._state[user_id] = current
            self._persist()

    def get_session(self, session_id: Optional[str]) -> Dict[str, Any]:
        if not session_id:
            return {}
        key = f"session:{session_id}"
        with self._lock:
            return dict(self._state.get(key, {}))

    def update_session(self, session_id: Optional[str], values: Dict[str, Any]) -> None:
        if not session_id:
            return
        allowed: Dict[str, Any] = {}
        for key in [
            "claim_id",
            "policy_id",
            "incident_type",
            "last_intent",
            "last_mode",
            "last_trace_id",
            "last_question_redacted",
            "incident_date",
            "incident_age_days",
            "claim_type",
            "location_country",
            "key_constraints",
            "reporting_stage",
            "needs_persist",
            "last_user_message_redacted",
            "asked_claim_fields",
            "recent_turns",
            "police_reported",
            "greeted",
        ]:
            if key not in values:
                continue
            val = values.get(key)
            if val is None:
                continue
            if isinstance(val, str) and not val.strip():
                continue
            if isinstance(val, list) and not val:
                continue
            allowed[key] = val
        if not allowed:
            return
        key = f"session:{session_id}"
        with self._lock:
            current = self._state.get(key, {})
            current.update(allowed)
            self._state[key] = current
            self._persist()

    def clear_session(self, session_id: Optional[str]) -> None:
        if not session_id:
            return
        key = f"session:{session_id}"
        with self._lock:
            if key in self._state:
                del self._state[key]
                self._persist()
