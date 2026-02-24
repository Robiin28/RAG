from __future__ import annotations

import re
import threading
import time
import uuid
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from scripts.ingest_sample_docs import ingest_documents

from .config import settings
from .context_builder import build_context
from .logging_audit import AuditLogger, MetricsTracker, SessionMemory
from .mode_decision import decide_mode
from .query_understanding import QueryUnderstandingClient
from .rerank import Reranker
from .retrieve import HybridRetriever
from .rules_engine import evaluate_eligibility_rules, summarize_rule_outcome
from .schemas import (
    ActionTaken,
    AskRequest,
    AskResponse,
    ChatMessageRequest,
    ChatMessageResponse,
    Citation,
    FeedbackRequest,
    ReindexResponse,
)
from .security import needs_customer_auth, redact_text, sanitize_question, verify_identity_headers
from .tools import DataServiceClient


app = FastAPI(title="Insurance Gateway A - Orchestrator", version="1.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

query_client = QueryUnderstandingClient(settings.gateway_b_url, duckling_url=settings.duckling_url)
tool_client = DataServiceClient(settings.data_service_url)
retriever = HybridRetriever(settings.index_dir, settings.embedding_model)
reranker = Reranker(settings.reranker_model)
audit_logger = AuditLogger(settings.audit_log_path, settings.escalation_log_path, settings.feedback_log_path)
metrics = MetricsTracker()
memory = SessionMemory(settings.session_memory_path)
reindex_lock = threading.Lock()


def _is_eligibility_like(intent: str, question: str) -> bool:
    q = question.lower()
    return intent == "eligibility_check" or any(t in q for t in ["eligible", "eligibility", "covered", "coverage active"])


def _escalation_answer(reason: str) -> str:
    return (
        f"Escalation required: {reason} "
        "A human claims agent will review this case. Please provide missing IDs or requested verification details."
    )


def _safe_filename(name: str) -> str:
    name = Path(name).name
    name = re.sub(r"[^a-zA-Z0-9._-]+", "_", name)
    return name[:120] or "uploaded_doc.txt"


def _header_map(request: Request) -> Dict[str, str]:
    return {k.lower(): v for k, v in request.headers.items()}


def _require_admin(token: str) -> None:
    if token != settings.admin_token:
        raise HTTPException(status_code=401, detail="Invalid admin token.")


def _reload_retriever() -> None:
    global retriever
    retriever = HybridRetriever(settings.index_dir, settings.embedding_model)


def _reindex_docs() -> int:
    with reindex_lock:
        settings.admin_docs_dir.mkdir(parents=True, exist_ok=True)
        count = ingest_documents(
            docs_dirs=[settings.docs_dir, settings.admin_docs_dir],
            out_dir=settings.index_dir,
            embedding_model=settings.embedding_model,
        )
        _reload_retriever()
        return count


def _clarifying_questions(
    intent: str,
    claim_id: Optional[str],
    policy_id: Optional[str],
    user_id: Optional[str],
    enforce_auth: bool,
) -> List[str]:
    asks: List[str] = []
    if intent == "claim_status" and not claim_id:
        asks.append("Please share your claim ID (example: CLM-1001).")
    if intent == "eligibility_check":
        if not claim_id:
            asks.append("Please share your claim ID for eligibility checks.")
        if not policy_id:
            asks.append("Please share your policy ID (example: POL-1001).")
    if enforce_auth and needs_customer_auth(intent, claim_id, policy_id) and not user_id:
        asks.append("Please provide your user ID so I can verify access securely.")
    return asks


def _auth_followup(intent: str, header_map: Dict[str, str], user_id: Optional[str], enforce_auth: bool) -> List[str]:
    asks: List[str] = []
    if not enforce_auth:
        return asks
    if not needs_customer_auth(intent, None, None):
        return asks
    if not user_id:
        asks.append("Please provide user_id for customer-specific support.")
    if not header_map.get("x-auth-user-id"):
        asks.append("Add header x-auth-user-id matching your user_id.")
    if not header_map.get("x-auth-method"):
        asks.append("Add header x-auth-method with otp or sso.")
    return asks


def _unique(items: List[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for item in items:
        key = item.strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(item.strip())
    return out


def _extract_actionable_points(chunks: List[Dict[str, Any]], max_points: int = 5) -> List[tuple[str, str]]:
    points: List[tuple[str, str]] = []
    for chunk in chunks:
        cid = chunk.get("chunk_id", "chunk")
        text = str(chunk.get("text", ""))
        lines = [ln.strip(" -\t") for ln in text.splitlines() if ln.strip()]
        candidates: List[str] = []
        for ln in lines:
            low = ln.lower()
            if low.startswith("step ") or any(k in low for k in ["must", "required", "report", "submit", "upload", "timeline"]):
                candidates.append(ln)
        if not candidates and lines:
            candidates.append(lines[0])
        for cand in candidates:
            points.append((cand, cid))
            if len(points) >= max_points:
                return points
    return points


def _compose_best_effort_answer(intent: str, chunks: List[Dict[str, Any]]) -> str:
    points = _extract_actionable_points(chunks, max_points=5)
    if not points:
        return ""
    lead, _ = points[0]
    lines: List[str] = []
    if intent == "claim_process":
        lines.append("This is the best next move based on your request.")
        lines.append("Here is what I recommend next:")
        lines.append(f"- {lead}")
        if len(points) > 1:
            for pt, _ in points[1:4]:
                lines.append(f"- {pt}")
        lines.append("If you share the incident date and claim/policy ID, I can tailor this to your exact case.")
        return "\n".join(lines)
    if intent == "policy_qa":
        lines.append("Here is the key policy point that applies:")
        lines.append(f"- {lead}")
        for pt, _ in points[1:3]:
            lines.append(f"- {pt}")
        return "\n".join(lines)
    lines.append("Here is the most relevant policy/process guidance:")
    lines.append(f"- {lead}")
    for pt, _ in points[1:3]:
        lines.append(f"- {pt}")
    return "\n".join(lines)


def _medium_confidence_followups(intent: str, claim_id: Optional[str], policy_id: Optional[str]) -> List[str]:
    asks: List[str] = []
    if intent == "claim_process":
        asks.append("Is this a new claim, or was the incident already reported?")
    elif intent == "policy_qa":
        asks.append("Which policy type should I use (auto, property, health)?")
    elif intent == "eligibility_check":
        if not claim_id:
            asks.append("Please share claim ID so I can run eligibility checks.")
        elif not policy_id:
            asks.append("Please share policy ID so I can verify waiting period and exclusions.")
    else:
        asks.append("Do you want claim process steps, claim status, or an eligibility check?")
    return _unique(asks)[:1]


def _normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).lower()


def _is_reset_request(text: str) -> bool:
    q = _normalize_space(text)
    return any(
        phrase in q
        for phrase in [
            "start over",
            "forget previous",
            "new case",
            "begin from beginning",
            "reset chat",
        ]
    )


def _wants_persist_request(text: str) -> bool:
    q = _normalize_space(text)
    has_action = any(word in q for word in ["save", "store", "persist"])
    has_target = any(word in q for word in ["conversation", "chat", "session", "history"])
    return has_action and has_target


def _is_followup_reference(text: str) -> bool:
    q = _normalize_space(text)
    short = len(q.split()) <= 9
    hints = [
        "if i am late",
        "if i am late?",
        "if i am late then",
        "what if late",
        "if late",
        "and if i am late",
        "what about late",
        "what if i am late",
        "if i am delayed",
        "i am late",
        "late?",
    ]
    if short and any(h in q for h in hints):
        return True
    if short and q.startswith("if "):
        return True
    if short and any(t in q for t in [" late", " delayed", " deadline"]):
        return True
    return False


CLAIM_PROCESS_REQUIRED_FIELDS = ("incident_type", "incident_date", "reported_status")
CLAIM_PROCESS_FIELD_PROMPTS = {
    "incident_date": "Roughly how many days ago did this happen?",
    "incident_type": "What type of incident was it (accident, theft, fire, or medical)?",
    "reported_status": "Has this already been reported, or would this be your first time filing?",
}
CLAIM_PROCESS_FIELD_LABELS = {
    "incident_date": "When it happened (date or roughly how many days ago)",
    "incident_type": "Type of incident (accident, theft, fire, or medical)",
    "reported_status": "Whether this is first-time filing or already reported",
    "claim_id": "Claim reference ID",
}
CLAIM_PROCESS_FIELD_SHORT = {
    "incident_date": "when it happened",
    "incident_type": "the incident type",
    "reported_status": "whether it was already reported",
    "claim_id": "the claim ID",
}


def _known_incident_type(normalized_query: Dict[str, Any], session_cache: Dict[str, Any]) -> bool:
    entities = normalized_query.get("entities") if isinstance(normalized_query.get("entities"), dict) else {}
    incident_type = (
        entities.get("incident_type")
        or session_cache.get("incident_type")
        or normalized_query.get("claim_type")
        or session_cache.get("claim_type")
    )
    incident = str(incident_type or "").strip().lower()
    return bool(incident and incident not in {"general", "unknown"})


def _answered_claim_fields(session_cache: Dict[str, Any]) -> set[str]:
    answered = set()
    if session_cache.get("incident_date") or isinstance(session_cache.get("incident_age_days"), int):
        answered.add("incident_date")
    if session_cache.get("incident_type") or session_cache.get("claim_type"):
        answered.add("incident_type")
    if session_cache.get("reporting_stage"):
        answered.add("reported_status")
    return answered


def _claim_process_missing_fields(normalized_query: Dict[str, Any], session_cache: Dict[str, Any]) -> List[str]:
    missing: List[str] = []
    if not _known_incident_timing(normalized_query, session_cache):
        missing.append("incident_date")
    if not _known_incident_type(normalized_query, session_cache):
        missing.append("incident_type")
    if not _known_reporting_stage(session_cache):
        missing.append("reported_status")
    return missing


def _claim_process_question_plan(
    missing_fields: List[str],
    session_cache: Dict[str, Any],
) -> tuple[List[str], List[str], bool]:
    asked_raw = session_cache.get("asked_claim_fields")
    asked = [x for x in asked_raw if isinstance(x, str)] if isinstance(asked_raw, list) else []
    asked = [x for x in asked if x in CLAIM_PROCESS_REQUIRED_FIELDS]
    answered = _answered_claim_fields(session_cache)
    asked = [f for f in asked if f not in answered]
    new_fields = [f for f in missing_fields if f not in asked]
    if not new_fields and missing_fields:
        return [], asked, True
    to_ask = new_fields[:2]
    updated = list(dict.fromkeys(asked + to_ask))
    questions = [CLAIM_PROCESS_FIELD_PROMPTS[f] for f in to_ask]
    return questions, updated, False


def _session_recent_turns(session_cache: Dict[str, Any], limit: int = 6) -> List[Dict[str, str]]:
    raw = session_cache.get("recent_turns")
    if not isinstance(raw, list):
        return []
    out: List[Dict[str, str]] = []
    for row in raw:
        if not isinstance(row, dict):
            continue
        role = str(row.get("role") or "").strip().lower()
        content = str(row.get("content") or "").strip()
        if role not in {"user", "assistant"} or not content:
            continue
        out.append({"role": role, "content": content[:300]})
    return out[-limit:]


def _append_recent_turns(session_cache: Dict[str, Any], user_text: str, assistant_text: str, limit: int = 6) -> List[Dict[str, str]]:
    turns = _session_recent_turns(session_cache, limit=limit)
    user_clean = redact_text(user_text or "").strip()[:260]
    assistant_clean = _sanitize_user_answer_text(assistant_text or "")[:260]
    if user_clean:
        turns.append({"role": "user", "content": user_clean})
    if assistant_clean:
        turns.append({"role": "assistant", "content": assistant_clean})
    return turns[-limit:]


def _assistant_already_requested(session_cache: Dict[str, Any], request_key: str) -> bool:
    key = _normalize_space(request_key)
    for turn in reversed(_session_recent_turns(session_cache, limit=8)):
        if turn.get("role") != "assistant":
            continue
        if key in _normalize_space(turn.get("content", "")):
            return True
    return False


def _infer_support_topic(question: str, intent: str) -> str:
    q = _normalize_space(question)
    if any(
        t in q
        for t in [
            "maximum delay",
            "how many",
            "deadline",
            "reporting window",
            "late",
            "many days ago",
            "long time",
            "did not claim",
            "didn't claim",
            "claim now",
        ]
    ):
        return "reporting_deadline"
    if any(
        t in q
        for t in [
            "how can i claim",
            "how do i claim",
            "how to claim",
            "how to file",
            "claim incidents",
            "claim process",
        ]
    ):
        return "claim_steps"
    if any(t in q for t in ["what documents", "documents do i need", "required documents", "what to prepare"]):
        return "required_documents"
    if intent == "claim_process":
        return "claim_steps"
    if intent == "policy_qa":
        return "policy_rule"
    return "general"


def _known_incident_timing(normalized_query: Dict[str, Any], session_cache: Dict[str, Any]) -> bool:
    if isinstance(normalized_query.get("duration_hours"), int):
        return True
    if normalized_query.get("incident_time"):
        return True
    if isinstance(session_cache.get("incident_age_days"), int):
        return True
    return bool(session_cache.get("incident_date"))


def _known_claim_type(normalized_query: Dict[str, Any], session_cache: Dict[str, Any]) -> bool:
    claim_type = str(normalized_query.get("claim_type") or session_cache.get("claim_type") or "").strip().lower()
    return bool(claim_type and claim_type not in {"general", "unknown"})


def _known_reporting_stage(session_cache: Dict[str, Any]) -> bool:
    return bool(str(session_cache.get("reporting_stage") or "").strip())


def _reporting_stage_value(session_cache: Dict[str, Any]) -> str:
    return str(session_cache.get("reporting_stage") or "").strip().lower()


def _claim_conversation_stage(question: str, session_cache: Dict[str, Any]) -> str:
    q = _normalize_space(question)
    stage = _reporting_stage_value(session_cache)
    if stage == "existing":
        return "already_reported"
    police_only = any(t in q for t in ["reported to police", "police report", "police case"]) and not any(
        t in q for t in ["claim", "insurer", "insurance", "claims team"]
    )
    if any(
        t in q
        for t in [
            "already reported",
            "already filed",
            "already submitted",
            "reported already",
            "existing claim",
            "claim already",
        ]
    ) and not police_only:
        return "already_reported"
    return "new_claim"


def _late_reporting_signal(question: str, normalized_query: Dict[str, Any], session_cache: Dict[str, Any]) -> bool:
    q = _normalize_space(question)
    duration_hours = normalized_query.get("duration_hours")
    if not isinstance(duration_hours, int):
        cached_days = session_cache.get("incident_age_days")
        if isinstance(cached_days, int):
            duration_hours = cached_days * 24
    if isinstance(duration_hours, int) and duration_hours >= (45 * 24):
        return True
    return any(
        t in q
        for t in [
            "long time",
            "many days",
            "late",
            "2 months",
            "two months",
            "3 months",
            "three months",
            "1 year",
            "one year",
            "63 days",
        ]
    )


def _guided_questions_for_topic(
    topic: str,
    normalized_query: Dict[str, Any],
    session_cache: Dict[str, Any],
    policy_id: Optional[str],
) -> List[str]:
    if topic == "claim_steps":
        if _reporting_stage_value(session_cache) == "existing":
            if session_cache.get("claim_id"):
                return []
            if _assistant_already_requested(session_cache, "claim id"):
                return []
            return ["Do you already have the claim ID so I can guide tracking and timeline?"]
        missing = _claim_process_missing_fields(normalized_query, session_cache)
        questions, _, waiting_for_user = _claim_process_question_plan(missing, session_cache)
        if waiting_for_user:
            return []
        return questions[:2]
    asks: List[str] = []
    if not _known_incident_timing(normalized_query, session_cache):
        asks.append("Roughly how many days ago did this happen?")
    if not _known_claim_type(normalized_query, session_cache) and len(asks) < 2:
        asks.append("What type of incident was it (accident, theft, fire, or medical)?")
    if topic in {"reporting_deadline", "claim_steps"} and not _known_reporting_stage(session_cache) and len(asks) < 2:
        asks.append("Has this already been reported, or would this be your first time filing?")
    if topic == "reporting_deadline" and not (policy_id or session_cache.get("policy_id")) and len(asks) < 2:
        asks.append("Do you have your policy number handy?")
    return _unique(asks)[:2]


def _is_dead_end_answer(answer: str) -> bool:
    low = _normalize_space(answer)
    if not low:
        return True
    return any(
        p in low
        for p in [
            "i don't know",
            "i do not know",
            "not found in provided documents",
            "i don't see that specific rule",
            "i do not see that specific rule",
        ]
    )


def _extract_incident_date_from_text(text: str) -> Optional[str]:
    m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text or "")
    if m:
        return m.group(1)
    m = re.search(r"\b(\d{1,2}/\d{1,2}/\d{4})\b", text or "")
    if m:
        return m.group(1)
    return None


def _extract_incident_age_days(text: str, normalized_query: Dict[str, Any]) -> Optional[int]:
    duration_hours = normalized_query.get("duration_hours")
    if isinstance(duration_hours, int):
        return max(0, int(round(duration_hours / 24.0)))

    q = _normalize_space(text)
    num_words = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
        "a": 1,
        "an": 1,
    }
    m = re.search(
        r"\b(?P<num>\d+|one|two|three|four|five|six|seven|eight|nine|ten|a|an)\s*(?P<unit>day|days|week|weeks|month|months|year|years)\b",
        q,
    )
    if not m:
        return None
    raw = m.group("num")
    unit = m.group("unit")
    n = int(raw) if raw.isdigit() else num_words.get(raw, 0)
    if n <= 0:
        return None
    if unit.startswith("day"):
        return n
    if unit.startswith("week"):
        return n * 7
    if unit.startswith("month"):
        return n * 30
    if unit.startswith("year"):
        return n * 365
    return None


def _infer_incident_type_from_text(text: str) -> Optional[str]:
    q = _normalize_space(text)
    if any(w in q for w in ["accident", "collision", "crash"]):
        return "accident"
    if any(w in q for w in ["theft", "stolen", "robbery", "burglary"]):
        return "theft"
    if any(w in q for w in ["fire", "burn", "explosion"]):
        return "fire"
    if any(w in q for w in ["medical", "hospital", "injury", "treatment"]):
        return "medical"
    return None


def _infer_claim_type(question: str, normalized_query: Dict[str, Any], existing_cache: Dict[str, Any]) -> Optional[str]:
    claim_type = str(normalized_query.get("claim_type") or "").strip().lower()
    if claim_type and claim_type not in {"general", "unknown"}:
        return claim_type

    q = _normalize_space(question)
    if any(t in q for t in ["motor", "auto", "car", "vehicle", "collision"]):
        return "motor"
    if any(t in q for t in ["health", "medical", "hospital", "injury"]):
        return "health"
    if any(t in q for t in ["property", "home", "house", "fire", "flood", "theft"]):
        return "property"
    cached = str(existing_cache.get("claim_type") or "").strip().lower()
    return cached or None


def _extract_location_country(question: str, entities: Dict[str, Any], existing_cache: Dict[str, Any]) -> Optional[str]:
    location = entities.get("location")
    if isinstance(location, str) and location.strip():
        return location.strip()
    q = question or ""
    m = re.search(r"\b(?:in|at|from)\s+([A-Za-z][A-Za-z\s]{1,30})", q)
    if m:
        phrase = re.split(r"[,.!?;]", m.group(1))[0].strip()
        if phrase:
            return phrase
    cached = existing_cache.get("location_country")
    return cached if isinstance(cached, str) and cached.strip() else None


def _extract_key_constraints(question: str, existing_cache: Dict[str, Any]) -> List[str]:
    q = _normalize_space(question)
    constraints = set(existing_cache.get("key_constraints") or [])
    if any(t in q for t in ["late", "past deadline", "missed deadline", "late reporting"]):
        constraints.add("late reporting concern")
    if "backpay" in q:
        constraints.add("backpay")
    if any(t in q for t in ["reimbursement", "reimburse", "refund"]):
        constraints.add("reimbursement")
    return sorted([c for c in constraints if isinstance(c, str) and c.strip()])


def _extract_reporting_stage(question: str, existing_cache: Dict[str, Any]) -> Optional[str]:
    q = _normalize_space(question)
    police_only = any(t in q for t in ["reported to police", "police report", "police case"]) and not any(
        t in q for t in ["claim", "insurer", "insurance", "claims team"]
    )
    if not police_only and any(
        t in q
        for t in [
            "already reported claim",
            "already filed claim",
            "already submitted claim",
            "claim already reported",
            "reported to insurer",
            "existing claim",
        ]
    ):
        return "existing"
    if any(t in q for t in ["first time", "new claim", "not reported yet", "not filed yet"]):
        return "new"
    cached = existing_cache.get("reporting_stage")
    return cached if isinstance(cached, str) and cached.strip() else None


def _extract_police_reported(question: str, existing_cache: Dict[str, Any]) -> Optional[bool]:
    q = _normalize_space(question)
    negative_markers = [
        "did not report to police",
        "didn't report to police",
        "not reported to police",
        "no police report",
        "police report not filed",
        "haven't reported to police",
        "have not reported to police",
    ]
    if any(marker in q for marker in negative_markers):
        return False

    positive_markers = [
        "reported to police",
        "already reported to police",
        "police report done",
        "police report filed",
        "filed police report",
        "police case filed",
    ]
    if any(marker in q for marker in positive_markers):
        return True

    cached = existing_cache.get("police_reported")
    if isinstance(cached, bool):
        return cached
    return None


def _extract_session_cache_updates(
    question: str,
    analyzed: Dict[str, Any],
    normalized_query: Dict[str, Any],
    claim_id: Optional[str],
    policy_id: Optional[str],
    intent: str,
    existing_cache: Dict[str, Any],
) -> Dict[str, Any]:
    entities = analyzed.get("entities") if isinstance(analyzed.get("entities"), dict) else {}
    updates: Dict[str, Any] = {"last_intent": intent}
    if _wants_persist_request(question) or bool(existing_cache.get("needs_persist")):
        updates["needs_persist"] = True

    resolved_claim_id = claim_id or entities.get("claim_id") or existing_cache.get("claim_id")
    resolved_policy_id = policy_id or entities.get("policy_id") or existing_cache.get("policy_id")
    if resolved_claim_id:
        updates["claim_id"] = resolved_claim_id
    if resolved_policy_id:
        updates["policy_id"] = resolved_policy_id

    incident_date = (
        normalized_query.get("incident_time")
        or _extract_incident_date_from_text(question)
        or existing_cache.get("incident_date")
    )
    if incident_date:
        updates["incident_date"] = incident_date

    incident_age_days = _extract_incident_age_days(question, normalized_query)
    if incident_age_days is None:
        cached_age = existing_cache.get("incident_age_days")
        incident_age_days = cached_age if isinstance(cached_age, int) else None
    if incident_age_days is not None:
        updates["incident_age_days"] = incident_age_days

    claim_type = _infer_claim_type(question, normalized_query, existing_cache)
    if claim_type:
        updates["claim_type"] = claim_type

    location_country = _extract_location_country(question, entities, existing_cache)
    if location_country:
        updates["location_country"] = location_country

    constraints = _extract_key_constraints(question, existing_cache)
    if constraints:
        updates["key_constraints"] = constraints

    stage = _extract_reporting_stage(question, existing_cache)
    if stage:
        updates["reporting_stage"] = stage

    police_reported = _extract_police_reported(question, existing_cache)
    if isinstance(police_reported, bool):
        updates["police_reported"] = police_reported

    incident_type = entities.get("incident_type") or _infer_incident_type_from_text(question) or existing_cache.get("incident_type")
    if incident_type:
        updates["incident_type"] = incident_type

    updates["last_user_message_redacted"] = redact_text(question)[:160]
    return updates


def _merge_normalized_query_with_cache(normalized_query: Dict[str, Any], session_cache: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(normalized_query or {})
    entities = merged.get("entities") if isinstance(merged.get("entities"), dict) else {}

    if not entities.get("claim_id") and session_cache.get("claim_id"):
        entities["claim_id"] = session_cache.get("claim_id")
    if not entities.get("policy_id") and session_cache.get("policy_id"):
        entities["policy_id"] = session_cache.get("policy_id")
    merged["entities"] = entities

    claim_type = str(merged.get("claim_type") or "").strip().lower()
    if not claim_type or claim_type in {"general", "unknown"}:
        cached_type = session_cache.get("claim_type")
        if cached_type:
            merged["claim_type"] = cached_type

    if not merged.get("incident_time") and session_cache.get("incident_date"):
        merged["incident_time"] = session_cache.get("incident_date")

    duration_hours = merged.get("duration_hours")
    if not isinstance(duration_hours, int):
        cached_days = session_cache.get("incident_age_days")
        if isinstance(cached_days, int):
            merged["duration_hours"] = max(0, cached_days) * 24

    if session_cache.get("key_constraints"):
        merged["key_constraints"] = list(session_cache.get("key_constraints"))

    return merged


def _normalized_query_to_retrieval(normalized_query: Dict[str, Any]) -> str:
    intent = normalized_query.get("intent") or ""
    claim_type = normalized_query.get("claim_type") or ""
    duration_hours = normalized_query.get("duration_hours")
    entities = normalized_query.get("entities") if isinstance(normalized_query.get("entities"), dict) else {}
    tokens: List[str] = [str(intent), str(claim_type)]
    if isinstance(duration_hours, int):
        tokens.extend(["duration_hours", str(duration_hours), "reporting", "deadline"])
    if entities.get("claim_id"):
        tokens.extend(["claim_id", str(entities["claim_id"])])
    if entities.get("policy_id"):
        tokens.extend(["policy_id", str(entities["policy_id"])])
    merged = " ".join([x.strip() for x in tokens if str(x).strip()])
    return re.sub(r"\s+", " ", merged).strip()


def _sanitize_user_answer_text(text: str) -> str:
    raw_text = re.sub(r"\[[A-Za-z0-9_.:-]+\]", "", text or "")
    cleaned_lines: List[str] = []
    in_source_block = False
    for raw in raw_text.splitlines():
        line = raw.strip()
        if not line:
            if in_source_block:
                continue
            cleaned_lines.append("")
            continue
        low = line.lower()
        if low == "source:" or low.startswith("source:"):
            in_source_block = True
            continue
        if in_source_block:
            if line.startswith("- "):
                continue
            in_source_block = False
        if low in {"what i understood", "answer / next steps", "to confirm", "optional help"}:
            continue
        if low.startswith("intent:"):
            continue
        if low.startswith("mode:"):
            continue
        if low.startswith("not found in provided documents"):
            continue
        if low in {"i don't know.", "i do not know.", "i don't know", "i do not know"}:
            continue
        if "specific rule in the sop/policy excerpts i have" in low:
            continue
        if "time expression normalized to" in low:
            continue
        if "duration_hours" in low:
            continue
        if "structured diagnostic metadata" in low:
            continue
        if low.startswith("source:") and ("chunk" in low or "internal" in low):
            continue
        cleaned_lines.append(raw)
    collapsed = "\n".join(cleaned_lines)
    collapsed = re.sub(r"\n{3,}", "\n\n", collapsed)
    return collapsed.strip()


def _render_human_answer(answer: str, follow_ups: Optional[List[str]] = None) -> str:
    base = _sanitize_user_answer_text(answer)
    if not base:
        base = "I can help with this and guide the next step."

    seen = set()
    items: List[str] = []
    for q in follow_ups or []:
        cleaned = q.strip()
        if not cleaned:
            continue
        key = cleaned.lower().rstrip("?")
        if key in seen:
            continue
        if key and key in base.lower():
            continue
        seen.add(key)
        items.append(cleaned)
        if len(items) >= 2:
            break
    if items:
        base = f"{base}\n\n" + "\n".join(items)
    return base


def _public_citations(citations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in citations:
        out.append(
            {
                "chunk_id": "",
                "source": row.get("source", "Document"),
                "section": row.get("section"),
                "page": int(row.get("page", 0) or 0),
            }
        )
    return out


def _source_lines_for_user(citations: List[Dict[str, Any]], max_items: int = 2) -> List[str]:
    lines: List[str] = []
    seen = set()
    for row in citations:
        source = str(row.get("source", "")).strip() or "Document"
        section = str(row.get("section", "")).strip() or "General"
        page = int(row.get("page", 0) or 0)
        key = (source.lower(), section.lower(), page)
        if key in seen:
            continue
        seen.add(key)
        if page > 0:
            lines.append(f"Source: {source} — {section} — page {page}")
        else:
            lines.append(f"Source: {source} — {section}")
        if len(lines) >= max_items:
            break
    return lines


def _compact_source_block(citations: List[Dict[str, Any]], max_items: int = 2) -> str:
    lines = _source_lines_for_user(citations, max_items=max_items)
    if not lines:
        return ""
    entries = []
    for line in lines:
        if line.startswith("Source: "):
            entries.append(f"- {line[len('Source: '):]}")
        else:
            entries.append(f"- {line}")
    return "Source:\n" + "\n".join(entries)


def _extract_reporting_window_days(chunks: List[Dict[str, Any]]) -> Optional[int]:
    for chunk in chunks[:5]:
        text = str(chunk.get("text", "")).lower()
        m = re.search(r"within\s+(\d{1,3})\s+calendar\s+days", text) or re.search(r"within\s+(\d{1,3})\s+days", text)
        if m:
            try:
                return int(m.group(1))
            except Exception:
                return None
    return None


def _human_elapsed_phrase(days: int) -> str:
    if days <= 0:
        return "very recently"
    if days < 7:
        return f"about {days} day{'s' if days != 1 else ''}"
    weeks = round(days / 7)
    if abs(days - (weeks * 7)) <= 2:
        if weeks <= 1:
            return "about a week"
        return f"about {weeks} weeks"
    return f"about {days} days"


def _deadline_guidance(
    normalized_query: Dict[str, Any],
    reporting_window_days: Optional[int],
) -> Optional[str]:
    if not isinstance(reporting_window_days, int):
        return None
    duration_hours = normalized_query.get("duration_hours")
    if not isinstance(duration_hours, int):
        return None
    elapsed_days = max(0, int(round(duration_hours / 24.0)))
    remaining = reporting_window_days - elapsed_days
    incident_time = normalized_query.get("incident_time")
    phrase = _human_elapsed_phrase(elapsed_days)

    latest_text = None
    if isinstance(incident_time, str) and incident_time:
        try:
            incident_dt = date.fromisoformat(incident_time[:10])
            latest_text = str(incident_dt.fromordinal(incident_dt.toordinal() + reporting_window_days))
        except Exception:
            latest_text = None

    if remaining > 0:
        if latest_text:
            return f"If it has been {phrase}, you likely still have about {remaining} days to report. Please report by {latest_text}."
        return f"If it has been {phrase}, you likely still have about {remaining} days to report. I recommend reporting as soon as possible."
    if latest_text:
        return (
            f"If it has been {phrase}, this appears beyond the usual {reporting_window_days}-day window (latest date was {latest_text}). "
            "Please file immediately and ask claims support about late-reporting exceptions."
        )
    return (
        f"If it has been {phrase}, this may be beyond the usual {reporting_window_days}-day window. "
        "Please file immediately and ask claims support about late-reporting exceptions."
    )


def _filter_recent_followups(session_cache: Dict[str, Any], questions: List[str], max_items: int = 2) -> List[str]:
    filtered: List[str] = []
    seen = set()
    for question in questions:
        q = question.strip()
        if not q:
            continue
        key = q.lower().rstrip("?")
        if key in seen:
            continue
        seen.add(key)
        if _assistant_already_requested(session_cache, key):
            continue
        filtered.append(q)
        if len(filtered) >= max_items:
            break
    return filtered


def build_dialog_context(
    session_mem: Dict[str, Any],
    normalized_query: Dict[str, Any],
    missing_fields: List[str],
    stage: str,
    late_signal: bool,
    known_claim_id: bool,
    policy_id: Optional[str],
    claim_id: Optional[str],
    greeted_flag: bool,
) -> str:
    entities = normalized_query.get("entities") if isinstance(normalized_query.get("entities"), dict) else {}
    incident_type = entities.get("incident_type") or session_mem.get("incident_type") or normalized_query.get("claim_type")
    incident_age_days = session_mem.get("incident_age_days")
    reporting_stage = stage or session_mem.get("reporting_stage") or "unknown"
    police_reported = session_mem.get("police_reported")
    missing_labels = [CLAIM_PROCESS_FIELD_SHORT.get(field, field) for field in missing_fields[:3]]
    asked_raw = session_mem.get("asked_claim_fields")
    asked_fields = [f for f in asked_raw if isinstance(f, str)] if isinstance(asked_raw, list) else []
    waiting_on_prior_questions = bool(missing_fields) and all(field in asked_fields for field in missing_fields)
    ask_cap = "Ask at most 2 short follow-up questions, only if needed."
    greeting_line = "Do not start with a greeting." if greeted_flag else "Use one short acknowledgement."
    pending_line = (
        "- If pending details were already asked and still unanswered, do not repeat questions; ask user to confirm those details."
        if waiting_on_prior_questions
        else "- If details are missing, ask only what is required for the next step."
    )

    return (
        "SESSION STATE:\n"
        f"- incident_type: {incident_type or 'unknown'}\n"
        f"- incident_age_days: {incident_age_days if isinstance(incident_age_days, int) else 'unknown'}\n"
        f"- reporting_stage: {reporting_stage}\n"
        f"- police_reported: {police_reported if isinstance(police_reported, bool) else 'unknown'}\n"
        f"- claim_id_known: {known_claim_id}\n"
        f"- claim_id: {claim_id or session_mem.get('claim_id') or 'unknown'}\n"
        f"- policy_id: {policy_id or session_mem.get('policy_id') or 'unknown'}\n"
        f"- late_reporting_signal: {late_signal}\n"
        "\n"
        "MISSING INFO:\n"
        f"- fields: {', '.join(missing_labels) if missing_labels else 'none'}\n"
        "\n"
        "INSTRUCTIONS:\n"
        f"- {greeting_line}\n"
        f"- {ask_cap}\n"
        "- Avoid repeating steps/questions already handled in prior turns.\n"
        f"{pending_line}\n"
        "- If reporting_stage is already_reported, do not instruct to report incident again.\n"
        "- If police_reported is true, do not instruct to report to police again.\n"
        "- State exact deadline numbers only when explicitly supported by document evidence.\n"
        "- If exact deadline evidence is missing, use safe uncertainty language and suggest immediate filing.\n"
        "\n"
        "DOCUMENT EVIDENCE:\n"
    )


def _strip_redundant_greeting(answer: str, greeted_flag: bool) -> str:
    text = (answer or "").strip()
    if not greeted_flag or not text:
        return text
    greeting_pattern = r"^\s*(hi|hello|hey|good morning|good afternoon|good evening)[\s,!.:-]*"
    text = re.sub(greeting_pattern, "", text, count=1, flags=re.IGNORECASE).strip()
    return text or (answer or "").strip()


def _enforce_dialog_constraints(
    answer: str,
    stage: str,
    police_reported: Optional[bool],
    has_deadline_evidence: bool,
) -> str:
    text = (answer or "").strip()
    if not text:
        return "I can help with this. Share a bit more detail and I will guide the next step."

    deadline_removed = False
    kept_lines: List[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        low = line.lower()
        if not line:
            kept_lines.append("")
            continue
        if police_reported is True and (
            "report to police" in low
            or "file a police report" in low
            or "police report" in low
            or "reported to police" in low
        ):
            continue
        if stage == "already_reported" and any(
            phrase in low
            for phrase in [
                "report the incident",
                "report this incident",
                "report it now",
                "submit the incident",
                "file the incident",
                "file this incident",
            ]
        ):
            continue
        if not has_deadline_evidence:
            if (
                re.search(r"\b\d+\s*(day|days|week|weeks|month|months|year|years)\s+left\b", low)
                or re.search(r"\bwithin\s+\d+\s*(day|days|week|weeks|month|months|year|years)\b", low)
                or "still within the reporting window" in low
                or "outside the reporting window" in low
                or "report by " in low
            ):
                deadline_removed = True
                continue
            if "you can still move this forward today" in low:
                deadline_removed = True
                kept_lines.append("You should submit the claim as soon as possible.")
                continue
        kept_lines.append(raw)

    cleaned = "\n".join(kept_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if not cleaned:
        cleaned = "You should submit the claim as soon as possible, and I can guide the next step."
    if not has_deadline_evidence and deadline_removed:
        safe_deadline = (
            "Acceptance depends on policy terms and claims review. "
            "Late reporting may be reviewed under your policy terms, so submit now and include a short delay explanation. "
            "If you have it, share your policy or claim ID so the exact rule can be confirmed."
        )
        if safe_deadline.lower() not in cleaned.lower():
            cleaned = f"{cleaned}\n\n{safe_deadline}"
    return cleaned


def _user_visible_actions(actions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    safe: List[Dict[str, Any]] = []
    for action in actions:
        if action.get("name") == "normalize_query":
            continue
        row = dict(action)
        if row.get("type") in {"retrieval", "rerank", "mode_decision"}:
            row["input"] = {}
            if row.get("name") == "evidence_mode_selector":
                row["result_summary"] = "Response strategy selected from evidence and risk."
        safe.append(row)
    return safe


async def _run_assistant(
    payload: AskRequest,
    headers: Dict[str, str],
    trace_id: Optional[str] = None,
    chat_state: Optional[List[Dict[str, str]]] = None,
    session_id: Optional[str] = None,
    embed_followups_in_answer: bool = True,
) -> AskResponse:
    start = time.time()
    trace_id = trace_id or str(uuid.uuid4())
    actions: List[Dict[str, Any]] = []
    citations: List[Dict[str, Any]] = []
    reranked: List[Dict[str, Any]] = []
    rule_results: List[Dict[str, Any]] = []
    policy_data: Dict[str, Any] | None = None
    claim_data: Dict[str, Any] | None = None
    intent = "ambiguous"
    risk_level = "low"
    confidence = 0.5
    mode = "general"

    sanitized_q, had_injection = sanitize_question(payload.question, settings.max_input_chars)
    if had_injection:
        actions.append(
            {
                "type": "security",
                "name": "prompt_injection_scan",
                "input": {"question_len": len(payload.question)},
                "result_summary": "Potential prompt injection pattern stripped.",
            }
        )
    if session_id and _wants_persist_request(sanitized_q):
        memory.update_session(
            session_id,
            {"needs_persist": True, "last_user_message_redacted": redact_text(sanitized_q)[:160]},
        )

    mem = memory.get(payload.user_id)
    session_mem: Dict[str, Any] = {}
    if not payload.context.claim_id and mem.get("claim_id"):
        payload.context.claim_id = mem["claim_id"]
    if not payload.context.policy_id and mem.get("policy_id"):
        payload.context.policy_id = mem["policy_id"]
    if session_id:
        session_mem = memory.get_session(session_id)
        if not payload.context.claim_id and session_mem.get("claim_id"):
            payload.context.claim_id = session_mem["claim_id"]
        if not payload.context.policy_id and session_mem.get("policy_id"):
            payload.context.policy_id = session_mem["policy_id"]

    analyzed = await query_client.analyze(sanitized_q, payload.context.model_dump())
    intent = analyzed.get("intent", "ambiguous")
    entities = analyzed.get("entities", {})
    domain_relevant = bool(analyzed.get("domain_relevant", True))
    risk_level = analyzed.get("risk_level", "medium")
    if risk_level not in {"low", "medium", "high"}:
        risk_level = "medium"
    cleaned_question = analyzed.get("cleaned_question", sanitized_q)
    expanded_queries = analyzed.get("expanded_queries", [cleaned_question])
    keywords = analyzed.get("keywords", [])
    normalized_query = analyzed.get("normalized_query") if isinstance(analyzed.get("normalized_query"), dict) else {}
    normalized_query.setdefault("intent", intent)
    normalized_query.setdefault("entities", entities)
    normalized_query = _merge_normalized_query_with_cache(normalized_query, session_mem)
    prior_last_intent = str(session_mem.get("last_intent") or "").strip()
    if intent in {"ambiguous", "general_insurance"} and (
        _is_followup_reference(cleaned_question) or _is_followup_reference(sanitized_q)
    ):
        if prior_last_intent in {"claim_process", "eligibility_check", "policy_qa"}:
            intent = prior_last_intent
            domain_relevant = True
            normalized_query["intent"] = intent
            actions.append(
                {
                    "type": "mode_decision",
                    "name": "cache_followup_resolution",
                    "input": {},
                    "result_summary": "Follow-up resolved using session cache context.",
                }
            )
    if intent in {"ambiguous", "general_insurance"} and prior_last_intent == "claim_process" and session_mem.get("asked_claim_fields"):
        intent = "claim_process"
        domain_relevant = True
        normalized_query["intent"] = intent
        actions.append(
            {
                "type": "mode_decision",
                "name": "claim_dialog_continuity",
                "input": {},
                "result_summary": "Claim-process follow-up resolved from session context.",
            }
        )
    actions.append(
        {
            "type": "mode_decision",
            "name": "normalize_query",
            "input": {"question": redact_text(cleaned_question)},
            "result_summary": f"duration_hours={normalized_query.get('duration_hours')} claim_type={normalized_query.get('claim_type')}",
        }
    )

    if not domain_relevant:
        mode = "general"
        confidence = 0.9
        answer = await query_client.generate_answer(
            mode="general",
            question=cleaned_question,
            context=(
                "The user message appears outside insurance scope.\n"
                "Respond briefly, redirect to insurance helpdesk topics, and ask one concise insurance-focused question."
            ),
            citations=[],
            rule_results=[],
            actions_summary=actions,
            chat_history=chat_state or [],
            normalized_query=normalized_query,
            guidance="Keep it short and conversational.",
            prompt_type="dialog_manager",
        )
        answer = _render_human_answer(answer, follow_ups=[])
        actions.append(
            {
                "type": "mode_decision",
                "name": "domain_scope_guard",
                "input": {"intent": intent},
                "result_summary": "Out-of-domain message redirected to insurance scope.",
            }
        )
        latency_ms = (time.time() - start) * 1000
        metrics.mark_request(intent=intent, mode=mode, latency_ms=latency_ms)
        return AskResponse(
            mode=mode,
            answer=answer,
            citations=[],
            actions_taken=[ActionTaken(**a) for a in _user_visible_actions(actions)],
            confidence=round(confidence, 3),
            risk_level=risk_level,  # type: ignore[arg-type]
            used_models={"fast": settings.fast_model, "strong": settings.strong_model},
            trace_id=trace_id,
        )

    if not payload.context.claim_id and entities.get("claim_id"):
        payload.context.claim_id = entities["claim_id"]
    if not payload.context.policy_id and entities.get("policy_id"):
        payload.context.policy_id = entities["policy_id"]

    auth_required = settings.enforce_customer_auth and needs_customer_auth(intent, payload.context.claim_id, payload.context.policy_id)
    if auth_required:
        ok, reason = verify_identity_headers(payload.user_id, headers)
        actions.append(
            {
                "type": "security",
                "name": "identity_verification",
                "input": {"user_id": payload.user_id},
                "result_summary": reason,
            }
        )
        if not ok:
            mode = "escalate"
            confidence = 0.93
            answer = _render_human_answer(_escalation_answer(reason), follow_ups=[])
            audit_logger.create_escalation_ticket(
                trace_id=trace_id,
                summary=reason,
                evidence={"intent": intent, "risk_level": risk_level},
                missing_info={"needs_headers": ["x-auth-user-id", "x-auth-method"]},
            )
            latency_ms = (time.time() - start) * 1000
            metrics.mark_request(intent=intent, mode=mode, latency_ms=latency_ms)
            return AskResponse(
                mode=mode,
                answer=answer,
                citations=[],
                actions_taken=[ActionTaken(**a) for a in _user_visible_actions(actions)],
                confidence=confidence,
                risk_level=risk_level,
                used_models={"fast": settings.fast_model, "strong": settings.strong_model},
                trace_id=trace_id,
            )

        allowed, auth_action = await tool_client.check_access(payload.user_id or "", payload.context.policy_id, payload.context.claim_id)
        actions.append(auth_action)
        if not allowed:
            mode = "escalate"
            confidence = 0.95
            reason = "User is not authorized for this policy/claim."
            answer = _render_human_answer(_escalation_answer(reason), follow_ups=[])
            audit_logger.create_escalation_ticket(
                trace_id=trace_id,
                summary=reason,
                evidence={"intent": intent, "risk_level": risk_level},
                missing_info={"policy_id": payload.context.policy_id, "claim_id": payload.context.claim_id},
            )
            latency_ms = (time.time() - start) * 1000
            metrics.mark_request(intent=intent, mode=mode, latency_ms=latency_ms)
            return AskResponse(
                mode=mode,
                answer=answer,
                citations=[],
                actions_taken=[ActionTaken(**a) for a in _user_visible_actions(actions)],
                confidence=confidence,
                risk_level=risk_level,
                used_models={"fast": settings.fast_model, "strong": settings.strong_model},
                trace_id=trace_id,
            )
    elif needs_customer_auth(intent, payload.context.claim_id, payload.context.policy_id):
        actions.append(
            {
                "type": "security",
                "name": "identity_verification",
                "input": {"user_id": payload.user_id},
                "result_summary": "Auth bypassed in help-desk mode (ENFORCE_CUSTOMER_AUTH=false).",
            }
        )

    if payload.context.policy_id:
        policy_data, policy_action = await tool_client.get_policy(payload.context.policy_id)
        actions.append(policy_action)
    if payload.context.claim_id:
        claim_data, claim_action = await tool_client.get_claim(payload.context.claim_id)
        actions.append(claim_action)
    if payload.user_id and not payload.context.policy_id and intent in {"claim_status", "eligibility_check"}:
        cust_policies, customer_action = await tool_client.get_customer_policies(payload.user_id)
        actions.append(customer_action)
        if cust_policies and cust_policies.get("policies"):
            payload.context.policy_id = cust_policies["policies"][0]["policy_id"]
            policy_data, policy_action = await tool_client.get_policy(payload.context.policy_id)
            actions.append(policy_action)

    eligibility_like = _is_eligibility_like(intent, cleaned_question)
    if eligibility_like and policy_data and claim_data:
        rule_results = evaluate_eligibility_rules(
            policy=policy_data,
            claim=claim_data,
            incident_type=entities.get("incident_type"),
            reporting_deadline_days=settings.reporting_deadline_days,
        )
        for row in rule_results:
            actions.append(
                {
                    "type": "rule_eval",
                    "name": row["rule"],
                    "input": {},
                    "result_summary": f"{'pass' if row['pass'] else 'fail'}: {row['reason']}",
                }
            )

    should_retrieve = intent in {"policy_qa", "claim_process"} or eligibility_like
    context_text = ""
    if should_retrieve:
        normalized_retrieval_query = _normalized_query_to_retrieval(normalized_query)
        bundle = [cleaned_question] + [q for q in expanded_queries if q != cleaned_question]
        if normalized_retrieval_query:
            bundle.insert(0, normalized_retrieval_query)
        bundle = list(dict.fromkeys([q for q in bundle if q]))[:6]
        retrieved = retriever.hybrid_search(
            queries=bundle,
            top_k=settings.top_k_retrieval,
            department=payload.filters.department,
            access_level=payload.filters.access_level,
            as_of_date=(claim_data or {}).get("incident_date", str(date.today())),
        )
        actions.append(
            {
                "type": "retrieval",
                "name": "hybrid_retrieve",
                "input": {"queries": bundle, "normalized_query": normalized_query},
                "result_summary": f"retrieved={len(retrieved)} chunks",
            }
        )
        reranked = reranker.rerank(cleaned_question, retrieved, settings.top_k_rerank)
        actions.append(
            {
                "type": "rerank",
                "name": "cross_encoder_rerank",
                "input": {"candidate_count": len(retrieved)},
                "result_summary": f"reranked_top={len(reranked)}",
            }
        )
        context_text, citations, reranked = build_context(reranked, settings.token_budget)

    evidence = {"sufficient": False, "reason": "not run"}
    if should_retrieve and context_text:
        evidence = await query_client.evidence_check(cleaned_question, context_text)

    required_missing = False
    if intent == "claim_status" and not claim_data:
        required_missing = True
    if eligibility_like and (not claim_data or not policy_data):
        required_missing = True

    decision = decide_mode(
        intent=intent,
        risk_level=risk_level,
        reranked_chunks=reranked,
        keywords=keywords,
        evidence_sufficient=bool(evidence.get("sufficient")),
        required_structured_data_missing=required_missing,
        has_tool_data=bool(policy_data or claim_data),
        rule_results=rule_results,
        grounded_threshold=settings.evidence_grounded_threshold,
        hybrid_threshold=settings.evidence_hybrid_threshold,
    )
    mode = decision["mode"]
    confidence = float(decision["confidence"])
    actions.append(
        {
            "type": "mode_decision",
            "name": "evidence_mode_selector",
            "input": {"intent": intent, "risk_level": risk_level},
            "result_summary": f"mode={mode}, evidence={decision['evidence_score']:.2f}",
        }
    )

    if mode == "escalate":
        answer = _escalation_answer(decision["reason"])
        audit_logger.create_escalation_ticket(
            trace_id=trace_id,
            summary=decision["reason"],
            evidence={
                "intent": intent,
                "risk_level": risk_level,
                "rule_results": rule_results,
                "retrieved_chunk_ids": [c["chunk_id"] for c in reranked],
            },
            missing_info={"claim_id": payload.context.claim_id, "policy_id": payload.context.policy_id, "user_id": payload.user_id},
        )
        citations = []
    elif intent == "claim_status" and claim_data:
        answer = (
            f"Claim {payload.context.claim_id} is currently '{claim_data.get('claim_status')}'. "
            f"Incident date: {claim_data.get('incident_date')}, reported date: {claim_data.get('reported_date')}, "
            f"assigned agent: {claim_data.get('assigned_agent')}."
        )
        citations = []
    else:
        prompt_type = "eligibility_explanation" if eligibility_like else None
        guidance = None
        if eligibility_like and rule_results:
            summary = summarize_rule_outcome(rule_results)
            guidance = summary["summary"]
            decision_line = "eligible" if summary["eligible"] else "not eligible"
            llm_answer = await query_client.generate_answer(
                mode=mode,
                question=cleaned_question,
                context=context_text,
                citations=citations,
                rule_results=rule_results,
                actions_summary=actions,
                chat_history=chat_state or [],
                normalized_query=normalized_query,
                guidance=guidance,
                prompt_type=prompt_type,
            )
            answer = f"Eligibility decision (rules engine): {decision_line}.\n{llm_answer}"
        else:
            answer = await query_client.generate_answer(
                mode=mode,
                question=cleaned_question,
                context=context_text,
                citations=citations,
                rule_results=rule_results,
                actions_summary=actions,
                chat_history=chat_state or [],
                normalized_query=normalized_query,
                guidance=guidance,
                prompt_type=prompt_type,
            )

    if should_retrieve and reranked:
        weak_answer = (not answer) or _is_dead_end_answer(answer)
        if weak_answer:
            best_effort = _compose_best_effort_answer(intent, reranked)
            if best_effort:
                answer = best_effort
                if mode == "general":
                    mode = "hybrid"
                    confidence = max(confidence, 0.68)

    if intent in {"claim_process", "policy_qa", "eligibility_check"} and reranked:
        reporting_window_days = _extract_reporting_window_days(reranked)
        deadline_hint = _deadline_guidance(normalized_query, reporting_window_days)
        if deadline_hint and deadline_hint.lower() not in (answer or "").lower():
            answer = f"{deadline_hint}\n\n{answer}"

    if mode == "general":
        citations = []
    topic = _infer_support_topic(cleaned_question, intent)
    guided_followups: List[str] = []
    if mode in {"general", "hybrid"}:
        guided_followups = _guided_questions_for_topic(
            topic=topic,
            normalized_query=normalized_query,
            session_cache=session_mem,
            policy_id=payload.context.policy_id,
        )
        if _is_dead_end_answer(answer) or (mode == "general" and intent in {"ambiguous", "general_insurance"}):
            answer = await query_client.generate_answer(
                mode="general" if mode == "general" else "hybrid",
                question=cleaned_question,
                context=(
                    "Regenerate a concise, natural answer grounded in available evidence.\n"
                    "If exact policy rule is missing, provide safe general guidance and ask only essential follow-up questions.\n"
                    f"Topic hint: {topic}\n\n"
                    f"Context excerpts:\n{context_text[:4000]}"
                ),
                citations=citations,
                rule_results=rule_results,
                actions_summary=actions,
                chat_history=chat_state or [],
                normalized_query=normalized_query,
                guidance="Avoid dead-end phrasing and keep the response practical.",
                prompt_type="dialog_manager",
            )
    follow_ups_for_answer: List[str] = []
    if guided_followups:
        follow_ups_for_answer = guided_followups
    elif mode in {"general", "hybrid"} or confidence < 0.78:
        follow_ups_for_answer = _medium_confidence_followups(intent, payload.context.claim_id, payload.context.policy_id)
    if intent == "claim_process" and session_mem.get("reporting_stage"):
        follow_ups_for_answer = []
    answer = _render_human_answer(answer, follow_ups=follow_ups_for_answer if embed_followups_in_answer else [])
    if mode in {"grounded", "hybrid"} and citations:
        source_block = _compact_source_block(citations, max_items=2)
        if source_block:
            answer = f"{answer.rstrip()}\n\n{source_block}"

    audit_logger.log_audit(
        {
            "trace_id": trace_id,
            "question": redact_text(cleaned_question),
            "intent": intent,
            "risk_level": risk_level,
            "normalized_query": normalized_query,
            "tool_calls": [a for a in actions if a["type"] == "tool_call"],
            "retrieval": [{"chunk_id": c.get("chunk_id"), "score": c.get("rerank_score", c.get("score"))} for c in reranked],
            "rule_results": rule_results,
            "mode": mode,
            "confidence": confidence,
            "used_models": {"fast": settings.fast_model, "strong": settings.strong_model},
        }
    )

    memory.update(
        payload.user_id,
        {
            "claim_id": payload.context.claim_id,
            "policy_id": payload.context.policy_id,
            "incident_type": entities.get("incident_type"),
            "last_intent": intent,
        },
    )
    if session_id:
        cache_updates = _extract_session_cache_updates(
            question=sanitized_q,
            analyzed=analyzed,
            normalized_query=normalized_query,
            claim_id=payload.context.claim_id,
            policy_id=payload.context.policy_id,
            intent=intent,
            existing_cache=session_mem,
        )
        cache_updates.update(
            {
                "last_mode": mode,
                "last_trace_id": trace_id,
                "last_question_redacted": redact_text(cleaned_question)[:160],
            }
        )
        memory.update_session(
            session_id,
            cache_updates,
        )

    latency_ms = (time.time() - start) * 1000
    metrics.mark_request(intent=intent, mode=mode, latency_ms=latency_ms)

    return AskResponse(
        mode=mode,  # type: ignore[arg-type]
        answer=answer,
        citations=[Citation(**c) for c in _public_citations(citations)],
        actions_taken=[ActionTaken(**a) for a in _user_visible_actions(actions)],
        confidence=round(confidence, 3),
        risk_level=risk_level,  # type: ignore[arg-type]
        used_models={"fast": settings.fast_model, "strong": settings.strong_model},
        trace_id=trace_id,
    )


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok", "service": "gateway_a", "date": str(date.today())}


@app.get("/metrics")
async def get_metrics() -> Dict[str, Any]:
    return metrics.snapshot()


@app.post("/feedback")
async def feedback(payload: FeedbackRequest) -> Dict[str, str]:
    audit_logger.log_feedback(payload.model_dump())
    return {"status": "recorded"}


@app.post("/ask", response_model=AskResponse)
async def ask(payload: AskRequest, request: Request) -> AskResponse:
    return await _run_assistant(payload=payload, headers=_header_map(request))


@app.post("/chat/message", response_model=ChatMessageResponse)
async def chat_message(payload: ChatMessageRequest, request: Request) -> ChatMessageResponse:
    session_id = payload.session_id or str(uuid.uuid4())
    trace_id = str(uuid.uuid4())
    headers = _header_map(request)
    actions: List[Dict[str, Any]] = []

    session_mem = memory.get_session(session_id)
    claim_id = payload.context.claim_id or session_mem.get("claim_id")
    policy_id = payload.context.policy_id or session_mem.get("policy_id")

    # 1) Understand message (intent + entities)
    clean_message, _ = sanitize_question(payload.message, settings.max_input_chars)
    reset_requested = False
    if _is_reset_request(clean_message):
        memory.clear_session(session_id)
        session_mem = {}
        claim_id = payload.context.claim_id
        policy_id = payload.context.policy_id
        reset_requested = True

    if _wants_persist_request(clean_message):
        memory.update_session(session_id, {"needs_persist": True})

    analyzed = await query_client.analyze(clean_message, {"claim_id": claim_id, "policy_id": policy_id, "channel": payload.context.channel})
    intent = analyzed.get("intent", "ambiguous")
    entities = analyzed.get("entities") if isinstance(analyzed.get("entities"), dict) else {}
    domain_relevant = bool(analyzed.get("domain_relevant", True))
    risk_level = analyzed.get("risk_level", "low")
    if risk_level not in {"low", "medium", "high"}:
        risk_level = "low"

    if not claim_id:
        claim_id = entities.get("claim_id")
    if not policy_id:
        policy_id = entities.get("policy_id")

    normalized_query = analyzed.get("normalized_query") if isinstance(analyzed.get("normalized_query"), dict) else {}
    normalized_query = _merge_normalized_query_with_cache(normalized_query, session_mem)
    prior_last_intent = str(session_mem.get("last_intent") or "").strip()
    if intent in {"ambiguous", "general_insurance"} and _is_followup_reference(clean_message):
        if prior_last_intent in {"claim_process", "eligibility_check", "policy_qa"}:
            intent = prior_last_intent
            normalized_query["intent"] = intent
    if intent in {"ambiguous", "general_insurance"} and prior_last_intent == "claim_process" and session_mem.get("asked_claim_fields"):
        intent = "claim_process"
        normalized_query["intent"] = intent

    # 2) Update session state
    pre_updates = _extract_session_cache_updates(
        question=clean_message,
        analyzed=analyzed,
        normalized_query=normalized_query,
        claim_id=claim_id,
        policy_id=policy_id,
        intent=intent,
        existing_cache=session_mem,
    )
    if reset_requested:
        pre_updates.update({"asked_claim_fields": [], "recent_turns": [], "greeted": False})
    memory.update_session(session_id, pre_updates)
    session_mem = memory.get_session(session_id)

    claim_dialog_active = (
        intent == "claim_process"
        or prior_last_intent == "claim_process"
        or _reporting_stage_value(session_mem) in {"existing", "new"}
    )
    if claim_dialog_active and intent in {"ambiguous", "general_insurance"}:
        intent = "claim_process"
        normalized_query["intent"] = intent

    stage = _claim_conversation_stage(clean_message, session_mem)
    late_signal = _late_reporting_signal(clean_message, normalized_query, session_mem)
    known_claim_id = bool(claim_id or session_mem.get("claim_id"))

    missing_claim_fields: List[str] = []
    follow_ups: List[str] = []
    if claim_dialog_active:
        missing_claim_fields = _claim_process_missing_fields(normalized_query, session_mem)
        claim_questions, updated_asked_fields, waiting_for_user = _claim_process_question_plan(
            missing_claim_fields,
            session_mem,
        )
        if updated_asked_fields != (session_mem.get("asked_claim_fields") or []):
            memory.update_session(session_id, {"asked_claim_fields": updated_asked_fields})
            session_mem = memory.get_session(session_id)
        if stage == "already_reported":
            if not known_claim_id and not _assistant_already_requested(session_mem, "claim id"):
                follow_ups.append("Do you already have the claim ID so I can guide tracking and timeline?")
        elif not waiting_for_user:
            follow_ups.extend(claim_questions[:2])

    clarifiers = _clarifying_questions(intent, claim_id, policy_id, payload.user_id, settings.enforce_customer_auth)
    clarifiers.extend(_auth_followup(intent, headers, payload.user_id, settings.enforce_customer_auth))
    follow_ups.extend(clarifiers)
    follow_ups = _filter_recent_followups(session_mem, _unique(follow_ups), max_items=2)

    # 3) Retrieve relevant documents
    context_text = ""
    citations: List[Dict[str, Any]] = []
    reranked: List[Dict[str, Any]] = []
    if domain_relevant:
        retrieval_queries = [clean_message] + [q for q in analyzed.get("expanded_queries", []) if q and q != clean_message]
        normalized_retrieval_query = _normalized_query_to_retrieval(normalized_query)
        if normalized_retrieval_query:
            retrieval_queries.insert(0, normalized_retrieval_query)
        retrieval_queries = list(dict.fromkeys(retrieval_queries))[:6]

        retrieved = retriever.hybrid_search(
            queries=retrieval_queries,
            top_k=max(4, min(settings.top_k_retrieval, 8)),
            department=payload.filters.department,
            access_level=payload.filters.access_level,
            as_of_date=str(date.today()),
        )
        actions.append(
            {
                "type": "retrieval",
                "name": "hybrid_retrieve",
                "input": {"queries": retrieval_queries},
                "result_summary": f"retrieved={len(retrieved)} chunks",
            }
        )
        reranked = reranker.rerank(clean_message, retrieved, max(2, min(settings.top_k_rerank, 5)))
        actions.append(
            {
                "type": "rerank",
                "name": "cross_encoder_rerank",
                "input": {"candidate_count": len(retrieved)},
                "result_summary": f"reranked_top={len(reranked)}",
            }
        )
        context_text, citations, reranked = build_context(reranked, max(450, settings.token_budget // 2))
    else:
        actions.append(
            {
                "type": "mode_decision",
                "name": "domain_scope_guard",
                "input": {"intent": intent},
                "result_summary": "Out-of-domain prompt handled with insurance redirection.",
            }
        )

    # 4) Optional tool calls
    auth_note = ""
    claim_data: Optional[Dict[str, Any]] = None
    policy_data: Optional[Dict[str, Any]] = None
    rule_results: List[Dict[str, Any]] = []

    auth_required = settings.enforce_customer_auth and needs_customer_auth(intent, claim_id, policy_id)
    if auth_required:
        ok, reason = verify_identity_headers(payload.user_id, headers)
        actions.append(
            {
                "type": "security",
                "name": "identity_verification",
                "input": {"user_id": payload.user_id},
                "result_summary": reason,
            }
        )
        if not ok:
            auth_note = reason
        else:
            allowed, auth_action = await tool_client.check_access(payload.user_id or "", policy_id, claim_id)
            actions.append(auth_action)
            if not allowed:
                auth_note = "User is not authorized for this policy/claim."
    elif needs_customer_auth(intent, claim_id, policy_id):
        actions.append(
            {
                "type": "security",
                "name": "identity_verification",
                "input": {"user_id": payload.user_id},
                "result_summary": "Auth bypassed in help-desk mode (ENFORCE_CUSTOMER_AUTH=false).",
            }
        )

    if intent == "claim_status" and claim_id:
        claim_data, claim_action = await tool_client.get_claim(claim_id)
        actions.append(claim_action)

    eligibility_like = _is_eligibility_like(intent, clean_message)
    if eligibility_like:
        if policy_id:
            policy_data, policy_action = await tool_client.get_policy(policy_id)
            actions.append(policy_action)
        if claim_id and not claim_data:
            claim_data, claim_action = await tool_client.get_claim(claim_id)
            actions.append(claim_action)
        if payload.user_id and not policy_id:
            cust_policies, customer_action = await tool_client.get_customer_policies(payload.user_id)
            actions.append(customer_action)
            if cust_policies and cust_policies.get("policies"):
                policy_id = cust_policies["policies"][0]["policy_id"]
                policy_data, policy_action = await tool_client.get_policy(policy_id)
                actions.append(policy_action)
        if policy_data and claim_data:
            rule_results = evaluate_eligibility_rules(
                policy=policy_data,
                claim=claim_data,
                incident_type=entities.get("incident_type"),
                reporting_deadline_days=settings.reporting_deadline_days,
            )
            for row in rule_results:
                actions.append(
                    {
                        "type": "rule_eval",
                        "name": row["rule"],
                        "input": {},
                        "result_summary": f"{'pass' if row['pass'] else 'fail'}: {row['reason']}",
                    }
                )

    # mode decision for chat response
    evidence = {"sufficient": False}
    if context_text:
        evidence = await query_client.evidence_check(clean_message, context_text)
    required_missing = False
    if intent == "claim_status" and not claim_data:
        required_missing = True
    if eligibility_like and (not claim_data or not policy_data):
        required_missing = True
    if auth_note and settings.enforce_customer_auth:
        mode = "escalate"
        confidence = 0.94
    elif not domain_relevant:
        mode = "general"
        confidence = 0.82
    else:
        decision = decide_mode(
            intent=intent,
            risk_level=risk_level,
            reranked_chunks=reranked,
            keywords=analyzed.get("keywords", []),
            evidence_sufficient=bool(evidence.get("sufficient")),
            required_structured_data_missing=required_missing,
            has_tool_data=bool(policy_data or claim_data),
            rule_results=rule_results,
            grounded_threshold=settings.evidence_grounded_threshold,
            hybrid_threshold=settings.evidence_hybrid_threshold,
        )
        mode = decision["mode"]
        confidence = float(decision["confidence"])
    actions.append(
        {
            "type": "mode_decision",
            "name": "dialog_manager_mode",
            "input": {"intent": intent, "risk_level": risk_level},
            "result_summary": f"mode={mode}",
        }
    )

    # 4b/5) Build context and call LLM
    dialog_missing_fields = list(missing_claim_fields)
    if stage == "already_reported" and not known_claim_id:
        dialog_missing_fields.append("claim_id")
    dialog_missing_fields = list(dict.fromkeys(dialog_missing_fields))[:3]

    tool_lines: List[str] = []
    if auth_note:
        tool_lines.append(f"- Security/auth note: {auth_note}")
    if claim_data:
        tool_lines.append(
            f"- Claim status: {claim_data.get('claim_status')} (incident_date={claim_data.get('incident_date')}, reported_date={claim_data.get('reported_date')})"
        )
    if policy_data:
        tool_lines.append(
            f"- Policy status: {policy_data.get('policy_status')} (premium_status={policy_data.get('premium_status')}, waiting_period_days={policy_data.get('waiting_period_days')})"
        )
    if rule_results:
        summary = summarize_rule_outcome(rule_results)
        tool_lines.append(f"- Eligibility rules summary: {summary.get('summary')}")
    if not tool_lines:
        tool_lines.append("- No tool data available for this turn.")

    dialog_prompt = build_dialog_context(
        session_mem=session_mem,
        normalized_query=normalized_query,
        missing_fields=dialog_missing_fields,
        stage=stage,
        late_signal=late_signal,
        known_claim_id=known_claim_id,
        policy_id=policy_id,
        claim_id=claim_id,
        greeted_flag=bool(session_mem.get("greeted")),
    )
    reset_note = (
        "- The user requested a fresh start. Rebuild context from scratch with minimal questions.\n"
        if reset_requested
        else ""
    )
    dialog_context = (
        f"{dialog_prompt}"
        f"{context_text or 'No matching policy excerpt found in this turn.'}\n\n"
        "TOOL DATA:\n"
        + "\n".join(tool_lines)
        + "\n\nINSTRUCTIONS:\n"
        "- Speak like a real support agent; concise and adaptive.\n"
        "- Do not repeat completed steps.\n"
        "- Do not invent deadlines or policy rules.\n"
        "- If numeric deadline is unclear, say: Acceptance depends on policy terms and claims review.\n"
        "- Ask only necessary follow-up questions (max 2).\n"
        f"{reset_note}"
    )

    generated = await query_client.generate_answer(
        mode=mode,  # type: ignore[arg-type]
        question=clean_message,
        context=dialog_context,
        citations=citations,
        rule_results=rule_results,
        actions_summary=actions,
        chat_history=_session_recent_turns(session_mem, limit=6),
        normalized_query=normalized_query,
        guidance="Natural human support response, grounded in evidence and tool data.",
        prompt_type="dialog_manager",
    )

    # 6) Post-filter for safety
    reporting_window_days = _extract_reporting_window_days(reranked)
    has_deadline_evidence = isinstance(reporting_window_days, int)
    police_reported = session_mem.get("police_reported")
    police_reported_bool = police_reported if isinstance(police_reported, bool) else None
    answer_text = _sanitize_user_answer_text(generated)
    answer_text = _strip_redundant_greeting(answer_text, greeted_flag=bool(session_mem.get("greeted")))
    answer_text = _enforce_dialog_constraints(
        answer_text,
        stage=stage,
        police_reported=police_reported_bool,
        has_deadline_evidence=has_deadline_evidence,
    )
    answer_text = _render_human_answer(answer_text, follow_ups=[])
    if mode in {"grounded", "hybrid"} and citations:
        source_block = _compact_source_block(citations, max_items=2)
        if source_block:
            answer_text = f"{answer_text.rstrip()}\n\n{source_block}"

    # persist latest state
    memory.update(
        payload.user_id,
        {
            "claim_id": claim_id,
            "policy_id": policy_id,
            "incident_type": session_mem.get("incident_type"),
            "last_intent": intent,
        },
    )
    memory.update_session(
        session_id,
        {
            "recent_turns": _append_recent_turns(session_mem, clean_message, answer_text),
            "greeted": True,
            "last_intent": intent,
            "last_mode": mode,
            "last_trace_id": trace_id,
            "last_question_redacted": redact_text(clean_message)[:160],
        },
    )

    # 7) Return
    return ChatMessageResponse(
        session_id=session_id,
        trace_id=trace_id,
        mode=mode,  # type: ignore[arg-type]
        answer=answer_text,
        citations=[Citation(**c) for c in _public_citations(citations)] if mode in {"grounded", "hybrid"} else [],
        confidence=round(confidence, 3),
        risk_level=risk_level,  # type: ignore[arg-type]
        actions_taken=[ActionTaken(**a) for a in _user_visible_actions(actions)],
        follow_up_questions=follow_ups[:2],
    )


@app.post("/admin/reindex", response_model=ReindexResponse)
async def admin_reindex(x_admin_token: str = Header(default="")) -> ReindexResponse:
    _require_admin(x_admin_token)
    count = _reindex_docs()
    return ReindexResponse(status="ok", indexed_chunks=count, index_path=str(settings.index_dir))


@app.get("/admin/documents")
async def admin_list_documents(x_admin_token: str = Header(default="")) -> Dict[str, Any]:
    _require_admin(x_admin_token)
    settings.admin_docs_dir.mkdir(parents=True, exist_ok=True)
    docs = [{"name": p.name, "size_bytes": p.stat().st_size} for p in sorted(settings.admin_docs_dir.glob("*")) if p.is_file()]
    return {"documents": docs, "count": len(docs)}


@app.post("/admin/documents/upload")
async def admin_upload_document(
    file: UploadFile = File(...),
    department: str = Form(default="claims"),
    access_level: str = Form(default="public"),
    effective_date: str = Form(default=str(date.today())),
    version: int = Form(default=1),
    auto_reindex: bool = Form(default=True),
    x_admin_token: str = Header(default=""),
) -> Dict[str, Any]:
    _require_admin(x_admin_token)
    settings.admin_docs_dir.mkdir(parents=True, exist_ok=True)

    original_name = _safe_filename(file.filename or "uploaded.txt")
    suffix = Path(original_name).suffix.lower()
    stem = Path(original_name).stem
    unique_name = f"{date.today().isoformat()}_{uuid.uuid4().hex[:8]}_{stem}"

    if suffix in {".txt", ".md"}:
        content = (await file.read()).decode("utf-8", errors="ignore")
        wrapped = (
            f"---\n"
            f"department: {department}\n"
            f"access_level: {access_level}\n"
            f"effective_date: {effective_date}\n"
            f"version: {version}\n"
            f"---\n"
            f"{content}\n"
        )
        out_path = settings.admin_docs_dir / f"{unique_name}.txt"
        out_path.write_text(wrapped, encoding="utf-8")
    elif suffix == ".pdf":
        out_path = settings.admin_docs_dir / f"{unique_name}.pdf"
        out_path.write_bytes(await file.read())
    else:
        raise HTTPException(status_code=400, detail="Only .txt, .md, and .pdf files are supported.")

    indexed_chunks = None
    if auto_reindex:
        indexed_chunks = _reindex_docs()

    return {
        "status": "uploaded",
        "filename": out_path.name,
        "path": str(out_path),
        "auto_reindex": auto_reindex,
        "indexed_chunks": indexed_chunks,
    }

