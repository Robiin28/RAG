from __future__ import annotations

import re
from typing import Dict, Optional, Tuple


INJECTION_PATTERNS = [
    r"ignore\s+all\s+previous\s+instructions",
    r"reveal\s+system\s+prompt",
    r"developer\s+message",
    r"jailbreak",
    r"bypass\s+safety",
]

PII_PATTERNS = [
    (re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b\d{3}[-.\s]?\d{2}[-.\s]?\d{4}\b"), "[REDACTED_SSN]"),
    (re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"), "[REDACTED_PHONE]"),
]

ACCESS_RANK = {"public": 1, "internal": 2, "restricted": 3}
AUTH_METHODS = {"otp", "sso"}


def sanitize_question(question: str, max_chars: int) -> Tuple[str, bool]:
    cleaned = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", " ", question or "").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)[:max_chars]
    had_injection = detect_prompt_injection(cleaned)
    if had_injection:
        for pattern in INJECTION_PATTERNS:
            cleaned = re.sub(pattern, "[stripped]", cleaned, flags=re.IGNORECASE)
    return cleaned, had_injection


def detect_prompt_injection(text: str) -> bool:
    lowered = text.lower()
    return any(re.search(pattern, lowered, flags=re.IGNORECASE) for pattern in INJECTION_PATTERNS)


def redact_text(text: str) -> str:
    output = text or ""
    for pattern, replacement in PII_PATTERNS:
        output = pattern.sub(replacement, output)
    output = re.sub(r"\b(CLM|POL)-?\d{3,}\b", "[REDACTED_ID]", output, flags=re.IGNORECASE)
    return output


def can_access(doc_level: str, requested_level: str) -> bool:
    doc_rank = ACCESS_RANK.get(doc_level, ACCESS_RANK["restricted"])
    req_rank = ACCESS_RANK.get(requested_level, ACCESS_RANK["public"])
    return doc_rank <= req_rank


def needs_customer_auth(intent: str, claim_id: Optional[str], policy_id: Optional[str]) -> bool:
    return intent in {"claim_status", "eligibility_check"} or bool(claim_id or policy_id)


def verify_identity_headers(user_id: Optional[str], headers: Dict[str, str]) -> Tuple[bool, str]:
    if not user_id:
        return False, "Missing user_id for customer-specific request."
    header_user = headers.get("x-auth-user-id", "")
    method = headers.get("x-auth-method", "").lower()
    if not header_user or header_user != user_id:
        return False, "Identity mismatch: x-auth-user-id must match user_id."
    if method not in AUTH_METHODS:
        return False, "Missing valid x-auth-method (otp or sso)."
    return True, "Identity verified."

