from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional


def _avg_top_score(chunks: List[Dict[str, Any]], top_n: int = 3) -> float:
    if not chunks:
        return 0.0
    scores = [float(c.get("rerank_score", c.get("score", 0.0))) for c in chunks[:top_n]]
    return max(0.0, min(1.0, sum(scores) / max(1, len(scores))))


def _keyword_overlap_score(keywords: Iterable[str], chunks: List[Dict[str, Any]]) -> float:
    kw = {k.lower() for k in keywords if k}
    if not kw or not chunks:
        return 0.0
    text = " ".join((c.get("text", "") or "").lower() for c in chunks[:5])
    matched = sum(1 for token in kw if token in text)
    return matched / max(1, len(kw))


def decide_mode(
    intent: str,
    risk_level: str,
    reranked_chunks: List[Dict[str, Any]],
    keywords: List[str],
    evidence_sufficient: bool,
    required_structured_data_missing: bool,
    has_tool_data: bool,
    rule_results: Optional[List[Dict[str, Any]]] = None,
    grounded_threshold: float = 0.66,
    hybrid_threshold: float = 0.40,
) -> Dict[str, Any]:
    avg_score = _avg_top_score(reranked_chunks)
    overlap = _keyword_overlap_score(keywords, reranked_chunks)
    sufficiency_bonus = 0.15 if evidence_sufficient else -0.04
    evidence_score = max(0.0, min(1.0, (0.65 * avg_score) + (0.35 * overlap) + sufficiency_bonus))

    if required_structured_data_missing:
        return {"mode": "escalate", "confidence": 0.92, "evidence_score": evidence_score, "reason": "Required customer data missing."}

    if risk_level == "high" and evidence_score < 0.85:
        return {"mode": "escalate", "confidence": 0.90, "evidence_score": evidence_score, "reason": "High-risk query requires human review."}

    if intent == "claim_status":
        if has_tool_data:
            return {"mode": "grounded", "confidence": 0.93, "evidence_score": evidence_score, "reason": "Claim status resolved from tools."}
        return {"mode": "escalate", "confidence": 0.89, "evidence_score": evidence_score, "reason": "Claim status unavailable."}

    if intent == "eligibility_check":
        if not has_tool_data:
            return {"mode": "escalate", "confidence": 0.91, "evidence_score": evidence_score, "reason": "Eligibility requires policy and claim data."}
        failed = any(not r.get("pass", False) for r in (rule_results or []))
        if evidence_score >= hybrid_threshold:
            return {"mode": "grounded", "confidence": 0.88 if failed else 0.91, "evidence_score": evidence_score, "reason": "Eligibility from rules; docs support explanation."}
        return {"mode": "general", "confidence": 0.72, "evidence_score": evidence_score, "reason": "Eligibility determined by rules; limited document evidence."}

    if evidence_score >= grounded_threshold and evidence_sufficient:
        return {"mode": "grounded", "confidence": 0.86, "evidence_score": evidence_score, "reason": "Sufficient evidence in documents."}
    if intent in {"claim_process", "policy_qa"} and reranked_chunks and evidence_score >= 0.30:
        return {"mode": "hybrid", "confidence": 0.71, "evidence_score": evidence_score, "reason": "Related evidence found; clarification may improve precision."}
    if evidence_score >= hybrid_threshold:
        return {"mode": "hybrid", "confidence": 0.74, "evidence_score": evidence_score, "reason": "Partial document evidence with gaps."}
    return {"mode": "general", "confidence": 0.63, "evidence_score": evidence_score, "reason": "Insufficient document evidence."}
