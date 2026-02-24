from __future__ import annotations

import re
from datetime import date
from typing import Any, Dict, List, Optional

try:
    import httpx
except Exception:  # pragma: no cover
    httpx = None


INTENTS = [
    "policy_qa",
    "claim_process",
    "claim_status",
    "eligibility_check",
    "general_insurance",
    "ambiguous",
]

HIGH_RISK_TERMS = {"injury", "fraud", "lawyer", "legal", "complaint", "sue", "privacy", "regulator", "police"}
NUMBER_WORDS = {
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
UNIT_TO_HOURS = {
    "hr": 1,
    "hrs": 1,
    "hour": 1,
    "hours": 1,
    "day": 24,
    "days": 24,
    "week": 24 * 7,
    "weeks": 24 * 7,
    "month": 24 * 30,
    "months": 24 * 30,
    "year": 24 * 365,
    "years": 24 * 365,
}
DOMAIN_TERMS = {
    "insurance",
    "claim",
    "claims",
    "policy",
    "coverage",
    "covered",
    "deductible",
    "premium",
    "incident",
    "accident",
    "payout",
    "exclusion",
    "eligibility",
    "report",
    "file",
}
COLLOQUIAL_CLAIM_PROCESS_TERMS = {
    "how can i claim",
    "how do i claim",
    "i got accident",
    "if i get accident",
    "i had accident",
    "what should i do",
    "how to claim after accident",
    "claim after accident",
    "incident after",
    "incident happened",
    "days ago incident",
    "incident after 20 days",
    "claim 20 days later",
    "claim after 20 days",
    "can i claim after",
    "claim later",
    "maximum delay",
    "reporting deadline",
    "late reporting",
    "how many days",
    "how do i claim now",
}
TYPO_FIXES = {
    "accdent": "accident",
    "acident": "accident",
    "dyas": "days",
    "dya": "day",
    "cliam": "claim",
    "insurence": "insurance",
    "polciy": "policy",
    "eligiblity": "eligibility",
    "documnts": "documents",
    "statuz": "status",
}


class QueryUnderstandingClient:
    def __init__(self, gateway_b_url: str, timeout: float = 8.0, duckling_url: str = ""):
        self.gateway_b_url = gateway_b_url.rstrip("/")
        self.timeout = timeout
        self.duckling_url = duckling_url.rstrip("/")

    async def _post(self, path: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if httpx is None:
            return None
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(f"{self.gateway_b_url}{path}", json=payload)
            if resp.status_code != 200:
                return None
            return resp.json()
        except Exception:
            return None

    @staticmethod
    def _normalize_question(question: str) -> str:
        q = re.sub(r"\s+", " ", (question or "").strip()).lower()
        for wrong, right in TYPO_FIXES.items():
            q = re.sub(rf"\b{re.escape(wrong)}\b", right, q)
        q = re.sub(r"\b(\d+)\s*(dyas|dya)\b", r"\1 days", q)
        q = re.sub(r"\bi[' ]?m\b", "i am", q)
        return q

    @staticmethod
    def _word_to_number(raw: str) -> Optional[int]:
        token = (raw or "").strip().lower()
        if token.isdigit():
            return int(token)
        return NUMBER_WORDS.get(token)

    @staticmethod
    def _regex_duration_hours(question: str) -> Optional[int]:
        q = QueryUnderstandingClient._normalize_question(question)
        pattern = re.compile(
            r"\b(?P<num>\d+|one|two|three|four|five|six|seven|eight|nine|ten|a|an)\s*"
            r"(?P<unit>hr|hrs|hour|hours|day|days|week|weeks|month|months|year|years)\b"
        )
        match = pattern.search(q)
        if not match:
            return None
        qty = QueryUnderstandingClient._word_to_number(match.group("num"))
        if qty is None:
            return None
        unit = match.group("unit")
        factor = UNIT_TO_HOURS.get(unit)
        if not factor:
            return None
        return int(qty * factor)

    async def _duckling_duration_hours(self, question: str) -> Optional[int]:
        if not self.duckling_url or httpx is None:
            return None
        try:
            async with httpx.AsyncClient(timeout=min(self.timeout, 3.5)) as client:
                resp = await client.post(
                    f"{self.duckling_url}/parse",
                    data={"text": question, "locale": "en_US"},
                )
            if resp.status_code != 200:
                return None
            rows = resp.json()
            if not isinstance(rows, list):
                return None
            for row in rows:
                if not isinstance(row, dict) or row.get("dim") != "duration":
                    continue
                value = row.get("value") if isinstance(row.get("value"), dict) else {}
                normalized = value.get("normalized") if isinstance(value.get("normalized"), dict) else {}
                if isinstance(normalized.get("value"), (int, float)):
                    # Duckling normalized duration is typically in seconds.
                    return int(round(float(normalized["value"]) / 3600.0))
                unit = str(value.get("unit", "")).lower()
                raw_val = value.get("value")
                if isinstance(raw_val, (int, float)):
                    if unit.startswith("hour"):
                        return int(round(float(raw_val)))
                    if unit.startswith("day"):
                        return int(round(float(raw_val) * 24))
                    if unit.startswith("week"):
                        return int(round(float(raw_val) * 24 * 7))
        except Exception:
            return None
        return None

    async def normalize_query(
        self,
        raw_text: str,
        intent: str,
        entities: Dict[str, Any],
        llm_duration_hours: Optional[int] = None,
    ) -> Dict[str, Any]:
        duration_hours = await self._duckling_duration_hours(raw_text)
        if duration_hours is None:
            duration_hours = self._regex_duration_hours(raw_text)
        if duration_hours is None and isinstance(llm_duration_hours, int):
            duration_hours = llm_duration_hours

        dates = entities.get("dates") if isinstance(entities.get("dates"), list) else []
        coverage_types = entities.get("coverage_types") if isinstance(entities.get("coverage_types"), list) else []
        claim_type = entities.get("incident_type") or (coverage_types[0] if coverage_types else "general")

        return {
            "intent": intent,
            "claim_type": claim_type,
            "incident_time": dates[0] if len(dates) > 0 else None,
            "report_time": dates[1] if len(dates) > 1 else None,
            "duration_hours": duration_hours,
            "entities": entities,
            "original_text": raw_text,
        }

    @staticmethod
    def _domain_relevant(question: str, entities: Dict[str, Any]) -> bool:
        q_tokens = set(re.findall(r"[a-zA-Z0-9_]+", question.lower()))
        if entities.get("claim_id") or entities.get("policy_id"):
            return True
        return len(q_tokens.intersection(DOMAIN_TERMS)) > 0

    @staticmethod
    def _force_claim_process_from_phrase(question: str) -> bool:
        q = question.lower()
        # Temporal claim phrasing should be treated as claim-process intent,
        # even when incident/accident words are omitted by the user.
        if QueryUnderstandingClient._is_temporal_claim_question(q):
            return True
        if ("incident" in q or "accident" in q) and any(tok in q for tok in ["after", "ago", "days", "day"]):
            return True
        if re.search(r"\bincident\b.*\b\d+\s*day", q):
            return True
        if re.search(r"\b\d+\s*day[s]?\s+ago\b", q):
            return True
        return False

    @staticmethod
    def _is_temporal_claim_question(question: str) -> bool:
        q = question.lower()
        if "claim" not in q:
            return False
        has_time_word = bool(re.search(r"\b(after|later|ago|within)\b", q))
        has_duration = bool(re.search(r"\b\d+\s*(hr|hrs|hour|hours|day|days|week|weeks|month|months|year|years)\b", q))
        has_time_unit_without_number = bool(re.search(r"\b(hr|hour|day|week|month|year)\b", q))
        return (has_time_word and has_time_unit_without_number) or has_duration

    @staticmethod
    def _extract_entities_fallback(question: str) -> Dict[str, Any]:
        claim_match = re.search(r"\b(CLM-?\d{3,})\b", question, flags=re.IGNORECASE)
        policy_match = re.search(r"\b(POL-?\d{3,})\b", question, flags=re.IGNORECASE)
        date_matches = re.findall(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{4}\b", question)
        coverage_types = []
        for token in ["collision", "comprehensive", "liability", "fire", "theft", "medical", "flood"]:
            if token in question.lower():
                coverage_types.append(token)
        incident_type = None
        for token in ["accident", "theft", "flood", "fire", "injury", "vandalism"]:
            if token in question.lower():
                incident_type = token
                break
        return {
            "claim_id": claim_match.group(1).upper() if claim_match else None,
            "policy_id": policy_match.group(1).upper() if policy_match else None,
            "dates": date_matches,
            "coverage_types": coverage_types,
            "location": None,
            "incident_type": incident_type,
        }

    @staticmethod
    def _intent_fallback(question: str) -> str:
        q = QueryUnderstandingClient._normalize_question(question)
        if "status" in q and "claim" in q:
            return "claim_status"
        if any(t in q for t in ["already reported", "already filed", "already submitted", "what next", "next step"]) and (
            "claim" in q or "reported" in q
        ):
            return "claim_process"
        if any(t in q for t in ["eligible", "eligibility", "covered", "coverage active", "waiting period"]):
            return "eligibility_check"
        if any(t in q for t in ["maximum delay", "reporting deadline", "late reporting", "deadline"]) and any(
            w in q for w in ["incident", "claim", "report"]
        ):
            return "claim_process"
        if QueryUnderstandingClient._is_temporal_claim_question(q):
            return "claim_process"
        if QueryUnderstandingClient._force_claim_process_from_phrase(q):
            return "claim_process"
        if ("accident" in q and "claim" in q) or any(t in q for t in COLLOQUIAL_CLAIM_PROCESS_TERMS):
            return "claim_process"
        if any(
            t in q
            for t in [
                "how to file",
                "process",
                "steps",
                "step by step",
                "what should i do",
                "documents required",
                "after accident",
                "claim advice",
            ]
        ):
            return "claim_process"
        if any(t in q for t in ["deductible", "exclusion", "policy", "limit"]):
            return "policy_qa"
        if any(t in q for t in ["insurance", "premium", "claim"]):
            return "general_insurance"
        return "ambiguous"

    @staticmethod
    def _expand_fallback(
        question: str,
        intent: str,
        entities: Dict[str, Any],
        normalized_query: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        cleaned = QueryUnderstandingClient._normalize_question(question)
        keywords = re.findall(r"[A-Za-z]{4,}", cleaned.lower())
        deduped_keywords = []
        for token in keywords:
            if token not in deduped_keywords:
                deduped_keywords.append(token)
        expansions = [cleaned]
        if intent == "policy_qa":
            expansions += [
                f"{cleaned} policy handbook",
                f"{cleaned} exclusions deductible limits",
                f"{cleaned} coverage terms definitions",
            ]
        elif intent == "claim_process":
            expansions += [
                f"{cleaned} steps required documents",
                "insurance claim process timeline documents",
                "how to file insurance claim after accident",
                "accident claim procedure required evidence",
                "late claim reporting window deadline",
            ]
        elif intent == "eligibility_check":
            expansions += [
                f"{cleaned} waiting period premium active coverage",
                "eligibility rules policy active reporting deadline",
                "coverage active premium paid exclusion check",
            ]
        if entities.get("policy_id"):
            expansions.append(f"policy {entities['policy_id']} coverage terms")
        if entities.get("claim_id"):
            expansions.append(f"claim {entities['claim_id']} status timeline")
        if normalized_query:
            duration_hours = normalized_query.get("duration_hours")
            claim_type = normalized_query.get("claim_type")
            if duration_hours is not None:
                expansions.append(f"{intent} duration_hours {duration_hours} reporting window")
            if claim_type:
                expansions.append(f"{intent} claim_type {claim_type}")
        expansions = list(dict.fromkeys(expansions))[:6]
        return {"cleaned_question": cleaned, "expanded_queries": expansions, "keywords": deduped_keywords[:16]}

    @staticmethod
    def _risk_fallback(question: str) -> str:
        lowered = QueryUnderstandingClient._normalize_question(question)
        if any(term in lowered for term in HIGH_RISK_TERMS):
            return "high"
        if any(term in lowered for term in ["urgent", "angry", "escalate", "complaint"]):
            return "medium"
        return "low"

    async def analyze(self, question: str, context: Dict[str, Any]) -> Dict[str, Any]:
        normalized = self._normalize_question(question)
        fallback_entities = self._extract_entities_fallback(normalized)
        heuristic_intent = self._intent_fallback(normalized)
        domain_relevant = self._domain_relevant(normalized, fallback_entities)

        payload = {"question": normalized, "context": context}
        result = await self._post("/fast/analyze", payload)
        if result and result.get("intent") in INTENTS:
            model_intent = result.get("intent")
            entities = result.get("entities") if isinstance(result.get("entities"), dict) else fallback_entities
            llm_duration = result.get("duration_hours")
            if isinstance(llm_duration, bool) or not isinstance(llm_duration, int):
                llm_duration = None
            if heuristic_intent == "claim_process" and model_intent in {"ambiguous", "general_insurance"}:
                model_intent = "claim_process"
            if not self._domain_relevant(normalized, entities):
                model_intent = "ambiguous"
            normalized_query = await self.normalize_query(question, model_intent, entities, llm_duration_hours=llm_duration)
            expanded = self._expand_fallback(normalized, model_intent, entities, normalized_query)
            return {
                "intent": model_intent,
                "entities": entities,
                "risk_level": result.get("risk_level", self._risk_fallback(normalized)),
                "topic": "claims" if model_intent in {"claim_process", "claim_status", "eligibility_check"} else "policy",
                "action": "guide" if model_intent in {"claim_process", "policy_qa"} else "check",
                "domain_relevant": self._domain_relevant(normalized, entities),
                "normalized_query": normalized_query,
                **expanded,
            }

        intent = heuristic_intent if domain_relevant else "ambiguous"
        normalized_query = await self.normalize_query(question, intent, fallback_entities)
        expanded = self._expand_fallback(normalized, intent, fallback_entities, normalized_query)
        return {
            "intent": intent,
            "entities": fallback_entities,
            "risk_level": self._risk_fallback(normalized),
            "topic": "claims" if intent in {"claim_process", "claim_status", "eligibility_check"} else "policy",
            "action": "guide" if intent in {"claim_process", "policy_qa"} else "check",
            "domain_relevant": domain_relevant,
            "normalized_query": normalized_query,
            **expanded,
        }

    async def evidence_check(self, question: str, context: str) -> Dict[str, Any]:
        payload = {"question": question, "context": context[:6000]}
        result = await self._post("/fast/evidence", payload)
        if result and "sufficient" in result:
            return result
        q_tokens = set(re.findall(r"[a-zA-Z0-9_]+", question.lower()))
        c_tokens = set(re.findall(r"[a-zA-Z0-9_]+", context.lower()))
        overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
        sufficient = len(context) > 200 and overlap >= 0.22
        return {"sufficient": sufficient, "reason": "heuristic overlap check"}

    async def generate_answer(
        self,
        mode: str,
        question: str,
        context: str,
        citations: List[Dict[str, Any]],
        rule_results: List[Dict[str, Any]],
        actions_summary: List[Dict[str, Any]],
        chat_history: Optional[List[Dict[str, str]]] = None,
        normalized_query: Optional[Dict[str, Any]] = None,
        guidance: Optional[str] = None,
        prompt_type: Optional[str] = None,
    ) -> str:
        payload = {
            "mode": mode,
            "question": question,
            "context": context,
            "citations": citations,
            "rule_results": rule_results,
            "actions_summary": actions_summary,
            "chat_history": chat_history or [],
            "normalized_query": normalized_query or {},
            "guidance": guidance,
            "prompt_type": prompt_type,
            "today": str(date.today()),
        }
        result = await self._post("/generate", payload)
        if result and result.get("answer"):
            return result["answer"]

        if mode == "grounded":
            return "Based on the provided documents and tools, here is the supported answer. See citations for evidence."
        if mode == "hybrid":
            return "Supported details are provided from documents, followed by general guidance for missing details."
        if mode == "general":
            return "Not found in provided documents. Here is general guidance and what information is still required."
        return "I am escalating this request to a human agent due to risk or missing required data."
