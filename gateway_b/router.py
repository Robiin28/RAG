from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from .config import settings
from .llm_ollama import OllamaClient
from .prompts import (
    DIALOG_MANAGER_PROMPT,
    ELIGIBILITY_EXPLANATION_PROMPT,
    GENERAL_SYSTEM_PROMPT,
    GROUNDED_SYSTEM_PROMPT,
    HYBRID_SYSTEM_PROMPT,
)
from .schemas import GenerateRequest


class ModelRouter:
    def __init__(self):
        if settings.llm_provider != "ollama":
            raise ValueError("Only local Ollama provider is allowed. Set LLM_PROVIDER=ollama.")
        self.fast_model = settings.fast_model
        self.strong_model = settings.strong_model
        self.client = OllamaClient(base_url=settings.llm_base_url, timeout=35.0)
        self.model_fallback = settings.ollama_model_fallback

    def _chat_with_fallback(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        num_predict: int,
    ) -> str | None:
        answer = self.client.chat(model, system_prompt, user_prompt, temperature=temperature, num_predict=num_predict)
        if answer:
            return answer
        if model == settings.llm_model and self.model_fallback and self.model_fallback != model:
            return self.client.chat(
                self.model_fallback,
                system_prompt,
                user_prompt,
                temperature=temperature,
                num_predict=num_predict,
            )
        return None

    @staticmethod
    def _extract_json_block(text: str) -> Dict[str, Any]:
        if not text:
            return {}
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            return {}
        try:
            return json.loads(match.group(0))
        except Exception:
            return {}

    @staticmethod
    def _fallback_intent(question: str) -> str:
        q = question.lower()
        if "status" in q and "claim" in q:
            return "claim_status"
        if any(t in q for t in ["already reported", "already filed", "already submitted", "what next", "next step"]) and (
            "claim" in q or "reported" in q
        ):
            return "claim_process"
        if any(t in q for t in ["eligible", "eligibility", "covered", "waiting period"]):
            return "eligibility_check"
        if "claim" in q and re.search(r"\b(after|later|ago|within)\b", q) and re.search(
            r"\b\d+\s*(day|days|week|weeks|month|months|year|years)\b", q
        ):
            return "claim_process"
        if ("accident" in q and "claim" in q) or any(
            t in q
            for t in [
                "how can i claim",
                "how do i claim",
                "if i get accident",
                "i had accident",
                "i got accident",
            ]
        ):
            return "claim_process"
        if any(
            t in q
            for t in [
                "how do i file",
                "how to file",
                "steps",
                "step by step",
                "what should i do",
                "documents",
                "timeline",
                "after accident",
                "claim advice",
            ]
        ):
            return "claim_process"
        if any(t in q for t in ["deductible", "exclusion", "policy", "coverage limit"]):
            return "policy_qa"
        if any(t in q for t in ["insurance", "claim", "premium"]):
            return "general_insurance"
        return "ambiguous"

    def analyze(self, question: str, context: Dict[str, Any]) -> Dict[str, Any]:
        system = "Classify insurance support query. Return strict JSON only."
        user = f"""
Question: {question}
Context: {json.dumps(context)}

Return JSON with keys:
- intent: one of policy_qa, claim_process, claim_status, eligibility_check, general_insurance, ambiguous
- topic: short label like claims/policy/process
- action: short label like guide/check/explain
- entities: {{claim_id, policy_id, dates, coverage_types, location, incident_type}}
- duration_hours: integer or null
- cleaned_question
- expanded_queries (3-6)
- keywords (<=16)
- risk_level: low|medium|high (high if injury/legal/fraud/complaint/privacy)
"""
        raw = self._chat_with_fallback(self.fast_model, system, user, temperature=0.0, num_predict=280)
        parsed = self._extract_json_block(raw or "")
        if parsed.get("intent") in {
            "policy_qa",
            "claim_process",
            "claim_status",
            "eligibility_check",
            "general_insurance",
            "ambiguous",
        }:
            cleaned = str(parsed.get("cleaned_question") or re.sub(r"\s+", " ", question).strip())
            expanded = parsed.get("expanded_queries") or [cleaned]
            if not isinstance(expanded, list):
                expanded = [cleaned]
            keywords = parsed.get("keywords") or re.findall(r"[a-zA-Z]{4,}", cleaned.lower())[:16]
            if not isinstance(keywords, list):
                keywords = re.findall(r"[a-zA-Z]{4,}", cleaned.lower())[:16]
            entities = parsed.get("entities") if isinstance(parsed.get("entities"), dict) else {}
            risk = str(parsed.get("risk_level", "medium")).lower()
            if risk not in {"low", "medium", "high"}:
                risk = "medium"
            duration_hours = parsed.get("duration_hours")
            if isinstance(duration_hours, bool):
                duration_hours = None
            if not isinstance(duration_hours, int):
                duration_hours = None
            return {
                "intent": parsed["intent"],
                "entities": entities,
                "duration_hours": duration_hours,
                "cleaned_question": cleaned,
                "expanded_queries": expanded[:6],
                "keywords": keywords[:16],
                "risk_level": risk,
                "topic": parsed.get("topic", "claims" if parsed["intent"] in {"claim_process", "claim_status", "eligibility_check"} else "policy"),
                "action": parsed.get("action", "guide" if parsed["intent"] in {"claim_process", "policy_qa"} else "check"),
            }

        # Fallback heuristic
        intent = self._fallback_intent(question)
        entities = {
            "claim_id": re.search(r"\b(CLM-?\d{3,})\b", question, flags=re.IGNORECASE).group(1).upper()
            if re.search(r"\b(CLM-?\d{3,})\b", question, flags=re.IGNORECASE)
            else None,
            "policy_id": re.search(r"\b(POL-?\d{3,})\b", question, flags=re.IGNORECASE).group(1).upper()
            if re.search(r"\b(POL-?\d{3,})\b", question, flags=re.IGNORECASE)
            else None,
            "dates": re.findall(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{4}\b", question),
            "coverage_types": [x for x in ["collision", "comprehensive", "liability"] if x in question.lower()],
            "location": None,
            "incident_type": next((x for x in ["accident", "theft", "flood", "fire", "injury"] if x in question.lower()), None),
        }
        risk_level = "high" if any(t in question.lower() for t in ["injury", "legal", "lawyer", "fraud", "privacy", "complaint"]) else "low"
        cleaned = re.sub(r"\s+", " ", question).strip()
        return {
            "intent": intent,
            "entities": entities,
            "duration_hours": self._extract_duration_hours(question),
            "cleaned_question": cleaned,
            "expanded_queries": [
                cleaned,
                f"{cleaned} policy terms",
                f"{cleaned} insurance process",
                "how to file insurance claim after accident",
                "claim process documents timeline",
            ][:6],
            "keywords": re.findall(r"[a-zA-Z]{4,}", cleaned.lower())[:16],
            "risk_level": risk_level,
            "topic": "claims" if intent in {"claim_process", "claim_status", "eligibility_check"} else "policy",
            "action": "guide" if intent in {"claim_process", "policy_qa"} else "check",
        }

    def evidence_check(self, question: str, context: str) -> Dict[str, Any]:
        system = "Judge whether context is sufficient to answer insurance question. Return strict JSON only."
        user = f"""
Question: {question}
Context:
{context[:5000]}

Return JSON:
{{"sufficient": true|false, "reason": "short reason"}}
"""
        raw = self._chat_with_fallback(self.fast_model, system, user, temperature=0.0, num_predict=120)
        parsed = self._extract_json_block(raw or "")
        if "sufficient" in parsed:
            return {"sufficient": bool(parsed["sufficient"]), "reason": str(parsed.get("reason", ""))}
        q_tokens = set(re.findall(r"[a-zA-Z0-9_]+", question.lower()))
        c_tokens = set(re.findall(r"[a-zA-Z0-9_]+", context.lower()))
        overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
        return {"sufficient": bool(len(context) > 200 and overlap >= 0.22), "reason": "heuristic overlap"}

    def _system_prompt_for(self, req: GenerateRequest) -> str:
        if req.prompt_type == "dialog_manager":
            return DIALOG_MANAGER_PROMPT
        if req.prompt_type == "eligibility_explanation":
            return ELIGIBILITY_EXPLANATION_PROMPT
        if req.mode == "grounded":
            return GROUNDED_SYSTEM_PROMPT
        if req.mode == "hybrid":
            return HYBRID_SYSTEM_PROMPT
        if req.mode == "general":
            return GENERAL_SYSTEM_PROMPT
        return GENERAL_SYSTEM_PROMPT

    @staticmethod
    def _extract_context_points(context: str, question: str, max_points: int = 4) -> List[str]:
        points: List[str] = []
        if not context:
            return points
        q_tokens = set(re.findall(r"[a-zA-Z0-9_]+", question.lower()))
        wants_accident = "accident" in q_tokens or "collision" in q_tokens
        pattern = re.compile(r"Source:[^\n]*\n(?P<body>.*?)(?=\nSource:|\Z)", re.DOTALL)
        scored: List[tuple[float, str]] = []
        for match in pattern.finditer(context):
            body = match.group("body").strip()
            if not body:
                continue
            lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
            if not lines:
                continue
            for ln in lines:
                low = ln.lower()
                if any(token in low for token in ["handbook", "guide", "matrix"]):
                    continue
                ln_tokens = set(re.findall(r"[a-zA-Z0-9_]+", low))
                overlap = len(q_tokens & ln_tokens) / max(1, len(q_tokens))
                score = overlap
                if low.startswith("step "):
                    score += 0.30
                if any(k in low for k in ["submit", "upload", "report", "required", "timeline"]):
                    score += 0.20
                if wants_accident and "theft" in low:
                    score -= 0.20
                scored.append((score, ln))
        scored.sort(key=lambda x: x[0], reverse=True)
        for _, ln in scored:
            if ln not in points:
                points.append(ln)
            if len(points) >= max_points:
                break
        return points

    @staticmethod
    def _source_lines(citations: List[Dict[str, Any]], max_items: int = 2) -> List[str]:
        lines: List[str] = []
        seen = set()
        for row in citations:
            source = str(row.get("source", "")).strip() or "Document"
            section = str(row.get("section", "")).strip() or "General"
            page = row.get("page")
            key = (source.lower(), section.lower(), page)
            if key in seen:
                continue
            seen.add(key)
            if isinstance(page, int) and page > 0:
                lines.append(f"Source: {source} — {section} — page {page}")
            else:
                lines.append(f"Source: {source} — {section}")
            if len(lines) >= max_items:
                break
        return lines

    @staticmethod
    def _extract_days(question: str) -> int | None:
        q = question.lower()
        m = re.search(r"\b(\d{1,3})\s*day[s]?\b", q)
        if not m:
            m = re.search(r"\b(\d{1,3})\s*week[s]?\b", q)
            if m:
                try:
                    return int(m.group(1)) * 7
                except Exception:
                    return None
            m = re.search(r"\b(\d{1,3})\s*month[s]?\b", q)
            if m:
                try:
                    return int(m.group(1)) * 30
                except Exception:
                    return None
            m = re.search(r"\b(\d{1,2})\s*year[s]?\b", q)
            if m:
                try:
                    return int(m.group(1)) * 365
                except Exception:
                    return None
            return None
        try:
            return int(m.group(1))
        except Exception:
            return None

    @staticmethod
    def _extract_duration_hours(question: str) -> int | None:
        q = question.lower()
        hour_match = re.search(r"\b(\d{1,4})\s*(hr|hrs|hour|hours)\b", q)
        if hour_match:
            try:
                return int(hour_match.group(1))
            except Exception:
                return None
        word_map = {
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
        word_match = re.search(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|a|an)\s*(day|days|week|weeks)\b", q)
        if word_match:
            num = word_map.get(word_match.group(1), 0)
            unit = word_match.group(2)
            if unit.startswith("day"):
                return num * 24
            return num * 24 * 7
        days = ModelRouter._extract_days(q)
        if days is None:
            return None
        return int(days * 24)

    def _human_fallback_grounded(self, question: str, points: List[str]) -> str:
        if not points:
            return "The exact rule can vary by policy and incident type, but I can guide the next best step."
        days = self._extract_days(question)
        intro = "Thanks for the details. You can still move this claim forward."
        for line in points:
            if "30 calendar days" in line.lower() and days is not None:
                if days <= 30:
                    intro = (
                        f"If it has been about {days} days, you are likely still within the reporting window."
                    )
                else:
                    intro = (
                        f"If it has been about {days} days, this may be outside the usual reporting window."
                    )
                break
        lead = points[0]
        remaining = points[1:3]
        lines = [intro, "", "Here is what I recommend next:"]
        lines.append(f"- {lead}")
        if remaining:
            lines.extend([f"- {p}" for p in remaining])
        lines.append("")
        lines.append("If this is your first time filing, I can guide each step. If it was already reported, share the claim ID and I will explain the next stage.")
        return "\n".join(lines)

    @staticmethod
    def _human_fallback_hybrid(question: str, points: List[str]) -> str:
        days = ModelRouter._extract_days(question)
        if points:
            lead = points[0]
            extra = points[1:3]
            lines = ["You can still move this claim forward.", "", "Here is what I recommend next:", f"- {lead}"]
            lines.extend([f"- {p}" for p in extra])
        else:
            lines = ["The exact rule can vary by policy and incident type, but I can guide the next best step."]

        if days is not None and days <= 30:
            lines.insert(0, f"If it has been around {days} days, you are usually still within the reporting window.")
        elif days is not None and days > 30:
            lines.insert(0, f"If it has been around {days} days, this may be outside the normal reporting window.")

        lines.append("")
        lines.append("General guidance: keep photos/receipts and share incident date, policy ID, and claim ID so I can verify the next action.")
        lines.append("If this is your first time filing, I can guide each step. If it was already reported, share the claim ID and I will explain the next stage.")
        return "\n".join(lines)

    def generate(self, req: GenerateRequest) -> str:
        if req.mode == "escalate":
            return "Escalation required due to high risk or missing required structured data."

        system_prompt = self._system_prompt_for(req)
        user_prompt = (
            f"Question: {req.question}\n"
            f"Date: {req.today}\n"
            f"Guidance: {req.guidance or ''}\n"
            f"Normalized query fields: {json.dumps(req.normalized_query)}\n"
            f"Chat memory (safe state): {json.dumps(req.chat_history)}\n"
            f"Rule results: {json.dumps(req.rule_results)}\n"
            f"Tool summaries: {json.dumps(req.actions_summary)}\n"
            f"Available sources: {json.dumps([{'source': c.get('source'), 'section': c.get('section'), 'page': c.get('page')} for c in req.citations])}\n\n"
            f"Context excerpts:\n{req.context[:10000]}"
        )
        answer = self._chat_with_fallback(self.strong_model, system_prompt, user_prompt, temperature=0.1, num_predict=700)
        if not answer:
            answer = self._chat_with_fallback(self.fast_model, system_prompt, user_prompt, temperature=0.1, num_predict=500)
        if not answer:
            points = self._extract_context_points(req.context, req.question)
            if req.mode == "general":
                if any(t in req.question.lower() for t in ["maximum delay", "deadline", "late", "reporting window", "how many"]):
                    return (
                        "Deadlines can vary by policy and incident type, but the safest approach is to report as soon as possible.\n"
                        "General guidance: if there has been a delay, you may still be able to file, and the claims team can ask for a short explanation."
                    )
                return (
                    "You can still move forward.\n"
                    "General guidance: report the incident as soon as possible, keep evidence (photos/receipts/reports), "
                    "and share policy or claim ID so I can narrow this to your case."
                )
            if req.mode == "hybrid":
                return self._human_fallback_hybrid(req.question, points)
            if req.mode == "grounded":
                return self._human_fallback_grounded(req.question, points)
            return "I can guide you through the next best insurance step."

        if req.mode == "general":
            bad_phrases = [
                "i don't know",
                "i do not know",
                "not found",
                "i don't see that specific rule",
                "i do not see that specific rule",
            ]
            if any(p in answer.lower() for p in bad_phrases):
                if any(t in req.question.lower() for t in ["maximum delay", "deadline", "late", "reporting window", "how many"]):
                    answer = (
                        "Deadlines can vary by policy and incident type, but the safest approach is to report as soon as possible.\n"
                        "General guidance: if there has been a delay, you may still be able to file, and the claims team can ask for a short explanation."
                    )
                else:
                    answer = (
                        "You can still move forward.\n"
                        "General guidance: report the incident as soon as possible, keep evidence (photos/receipts/reports), "
                        "and share policy or claim ID so I can narrow this to your case."
                    )
        return answer


