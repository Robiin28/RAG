from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional


def _to_date(value: Optional[str]) -> Optional[date]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value[:10]).date()
    except ValueError:
        return None


def coverage_active_check(policy: Dict[str, Any], incident_date: Optional[str]) -> Dict[str, Any]:
    incident = _to_date(incident_date)
    start = _to_date(policy.get("start_date"))
    end = _to_date(policy.get("end_date"))
    if not incident:
        return {"rule": "coverage_active_check", "pass": False, "reason": "Missing incident_date."}
    if not start or not end:
        return {"rule": "coverage_active_check", "pass": False, "reason": "Policy dates are missing."}
    passed = start <= incident <= end and policy.get("policy_status") == "active"
    reason = f"Incident date {incident} is within active coverage window." if passed else "Policy inactive on incident date."
    return {"rule": "coverage_active_check", "pass": passed, "reason": reason}


def waiting_period_check(policy: Dict[str, Any], incident_date: Optional[str]) -> Dict[str, Any]:
    incident = _to_date(incident_date)
    start = _to_date(policy.get("start_date"))
    waiting = int(policy.get("waiting_period_days", 0))
    if not incident or not start:
        return {"rule": "waiting_period_check", "pass": False, "reason": "Missing incident_date or policy start date."}
    eligible_date = start + timedelta(days=waiting)
    passed = incident >= eligible_date
    reason = f"Waiting period completed on {eligible_date}." if passed else f"Waiting period completes on {eligible_date}."
    return {"rule": "waiting_period_check", "pass": passed, "reason": reason}


def premium_paid_check(policy: Dict[str, Any]) -> Dict[str, Any]:
    status = (policy.get("premium_status") or "").lower()
    passed = status == "paid"
    reason = "Premium is paid." if passed else f"Premium status is '{status or 'unknown'}'."
    return {"rule": "premium_paid_check", "pass": passed, "reason": reason}


def reporting_deadline_check(claim: Dict[str, Any], allowed_window_days: int) -> Dict[str, Any]:
    incident = _to_date(claim.get("incident_date"))
    reported = _to_date(claim.get("reported_date"))
    if not incident or not reported:
        return {"rule": "reporting_deadline_check", "pass": False, "reason": "Missing incident_date or reported_date."}
    days = (reported - incident).days
    passed = days <= allowed_window_days
    reason = f"Reported in {days} days (limit: {allowed_window_days})." if passed else f"Reported after {days} days."
    return {"rule": "reporting_deadline_check", "pass": passed, "reason": reason}


def exclusion_check(policy: Dict[str, Any], incident_type: Optional[str]) -> Dict[str, Any]:
    exclusions = [str(x).lower() for x in policy.get("exclusions", [])]
    incident = (incident_type or "").lower()
    if not incident:
        return {"rule": "exclusion_check", "pass": False, "reason": "Missing incident_type."}
    matched = any(exc in incident for exc in exclusions)
    passed = not matched
    reason = "Incident type is not excluded." if passed else f"Incident type '{incident_type}' matches exclusions."
    return {"rule": "exclusion_check", "pass": passed, "reason": reason}


def evaluate_eligibility_rules(
    policy: Dict[str, Any],
    claim: Dict[str, Any],
    incident_type: Optional[str],
    reporting_deadline_days: int,
) -> List[Dict[str, Any]]:
    results = [
        coverage_active_check(policy, claim.get("incident_date")),
        waiting_period_check(policy, claim.get("incident_date")),
        premium_paid_check(policy),
        reporting_deadline_check(claim, reporting_deadline_days),
        exclusion_check(policy, incident_type or claim.get("incident_type")),
    ]
    return results


def summarize_rule_outcome(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    failed = [r for r in results if not r.get("pass")]
    return {
        "eligible": len(failed) == 0,
        "failed_rules": [r["rule"] for r in failed],
        "summary": "Eligible based on deterministic checks." if not failed else "Not eligible based on deterministic checks.",
    }

