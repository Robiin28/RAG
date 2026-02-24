import pytest

pytest.importorskip("fastapi")

from gateway_a.main import (
    _enforce_dialog_constraints,
    _extract_police_reported,
    _filter_recent_followups,
    _strip_redundant_greeting,
)


def test_extract_police_reported_from_user_text():
    assert _extract_police_reported("I already reported to police yesterday.", {}) is True
    assert _extract_police_reported("I did not report to police yet.", {}) is False


def test_police_reported_true_removes_repeat_police_instruction():
    raw = "For theft claims, report to police first, then submit the claim with receipts."
    out = _enforce_dialog_constraints(
        raw,
        stage="new_claim",
        police_reported=True,
        has_deadline_evidence=True,
    )
    low = out.lower()
    assert "report to police" not in low
    assert "submit the claim" in low


def test_existing_stage_removes_report_incident_instruction():
    raw = "Report the incident now. Then track claim review progress using your claim ID."
    out = _enforce_dialog_constraints(
        raw,
        stage="already_reported",
        police_reported=None,
        has_deadline_evidence=True,
    )
    low = out.lower()
    assert "report the incident" not in low
    assert "track claim review progress" in low


def test_no_deadline_evidence_avoids_numeric_guarantee_for_late_case():
    raw = (
        "Since it has been 87 days, you are still within the reporting window and have 3 days left. "
        "Please report by 2026-03-01."
    )
    out = _enforce_dialog_constraints(
        raw,
        stage="new_claim",
        police_reported=None,
        has_deadline_evidence=False,
    )
    low = out.lower()
    assert "3 days left" not in low
    assert "still within the reporting window" not in low
    assert "report by 2026-03-01" not in low
    assert "late reporting may be reviewed under your policy terms" in low
    assert "policy or claim id" in low


def test_greeting_not_repeated_after_first_response():
    out = _strip_redundant_greeting("Hi there. I can help with that now.", greeted_flag=True)
    assert not out.lower().startswith("hi ")
    assert "help with that" in out.lower()


def test_followup_questions_not_repeated_if_already_asked():
    session_cache = {
        "recent_turns": [
            {
                "role": "assistant",
                "content": "Has this already been reported, or would this be your first time filing?",
            }
        ]
    }
    questions = [
        "Has this already been reported, or would this be your first time filing?",
        "What type of incident was it (accident, theft, fire, or medical)?",
    ]
    out = _filter_recent_followups(session_cache, questions, max_items=2)
    assert len(out) == 1
    assert out[0].lower().startswith("what type of incident")
