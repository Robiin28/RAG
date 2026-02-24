from gateway_a.logging_audit import SessionMemory


def test_session_memory_stores_high_value_fields(tmp_path):
    path = tmp_path / "session_memory.json"
    mem = SessionMemory(path)

    mem.update_session(
        "sess-1",
        {
            "incident_date": "2026-02-01",
            "incident_age_days": 20,
            "claim_type": "motor",
            "location_country": "ethiopia",
            "key_constraints": ["late reporting concern", "reimbursement"],
            "needs_persist": True,
            "police_reported": True,
            "greeted": True,
        },
    )
    row = mem.get_session("sess-1")
    assert row["incident_date"] == "2026-02-01"
    assert row["incident_age_days"] == 20
    assert row["claim_type"] == "motor"
    assert row["location_country"] == "ethiopia"
    assert "late reporting concern" in row["key_constraints"]
    assert row["needs_persist"] is True
    assert row["police_reported"] is True
    assert row["greeted"] is True


def test_session_memory_clear_session(tmp_path):
    path = tmp_path / "session_memory.json"
    mem = SessionMemory(path)
    mem.update_session("sess-2", {"claim_id": "CLM-1001", "last_intent": "claim_process"})
    assert mem.get_session("sess-2")["claim_id"] == "CLM-1001"

    mem.clear_session("sess-2")
    assert mem.get_session("sess-2") == {}
