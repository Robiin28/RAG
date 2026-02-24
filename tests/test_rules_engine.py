from gateway_a.rules_engine import evaluate_eligibility_rules, summarize_rule_outcome


def test_rules_all_pass():
    policy = {
        "policy_status": "active",
        "start_date": "2025-01-01",
        "end_date": "2026-01-01",
        "premium_status": "paid",
        "waiting_period_days": 10,
        "exclusions": ["fraud"],
    }
    claim = {
        "incident_date": "2025-02-01",
        "reported_date": "2025-02-05",
        "incident_type": "accident",
    }
    results = evaluate_eligibility_rules(policy, claim, incident_type="accident", reporting_deadline_days=30)
    summary = summarize_rule_outcome(results)
    assert all(r["pass"] for r in results)
    assert summary["eligible"] is True


def test_rules_fail_for_unpaid_and_exclusion():
    policy = {
        "policy_status": "active",
        "start_date": "2025-01-01",
        "end_date": "2026-01-01",
        "premium_status": "unpaid",
        "waiting_period_days": 0,
        "exclusions": ["flood"],
    }
    claim = {
        "incident_date": "2025-04-01",
        "reported_date": "2025-04-20",
        "incident_type": "flood",
    }
    results = evaluate_eligibility_rules(policy, claim, incident_type="flood", reporting_deadline_days=10)
    failed = [r["rule"] for r in results if not r["pass"]]
    assert "premium_paid_check" in failed
    assert "reporting_deadline_check" in failed
    assert "exclusion_check" in failed

