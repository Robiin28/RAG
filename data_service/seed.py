from __future__ import annotations

import json

from .db import get_conn


def seed_if_empty() -> None:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) AS count FROM policies")
    row = cur.fetchone()
    if row and row["count"] > 0:
        conn.close()
        return

    policies = [
        {
            "policy_id": "POL-1001",
            "user_id": "USR-001",
            "policy_status": "active",
            "start_date": "2025-01-01",
            "end_date": "2026-12-31",
            "premium_status": "paid",
            "coverage_limits": {"collision": 20000, "liability": 50000, "comprehensive": 15000},
            "deductible": 500.0,
            "waiting_period_days": 15,
            "exclusions": ["intentional damage", "racing", "fraud"],
            "version": 2,
            "effective_date": "2025-06-01",
        },
        {
            "policy_id": "POL-2001",
            "user_id": "USR-002",
            "policy_status": "active",
            "start_date": "2024-10-15",
            "end_date": "2026-10-14",
            "premium_status": "unpaid",
            "coverage_limits": {"fire": 30000, "theft": 25000, "flood": 10000},
            "deductible": 1000.0,
            "waiting_period_days": 30,
            "exclusions": ["wear and tear", "war", "nuclear"],
            "version": 1,
            "effective_date": "2024-10-15",
        },
    ]
    claims = [
        {
            "claim_id": "CLM-1001",
            "user_id": "USR-001",
            "policy_id": "POL-1001",
            "claim_status": "under_review",
            "incident_date": "2025-06-20",
            "reported_date": "2025-06-25",
            "assigned_agent": "A. Carter",
            "notes_summary": "Collision at intersection. Police report received.",
            "incident_type": "accident",
        },
        {
            "claim_id": "CLM-2001",
            "user_id": "USR-002",
            "policy_id": "POL-2001",
            "claim_status": "rejected",
            "incident_date": "2025-01-01",
            "reported_date": "2025-03-15",
            "assigned_agent": "M. Diaz",
            "notes_summary": "Late reporting and unpaid premium.",
            "incident_type": "flood",
        },
    ]

    for p in policies:
        cur.execute(
            """
            INSERT OR REPLACE INTO policies (
                policy_id, user_id, policy_status, start_date, end_date, premium_status,
                coverage_limits, deductible, waiting_period_days, exclusions, version, effective_date
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                p["policy_id"],
                p["user_id"],
                p["policy_status"],
                p["start_date"],
                p["end_date"],
                p["premium_status"],
                json.dumps(p["coverage_limits"]),
                p["deductible"],
                p["waiting_period_days"],
                json.dumps(p["exclusions"]),
                p["version"],
                p["effective_date"],
            ),
        )
        cur.execute(
            "INSERT OR REPLACE INTO customer_policies (user_id, policy_id) VALUES (?, ?)",
            (p["user_id"], p["policy_id"]),
        )

    for c in claims:
        cur.execute(
            """
            INSERT OR REPLACE INTO claims (
                claim_id, user_id, policy_id, claim_status, incident_date, reported_date,
                assigned_agent, notes_summary, incident_type
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                c["claim_id"],
                c["user_id"],
                c["policy_id"],
                c["claim_status"],
                c["incident_date"],
                c["reported_date"],
                c["assigned_agent"],
                c["notes_summary"],
                c["incident_type"],
            ),
        )
        cur.execute(
            "INSERT OR REPLACE INTO customer_claims (user_id, claim_id) VALUES (?, ?)",
            (c["user_id"], c["claim_id"]),
        )

    conn.commit()
    conn.close()

