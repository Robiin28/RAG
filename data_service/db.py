from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional


BASE_DIR = Path(__file__).resolve().parents[1]
DB_PATH = Path(os.getenv("DATA_SERVICE_DB_PATH", str(BASE_DIR / "data" / "data_service.db")))


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS policies (
            policy_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            policy_status TEXT NOT NULL,
            start_date TEXT NOT NULL,
            end_date TEXT NOT NULL,
            premium_status TEXT NOT NULL,
            coverage_limits TEXT NOT NULL,
            deductible REAL NOT NULL,
            waiting_period_days INTEGER NOT NULL,
            exclusions TEXT NOT NULL,
            version INTEGER NOT NULL,
            effective_date TEXT NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS claims (
            claim_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            policy_id TEXT NOT NULL,
            claim_status TEXT NOT NULL,
            incident_date TEXT NOT NULL,
            reported_date TEXT NOT NULL,
            assigned_agent TEXT NOT NULL,
            notes_summary TEXT NOT NULL,
            incident_type TEXT NOT NULL,
            FOREIGN KEY(policy_id) REFERENCES policies(policy_id)
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS customer_policies (
            user_id TEXT NOT NULL,
            policy_id TEXT NOT NULL,
            PRIMARY KEY (user_id, policy_id),
            FOREIGN KEY(policy_id) REFERENCES policies(policy_id)
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS customer_claims (
            user_id TEXT NOT NULL,
            claim_id TEXT NOT NULL,
            PRIMARY KEY (user_id, claim_id),
            FOREIGN KEY(claim_id) REFERENCES claims(claim_id)
        )
        """
    )
    conn.commit()
    conn.close()


def _decode_policy(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "policy_id": row["policy_id"],
        "policy_status": row["policy_status"],
        "start_date": row["start_date"],
        "end_date": row["end_date"],
        "premium_status": row["premium_status"],
        "coverage_limits": json.loads(row["coverage_limits"]),
        "deductible": row["deductible"],
        "waiting_period_days": row["waiting_period_days"],
        "exclusions": json.loads(row["exclusions"]),
        "version": row["version"],
        "effective_date": row["effective_date"],
    }


def get_policy(policy_id: str) -> Optional[Dict[str, Any]]:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT * FROM policies WHERE policy_id = ?", (policy_id,))
    row = cur.fetchone()
    conn.close()
    if not row:
        return None
    return _decode_policy(row)


def get_claim(claim_id: str) -> Optional[Dict[str, Any]]:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT * FROM claims WHERE claim_id = ?", (claim_id,))
    row = cur.fetchone()
    conn.close()
    if not row:
        return None
    return {
        "claim_id": row["claim_id"],
        "policy_id": row["policy_id"],
        "claim_status": row["claim_status"],
        "incident_date": row["incident_date"],
        "reported_date": row["reported_date"],
        "assigned_agent": row["assigned_agent"],
        "notes_summary": row["notes_summary"],
        "incident_type": row["incident_type"],
    }


def get_customer_policies(user_id: str) -> List[Dict[str, Any]]:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT p.* FROM policies p
        INNER JOIN customer_policies cp ON cp.policy_id = p.policy_id
        WHERE cp.user_id = ?
        ORDER BY p.effective_date DESC, p.version DESC
        """,
        (user_id,),
    )
    rows = cur.fetchall()
    conn.close()
    return [_decode_policy(r) for r in rows]


def check_access(user_id: str, policy_id: Optional[str], claim_id: Optional[str]) -> Dict[str, Any]:
    if not user_id:
        return {"allowed": False, "reason": "Missing user_id."}
    conn = get_conn()
    cur = conn.cursor()
    if policy_id:
        cur.execute("SELECT 1 FROM customer_policies WHERE user_id = ? AND policy_id = ?", (user_id, policy_id))
        if not cur.fetchone():
            conn.close()
            return {"allowed": False, "reason": "User cannot access requested policy."}
    if claim_id:
        cur.execute("SELECT 1 FROM customer_claims WHERE user_id = ? AND claim_id = ?", (user_id, claim_id))
        if not cur.fetchone():
            conn.close()
            return {"allowed": False, "reason": "User cannot access requested claim."}
    conn.close()
    return {"allowed": True, "reason": "Access granted."}

