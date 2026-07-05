"""
tools.py
Supporting tools for the action agent: a mock calendar API (stand-in for a
real Google Calendar / EHR scheduling integration) and an audit logger that
records every agent decision for compliance/traceability.
"""

import os
import json
import random
import datetime


AUDIT_LOG_PATH = os.path.join(os.path.dirname(__file__), "..", "logs", "audit_log.jsonl")


def log_event(step: str, data: dict):
    """Append a structured event to the audit trail. Never overwrites history."""
    os.makedirs(os.path.dirname(AUDIT_LOG_PATH), exist_ok=True)
    event = {
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "step": step,
        **data,
    }
    with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")
    return event


def mock_book_appointment(reason: str, urgency: str) -> dict:
    """Stand-in for a real calendar API call (e.g. Google Calendar, Epic/EHR
    scheduling API). Returns a plausible next-available slot."""
    days_out = 0 if urgency == "URGENT_CARE" else random.randint(2, 5)
    slot_date = datetime.date.today() + datetime.timedelta(days=days_out)
    slot_time = random.choice(["9:00 AM", "10:30 AM", "1:15 PM", "3:45 PM"])
    return {
        "status": "booked",
        "date": slot_date.isoformat(),
        "time": slot_time,
        "reason_for_visit": reason,
    }


def mock_notify_doctor(reason: str, severity: str) -> dict:
    """Stand-in for a real paging/EHR alert integration for emergency escalation."""
    return {
        "status": "escalated",
        "notified": "on-call physician",
        "severity": severity,
        "reason": reason,
        "response_expected_within_minutes": 5 if severity == "EMERGENCY" else 30,
    }
