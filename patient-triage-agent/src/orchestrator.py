"""
orchestrator.py
Wires the Intake, Triage, Coordinator, and Action agents together as a
LangGraph state machine. This is the "coordinator agent" from the
architecture diagram made concrete: it holds shared state and decides
which node runs next based on the triage outcome.

Flow:
    intake -> triage -> route (conditional) -> book_appointment  -> END
                                             -> escalate_emergency -> END
"""

import os
from typing import TypedDict, List, Optional
from langgraph.graph import StateGraph, END

from src.intake_agent import IntakeAgent
from src.triage_agent import TriageAgent
from src.tools import mock_book_appointment, mock_notify_doctor, log_event

GUIDELINES_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "guidelines")


class TriageState(TypedDict):
    patient_messages: List[str]
    symptom_summary: Optional[str]
    severity: Optional[str]
    reasoning: Optional[str]
    used_llm: Optional[bool]
    retrieved_context: Optional[list]
    action_result: Optional[dict]


# Agents are instantiated once and reused across graph invocations
_intake_agent = IntakeAgent()
_triage_agent = TriageAgent(GUIDELINES_DIR)


def intake_node(state: TriageState) -> dict:
    summary = _intake_agent.summarize(state["patient_messages"])
    log_event("intake", {"patient_messages": state["patient_messages"], "summary": summary})
    return {"symptom_summary": summary}


def triage_node(state: TriageState) -> dict:
    result = _triage_agent.assess(state["symptom_summary"])
    log_event("triage", {
        "symptom_summary": state["symptom_summary"],
        "severity": result["severity"],
        "reasoning": result["reasoning"],
        "used_llm": result["used_llm"],
    })
    return {
        "severity": result["severity"],
        "reasoning": result["reasoning"],
        "used_llm": result["used_llm"],
        "retrieved_context": result.get("retrieved_context", []),
    }


def route_after_triage(state: TriageState) -> str:
    """Coordinator's routing decision -- the branch point in the architecture diagram."""
    if state["severity"] == "EMERGENCY":
        return "escalate_emergency"
    return "book_appointment"


def book_appointment_node(state: TriageState) -> dict:
    result = mock_book_appointment(reason=state["symptom_summary"], urgency=state["severity"])
    log_event("action_book_appointment", {"severity": state["severity"], "result": result})
    return {"action_result": result}


def escalate_emergency_node(state: TriageState) -> dict:
    result = mock_notify_doctor(reason=state["symptom_summary"], severity=state["severity"])
    log_event("action_escalate", {"severity": state["severity"], "result": result})
    return {"action_result": result}


def build_graph():
    graph = StateGraph(TriageState)

    graph.add_node("intake", intake_node)
    graph.add_node("triage", triage_node)
    graph.add_node("book_appointment", book_appointment_node)
    graph.add_node("escalate_emergency", escalate_emergency_node)

    graph.set_entry_point("intake")
    graph.add_edge("intake", "triage")
    graph.add_conditional_edges("triage", route_after_triage, {
        "book_appointment": "book_appointment",
        "escalate_emergency": "escalate_emergency",
    })
    graph.add_edge("book_appointment", END)
    graph.add_edge("escalate_emergency", END)

    return graph.compile()


if __name__ == "__main__":
    app = build_graph()

    test_conversations = [
        ["I have crushing chest pain radiating to my arm and I'm sweating a lot"],
        ["I've had a mild cough and a stuffy nose for the past two days, no fever"],
        ["my stomach has been hurting badly on the lower right side, it's getting worse over the last few hours"],
    ]

    for convo in test_conversations:
        print(f"PATIENT SAYS: {convo[0]}")
        final_state = app.invoke({"patient_messages": convo})
        print(f"  -> Symptom summary: {final_state['symptom_summary']}")
        print(f"  -> Severity: {final_state['severity']}")
        print(f"  -> Reasoning: {final_state['reasoning']}")
        print(f"  -> Action result: {final_state['action_result']}")
        print()

    print(f"Full audit trail written to logs/audit_log.jsonl")
