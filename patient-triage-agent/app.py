"""
app.py
Streamlit chat interface for the patient triage agent demo.

Run with: streamlit run app.py

Patients describe symptoms in a normal chat. When ready, they click
"Run triage assessment" and the full agent pipeline (intake -> triage ->
coordinator routing -> action) runs, with results and the audit trail
shown live in the sidebar.
"""

import json
import os
import streamlit as st

# On Streamlit Community Cloud, API keys are set via the Secrets manager
# (st.secrets), not shell env vars. Bridge them into os.environ so the
# rest of the codebase (which reads os.environ) works unchanged whether
# running locally or deployed.
for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
    try:
        if key in st.secrets and not os.environ.get(key):
            os.environ[key] = st.secrets[key]
    except Exception:
        pass  # No secrets.toml present (e.g. local run without one) -- fine, just use env vars.

from src.orchestrator import build_graph
from src.tools import AUDIT_LOG_PATH

st.set_page_config(page_title="Patient triage agent", page_icon="🩺", layout="centered")

SEVERITY_STYLE = {
    "EMERGENCY": {"color": "#E24B4A", "label": "Emergency"},
    "URGENT_CARE": {"color": "#EF9F27", "label": "Urgent care"},
    "SELF_CARE": {"color": "#639922", "label": "Self-care"},
}

if "messages" not in st.session_state:
    st.session_state.messages = []
if "result" not in st.session_state:
    st.session_state.result = None
if "graph" not in st.session_state:
    st.session_state.graph = build_graph()

st.title("Patient triage & care coordination agent")
st.caption(
    "Capstone demo — agentic AI + RAG. Not a medical device. "
    "For demonstration purposes only; do not use for real symptoms."
)

with st.sidebar:
    st.subheader("System status")
    llm_on = bool(os.environ.get("ANTHROPIC_API_KEY"))
    st.write(f"LLM reasoning: {'enabled' if llm_on else 'fallback mode (no API key set)'}")

    st.subheader("Audit trail (latest events)")
    if os.path.exists(AUDIT_LOG_PATH):
        with open(AUDIT_LOG_PATH, "r", encoding="utf-8") as f:
            lines = f.readlines()[-8:]
        for line in lines:
            event = json.loads(line)
            st.caption(f"`{event['timestamp'][11:19]}` — {event['step']}")
    else:
        st.caption("No events logged yet.")

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.session_state.result = None
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

user_input = st.chat_input("Describe your symptoms...")
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.session_state.result = None
    with st.chat_message("user"):
        st.write(user_input)

patient_messages = [m["content"] for m in st.session_state.messages if m["role"] == "user"]

if patient_messages:
    if st.button("Run triage assessment", type="primary", use_container_width=True):
        with st.spinner("Running intake -> triage -> coordinator..."):
            final_state = st.session_state.graph.invoke({"patient_messages": patient_messages})
        st.session_state.result = final_state

if st.session_state.result:
    result = st.session_state.result
    severity = result["severity"]
    style = SEVERITY_STYLE.get(severity, {"color": "#888", "label": severity})

    with st.chat_message("assistant"):
        st.markdown(
            f"<span style='background-color:{style['color']}22; "
            f"color:{style['color']}; padding:4px 12px; border-radius:12px; "
            f"font-weight:500;'>{style['label']}</span>",
            unsafe_allow_html=True,
        )
        st.write(result["reasoning"])

        if result["severity"] == "EMERGENCY":
            st.error(
                f"On-call physician notified. Expected response within "
                f"{result['action_result']['response_expected_within_minutes']} minutes."
            )
        else:
            action = result["action_result"]
            st.success(f"Appointment booked: {action['date']} at {action['time']}")

        with st.expander("Show retrieved guideline context (RAG grounding)"):
            if result.get("retrieved_context"):
                for ctx in result["retrieved_context"]:
                    st.caption(f"{ctx['source']} — similarity {ctx['score']}")
            else:
                st.caption("No retrieval needed — matched the hard-coded safety net directly.")

        st.caption(f"Reasoning source: {'LLM (Claude)' if result['used_llm'] else 'rule-based fallback'}")
