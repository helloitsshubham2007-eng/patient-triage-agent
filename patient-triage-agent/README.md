# Autonomous patient triage & care coordination agent

**Capstone project — Agentic AI + RAG**

## Problem

Patients often don't know whether their symptoms need emergency care, a same-day
visit, or can be safely self-managed. This causes both ER overcrowding (people
who didn't need to go) and delayed care (people who needed to go but didn't).
Clinics also spend significant staff time on manual intake and scheduling.

## Approach

A multi-agent system where:
1. An **intake agent** collects symptoms conversationally
2. A **triage agent** classifies severity, grounded in medical guideline
   documents via RAG (retrieval-augmented generation) — not the LLM's
   unverified judgment alone
3. A **coordinator agent** routes the case
4. An **action agent** either books an appointment or escalates to a human
   for anything above self-care severity

A **hard-coded safety net** of emergency keywords runs before any LLM
reasoning and cannot be overridden — this is deliberate: a deterministic
floor is safer than trusting a model's judgment alone for emergencies.

## Status

- [x] Phase 1 — RAG knowledge base + retrieval (TF-IDF, fully offline)
- [x] Phase 2 — Triage agent with safety-net + LLM reasoning (fallback mode works without API key; add `ANTHROPIC_API_KEY` env var for full LLM reasoning)
- [x] Phase 3 — Multi-agent orchestration (intake + triage + coordinator routing + action agents via LangGraph), with a full JSONL audit trail in `logs/audit_log.jsonl`
- [x] Phase 4 — Chat UI (Streamlit) — run with `streamlit run app.py`
- [x] Bonus — Production-grade retriever: real OpenAI embeddings + persistent Chroma vector DB (`src/embedding_retriever.py`), auto-selected over the TF-IDF fallback whenever `OPENAI_API_KEY` is set. No code changes needed elsewhere -- `TriageAgent` picks the best available retriever automatically.

## Demo UI

```bash
streamlit run app.py
```

Describe symptoms in the chat box, then click "Run triage assessment" to
run the full intake -> triage -> coordinator -> action pipeline. The
sidebar shows whether LLM reasoning or the offline fallback is active, and
streams the live audit trail as events are logged.

For a LinkedIn demo video, this is the screen to record: type 2-3 symptom
scenarios (one emergency, one urgent, one self-care) and show the severity
badge, reasoning, and audit trail updating each time.

## Running the full multi-agent graph

```bash
python3 -m src.orchestrator
```

This runs three sample patient conversations through the complete graph:
intake -> triage -> coordinator routing -> (book appointment | escalate to
on-call physician), and prints the audit trail location.

## Architecture (implemented)

```
patient message
      |
      v
 [Intake agent] --------- summarizes conversation
      |
      v
 [Triage agent] --------- safety-net check (hard-coded, always first)
      |                   then RAG retrieval + LLM/fallback reasoning
      v
 [Coordinator: route_after_triage] -- conditional edge on severity
      |                     |
      v                     v
 [Escalate to doctor]  [Book appointment]
      |                     |
      v                     v
        Every step logged to logs/audit_log.jsonl
```

## Running it

```bash
pip install -r requirements.txt

# Test retrieval alone
python3 -m src.retriever

# Test the triage agent (works without an API key, using rule-based fallback)
python3 -m src.triage_agent

# For full LLM-grounded reasoning:
export ANTHROPIC_API_KEY=your_key_here
python3 -m src.triage_agent
```

## Project structure

```
patient-triage-agent/
├── data/guidelines/       # Sample medical severity guideline docs (source of truth for RAG)
├── src/
│   ├── retriever.py             # RAG: offline TF-IDF retriever (no external calls, always works)
│   ├── embedding_retriever.py   # RAG: real OpenAI embeddings + persistent Chroma vector DB (production upgrade)
│   ├── triage_agent.py          # Safety net + retrieval + LLM/fallback reasoning
│   ├── intake_agent.py          # Condenses raw patient conversation into a symptom summary
│   ├── tools.py                 # Mock calendar booking + doctor notification + audit logger
│   └── orchestrator.py          # LangGraph: wires all agents into a state machine with conditional routing
├── logs/audit_log.jsonl   # Full audit trail (timestamped, append-only)
└── requirements.txt
```

## Important note on the data

The guideline documents in `data/guidelines/` are illustrative sample content
written for this project, not reproduced from any single copyrighted source.
For a real deployment, replace these with licensed or public-domain clinical
guidelines (e.g. official government health agency publications) reviewed by
a medical professional. **This project is a technical demonstration, not a
medical device, and should never be used for real triage decisions.**
