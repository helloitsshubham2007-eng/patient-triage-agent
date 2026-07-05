# Demo script & LinkedIn post

## 90-second screen recording script

Record your screen with `streamlit run app.py` open. Talk through it like this:

**[0:00-0:15] Set up the problem**
"Patients often don't know if their symptoms need the ER, a same-day visit,
or can wait. That causes both ER overcrowding and delayed care. I built an
agentic AI system to help with that first triage step."

**[0:15-0:35] Show the emergency case**
Type: *"I have crushing chest pain radiating to my arm and I'm sweating a lot"*
Click "Run triage assessment."
"Notice this hits a hard-coded safety check before any AI reasoning even
runs — for anything this serious, I don't want the system's judgment to be
the only thing standing between a patient and a doctor."
Point at the red Emergency badge and the escalation message.

**[0:35-0:55] Show the RAG grounding**
Type: *"my stomach has been hurting badly on the lower right side, it's
getting worse over the last few hours"*
Click "Run triage assessment," then expand "Show retrieved guideline context."
"This is where RAG comes in — the agent isn't guessing, it's retrieving the
actual guideline text it based the decision on. You can see exactly which
document and how confident the match was."
Point at the Urgent Care badge and the appointment booking result.

**[0:55-1:15] Show the audit trail**
Point at the sidebar.
"Every step — intake, triage, action — gets logged with a timestamp. For
anything healthcare-adjacent, that traceability isn't optional."

**[1:15-1:30] Close**
"It's a multi-agent system built with LangGraph: an intake agent, a
RAG-grounded triage agent, a coordinator that routes based on severity, and
an action agent that books appointments or escalates to a human. Link to
the repo is in the comments."

---

## LinkedIn post draft

I built an agentic AI + RAG system that triages patient symptoms and
coordinates next steps — because "should I go to the ER?" is a question
too many people either over-worry or under-worry about.

How it works:
→ An intake agent has a normal conversation to collect symptoms
→ A triage agent classifies severity, grounded in actual medical guideline
documents via RAG — not the model's unverified judgment
→ A hard-coded safety net catches emergency keywords before any AI
reasoning runs, so the system never has to "trust" a model call for the
highest-stakes cases
→ A coordinator agent routes the case, and an action agent either books an
appointment or escalates straight to an on-call physician
→ Every decision is logged to a full audit trail

Stack: LangGraph for multi-agent orchestration, RAG grounded in medical
guidelines, Claude for reasoning, Chroma + OpenAI embeddings for retrieval,
Streamlit for the demo UI.

The part I spent the most time on wasn't the AI reasoning — it was deciding
what the AI should *not* be allowed to decide on its own. A deterministic
safety net that overrides the model for emergency cases feels like a small
detail, but it's the difference between a fun demo and something you'd
actually want deployed.

[demo video]
[repo link]

#AgenticAI #RAG #AI #HealthTech #MachineLearning
