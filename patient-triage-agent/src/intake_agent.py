"""
intake_agent.py
The Intake Agent: takes a raw conversation (list of patient messages) and
produces a clean symptom summary for the triage agent to reason over.

With an API key configured, an LLM call condenses the conversation and
extracts key details (onset, severity descriptors, associated symptoms).
Without one, a straightforward join/cleanup runs so the pipeline still
works end-to-end offline.
"""

import os


class IntakeAgent:
    def summarize(self, patient_messages: list) -> str:
        raw_text = " ".join(patient_messages).strip()

        if os.environ.get("ANTHROPIC_API_KEY"):
            return self._llm_summarize(raw_text)
        return self._fallback_summarize(raw_text)

    def _llm_summarize(self, raw_text: str) -> str:
        import anthropic
        client = anthropic.Anthropic()
        prompt = f"""You are a medical intake assistant. Condense the following
patient-reported messages into a single clear, clinical-style symptom
summary (1-2 sentences). Preserve every detail relevant to urgency
(onset, severity, location, associated symptoms). Do not add anything
the patient did not say. Do not offer a diagnosis or severity judgment
yourself -- that is a separate agent's job.

PATIENT MESSAGES:
{raw_text}

Respond with ONLY the summary sentence(s), no preamble."""
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=150,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.content[0].text.strip()

    def _fallback_summarize(self, raw_text: str) -> str:
        # No LLM available -- pass the cleaned raw text straight through.
        # The triage agent's retriever works fine on raw patient language,
        # so this is a safe degradation, not a broken path.
        return raw_text
