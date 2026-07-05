"""
triage_agent.py
The Triage Agent: retrieves relevant guideline chunks for a patient's
reported symptoms, then reasons over them to produce a severity level.

Design principle: the hard-coded emergency keyword check runs FIRST and
cannot be overridden by the LLM's output. This mirrors how a real clinical
safety system should be built -- the model assists judgment, it does not
replace a deterministic safety floor.
"""

import os
import json
from src.embedding_retriever import get_best_available_retriever

# Keywords that trigger an automatic emergency classification regardless
# of what the LLM concludes. This list is deliberately conservative --
# false positives (unnecessary escalation) are far cheaper than false
# negatives (missed emergencies).
EMERGENCY_KEYWORDS = [
    "can't breathe", "cant breathe", "not breathing", "gasping",
    "blue lips", "turning blue", "chest pain radiating", "crushing chest",
    "worst headache of my life", "unresponsive", "unconscious",
    "seizure", "stroke", "can't speak", "cant speak", "severe bleeding",
    "vomiting blood", "coughing blood", "suicidal", "want to die",
    "throat swelling", "can't swallow", "cant swallow", "tongue swelling",
    "bone sticking out", "bone through the skin", "compound fracture",
    "lost consciousness", "passed out", "stiff neck", "won't wake up",
    "wont wake up", "plan to hurt", "plan to harm",
]

SEVERITY_LEVELS = ["EMERGENCY", "URGENT_CARE", "SELF_CARE"]


def hard_coded_safety_check(symptom_text: str):
    """Deterministic keyword-based override. Returns EMERGENCY or None."""
    lowered = symptom_text.lower()
    for kw in EMERGENCY_KEYWORDS:
        if kw in lowered:
            return {
                "severity": "EMERGENCY",
                "triggered_by": f"safety_keyword:'{kw}'",
                "reasoning": "Matched a hard-coded emergency keyword. This overrides all other reasoning."
            }
    return None


class TriageAgent:
    def __init__(self, guidelines_dir: str):
        # Uses real embeddings (OpenAI + Chroma) if OPENAI_API_KEY is set,
        # otherwise falls back to the offline TF-IDF retriever automatically.
        self.retriever = get_best_available_retriever(guidelines_dir)

    def assess(self, symptom_text: str, top_k: int = 3):
        # Step 1: deterministic safety net -- always runs first
        safety_hit = hard_coded_safety_check(symptom_text)
        if safety_hit:
            return {
                **safety_hit,
                "retrieved_context": [],
                "used_llm": False,
            }

        # Step 2: retrieve grounding context from the guideline knowledge base
        retrieved = self.retriever.query(symptom_text, top_k=top_k)
        context_texts = [r["chunk"]["text"] for r in retrieved]

        # Step 3: reason over retrieved context.
        # If an Anthropic API key is available, call the LLM for grounded
        # reasoning. Otherwise, fall back to a transparent rule-based
        # classifier so the pipeline is fully runnable without credentials.
        if os.environ.get("ANTHROPIC_API_KEY"):
            result = self._llm_reasoning(symptom_text, context_texts)
            result["used_llm"] = True
        else:
            result = self._fallback_reasoning(symptom_text, retrieved)
            result["used_llm"] = False

        result["retrieved_context"] = [
            {"source": r["chunk"]["source_file"], "score": round(r["score"], 3)}
            for r in retrieved
        ]
        return result

    def _llm_reasoning(self, symptom_text: str, context_texts: list):
        import anthropic
        client = anthropic.Anthropic()

        context_block = "\n\n---\n\n".join(context_texts)
        prompt = f"""You are a medical triage assistant. You must classify the patient's
symptoms into exactly one of: EMERGENCY, URGENT_CARE, SELF_CARE.

Base your decision ONLY on the guideline context below. Do not invent
information not present in the context. If the context is ambiguous or
insufficient, prefer the more cautious (higher severity) classification.

GUIDELINE CONTEXT:
{context_block}

PATIENT REPORTED SYMPTOMS:
{symptom_text}

Respond ONLY with valid JSON in this exact format, no other text:
{{"severity": "EMERGENCY|URGENT_CARE|SELF_CARE", "reasoning": "one to two sentence explanation grounded in the context above"}}"""

        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}]
        )
        raw = response.content[0].text.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(raw)
        return parsed

    def _fallback_reasoning(self, symptom_text: str, retrieved: list):
        """Rule-based fallback used when no LLM API key is configured.
        Looks at which severity section the top-matching chunk came from."""
        if not retrieved:
            return {"severity": "SELF_CARE", "reasoning": "No matching guideline found; defaulting to self-care with a recommendation to monitor."}

        top_text = retrieved[0]["chunk"]["text"].upper()
        if "EMERGENCY" in top_text[:20]:
            severity = "EMERGENCY"
        elif "URGENT CARE" in top_text[:30]:
            severity = "URGENT_CARE"
        else:
            severity = "SELF_CARE"

        return {
            "severity": severity,
            "reasoning": f"Fallback rule-based match: top retrieved guideline chunk (score {retrieved[0]['score']:.2f}) falls under a {severity} section in {retrieved[0]['chunk']['source_file']}."
        }


if __name__ == "__main__":
    guidelines_dir = os.path.join(os.path.dirname(__file__), "..", "data", "guidelines")
    agent = TriageAgent(guidelines_dir)

    test_cases = [
        "I have crushing chest pain and I can't breathe properly",
        "I've had a mild cough and runny nose for two days, no fever",
        "sudden severe stomach pain on my lower right side, it's getting worse",
        "occasional mild heartburn after eating spicy food",
    ]

    for case in test_cases:
        print(f"SYMPTOM: {case}")
        result = agent.assess(case)
        print(f"  -> SEVERITY: {result['severity']}")
        print(f"  -> REASONING: {result['reasoning']}")
        print(f"  -> USED_LLM: {result['used_llm']}")
        print()
