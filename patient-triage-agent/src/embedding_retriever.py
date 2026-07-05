"""
embedding_retriever.py
Production-grade RAG retriever: real embeddings (OpenAI text-embedding-3-small)
stored in a persistent Chroma vector DB, instead of the TF-IDF stand-in used
in retriever.py. Same query interface, so it's a drop-in upgrade.

Requires OPENAI_API_KEY to be set. If it isn't, use build_retriever() from
retriever.py (TF-IDF) instead -- see get_best_available_retriever() below
for the auto-selecting factory used by the rest of the app.
"""

import os
import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings

from src.retriever import load_and_chunk_documents

CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "chroma_db")
COLLECTION_NAME = "medical_guidelines"


class OpenAIEmbeddingFunction(EmbeddingFunction):
    """Wraps OpenAI's embeddings API in Chroma's EmbeddingFunction interface."""

    def __init__(self, model: str = "text-embedding-3-small"):
        from openai import OpenAI
        self.client = OpenAI()
        self.model = model

    def __call__(self, input: Documents) -> Embeddings:
        response = self.client.embeddings.create(model=self.model, input=input)
        return [item.embedding for item in response.data]


class ChromaRetriever:
    """Chroma-backed retriever. Same .query() interface as TfidfRetriever
    in retriever.py, so triage_agent.py doesn't need to change."""

    def __init__(self, guidelines_dir: str, embedding_fn=None, persist: bool = True):
        self.embedding_fn = embedding_fn or OpenAIEmbeddingFunction()

        if persist:
            self.client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        else:
            self.client = chromadb.EphemeralClient()

        # Rebuild the collection fresh each time the guideline docs change.
        # For a large knowledge base you'd diff and upsert instead.
        try:
            self.client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
        self.collection = self.client.create_collection(
            name=COLLECTION_NAME, embedding_function=self.embedding_fn
        )

        chunks = load_and_chunk_documents(guidelines_dir)
        self.collection.add(
            ids=[c.doc_id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[{"source_file": c.source_file} for c in chunks],
        )
        self._num_chunks = len(chunks)

    def query(self, text: str, top_k: int = 3):
        results = self.collection.query(query_texts=[text], n_results=top_k)
        output = []
        for doc, meta, dist in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        ):
            # Chroma returns distance (lower = closer); convert to a similarity-style score
            similarity = 1 / (1 + dist)
            output.append({
                "chunk": {"text": doc, "source_file": meta["source_file"]},
                "score": similarity,
            })
        return output


def get_best_available_retriever(guidelines_dir: str):
    """Factory: use real embeddings if OPENAI_API_KEY is set, else fall back
    to the offline TF-IDF retriever. This mirrors the LLM/fallback pattern
    already used in triage_agent.py and intake_agent.py."""
    if os.environ.get("OPENAI_API_KEY"):
        return ChromaRetriever(guidelines_dir)
    from src.retriever import build_retriever
    return build_retriever(guidelines_dir)


if __name__ == "__main__":
    guidelines_dir = os.path.join(os.path.dirname(__file__), "..", "data", "guidelines")
    if not os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY not set -- this script requires it to call the real embeddings API.")
        print("Export it and re-run: export OPENAI_API_KEY=your_key_here")
    else:
        retriever = ChromaRetriever(guidelines_dir)
        print(f"Indexed {retriever._num_chunks} chunks into Chroma at {CHROMA_PERSIST_DIR}\n")
        for q in ["crushing chest pain radiating to my arm", "worst headache of my life"]:
            print(f"QUERY: {q}")
            for r in retriever.query(q, top_k=2):
                print(f"  [score={r['score']:.3f}] ({r['chunk']['source_file']}) {r['chunk']['text'][:100]}...")
            print()
