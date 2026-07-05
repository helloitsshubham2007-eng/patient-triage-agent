"""
retriever.py
Lightweight RAG retrieval engine for the patient triage agent.

Uses TF-IDF + cosine similarity so the whole pipeline runs fully offline
with no external model downloads. This is a swappable component:
in production, replace `TfidfRetriever` with an embedding-based retriever
(e.g. OpenAI/Cohere embeddings + a real vector DB like Chroma, Pinecone,
or Weaviate) without changing the interface below.
"""

import os
import re
import glob
import json
from dataclasses import dataclass, asdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Chunk:
    doc_id: str
    source_file: str
    text: str


def load_and_chunk_documents(guidelines_dir: str, chunk_size: int = 400, overlap: int = 50):
    """Load all .txt files in a directory and split them into overlapping chunks."""
    chunks = []
    for filepath in sorted(glob.glob(os.path.join(guidelines_dir, "*.txt"))):
        with open(filepath, "r", encoding="utf-8") as f:
            raw_text = f.read()

        # Split on blank-line-separated sections first (keeps severity bands intact)
        sections = re.split(r"\n\s*\n", raw_text.strip())
        for section in sections:
            section = section.strip()
            if not section:
                continue
            # Further split long sections into chunk_size windows with overlap
            words = section.split()
            if len(words) <= chunk_size:
                windows = [section]
            else:
                windows = []
                start = 0
                while start < len(words):
                    end = start + chunk_size
                    windows.append(" ".join(words[start:end]))
                    start = end - overlap
            for w in windows:
                chunks.append(Chunk(
                    doc_id=f"{os.path.basename(filepath)}::{len(chunks)}",
                    source_file=os.path.basename(filepath),
                    text=w
                ))
    return chunks


class TfidfRetriever:
    """Simple offline vector store using TF-IDF + cosine similarity."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english")
        corpus = [c.text for c in chunks]
        self.matrix = self.vectorizer.fit_transform(corpus)

    def query(self, text: str, top_k: int = 3):
        query_vec = self.vectorizer.transform([text])
        scores = cosine_similarity(query_vec, self.matrix).flatten()
        ranked_idx = scores.argsort()[::-1][:top_k]
        results = []
        for idx in ranked_idx:
            results.append({
                "chunk": asdict(self.chunks[idx]),
                "score": float(scores[idx])
            })
        return results

    def save_index_metadata(self, path: str):
        """Save chunk metadata (not the fitted vectorizer) for inspection/debugging."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump([asdict(c) for c in self.chunks], f, indent=2)


def build_retriever(guidelines_dir: str) -> TfidfRetriever:
    chunks = load_and_chunk_documents(guidelines_dir)
    return TfidfRetriever(chunks)


if __name__ == "__main__":
    guidelines_dir = os.path.join(os.path.dirname(__file__), "..", "data", "guidelines")
    retriever = build_retriever(guidelines_dir)
    print(f"Indexed {len(retriever.chunks)} chunks from {guidelines_dir}\n")

    test_queries = [
        "sudden severe chest pain with sweating and pain in my arm",
        "mild cough and stuffy nose for two days",
        "worst headache of my life",
    ]
    for q in test_queries:
        print(f"QUERY: {q}")
        results = retriever.query(q, top_k=2)
        for r in results:
            snippet = r["chunk"]["text"][:150].replace("\n", " ")
            print(f"  [score={r['score']:.3f}] ({r['chunk']['source_file']}) {snippet}...")
        print()
