"""
Dynamic Few-Shot Learning Module

Stores successful query-answer pairs and retrieves similar ones
as few-shot examples for future queries.

Key upgrade over tutorial:
- Examples are persisted to PostgreSQL (not a Python list)
- On startup, DB examples are reloaded into the in-memory index
- Learning genuinely survives restarts
"""

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from typing import List, Dict, Optional
from datetime import datetime


class LearningManager:
    """
    Persistent few-shot learning manager.

    In-memory index backed by sentence-transformer embeddings.
    Source of truth is PostgreSQL — reloaded on every startup.
    """

    def __init__(
        self,
        similarity_top_k: int = 2,
        model_name: str = "all-MiniLM-L6-v2",
    ):
        # Reuse same local model — no extra download
        self.embedder     = SentenceTransformer(model_name)
        self.top_k        = similarity_top_k
        self.examples: List[Dict] = []   # {query, answer, embedding, created_at}
        print("✅ LearningManager initialised")

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def add_example(self, query: str, answer: str, created_at: str = None):
        """Add one example to the in-memory index."""
        embedding = self.embedder.encode([query], show_progress_bar=False)[0]
        self.examples.append({
            "query":      query,
            "answer":     answer,
            "embedding":  embedding,
            "created_at": created_at or datetime.utcnow().isoformat(),
        })

    def bulk_load(self, rows: List[Dict]):
        """
        Called on startup to reload DB examples.
        rows: list of {query, answer, created_at}
        """
        for row in rows:
            self.add_example(row["query"], row["answer"], row.get("created_at"))
        print(f"  📥 Loaded {len(rows)} feedback examples from PostgreSQL")

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def get_few_shot_context(self, query: str) -> str:
        """
        Find the top-k most similar past examples and format them
        as a few-shot prefix for the generation prompt.

        Returns empty string if no examples exist.
        """
        if not self.examples:
            return ""

        q_emb = self.embedder.encode([query], show_progress_bar=False)
        all_embs = np.array([e["embedding"] for e in self.examples])
        sims = cosine_similarity(q_emb, all_embs)[0]

        top_indices = np.argsort(sims)[::-1][: self.top_k]
        top_examples = [self.examples[i] for i in top_indices if sims[i] > 0.3]

        if not top_examples:
            return ""

        lines = ["Here are similar past questions answered correctly:\n"]
        for i, ex in enumerate(top_examples, 1):
            lines.append(f"Example {i}:")
            lines.append(f"Q: {ex['query']}")
            lines.append(f"A: {ex['answer'][:300]}...")
            lines.append("")

        lines.append("Now answer the current question using the same style.\n")
        print(f"  🧠 Applied {len(top_examples)} few-shot example(s)")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def get_stats(self) -> Dict:
        if not self.examples:
            return {
                "total_examples": 0,
                "avg_feedback_score": 0.0,
                "example_queries": [],
                "oldest_example": None,
                "newest_example": None,
            }
        queries = [e["query"][:60] + "..." for e in self.examples[:5]]
        return {
            "total_examples":    len(self.examples),
            "avg_feedback_score": 1.0,   # all stored examples are positive
            "example_queries":   queries,
            "oldest_example":    self.examples[0]["created_at"],
            "newest_example":    self.examples[-1]["created_at"],
        }

    def count(self) -> int:
        return len(self.examples)
