"""
Faithfulness Scoring Module

Measures whether the generated answer is grounded in retrieved documents
or hallucinated from the LLM's parametric memory.

Score: 0.0 (fully hallucinated) → 1.0 (fully grounded)

This directly addresses the Accenture JD requirement:
"Validate AI-generated outputs and exercise sound judgement
regarding reliability, limitations and responsible AI practices."
"""

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import re
from typing import List, Dict


FAITHFULNESS_THRESHOLD = 0.40   # cosine similarity floor to count as grounded


class FaithfulnessScorer:
    """
    Sentence-level faithfulness scorer using local embeddings.
    No API calls — fully offline.

    Algorithm:
      1. Split generated answer into sentences.
      2. Embed each sentence and each retrieved document chunk.
      3. For each answer sentence, find its max cosine similarity
         to any retrieved chunk.
      4. A sentence is "grounded" if max_sim >= threshold.
      5. Score = grounded_sentences / total_sentences.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        threshold: float = FAITHFULNESS_THRESHOLD,
    ):
        # Reuse same model as vector store — no extra download
        self.embedder = SentenceTransformer(model_name)
        self.threshold = threshold

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score(
        self,
        answer: str,
        retrieved_docs: List[str],
    ) -> Dict:
        """
        Compute faithfulness score for a generated answer.

        Args:
            answer        : LLM-generated answer string
            retrieved_docs: List of document texts used as context

        Returns:
            {
              "faithfulness_score": float,   # 0.0 – 1.0
              "grounded_sentences": int,
              "total_sentences": int,
              "sentence_scores": list[dict], # per-sentence breakdown
              "verdict": str,               # "High" / "Medium" / "Low"
            }
        """
        sentences = self._split_sentences(answer)
        if not sentences or not retrieved_docs:
            return self._empty_result()

        # Embed everything once
        sent_embs = self.embedder.encode(sentences, show_progress_bar=False)
        doc_embs  = self.embedder.encode(retrieved_docs, show_progress_bar=False)

        sentence_scores = []
        grounded = 0

        for sent, s_emb in zip(sentences, sent_embs):
            sims = cosine_similarity([s_emb], doc_embs)[0]
            max_sim = float(np.max(sims))
            best_doc_idx = int(np.argmax(sims))
            is_grounded = max_sim >= self.threshold

            if is_grounded:
                grounded += 1

            sentence_scores.append({
                "sentence": sent[:120],          # truncate for UI
                "max_similarity": round(max_sim, 3),
                "grounded": is_grounded,
                "best_source_idx": best_doc_idx,
            })

        total = len(sentences)
        faith_score = round(grounded / total, 3) if total else 0.0

        return {
            "faithfulness_score": faith_score,
            "grounded_sentences": grounded,
            "total_sentences": total,
            "sentence_scores": sentence_scores,
            "verdict": self._verdict(faith_score),
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _split_sentences(self, text: str) -> List[str]:
        """Split on sentence boundaries; filter trivially short fragments."""
        raw = re.split(r'(?<=[.!?])\s+', text.strip())
        return [s.strip() for s in raw if len(s.strip()) > 15]

    def _verdict(self, score: float) -> str:
        if score >= 0.75:
            return "High"
        elif score >= 0.45:
            return "Medium"
        return "Low"

    def _empty_result(self) -> Dict:
        return {
            "faithfulness_score": 0.0,
            "grounded_sentences": 0,
            "total_sentences": 0,
            "sentence_scores": [],
            "verdict": "Low",
        }
