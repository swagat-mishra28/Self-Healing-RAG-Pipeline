"""
HyDE (Hypothetical Document Embeddings) Module

Improves retrieval by generating a hypothetical answer to the query,
then using THAT as the search vector instead of the raw query.

Why it works: real documents look like answers, not questions.
Embedding a question and comparing to answer-shaped documents
creates a modality mismatch. HyDE bridges that gap.

This version uses Gemini for generation (one cheap call)
and the local sentence-transformer for embedding (zero cost).
"""

import os
import google.generativeai as genai
from typing import Optional


def generate_hypothetical_document(
    query: str,
    gemini_api_key: Optional[str] = None,
    model: str = "gemini-3.5-flash-lite",
) -> str:
    """
    Ask Gemini to write a short passage that WOULD answer this query.
    We then embed this passage instead of the raw query.

    Args:
        query          : User's original question
        gemini_api_key : Gemini API key (falls back to env var)
        model          : Gemini model to use

    Returns:
        Hypothetical document string (100-200 words)
    """
    api_key = gemini_api_key or os.getenv("GEMINI_API_KEY")
    genai.configure(api_key=api_key)

    prompt = (
        "Write a short, factual passage (100–150 words) that directly answers "
        "the following question. Write it as if it were an excerpt from a "
        "technical document or Wikipedia article — not a conversation.\n\n"
        f"Question: {query}\n\n"
        "Passage:"
    )

    try:
        gemini = genai.GenerativeModel(model)
        response = gemini.generate_content(prompt)
        hyp_doc = response.text.strip()
        print(f"  🧠 HyDE generated hypothetical doc ({len(hyp_doc)} chars)")
        return hyp_doc
    except Exception as e:
        print(f"  ⚠️  HyDE generation failed: {e} — falling back to raw query")
        return query   # graceful degradation


class HyDERetriever:
    """
    Wraps the vector store with HyDE transformation.

    Usage:
        retriever = HyDERetriever(vector_store, gemini_api_key)
        docs = retriever.retrieve("How does CRAG work?", top_k=5)
    """

    def __init__(self, vector_store, gemini_api_key: Optional[str] = None):
        self.store = vector_store
        self.api_key = gemini_api_key or os.getenv("GEMINI_API_KEY")

    def retrieve(self, query: str, top_k: int = 5) -> list:
        """
        Generate hypothetical doc → embed it → retrieve real docs.

        Falls back to raw query embedding if HyDE generation fails.
        """
        hyp_doc = generate_hypothetical_document(query, self.api_key)

        # Embed the hypothetical doc, not the raw query
        results = self.store.retrieve(hyp_doc, top_k=top_k)

        # Tag each result so the UI can show it was HyDE-retrieved
        for r in results:
            r["retrieval_method"] = "HyDE"

        return results
