"""
Query Decomposition Module

Breaks complex multi-part queries into atomic sub-queries.
Each sub-query is retrieved independently; results are merged.

Uses Gemini (one call per complex query).
Simple queries pass through unchanged.
"""

import os
import json
import google.generativeai as genai
from typing import List, Optional


COMPLEXITY_SIGNALS = [
    " and ", " vs ", " versus ", " compare ", " difference between ",
    " both ", " also ", " additionally ", " furthermore ",
]


class QueryDecomposer:
    """Decomposes complex queries into atomic sub-queries via Gemini."""

    DECOMPOSE_PROMPT = """Break the following question into 2-4 simple, atomic sub-questions
that can each be answered independently by a search engine.

Return ONLY a JSON array of strings. Example: ["sub-q 1", "sub-q 2"]

Question: {query}

JSON array:"""

    def __init__(
        self,
        gemini_api_key: Optional[str] = None,
        model: str = "gemini-3.5-flash-lite",
    ):
        api_key = gemini_api_key or os.getenv("GEMINI_API_KEY")
        genai.configure(api_key=api_key)
        self.llm = genai.GenerativeModel(model)

    def is_complex(self, query: str) -> bool:
        q = query.lower()
        return any(sig in q for sig in COMPLEXITY_SIGNALS)

    def decompose(self, query: str) -> List[str]:
        """
        Returns list of sub-queries.
        Falls back to [query] on any error.
        """
        prompt = self.DECOMPOSE_PROMPT.format(query=query)
        try:
            resp = self.llm.generate_content(prompt)
            raw  = resp.text.strip()
            raw  = raw.replace("```json", "").replace("```", "").strip()
            sub_queries = json.loads(raw)
            if isinstance(sub_queries, list) and sub_queries:
                print(f"  📐 Decomposed into {len(sub_queries)} sub-queries")
                return [str(q) for q in sub_queries]
        except Exception as e:
            print(f"  ⚠️  Decomposition failed: {e}")
        return [query]
