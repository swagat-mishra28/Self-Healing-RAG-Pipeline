"""
CRAG (Corrective RAG) Module

Grades each retrieved document for relevance to the query.
Irrelevant documents are dropped. If too many are dropped,
the query is rewritten and re-retrieved from the vector store.

This version uses Gemini for grading (cheap, fast calls)
and the local vector store for re-retrieval — no web search,
no Tavily dependency, no OpenAI.

LangGraph state machine preserved — it's architecturally correct
and good to explain in interviews.
"""

import os
import json
import google.generativeai as genai
from typing import List, Dict, Optional, TypedDict, Literal
from langgraph.graph import END, StateGraph, START


# ── State ────────────────────────────────────────────────────────────────────

class GraphState(TypedDict):
    question: str
    documents: List[Dict]      # list of {text, metadata, score, ...}
    filtered_docs: List[Dict]
    needs_rewrite: bool
    rewritten_query: Optional[str]
    generation: str


# ── CRAG System ──────────────────────────────────────────────────────────────

class CRAGSystem:
    """
    Corrective RAG with LangGraph workflow.

    Pipeline:
      grade_documents → [if low relevance] rewrite_query → re_retrieve
                      → generate
    """

    RELEVANCE_PROMPT = """You are grading whether a document is relevant to a question.

Document:
{document}

Question: {question}

Is this document useful for answering the question?
Respond with ONLY a JSON object: {{"relevant": true}} or {{"relevant": false}}"""

    def __init__(
        self,
        vector_store,
        gemini_api_key: Optional[str] = None,
        relevance_threshold: float = 0.5,   # min fraction of docs that must pass
        model: str = "gemini-3.5-flash-lite",
    ):
        self.store = vector_store
        self.model_name = model
        self.threshold = relevance_threshold
        api_key = gemini_api_key or os.getenv("GEMINI_API_KEY")
        genai.configure(api_key=api_key)
        self.llm = genai.GenerativeModel(model)
        self.app = self._build_graph()

    # ── Node: grade documents ─────────────────────────────────────────────────

    def grade_documents(self, state: GraphState) -> GraphState:
        print("  🔍 CRAG: grading document relevance...")
        question  = state["question"]
        documents = state["documents"]
        filtered  = []

        for doc in documents:
            prompt = self.RELEVANCE_PROMPT.format(
                document=doc["text"][:600],   # cap to avoid token waste
                question=question,
            )
            try:
                resp = self.llm.generate_content(prompt)
                raw  = resp.text.strip()
                # Strip markdown fences if present
                raw  = raw.replace("```json", "").replace("```", "").strip()
                grade = json.loads(raw)
                if grade.get("relevant", False):
                    filtered.append(doc)
                else:
                    print(f"    ✗ dropped irrelevant doc (score {doc.get('score', '?')})")
            except Exception as e:
                print(f"    ⚠️  grading error: {e} — keeping doc")
                filtered.append(doc)   # safe default: keep on error

        total = len(documents)
        kept  = len(filtered)
        print(f"  ✅ CRAG kept {kept}/{total} documents")

        needs_rewrite = (total > 0) and (kept / total < self.threshold)

        return {
            **state,
            "filtered_docs": filtered,
            "needs_rewrite": needs_rewrite,
        }

    # ── Node: rewrite query ───────────────────────────────────────────────────

    def rewrite_query(self, state: GraphState) -> GraphState:
        print("  ✏️  CRAG: rewriting query for better retrieval...")
        prompt = (
            "Rewrite the following question to improve document retrieval. "
            "Make it more specific and use different vocabulary.\n\n"
            f"Original: {state['question']}\n\nRewritten:"
        )
        try:
            resp = self.llm.generate_content(prompt)
            rewritten = resp.text.strip()
            print(f"    → {rewritten[:80]}")
        except Exception as e:
            print(f"    ⚠️  rewrite failed: {e}")
            rewritten = state["question"]

        return {**state, "rewritten_query": rewritten}

    # ── Node: re-retrieve ────────────────────────────────────────────────────

    def re_retrieve(self, state: GraphState) -> GraphState:
        query = state.get("rewritten_query") or state["question"]
        print(f"  🔄 CRAG: re-retrieving with rewritten query...")
        new_docs = self.store.retrieve(query, top_k=5)
        # Merge with any docs that already passed grading
        merged = state["filtered_docs"] + [
            d for d in new_docs
            if d["text"] not in {x["text"] for x in state["filtered_docs"]}
        ]
        return {**state, "filtered_docs": merged}

    # ── Router ────────────────────────────────────────────────────────────────

    def route_after_grading(self, state: GraphState) -> str:
        return "rewrite_query" if state["needs_rewrite"] else "done"

    # ── Graph ─────────────────────────────────────────────────────────────────

    def _build_graph(self) -> StateGraph:
        wf = StateGraph(GraphState)
        wf.add_node("grade_documents", self.grade_documents)
        wf.add_node("rewrite_query",   self.rewrite_query)
        wf.add_node("re_retrieve",     self.re_retrieve)

        wf.add_edge(START, "grade_documents")
        wf.add_conditional_edges(
            "grade_documents",
            self.route_after_grading,
            {"rewrite_query": "rewrite_query", "done": END},
        )
        wf.add_edge("rewrite_query", "re_retrieve")
        wf.add_edge("re_retrieve",   END)

        return wf.compile()

    # ── Public API ────────────────────────────────────────────────────────────

    def run(self, question: str, documents: List[Dict]) -> Dict:
        """
        Run CRAG pipeline.

        Args:
            question  : User query
            documents : Retrieved docs from vector store

        Returns:
            Final state dict — use state["filtered_docs"] for results
        """
        initial: GraphState = {
            "question":       question,
            "documents":      documents,
            "filtered_docs":  [],
            "needs_rewrite":  False,
            "rewritten_query": None,
            "generation":     "",
        }
        return self.app.invoke(initial)
