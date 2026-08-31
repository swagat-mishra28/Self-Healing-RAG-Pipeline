"""
Self-Healing RAG System — Core Orchestrator

Architecture (all upgraded from tutorial):
  Retrieval  : ChromaDB persistent vector store + local sentence-transformers
  HyDE       : Gemini generates hypothetical doc → embed locally → retrieve
  CRAG       : Gemini grades docs → LangGraph routes → re-retrieve if needed
  Reranking  : Local cross-encoder (ms-marco-MiniLM-L-6-v2)
  Learning   : PostgreSQL-persisted few-shot examples
  Generation : Single Gemini call with grounded context
  Faithfulness: Local sentence-transformer scoring — no extra API call

Zero OpenAI dependency. One Gemini call per query (generation).
HyDE and CRAG use additional Gemini calls but are cheap (flash-lite).
"""

import os
import time
from typing import List, Dict, Any, Optional
from datetime import datetime

import google.generativeai as genai

from vector_store import PersistentVectorStore
from hyde import HyDERetriever
from corrective_rag import CRAGSystem
from reranker import Reranker
from dynamic_prompting import LearningManager
from faithfulness import FaithfulnessScorer
from query_decomposition import QueryDecomposer


# ── Sample corpus — CS / RAG / systems engineering ─────────────────────────
# Deliberately broader than the tutorial's RAG-only corpus
SAMPLE_DOCUMENTS = [
    "Retrieval-Augmented Generation (RAG) is a technique that combines pre-trained "
    "language models with external knowledge retrieval. The system retrieves relevant "
    "documents from a knowledge base and uses them as context for generation, grounding "
    "outputs in real data rather than purely parametric memory.",

    "HyDE (Hypothetical Document Embeddings) improves retrieval by generating a "
    "hypothetical answer to the query and embedding that instead of the raw question. "
    "This bridges the modality gap between short queries and long answer-shaped documents, "
    "improving recall by 15-30% on average.",

    "Corrective RAG (CRAG) adds a self-correction loop that grades each retrieved document "
    "for relevance using an LLM. Documents that fail the relevance check are dropped. "
    "If too many documents fail, the query is rewritten and retrieval is retried, "
    "preventing low-quality context from reaching the generator.",

    "Cross-encoder reranking scores query-document pairs jointly using full cross-attention, "
    "unlike bi-encoders that encode query and document separately. This joint encoding "
    "captures fine-grained relevance signals and improves precision by ~30% at the cost "
    "of higher latency. The standard pattern uses bi-encoder recall then cross-encoder rerank.",

    "Faithfulness scoring measures whether a generated answer is grounded in retrieved "
    "documents or hallucinated from parametric memory. Each sentence is embedded and "
    "compared to retrieved chunks via cosine similarity. A sentence scoring above a "
    "threshold is deemed grounded. The faithfulness score is grounded / total sentences.",

    "LangGraph is a framework for building stateful multi-step LLM applications as directed "
    "graphs. Nodes represent processing steps; conditional edges enable dynamic routing based "
    "on intermediate results. It is well-suited for CRAG workflows where the path depends "
    "on document quality scores.",

    "ChromaDB is an open-source vector database that persists embeddings to disk. Unlike "
    "in-memory stores, ChromaDB survives restarts and scales to millions of documents. "
    "It uses HNSW for approximate nearest-neighbour search and supports cosine, L2, and "
    "inner-product similarity metrics.",

    "Sentence-transformers are bi-encoder models fine-tuned for semantic similarity. "
    "Models like all-MiniLM-L6-v2 produce 384-dimensional embeddings and run locally "
    "without API calls, making them ideal for production RAG pipelines with cost constraints.",

    "Query decomposition breaks multi-part questions into atomic sub-queries. Each sub-query "
    "is retrieved independently and results are merged before reranking. This improves "
    "coverage for comparison questions like 'How does X differ from Y?' where a single "
    "query vector may not surface both X and Y documents.",

    "Dynamic few-shot learning stores successful query-answer pairs and retrieves similar "
    "ones as in-context examples for future queries. When persisted to a database and "
    "reloaded on startup, the system genuinely improves across sessions rather than "
    "resetting to zero on every restart.",

    "Rate limiting is a distributed systems pattern that controls the rate of requests "
    "to a service. Common algorithms include token bucket, leaky bucket, and sliding window "
    "counter. Token bucket allows burst traffic up to a bucket capacity while enforcing "
    "a long-term average rate.",

    "The CAP theorem states that a distributed system can guarantee at most two of: "
    "Consistency, Availability, and Partition tolerance. In practice, network partitions "
    "are unavoidable, so systems choose between CP (consistent under partition) and "
    "AP (available under partition) trade-offs.",

    "Docker Compose orchestrates multi-container applications. A docker-compose.yml defines "
    "services, networks, volumes, and health checks. Services can declare dependencies with "
    "condition: service_healthy to wait for dependent containers before starting.",

    "PostgreSQL materialized views precompute and cache the result of a query. Unlike "
    "regular views, they store data physically and must be refreshed explicitly. They are "
    "ideal for expensive aggregations over large tables that don't need real-time accuracy.",

    "Responsible AI practices include output validation, hallucination detection, "
    "uncertainty quantification, and human-in-the-loop review for high-stakes decisions. "
    "Faithfulness scoring and CRAG validation are concrete mechanisms that implement "
    "responsible AI in RAG systems.",
]


class SelfHealingRAGSystem:
    """
    Production Self-Healing RAG with:
    - ChromaDB persistent vector store (no in-memory loss on restart)
    - Local sentence-transformer embeddings (zero API cost for retrieval)
    - HyDE via Gemini (one cheap generative call)
    - CRAG via Gemini + LangGraph (document grading + conditional re-retrieval)
    - Cross-encoder reranking (local, no API)
    - Faithfulness scoring (local, no API)
    - Few-shot learning persisted to PostgreSQL
    - Single Gemini call for final answer generation
    """

    def __init__(
        self,
        gemini_api_key: Optional[str] = None,
        chroma_persist_dir: str = "./chroma_db",
    ):
        api_key = gemini_api_key or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not set")

        genai.configure(api_key=api_key)
        self.gemini = genai.GenerativeModel("gemini-3.5-flash-lite")
        self.api_key = api_key

        print("🚀 Initialising Self-Healing RAG System...")

        # Core components
        self.vector_store    = PersistentVectorStore(persist_dir=chroma_persist_dir)
        self.hyde_retriever  = HyDERetriever(self.vector_store, api_key)
        self.crag            = CRAGSystem(self.vector_store, api_key)
        self.reranker        = Reranker()
        self.learning        = LearningManager()
        self.faithfulness    = FaithfulnessScorer()
        self.decomposer      = QueryDecomposer(api_key)

        # Stats
        self._stats = {
            "total_queries":       0,
            "hyde_used":           0,
            "decomposed":          0,
            "crag_activated":      0,
            "reranked":            0,
            "learning_applied":    0,
            "total_time_s":        0.0,
        }

        # Load sample docs if store is empty
        if self.vector_store.count() == 0:
            print("📚 Empty store — loading sample corpus...")
            self.vector_store.add_documents(SAMPLE_DOCUMENTS)

        print("✅ System ready\n")

    # ------------------------------------------------------------------
    # Warm-up: reload persisted feedback from PostgreSQL
    # Called by api_server on startup after DB init
    # ------------------------------------------------------------------

    def load_persisted_feedback(self, examples: List[Dict]):
        """Reload positive feedback examples from DB into learning manager."""
        self.learning.bulk_load(examples)

    # ------------------------------------------------------------------
    # Document ingestion (for custom corpora)
    # ------------------------------------------------------------------

    def ingest_documents(self, texts: List[str], metadatas: List[Dict] = None):
        self.vector_store.add_documents(texts, metadatas)

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------

    def process_query(
        self,
        query: str,
        enable_hyde: bool = True,
        enable_decomposition: bool = True,
        enable_crag: bool = True,
        enable_reranking: bool = True,
        enable_learning: bool = True,
    ) -> Dict[str, Any]:

        start       = time.time()
        techniques  = []
        sub_queries = []

        self._stats["total_queries"] += 1
        print(f"\n{'='*65}")
        print(f"Query: {query[:80]}")
        print(f"{'='*65}")

        # ── STEP 1: Retrieval ───────────────────────────────────────────
        print("\n📡 STEP 1: Retrieval")
        all_docs: List[Dict] = []

        if enable_decomposition and self.decomposer.is_complex(query):
            print("  Complex query detected — decomposing...")
            sub_queries = self.decomposer.decompose(query)
            self._stats["decomposed"] += 1
            techniques.append("Query Decomposition")

            for sq in sub_queries:
                if enable_hyde:
                    docs = self.hyde_retriever.retrieve(sq, top_k=3)
                else:
                    docs = self.vector_store.retrieve(sq, top_k=3)
                # deduplicate
                seen = {d["text"] for d in all_docs}
                all_docs += [d for d in docs if d["text"] not in seen]
        else:
            if enable_hyde:
                print("  Using HyDE transformation...")
                all_docs = self.hyde_retriever.retrieve(query, top_k=6)
                self._stats["hyde_used"] += 1
                techniques.append("HyDE")
            else:
                all_docs = self.vector_store.retrieve(query, top_k=6)

        print(f"  Retrieved {len(all_docs)} documents")

        # ── STEP 2: CRAG validation ─────────────────────────────────────
        filtered_docs = all_docs
        if enable_crag and all_docs:
            print("\n🔍 STEP 2: CRAG Validation")
            result       = self.crag.run(query, all_docs)
            filtered_docs = result.get("filtered_docs", all_docs)
            dropped       = len(all_docs) - len(filtered_docs)
            if dropped > 0:
                print(f"  🚨 Dropped {dropped} irrelevant document(s)")
                self._stats["crag_activated"] += 1
                techniques.append("CRAG")
            else:
                print("  ✅ All documents passed relevance check")

        # ── STEP 3: Cross-encoder reranking ─────────────────────────────
        final_docs = filtered_docs
        if enable_reranking and len(filtered_docs) > 1:
            print("\n🎯 STEP 3: Cross-Encoder Reranking")
            texts    = [d["text"] for d in filtered_docs]
            reranked = self.reranker.rerank(query, texts, top_k=min(5, len(texts)))
            # Reconstruct dicts in reranked order
            text_to_doc = {d["text"]: d for d in filtered_docs}
            final_docs  = [text_to_doc[t] for t in reranked if t in text_to_doc]
            self._stats["reranked"] += 1
            techniques.append("Cross-Encoder Reranking")
            print(f"  ✅ Reranked to top {len(final_docs)}")

        # ── STEP 4: Few-shot context ─────────────────────────────────────
        few_shot = ""
        if enable_learning:
            print("\n🧠 STEP 4: Few-Shot Learning")
            few_shot = self.learning.get_few_shot_context(query)
            if few_shot:
                self._stats["learning_applied"] += 1
                techniques.append("Dynamic Learning")

        # ── STEP 5: Generation ──────────────────────────────────────────
        print("\n✍️  STEP 5: Answer Generation (Gemini)")
        answer = self._generate(query, final_docs, few_shot)

        # ── STEP 6: Faithfulness scoring ─────────────────────────────────
        print("\n📊 STEP 6: Faithfulness Scoring")
        faith = self.faithfulness.score(answer, [d["text"] for d in final_docs])
        print(f"  Score: {faith['faithfulness_score']} ({faith['verdict']}) "
              f"— {faith['grounded_sentences']}/{faith['total_sentences']} sentences grounded")

        elapsed = time.time() - start
        self._stats["total_time_s"] += elapsed

        print(f"\n✅ Done in {elapsed:.2f}s | Techniques: {', '.join(techniques) or 'none'}")
        print(f"{'='*65}\n")

        return {
            "query":                query,
            "sub_queries":          sub_queries,
            "answer":               answer,
            "documents_retrieved":  len(all_docs),
            "documents_after_crag": len(filtered_docs),
            "final_documents":      len(final_docs),
            "document_contents":    [d["text"][:200] + "..." for d in final_docs[:3]],
            "techniques_used":      techniques,
            "processing_time":      round(elapsed, 2),
            "faithfulness":         faith,
            "timestamp":            datetime.utcnow().isoformat(),
        }

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def _generate(
        self,
        query: str,
        docs: List[Dict],
        few_shot: str = "",
    ) -> str:
        if not docs:
            return "I couldn't find relevant information to answer your question."

        context = "\n\n".join(
            f"[Doc {i+1}]\n{d['text']}" for i, d in enumerate(docs[:5])
        )

        prompt_parts = []
        if few_shot:
            prompt_parts.append(few_shot)
            prompt_parts.append("---\n")

        prompt_parts += [
            "You are a technical assistant. Answer the question using ONLY the "
            "provided context. Do not use knowledge outside the context. "
            "If the context is insufficient, say so explicitly.\n",
            f"Context:\n{context}\n",
            f"Question: {query}\n",
            "Answer:",
        ]

        prompt = "\n".join(prompt_parts)

        try:
            response = self.gemini.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            return f"Generation error: {e}"

    # ------------------------------------------------------------------
    # Feedback — called by API server which also writes to PostgreSQL
    # ------------------------------------------------------------------

    def add_feedback(self, query: str, answer: str, is_positive: bool):
        if is_positive:
            self.learning.add_example(query, answer)
            print(f"📚 Added to learning system (total: {self.learning.count()})")

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def get_statistics(self) -> Dict[str, Any]:
        s     = self._stats
        total = max(1, s["total_queries"])
        avg_t = s["total_time_s"] / total

        return {
            "total_queries":      s["total_queries"],
            "avg_processing_time": f"{avg_t:.2f}s",
            "learning_examples":  self.learning.count(),
            "hyde_rate":          f"{s['hyde_used']/total*100:.1f}%",
            "decomposition_rate": f"{s['decomposed']/total*100:.1f}%",
            "crag_rate":          f"{s['crag_activated']/total*100:.1f}%",
            "reranking_rate":     f"{s['reranked']/total*100:.1f}%",
            "learning_rate":      f"{s['learning_applied']/total*100:.1f}%",
        }
