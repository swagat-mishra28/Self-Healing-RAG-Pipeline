"""
FastAPI Backend Server

Endpoints:
  POST /api/query      — run the full RAG pipeline
  POST /api/feedback   — submit thumbs up/down (persisted to PostgreSQL)
  GET  /api/statistics — system metrics
  GET  /api/health     — health check

Key upgrade: on startup, feedback examples are loaded from PostgreSQL
into the LearningManager so learning persists across restarts.
"""

import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from sqlalchemy.ext.asyncio import AsyncSession

from database import (
    init_db, get_session,
    load_feedback_examples,
    save_feedback_example,
    log_query_metric,
)
from self_healing_rag import SelfHealingRAGSystem

# ── Singleton RAG system ──────────────────────────────────────────────────────
rag_system: Optional[SelfHealingRAGSystem] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown handler."""
    global rag_system

    # 1. Initialise DB tables
    await init_db()

    # 2. Build RAG system
    rag_system = SelfHealingRAGSystem(
        gemini_api_key=os.getenv("GEMINI_API_KEY"),
        chroma_persist_dir=os.getenv("CHROMA_PERSIST_DIR", "./chroma_db"),
    )

    # 3. Reload persisted feedback examples → warm up learning system
    async with AsyncSession(
        bind=__import__("database").engine
    ) as session:
        examples = await load_feedback_examples(session)
        rag_system.load_persisted_feedback(examples)
        print(f"🔄 Reloaded {len(examples)} feedback example(s) from PostgreSQL")

    yield   # server runs

    print("👋 Shutting down")


app = FastAPI(
    title="Self-Healing RAG API",
    description="Production RAG with ChromaDB, Gemini, faithfulness scoring and persistent learning",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response models ─────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str
    enable_hyde: bool = True
    enable_decomposition: bool = True
    enable_crag: bool = True
    enable_reranking: bool = True
    enable_learning: bool = True


class FeedbackRequest(BaseModel):
    query: str
    answer: str
    is_positive: bool
    comment: Optional[str] = None


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/api/health")
async def health():
    return {
        "status": "online",
        "vector_docs": rag_system.vector_store.count() if rag_system else 0,
        "learning_examples": rag_system.learning.count() if rag_system else 0,
    }


@app.post("/api/query")
async def query(req: QueryRequest, session: AsyncSession = Depends(get_session)):
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG system not initialised")

    try:
        result = rag_system.process_query(
            query=req.query,
            enable_hyde=req.enable_hyde,
            enable_decomposition=req.enable_decomposition,
            enable_crag=req.enable_crag,
            enable_reranking=req.enable_reranking,
            enable_learning=req.enable_learning,
        )

        # Log to PostgreSQL
        await log_query_metric(
            session=session,
            query=req.query,
            techniques=result["techniques_used"],
            execution_time_ms=result["processing_time"] * 1000,
            docs_retrieved=result["documents_retrieved"],
            final_docs=result["final_documents"],
            faithfulness_score=result["faithfulness"]["faithfulness_score"],
            faithfulness_verdict=result["faithfulness"]["verdict"],
        )

        return result

    except Exception as e:
        await log_query_metric(
            session=session,
            query=req.query,
            techniques=[],
            execution_time_ms=0,
            docs_retrieved=0,
            final_docs=0,
            status="error",
            error=str(e),
        )
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/feedback")
async def feedback(req: FeedbackRequest, session: AsyncSession = Depends(get_session)):
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG system not initialised")

    # Update in-memory learning system
    rag_system.add_feedback(req.query, req.answer, req.is_positive)

    # Persist to PostgreSQL so it survives restarts
    await save_feedback_example(
        session=session,
        query=req.query,
        answer=req.answer,
        is_positive=req.is_positive,
        user_comment=req.comment,
    )

    return {"status": "ok", "persisted": True}


@app.get("/api/statistics")
async def statistics():
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG system not initialised")

    return {
        "system_stats":   rag_system.get_statistics(),
        "learning_stats": rag_system.learning.get_stats(),
        "vector_docs":    rag_system.vector_store.count(),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api_server:app", host="0.0.0.0", port=8000, reload=True)
