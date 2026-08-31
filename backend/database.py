"""
Database Module — PostgreSQL via SQLAlchemy async

Tables:
  query_metrics    — every query logged with techniques used, timing, faithfulness
  feedback_examples — positive feedback examples persisted across restarts

Key upgrade over tutorial: feedback_examples are reloaded on startup
so the learning system genuinely improves across sessions.
"""

import os
from datetime import datetime
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy import (
    Column, Integer, String, DateTime,
    Float, Boolean, JSON, Index, Text,
)
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+asyncpg://postgres:postgres@localhost:5432/self_healing_rag",
)

engine = create_async_engine(
    DATABASE_URL,
    echo=False,
    pool_size=10,
    max_overflow=0,
)

AsyncSessionLocal = sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)

Base = declarative_base()


# ── Models ────────────────────────────────────────────────────────────────────

class QueryMetric(Base):
    __tablename__ = "query_metrics"

    id                   = Column(Integer, primary_key=True, index=True)
    query                = Column(String, nullable=False, index=True)
    techniques_used      = Column(JSON)
    execution_time_ms    = Column(Float)
    documents_retrieved  = Column(Integer)
    final_documents_used = Column(Integer)
    faithfulness_score   = Column(Float, nullable=True)   # NEW — not in tutorial
    faithfulness_verdict = Column(String, nullable=True)  # NEW
    status               = Column(String, default="success")
    error_message        = Column(String, nullable=True)
    created_at           = Column(DateTime, default=datetime.utcnow, index=True)

    __table_args__ = (
        Index("idx_query_created", "query", "created_at"),
    )


class FeedbackExample(Base):
    """
    Positive feedback examples — persisted to survive restarts.
    On startup, the LearningManager reloads all is_positive=True rows.
    """
    __tablename__ = "feedback_examples"

    id           = Column(Integer, primary_key=True, index=True)
    query        = Column(String,  nullable=False, index=True)
    answer       = Column(Text,    nullable=False)
    retrieved_docs = Column(JSON,  nullable=True)
    is_positive  = Column(Boolean, default=True, index=True)
    feedback_type = Column(String, nullable=True)
    user_comment = Column(String,  nullable=True)
    created_at   = Column(DateTime, default=datetime.utcnow, index=True)

    __table_args__ = (
        Index("idx_positive_created", "is_positive", "created_at"),
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

async def init_db():
    """Create tables if they don't exist."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_session():
    async with AsyncSessionLocal() as session:
        yield session


async def load_feedback_examples(session: AsyncSession):
    """
    Fetch all positive feedback examples from DB.
    Called on startup to warm up the LearningManager.

    Returns list of dicts: {query, answer, created_at}
    """
    from sqlalchemy import select
    result = await session.execute(
        select(FeedbackExample)
        .where(FeedbackExample.is_positive == True)
        .order_by(FeedbackExample.created_at.asc())
    )
    rows = result.scalars().all()
    return [
        {"query": r.query, "answer": r.answer, "created_at": str(r.created_at)}
        for r in rows
    ]


async def save_feedback_example(
    session: AsyncSession,
    query: str,
    answer: str,
    is_positive: bool,
    user_comment: str = None,
):
    """Persist a feedback example to PostgreSQL."""
    example = FeedbackExample(
        query=query,
        answer=answer,
        is_positive=is_positive,
        user_comment=user_comment,
    )
    session.add(example)
    await session.commit()


async def log_query_metric(
    session: AsyncSession,
    query: str,
    techniques: list,
    execution_time_ms: float,
    docs_retrieved: int,
    final_docs: int,
    faithfulness_score: float = None,
    faithfulness_verdict: str = None,
    status: str = "success",
    error: str = None,
):
    """Log every query with faithfulness metrics."""
    metric = QueryMetric(
        query=query,
        techniques_used=techniques,
        execution_time_ms=execution_time_ms,
        documents_retrieved=docs_retrieved,
        final_documents_used=final_docs,
        faithfulness_score=faithfulness_score,
        faithfulness_verdict=faithfulness_verdict,
        status=status,
        error_message=error,
    )
    session.add(metric)
    await session.commit()
