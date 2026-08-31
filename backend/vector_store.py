"""
Persistent Vector Store Module

Uses ChromaDB for persistent document storage and semantic retrieval.
Embeddings generated locally via sentence-transformers (zero API cost).
Survives restarts — documents indexed once, reused forever.
"""

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Optional
import hashlib
import os


CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # local, free, fast


class PersistentVectorStore:
    """
    ChromaDB-backed persistent vector store with local sentence-transformer embeddings.
    Documents survive restarts. No OpenAI embedding API calls.
    """

    def __init__(
        self,
        collection_name: str = "rag_documents",
        persist_dir: str = CHROMA_PERSIST_DIR,
        embedding_model: str = EMBEDDING_MODEL,
    ):
        print(f"🗄️  Initializing persistent vector store...")
        print(f"   Model : {embedding_model}")
        print(f"   Store : {persist_dir}")

        # Local embedding model — zero API cost
        self.embedder = SentenceTransformer(embedding_model)

        # Persistent ChromaDB client
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        print(f"   ✅ Collection '{collection_name}' ready "
              f"({self.collection.count()} docs already indexed)")

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def _doc_id(self, text: str) -> str:
        """Stable deterministic ID so the same doc isn't double-indexed."""
        return hashlib.md5(text.encode()).hexdigest()

    def add_documents(self, texts: List[str], metadatas: Optional[List[Dict]] = None):
        """
        Embed and store documents. Skips duplicates automatically.

        Args:
            texts     : List of document strings
            metadatas : Optional list of metadata dicts (one per doc)
        """
        if not texts:
            return

        metadatas = metadatas or [{"source": "default"} for _ in texts]

        # Filter out already-indexed docs
        ids = [self._doc_id(t) for t in texts]
        existing = set(self.collection.get(ids=ids)["ids"])
        new_mask = [i for i, doc_id in enumerate(ids) if doc_id not in existing]

        if not new_mask:
            print(f"   ℹ️  All {len(texts)} documents already indexed — skipping")
            return

        new_texts = [texts[i] for i in new_mask]
        new_ids = [ids[i] for i in new_mask]
        new_meta = [metadatas[i] for i in new_mask]

        print(f"   📥 Embedding {len(new_texts)} new documents locally...")
        embeddings = self.embedder.encode(new_texts, show_progress_bar=False).tolist()

        self.collection.add(
            documents=new_texts,
            embeddings=embeddings,
            ids=new_ids,
            metadatas=new_meta,
        )
        print(f"   ✅ Indexed {len(new_texts)} docs "
              f"(total: {self.collection.count()})")

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Semantic retrieval against the persistent store.

        Returns list of dicts: {text, metadata, distance, score}
        """
        if self.collection.count() == 0:
            return []

        query_embedding = self.embedder.encode([query], show_progress_bar=False).tolist()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        docs = []
        for text, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            docs.append({
                "text": text,
                "metadata": meta,
                "distance": round(dist, 4),
                "score": round(1 - dist, 4),   # cosine similarity
            })

        return docs

    def embed_text(self, text: str) -> List[float]:
        """Embed a single string — used by HyDE and faithfulness scorer."""
        return self.embedder.encode([text], show_progress_bar=False).tolist()[0]

    # ------------------------------------------------------------------
    # Housekeeping
    # ------------------------------------------------------------------

    def count(self) -> int:
        return self.collection.count()

    def clear(self):
        """Wipe collection (useful for tests)."""
        self.client.delete_collection(self.collection.name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection.name,
            metadata={"hnsw:space": "cosine"},
        )
        print("🗑️  Vector store cleared")