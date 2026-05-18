"""Search engine: dense ANN with FAISS HNSW.

Lazy-load embedding model + index so the API can boot without
pulling MiniLM weights at startup. Index lives in memory; for prod
swap to a vector DB (Qdrant, Weaviate, Pinecone) once you outgrow
~100M items.
"""

from __future__ import annotations

import os
import threading
from typing import Optional

from .bm25 import BM25Index


class _SearchEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = None
        self._dim: Optional[int] = None
        self._faiss = None
        self._index = None
        self._ids: list[str] = []
        self._id_to_pos: dict[str, int] = {}
        self.bm25 = BM25Index()

    # -------- Embedding model ---------------------------------------------
    def _model_or_load(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer  # type: ignore

                name = os.environ.get(
                    "EMBED_MODEL",
                    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                )
                self._model = SentenceTransformer(name)
                self._dim = self._model.get_sentence_embedding_dimension()
        return self._model

    def _faiss_or_load(self):
        if self._faiss is not None:
            return self._faiss
        with self._lock:
            if self._faiss is None:
                import faiss  # type: ignore

                self._faiss = faiss
        return self._faiss

    def _ensure_index(self) -> None:
        if self._index is not None:
            return
        with self._lock:
            if self._index is None:
                faiss = self._faiss_or_load()
                _ = self._model_or_load()
                assert self._dim is not None
                # HNSW with 32 neighbors / efConstruction 80 is a good
                # default for <100M items at MiniLM-sized embeddings.
                idx = faiss.IndexHNSWFlat(self._dim, 32)
                idx.hnsw.efConstruction = 80
                idx.hnsw.efSearch = 64
                self._index = idx

    # ------------------------------- public API ---------------------------
    def index_doc(self, doc_id: str, text: str) -> None:
        """Add or refresh a document in both BM25 and the dense index."""
        # BM25 first — cheap and useful even if dense fails.
        if doc_id in self._id_to_pos:
            self.bm25.remove_doc(doc_id)
        self.bm25.add_doc(doc_id, text)

        model = self._model_or_load()
        self._ensure_index()
        emb = model.encode([text], normalize_embeddings=True).astype("float32")
        assert self._index is not None
        self._index.add(emb)
        self._ids.append(doc_id)
        self._id_to_pos[doc_id] = len(self._ids) - 1

    def search_dense(self, query: str, top_k: int = 50) -> list[tuple[str, float]]:
        if self._index is None or len(self._ids) == 0:
            return []
        model = self._model_or_load()
        q = model.encode([query], normalize_embeddings=True).astype("float32")
        assert self._index is not None
        scores, idxs = self._index.search(q, min(top_k, len(self._ids)))
        out: list[tuple[str, float]] = []
        for i, s in zip(idxs[0], scores[0]):
            if i == -1:
                continue
            out.append((self._ids[i], float(s)))
        return out

    def search_hybrid(self, query: str, top_k: int = 20) -> list[str]:
        from .bm25 import rrf_fuse

        dense = [d for d, _ in self.search_dense(query, top_k=top_k * 3)]
        sparse = [d for d, _ in self.bm25.search(query, top_k=top_k * 3)]
        if not dense:
            return sparse[:top_k]
        if not sparse:
            return dense[:top_k]
        return rrf_fuse([dense, sparse], top_k=top_k)


_singleton: Optional[_SearchEngine] = None


def engine() -> _SearchEngine:
    global _singleton
    if _singleton is None:
        _singleton = _SearchEngine()
    return _singleton
