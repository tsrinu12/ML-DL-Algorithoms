"""FastAPI surface for semantic-search.

Endpoints:
  GET  /health
  POST /index            — index/refresh a single document
  POST /index/batch      — bulk index
  GET  /search           — hybrid BM25 + dense
  GET  /search/dense     — dense-only (good for cross-lingual)
  GET  /search/bm25      — sparse-only (good for exact terms)
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from .engine import engine

app = FastAPI(
    title="distrebute · semantic-search",
    description=(
        "Multilingual semantic search over the video catalog. Hybrid BM25 "
        "+ dense (FAISS HNSW). Cross-language queries are first-class."
    ),
    version="0.1.0",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "semantic-search"}


class IndexDoc(BaseModel):
    doc_id: str
    text: str


@app.post("/index")
def index_doc(doc: IndexDoc) -> dict[str, str]:
    engine().index_doc(doc.doc_id, doc.text)
    return {"status": "indexed", "doc_id": doc.doc_id}


class BatchIndex(BaseModel):
    docs: list[IndexDoc]


@app.post("/index/batch")
def index_batch(batch: BatchIndex) -> dict[str, int]:
    for d in batch.docs:
        engine().index_doc(d.doc_id, d.text)
    return {"indexed": len(batch.docs)}


@app.get("/search")
def search(q: str, top_k: int = 20) -> dict:
    ids = engine().search_hybrid(q, top_k=top_k)
    return {"query": q, "results": ids, "mode": "hybrid"}


@app.get("/search/dense")
def search_dense(q: str, top_k: int = 20) -> dict:
    results = engine().search_dense(q, top_k=top_k)
    return {
        "query": q,
        "results": [{"doc_id": d, "score": s} for d, s in results],
        "mode": "dense",
    }


@app.get("/search/bm25")
def search_bm25(q: str, top_k: int = 20) -> dict:
    results = engine().bm25.search(q, top_k=top_k)
    return {
        "query": q,
        "results": [{"doc_id": d, "score": s} for d, s in results],
        "mode": "bm25",
    }
