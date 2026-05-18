"""Inference engine for the recommender.

Owns:
  - lazy load of the trained TwoTower model
  - the FAISS HNSW index over pre-computed item embeddings
  - candidate generation and MMR re-ranking

`engine()` is the single entry point. It's a lazy singleton so that
`main.py` can `from .engine import engine` without paying for torch/faiss
imports at module import time. This is what makes Tier 4 boot smoke
tests fast.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Optional

# Heavy imports are deferred into _load(); see _RecommenderEngine._load.


@dataclass
class Candidate:
    item_id: str
    score: float


class _RecommenderEngine:
    def __init__(self) -> None:
        self._loaded = False
        self._lock = threading.Lock()
        # Filled in by _load
        self._model = None
        self._index = None
        self._item_ids: list[str] = []
        self._item_embs = None  # torch.Tensor (N, D)
        self._dim = int(os.environ.get("MODEL_DIM", "64"))

    # ------------------------------------------------------------------ load
    def _load(self) -> None:
        with self._lock:
            if self._loaded:
                return

            import torch
            import numpy as np

            from .model import TwoTowerModel

            # In real life: load weights + item embeddings from a model
            # registry (MLflow, S3). For demo we instantiate fresh and
            # generate random item embeddings so the API works end-to-end.
            self._model = TwoTowerModel(
                user_cardinalities=[10_000, 50],   # user_id_hash, country
                user_dense_dim=8,                  # recency, watch_time z-scores, etc.
                item_cardinalities=[100_000, 200], # video_id_hash, category
                item_dense_dim=8,                  # age, duration, etc.
                emb_dim=self._dim,
            )
            self._model.eval()

            # Pretend we have 5_000 items in the catalog with cached embs.
            num_items = 5_000
            rng = np.random.default_rng(seed=42)
            embs = rng.standard_normal((num_items, self._dim)).astype("float32")
            # Normalize so dot ≡ cosine
            embs /= np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
            self._item_embs = torch.from_numpy(embs)
            self._item_ids = [f"vid_{i:06d}" for i in range(num_items)]

            # FAISS HNSW — the right ANN index for in-memory <100M items.
            # We make this optional so the service still boots if FAISS
            # isn't installed (degrades to brute force).
            try:
                import faiss  # type: ignore

                index = faiss.IndexHNSWFlat(self._dim, 32)
                index.hnsw.efConstruction = 80
                index.add(embs)
                self._index = index
            except ImportError:
                self._index = None

            self._loaded = True

    # ----------------------------------------------------------- public API
    def recommend(
        self,
        user_id: str,
        top_k: int = 20,
        candidate_k: int = 200,
        lambda_diversity: float = 0.3,
    ) -> list[Candidate]:
        if not self._loaded:
            self._load()

        import torch
        from .model import mmr_rerank

        # Synth a user feature vector. In prod this comes from the feature
        # store keyed by user_id (Redis here / Feast in prod).
        u_cats = torch.tensor([[hash(user_id) % 10_000, 0]], dtype=torch.long)
        u_dense = torch.zeros(1, 8)

        with torch.no_grad():
            u_emb = self._model.encode_user(u_cats, u_dense).cpu().numpy()  # (1, D)

        # ---- candidate generation: ANN search ------------------------------
        if self._index is not None:
            scores, idxs = self._index.search(u_emb, candidate_k)
            cand_idxs = idxs[0].tolist()
            cand_scores = scores[0].tolist()
        else:
            # Brute-force fallback
            sims = (self._item_embs @ torch.from_numpy(u_emb[0])).numpy()
            cand_idxs = sims.argsort()[::-1][:candidate_k].tolist()
            cand_scores = [float(sims[i]) for i in cand_idxs]

        cand_ids = [self._item_ids[i] for i in cand_idxs]
        cand_embs = self._item_embs[cand_idxs]

        # ---- re-rank with MMR for diversity --------------------------------
        reranked_ids = mmr_rerank(
            candidate_ids=cand_ids,
            candidate_scores=cand_scores,
            candidate_embs=cand_embs,
            top_k=top_k,
            lambda_diversity=lambda_diversity,
        )
        id_to_score = dict(zip(cand_ids, cand_scores))
        return [Candidate(item_id=i, score=id_to_score[i]) for i in reranked_ids]

    def score(self, user_id: str, item_id: str) -> float:
        """Score a single (user, item) pair — used by transparency-service."""
        if not self._loaded:
            self._load()
        import torch

        if item_id not in self._item_ids:
            return 0.0
        u_cats = torch.tensor([[hash(user_id) % 10_000, 0]], dtype=torch.long)
        u_dense = torch.zeros(1, 8)
        with torch.no_grad():
            u_emb = self._model.encode_user(u_cats, u_dense)  # (1, D)
            i_idx = self._item_ids.index(item_id)
            v_emb = self._item_embs[i_idx : i_idx + 1]
            return float((u_emb * v_emb).sum().item())


_singleton: Optional[_RecommenderEngine] = None


def engine() -> _RecommenderEngine:
    """Lazy singleton getter. Use this everywhere instead of importing the class."""
    global _singleton
    if _singleton is None:
        _singleton = _RecommenderEngine()
    return _singleton
