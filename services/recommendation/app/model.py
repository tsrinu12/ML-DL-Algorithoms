"""Two-Tower neural recommender.

User tower and item tower each project sparse + dense features into a shared
embedding space. Score = dot(user_emb, item_emb). Training uses sampled
softmax / in-batch negatives, which is what makes this scale to tens of
millions of items — you never have to score every item per user.

Inference path:
  1. Compute user embedding (fast, one tower forward pass).
  2. ANN-search against pre-computed item embeddings (FAISS HNSW).
  3. Re-rank top-K with diversity penalty (MMR-style).

This file owns the *model*. Loading + ANN index + serving live in `engine.py`
so that `main.py` can boot the FastAPI app without dragging torch in at
import time (boot smoke tests rely on that).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Tower(nn.Module):
    """One tower of the two-tower model.

    Takes a mix of categorical ids and dense features, runs them through
    embeddings + an MLP, L2-normalizes the output. Normalization is what
    turns the dot-product into a cosine similarity, which is much more
    stable to train.
    """

    def __init__(
        self,
        num_categoricals: int,
        cardinalities: list[int],
        cat_emb_dim: int,
        dense_dim: int,
        hidden_dims: tuple[int, ...] = (256, 128),
        out_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert len(cardinalities) == num_categoricals, (
            "Need one cardinality per categorical feature"
        )
        self.embs = nn.ModuleList(
            [nn.Embedding(card, cat_emb_dim) for card in cardinalities]
        )
        in_dim = num_categoricals * cat_emb_dim + dense_dim
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, out_dim)]
        self.mlp = nn.Sequential(*layers)

    def forward(
        self, cats: torch.Tensor, dense: torch.Tensor
    ) -> torch.Tensor:
        # cats: (B, num_categoricals) int64
        # dense: (B, dense_dim) float32
        emb_parts = [emb(cats[:, i]) for i, emb in enumerate(self.embs)]
        x = torch.cat(emb_parts + [dense], dim=-1)
        z = self.mlp(x)
        return F.normalize(z, p=2, dim=-1)


class TwoTowerModel(nn.Module):
    """User and item towers with shared output dimensionality."""

    def __init__(
        self,
        user_cardinalities: list[int],
        user_dense_dim: int,
        item_cardinalities: list[int],
        item_dense_dim: int,
        emb_dim: int = 64,
        cat_emb_dim: int = 16,
    ):
        super().__init__()
        self.user_tower = Tower(
            num_categoricals=len(user_cardinalities),
            cardinalities=user_cardinalities,
            cat_emb_dim=cat_emb_dim,
            dense_dim=user_dense_dim,
            out_dim=emb_dim,
        )
        self.item_tower = Tower(
            num_categoricals=len(item_cardinalities),
            cardinalities=item_cardinalities,
            cat_emb_dim=cat_emb_dim,
            dense_dim=item_dense_dim,
            out_dim=emb_dim,
        )
        self.emb_dim = emb_dim

    def score(
        self,
        u_cats: torch.Tensor,
        u_dense: torch.Tensor,
        i_cats: torch.Tensor,
        i_dense: torch.Tensor,
    ) -> torch.Tensor:
        u = self.user_tower(u_cats, u_dense)
        v = self.item_tower(i_cats, i_dense)
        # Pointwise score = cosine since both sides are L2-normalized
        return (u * v).sum(dim=-1)

    def encode_user(
        self, u_cats: torch.Tensor, u_dense: torch.Tensor
    ) -> torch.Tensor:
        return self.user_tower(u_cats, u_dense)

    def encode_item(
        self, i_cats: torch.Tensor, i_dense: torch.Tensor
    ) -> torch.Tensor:
        return self.item_tower(i_cats, i_dense)


def in_batch_softmax_loss(
    user_emb: torch.Tensor,
    item_emb: torch.Tensor,
    temperature: float = 0.05,
) -> torch.Tensor:
    """In-batch negatives.

    Treats every other item in the batch as a negative for the current user.
    Cheap and works extremely well in practice — it's how the YouTube paper
    trains theirs. Temperature is critical; too high → flat distribution,
    too low → only the hardest negative gets signal.
    """
    logits = user_emb @ item_emb.T / temperature  # (B, B)
    labels = torch.arange(logits.size(0), device=logits.device)
    return F.cross_entropy(logits, labels)


def mmr_rerank(
    candidate_ids: list[str],
    candidate_scores: list[float],
    candidate_embs: torch.Tensor,
    top_k: int,
    lambda_diversity: float = 0.3,
) -> list[str]:
    """Maximal Marginal Relevance re-ranker.

    Picks items one at a time, balancing relevance against similarity to
    items already picked. lambda_diversity = 0 → pure relevance (boring
    feed of near-duplicates); 1 → pure diversity (random-looking feed).
    0.3 is a reasonable default; tune online.
    """
    assert len(candidate_ids) == len(candidate_scores) == candidate_embs.size(0)
    if top_k >= len(candidate_ids):
        return list(candidate_ids)

    selected: list[int] = []
    remaining = list(range(len(candidate_ids)))
    scores_tensor = torch.tensor(candidate_scores)

    # First pick: just the highest-scoring item.
    first = int(torch.argmax(scores_tensor).item())
    selected.append(first)
    remaining.remove(first)

    while len(selected) < top_k and remaining:
        sel_emb = candidate_embs[selected]            # (s, d)
        rem_emb = candidate_embs[remaining]           # (r, d)
        # Max cosine similarity from each remaining to anything already picked
        sims = rem_emb @ sel_emb.T                    # (r, s)
        max_sim, _ = sims.max(dim=1)                  # (r,)
        rel = scores_tensor[remaining]
        mmr = (1 - lambda_diversity) * rel - lambda_diversity * max_sim
        best_local = int(torch.argmax(mmr).item())
        chosen = remaining[best_local]
        selected.append(chosen)
        remaining.remove(chosen)

    return [candidate_ids[i] for i in selected]
