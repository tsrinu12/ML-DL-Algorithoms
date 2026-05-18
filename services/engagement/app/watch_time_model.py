"""Deep & Cross Network v2 for watch-time regression.

DCN-v2 is a strong baseline for ranking tasks with sparse+dense features.
The cross-net explicitly models feature interactions via low-rank matrix
factorization; the deep-net handles the residual nonlinearity. Beats
vanilla MLPs by a lot on real ranking data with little tuning.

Why watch-time as the target (not click-through)?
  - CTR feedback loops produce clickbait. Watch-time is harder to game.
  - It's still gameable (super-long videos, autoplay), so we also clip
    targets at a per-creator percentile to avoid amplifying outliers.

Logged-treatment correction: training data is biased toward what the
current model already shows. We mitigate by reweighting examples with
inverse-propensity scores (1 / P(shown)) clipped to a sensible cap.
That weight calc lives in the training script; the model itself doesn't
know about it.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class CrossLayer(nn.Module):
    """One DCN-v2 cross layer with low-rank weight matrix.

    output = x0 * (U @ V^T @ xi + b) + xi

    Low-rank (rank=r) means each cross layer is O(d*r) params instead of
    O(d^2). For d=128, r=32 → 8k params per layer vs 16k full-rank, with
    no meaningful AUC loss in practice.
    """

    def __init__(self, dim: int, rank: int):
        super().__init__()
        self.U = nn.Linear(dim, rank, bias=False)
        self.V = nn.Linear(rank, dim, bias=True)

    def forward(self, x0: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        # x0, xi: (B, dim)
        z = self.V(self.U(xi))   # (B, dim)
        return x0 * z + xi


class DCNv2(nn.Module):
    def __init__(
        self,
        sparse_cardinalities: list[int],
        sparse_emb_dim: int,
        dense_dim: int,
        cross_layers: int = 3,
        cross_rank: int = 32,
        deep_hidden: tuple[int, ...] = (256, 128),
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embs = nn.ModuleList(
            [nn.Embedding(c, sparse_emb_dim) for c in sparse_cardinalities]
        )
        in_dim = len(sparse_cardinalities) * sparse_emb_dim + dense_dim

        self.cross_net = nn.ModuleList(
            [CrossLayer(in_dim, cross_rank) for _ in range(cross_layers)]
        )

        deep: list[nn.Module] = []
        prev = in_dim
        for h in deep_hidden:
            deep += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        self.deep_net = nn.Sequential(*deep)

        # Final head combines cross-output and deep-output, regresses to
        # watch-time-in-seconds (we apply softplus to ensure positivity).
        self.head = nn.Linear(in_dim + prev, 1)

    def forward(
        self, sparse_ids: torch.Tensor, dense: torch.Tensor
    ) -> torch.Tensor:
        # sparse_ids: (B, num_sparse) int64
        # dense: (B, dense_dim) float32
        emb_parts = [emb(sparse_ids[:, i]) for i, emb in enumerate(self.embs)]
        x0 = torch.cat(emb_parts + [dense], dim=-1)

        xi = x0
        for layer in self.cross_net:
            xi = layer(x0, xi)

        deep = self.deep_net(x0)

        z = torch.cat([xi, deep], dim=-1)
        raw = self.head(z).squeeze(-1)
        # softplus → strictly positive watch-time predictions
        return torch.nn.functional.softplus(raw)
