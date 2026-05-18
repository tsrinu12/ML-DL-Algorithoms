"""Train the two-tower model.

Run separately from serving. In real life you'd:
  1. Pull logged impressions + watch-time labels from your warehouse.
  2. Negative-sample (we use in-batch negatives below, which is enough).
  3. Train; save model + item embeddings; ship to model registry.

This script is the skeleton. Replace `_make_synthetic_batch` with a real
DataLoader pointing at your training table.

Usage:
    python -m app.training --epochs 3 --batch-size 1024
"""

from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader, IterableDataset

from .model import TwoTowerModel, in_batch_softmax_loss


class _SyntheticInteractions(IterableDataset):
    """Yields random (user, item) positive pairs. Replace for real training."""

    def __init__(self, num_batches: int, batch_size: int):
        self.num_batches = num_batches
        self.batch_size = batch_size

    def __iter__(self):
        for _ in range(self.num_batches):
            yield {
                "u_cats": torch.randint(0, 10_000, (self.batch_size, 2)),
                "u_dense": torch.randn(self.batch_size, 8),
                "i_cats": torch.randint(0, 100_000, (self.batch_size, 2)),
                "i_dense": torch.randn(self.batch_size, 8),
            }


def train(epochs: int, batch_size: int, lr: float, num_batches_per_epoch: int) -> None:
    model = TwoTowerModel(
        user_cardinalities=[10_000, 50],
        user_dense_dim=8,
        item_cardinalities=[100_000, 200],
        item_dense_dim=8,
        emb_dim=64,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    for epoch in range(epochs):
        ds = _SyntheticInteractions(num_batches_per_epoch, batch_size)
        loader = DataLoader(ds, batch_size=None)  # IterableDataset yields batches
        total_loss = 0.0
        for step, batch in enumerate(loader):
            u = model.encode_user(batch["u_cats"], batch["u_dense"])
            v = model.encode_item(batch["i_cats"], batch["i_dense"])
            loss = in_batch_softmax_loss(u, v, temperature=0.05)

            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += loss.item()
            if step % 50 == 0:
                print(f"epoch {epoch} step {step} loss {loss.item():.4f}")
        print(f"epoch {epoch} avg loss {total_loss / max(num_batches_per_epoch, 1):.4f}")

    torch.save(model.state_dict(), "two_tower.pt")
    print("Saved → two_tower.pt")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num-batches-per-epoch", type=int, default=200)
    args = p.parse_args()
    train(args.epochs, args.batch_size, args.lr, args.num_batches_per_epoch)


if __name__ == "__main__":
    main()
