"""Engagement engine — wraps the DCN-v2 watch-time model and a simple
gradient-boosted churn classifier.

Both heavy models load lazily so the FastAPI app boots cleanly.
"""

from __future__ import annotations

import os
import threading
from typing import Optional


class _EngagementEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._wt_model = None
        self._churn_model = None

    # ---------------- Watch-time (DCN-v2) -----------------------------------
    def watch_time_model(self):
        if self._wt_model is not None:
            return self._wt_model
        with self._lock:
            if self._wt_model is None:
                import torch  # noqa: F401

                from .watch_time_model import DCNv2

                # In prod these come from a config or model registry.
                self._wt_model = DCNv2(
                    sparse_cardinalities=[
                        10_000,   # user_id_hash
                        100_000,  # video_id_hash
                        200,      # category
                        50,       # device_type x platform
                    ],
                    sparse_emb_dim=16,
                    dense_dim=16,
                    cross_layers=3,
                    cross_rank=32,
                    deep_hidden=(256, 128),
                )
                self._wt_model.eval()
        return self._wt_model

    def predict_watch_time(
        self,
        user_id: str,
        video_id: str,
        category: int,
        device_kind: int,
        dense_features: list[float],
    ) -> float:
        """Returns predicted watch-time in seconds."""
        import torch

        model = self.watch_time_model()
        sparse_ids = torch.tensor(
            [
                [
                    hash(user_id) % 10_000,
                    hash(video_id) % 100_000,
                    category % 200,
                    device_kind % 50,
                ]
            ],
            dtype=torch.long,
        )
        # Pad / clip dense features to 16
        d = list(dense_features)[:16]
        while len(d) < 16:
            d.append(0.0)
        dense = torch.tensor([d], dtype=torch.float32)

        with torch.no_grad():
            pred = model(sparse_ids, dense)
        return float(pred.item())

    # ----------------------- Churn (LightGBM) -------------------------------
    def churn_model(self):
        if self._churn_model is not None:
            return self._churn_model
        with self._lock:
            if self._churn_model is None:
                # In prod: load a real lgb model. For the demo we build a
                # tiny one on synthetic data so /predict-churn returns
                # something meaningful end-to-end.
                self._churn_model = _build_demo_churn_model()
        return self._churn_model

    def predict_churn(self, features: list[float]) -> float:
        m = self.churn_model()
        import numpy as np

        x = np.array([features], dtype=np.float32)
        # LightGBM Booster predicts probabilities directly when objective is binary
        p = float(m.predict(x)[0])
        return max(0.0, min(1.0, p))


def _build_demo_churn_model():
    """Train a throwaway LightGBM model on synthetic churn data.

    Replace with weights loaded from S3 / MLflow in production.
    """
    import lightgbm as lgb
    import numpy as np

    rng = np.random.default_rng(seed=7)
    n = 4_000
    # Features: [recency_days, freq_per_week, session_minutes, scroll_ratio,
    #            distinct_creators_watched, completion_rate, days_since_signup]
    X = rng.standard_normal((n, 7)).astype("float32")
    # Synthetic ground truth: churn if recency high & freq low & completion low
    logits = 1.2 * X[:, 0] - 1.0 * X[:, 1] - 0.7 * X[:, 5] + 0.1 * X[:, 6]
    p = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(size=n) < p).astype("int32")

    train = lgb.Dataset(X, label=y)
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "feature_fraction": 0.9,
        "verbose": -1,
    }
    return lgb.train(params, train, num_boost_round=80)


_singleton: Optional[_EngagementEngine] = None


def engine() -> _EngagementEngine:
    global _singleton
    if _singleton is None:
        _singleton = _EngagementEngine()
    return _singleton
