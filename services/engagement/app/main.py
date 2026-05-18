"""FastAPI surface for the engagement service.

Endpoints:
  GET  /health
  POST /predict-watch-time   — DCN-v2 watch-time regression for a (user,video) pair
  POST /predict-churn        — LightGBM churn probability
  POST /creator-fairness     — fairness score for the recommender to consume
  POST /optimal-upload       — best 2-hour publish window from creator's audience histogram
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .engine import engine
from .fairness import CreatorSnapshot, fairness_score, optimal_upload_window

app = FastAPI(
    title="distrebute · engagement",
    description=(
        "Watch-time, churn, creator fairness, and predictive analytics. "
        "Designed to feed both ranking (via /creator-fairness and "
        "/predict-watch-time) and the creator dashboard (via /optimal-upload)."
    ),
    version="0.1.0",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "engagement"}


# ------------------------------------------------------ /predict-watch-time
class WatchTimeRequest(BaseModel):
    user_id: str
    video_id: str
    category: int = 0
    device_kind: int = 0
    dense_features: list[float] = Field(
        default_factory=list,
        description="Up to 16 normalized dense features (z-scored).",
    )


class WatchTimeResponse(BaseModel):
    user_id: str
    video_id: str
    predicted_watch_time_seconds: float


@app.post("/predict-watch-time", response_model=WatchTimeResponse)
def predict_watch_time(req: WatchTimeRequest) -> WatchTimeResponse:
    seconds = engine().predict_watch_time(
        user_id=req.user_id,
        video_id=req.video_id,
        category=req.category,
        device_kind=req.device_kind,
        dense_features=req.dense_features,
    )
    return WatchTimeResponse(
        user_id=req.user_id,
        video_id=req.video_id,
        predicted_watch_time_seconds=seconds,
    )


# ----------------------------------------------------------- /predict-churn
class ChurnRequest(BaseModel):
    features: list[float] = Field(
        description=(
            "[recency_days, freq_per_week, session_minutes, scroll_ratio, "
            "distinct_creators_watched, completion_rate, days_since_signup]"
        )
    )


class ChurnResponse(BaseModel):
    churn_probability: float


@app.post("/predict-churn", response_model=ChurnResponse)
def predict_churn(req: ChurnRequest) -> ChurnResponse:
    p = engine().predict_churn(req.features)
    return ChurnResponse(churn_probability=p)


# ------------------------------------------------------- /creator-fairness
class CreatorFairnessResponse(BaseModel):
    score: float
    breakdown: dict[str, float]


@app.post("/creator-fairness", response_model=CreatorFairnessResponse)
def creator_fairness(snap: CreatorSnapshot) -> CreatorFairnessResponse:
    score, breakdown = fairness_score(snap)
    return CreatorFairnessResponse(score=score, breakdown=breakdown)


# --------------------------------------------------------- /optimal-upload
class OptimalUploadRequest(BaseModel):
    watch_time_by_hour: list[float] = Field(
        description="24 elements, one per hour-of-day."
    )


class OptimalUploadResponse(BaseModel):
    start_hour: int
    end_hour: int


@app.post("/optimal-upload", response_model=OptimalUploadResponse)
def optimal_upload(req: OptimalUploadRequest) -> OptimalUploadResponse:
    s, e = optimal_upload_window(req.watch_time_by_hour)
    return OptimalUploadResponse(start_hour=s, end_hour=e)
