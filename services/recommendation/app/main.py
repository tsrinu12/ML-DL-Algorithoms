"""FastAPI surface for the recommendation service.

Endpoints:
  GET  /health
  GET  /recommend/{user_id}        — full two-tower + MMR recommendations
  POST /score                      — single (user, item) score (used by transparency)
  POST /content-score              — cold-start content-based score with breakdown
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .content_scorer import VideoMeta, content_score, score_breakdown
from .engine import engine

app = FastAPI(
    title="distrebute · recommendation",
    description=(
        "Two-tower neural recommender with MMR diversity re-ranking and a "
        "content-based cold-start fallback. See /docs for OpenAPI."
    ),
    version="0.1.0",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "recommendation"}


# -------------------------------------------------------------- /recommend
class RecommendItem(BaseModel):
    item_id: str
    score: float


class RecommendResponse(BaseModel):
    user_id: str
    items: list[RecommendItem]
    candidate_pool_size: int
    diversity_lambda: float


@app.get("/recommend/{user_id}", response_model=RecommendResponse)
def recommend(
    user_id: str,
    top_k: int = 20,
    candidate_k: int = 200,
    diversity: float = 0.3,
) -> RecommendResponse:
    candidates = engine().recommend(
        user_id=user_id,
        top_k=top_k,
        candidate_k=candidate_k,
        lambda_diversity=diversity,
    )
    return RecommendResponse(
        user_id=user_id,
        items=[RecommendItem(item_id=c.item_id, score=c.score) for c in candidates],
        candidate_pool_size=candidate_k,
        diversity_lambda=diversity,
    )


# ------------------------------------------------------------------ /score
class ScoreRequest(BaseModel):
    user_id: str
    item_id: str


class ScoreResponse(BaseModel):
    user_id: str
    item_id: str
    score: float


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest) -> ScoreResponse:
    s = engine().score(user_id=req.user_id, item_id=req.item_id)
    return ScoreResponse(user_id=req.user_id, item_id=req.item_id, score=s)


# ---------------------------------------------------------- /content-score
class ContentScoreRequest(BaseModel):
    user_interest_tags: list[str] = Field(default_factory=list)
    user_language: str = "en"
    video: VideoMeta


class ContentScoreResponse(BaseModel):
    score: float
    breakdown: dict[str, float]


@app.post("/content-score", response_model=ContentScoreResponse)
def content_score_endpoint(req: ContentScoreRequest) -> ContentScoreResponse:
    s = content_score(
        user_interest_tags=tuple(req.user_interest_tags),
        user_language=req.user_language,
        video=req.video,
    )
    breakdown = score_breakdown(
        user_interest_tags=tuple(req.user_interest_tags),
        user_language=req.user_language,
        video=req.video,
    )
    return ContentScoreResponse(score=s, breakdown=breakdown)
