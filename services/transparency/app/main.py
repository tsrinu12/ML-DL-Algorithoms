"""FastAPI surface for the transparency service.

This is the public-facing "why am I being shown this?" API. It composes
information from the recommendation service into structured, actionable
explanations.

Endpoints:
  GET  /health
  POST /explain                 — explain a given recommendation
  POST /explain/from-breakdown  — explain when caller already has the breakdown
  POST /attribute               — IG-style attribution (delta-form input)
"""

from __future__ import annotations

import os

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .explain import (
    SignalContribution,
    explain,
    integrated_gradients_attribution,
)

app = FastAPI(
    title="distrebute · transparency",
    description=(
        "Explains why a video was recommended, with actionable hints for "
        "the viewer. This is the API YouTube doesn't ship."
    ),
    version="0.1.0",
)

RECOMMENDATION_URL = os.environ.get(
    "RECOMMENDATION_URL", "http://recommendation:8000"
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "transparency"}


# -------------------------------------------------------------- /explain
class ExplainRequest(BaseModel):
    user_id: str
    item_id: str
    user_interest_tags: list[str] = []
    user_language: str = "en"
    video: dict  # passed through to recommendation /content-score


class ContributionOut(BaseModel):
    name: str
    weight: float
    description: str
    user_actionable_hint: str | None = None


class ExplainResponse(BaseModel):
    user_id: str
    item_id: str
    final_score: float
    contributions: list[ContributionOut]


@app.post("/explain", response_model=ExplainResponse)
def explain_endpoint(req: ExplainRequest) -> ExplainResponse:
    """Calls the recommendation service to get the contribution breakdown,
    then attaches human-readable descriptions and user-actionable hints."""
    try:
        with httpx.Client(timeout=2.0) as client:
            r = client.post(
                f"{RECOMMENDATION_URL}/content-score",
                json={
                    "user_interest_tags": req.user_interest_tags,
                    "user_language": req.user_language,
                    "video": req.video,
                },
            )
            r.raise_for_status()
            payload = r.json()
    except httpx.HTTPError as e:
        raise HTTPException(
            status_code=502,
            detail=f"upstream recommendation service unavailable: {e}",
        )

    contribs = explain(payload["breakdown"], payload["score"])
    return ExplainResponse(
        user_id=req.user_id,
        item_id=req.item_id,
        final_score=payload["score"],
        contributions=[ContributionOut(**c.__dict__) for c in contribs],
    )


# --------------------------------------------- /explain/from-breakdown
class FromBreakdownRequest(BaseModel):
    user_id: str
    item_id: str
    final_score: float
    breakdown: dict[str, float]


@app.post("/explain/from-breakdown", response_model=ExplainResponse)
def explain_from_breakdown(req: FromBreakdownRequest) -> ExplainResponse:
    """For callers (e.g. the feed renderer) that already hold the breakdown
    and just want the human-readable wrapping. Cheaper — no upstream call."""
    contribs = explain(req.breakdown, req.final_score)
    return ExplainResponse(
        user_id=req.user_id,
        item_id=req.item_id,
        final_score=req.final_score,
        contributions=[ContributionOut(**c.__dict__) for c in contribs],
    )


# --------------------------------------------------------------- /attribute
class AttributeRequest(BaseModel):
    baseline_score: float
    actual_score: float
    feature_deltas: dict[str, float]


class AttributeResponse(BaseModel):
    attributions: dict[str, float]
    total: float


@app.post("/attribute", response_model=AttributeResponse)
def attribute(req: AttributeRequest) -> AttributeResponse:
    """Scale provided feature deltas to sum to (actual - baseline).

    Cheap server-side IG approximation. Full IG over the recommender's
    parameters is in the recommendation service (training-time tooling).
    """
    attrs = integrated_gradients_attribution(
        baseline_score=req.baseline_score,
        actual_score=req.actual_score,
        feature_deltas=req.feature_deltas,
    )
    return AttributeResponse(attributions=attrs, total=sum(attrs.values()))
