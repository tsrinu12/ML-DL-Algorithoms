"""Creator-fairness score.

Sits on top of pure engagement metrics and tells the recommender:
"this creator is being structurally under-shown given their content
quality". The recommender uses it as a soft floor — it doesn't override
relevance, but breaks ties and keeps small creators visible.

Three inputs:
  1. Discovery deficit: how much smaller their reach is than peers
     making similar content.
  2. Quality signal: completion rate, return rate, comment quality —
     things that are harder to game than raw views.
  3. Tenure: brand-new accounts get a small floor too, but separately,
     to avoid pretending a 3-month-old account is "established but
     undiscovered".

This is pure-Python on dicts so it's testable. The actual quality model
(completion-rate prediction) is a separate ML head; here we just consume
its outputs.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CreatorSnapshot:
    creator_id: str
    total_videos: int
    median_views_per_video: float
    completion_rate: float        # 0..1
    return_viewer_rate: float     # 0..1 — viewers who watch >=2 of their videos
    avg_comment_quality: float    # 0..1 — from a separate spam/toxicity model
    account_age_days: int
    category_median_views: float  # median views of peer creators in same category


def discovery_deficit(snap: CreatorSnapshot) -> float:
    """How under-shown is this creator vs peers? Returns 0..1.

    0 = at-or-above peer median; 1 = drastically below.
    """
    peer = max(snap.category_median_views, 1.0)
    ratio = snap.median_views_per_video / peer
    if ratio >= 1.0:
        return 0.0
    # Smooth ramp: ratio=0.5 → deficit 0.4; ratio=0.1 → deficit 0.8
    return min(1.0, 1.0 - ratio * 0.8)


def quality_signal(snap: CreatorSnapshot) -> float:
    """Combined non-gameable quality score in 0..1."""
    # Weights chosen so completion dominates but return-viewer rate is
    # the strongest *trust* signal (impossible to spoof at scale).
    return (
        0.45 * snap.completion_rate
        + 0.35 * snap.return_viewer_rate
        + 0.20 * snap.avg_comment_quality
    )


def tenure_factor(account_age_days: int) -> float:
    """New accounts get a small ramp-up; very new accounts capped low to
    avoid spam-creator abuse."""
    if account_age_days < 7:
        return 0.2   # very small, just enough to not be invisible
    if account_age_days < 30:
        return 0.6
    if account_age_days < 180:
        return 1.0
    # established accounts don't *need* the fairness floor; let the
    # pure ranker decide
    return 0.7


def fairness_score(snap: CreatorSnapshot) -> tuple[float, dict[str, float]]:
    """Return (score, breakdown). Score is in 0..1.

    Recommender consumption: this score is added to the final rank
    score with weight ~0.05-0.1. Small enough not to override
    relevance, big enough to break ties in favor of under-discovered
    creators.
    """
    dd = discovery_deficit(snap)
    qs = quality_signal(snap)
    tf = tenure_factor(snap.account_age_days)

    # The product matters: high deficit AND high quality AND non-spam tenure.
    # If quality is low we don't boost — that's not "fairness", that's just
    # showing bad content.
    raw = dd * qs * tf
    return raw, {
        "discovery_deficit": dd,
        "quality_signal": qs,
        "tenure_factor": tf,
    }


def optimal_upload_window(
    watch_time_by_hour: list[float],
) -> tuple[int, int]:
    """Given a 24-element list of avg watch-time per hour-of-day, return
    the (start_hour, end_hour) of the best 2-hour window to publish.

    This is one of the predictive analytics distrebute can expose to
    creators *before* they upload — YouTube only shows lagging
    dashboards.
    """
    assert len(watch_time_by_hour) == 24, "Need exactly 24 hourly buckets"
    best_start = 0
    best_sum = -1.0
    for start in range(24):
        a = watch_time_by_hour[start]
        b = watch_time_by_hour[(start + 1) % 24]
        if a + b > best_sum:
            best_sum = a + b
            best_start = start
    return best_start, (best_start + 2) % 24
