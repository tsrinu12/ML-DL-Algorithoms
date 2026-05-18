"""Content-based cold-start scoring.

Used when we don't yet have enough signal for the two-tower model to
trust the user embedding (new user, anonymous session, or — critically —
a brand-new video the recommender hasn't indexed yet).

Pure Python on purpose: this is one of the modules Tier 3 pure-Python
unit checks can exercise without dragging torch into the test env.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VideoMeta:
    item_id: str
    tags: tuple[str, ...]
    language: str
    duration_seconds: int
    creator_followers: int
    age_hours: float
    views: int


def jaccard(a: tuple[str, ...], b: tuple[str, ...]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def freshness_boost(age_hours: float, half_life_hours: float = 48.0) -> float:
    """Exponential decay. Half-life of 48h matches typical platform recency."""
    if age_hours < 0:
        age_hours = 0.0
    return 0.5 ** (age_hours / half_life_hours)


def creator_fairness_floor(views: int, creator_followers: int) -> float:
    """Soft floor to keep small creators visible.

    This is the explicit anti-winner-take-all knob. Items with low views
    AND low follower counts get a small additive boost; items already huge
    get nothing. We *do not* boost high-view items even if the creator is
    small — that would just turn into clickbait amplification.
    """
    if views > 10_000 or creator_followers > 50_000:
        return 0.0
    # Smooth ramp: more boost for less-discovered combos, capped.
    raw = 1.0 / (1.0 + 0.0001 * (views + creator_followers))
    return min(raw, 0.15)


def content_score(
    user_interest_tags: tuple[str, ...],
    user_language: str,
    video: VideoMeta,
    *,
    weight_tag: float = 0.6,
    weight_freshness: float = 0.2,
    weight_language: float = 0.15,
    weight_fairness: float = 0.05,
) -> float:
    """Return a 0..1-ish content score for cold-start ranking.

    Each component is in [0, 1] except fairness which is bounded by its
    own cap. Components are kept separate so the transparency service
    can show *which* part contributed what.
    """
    tag_part = jaccard(user_interest_tags, video.tags)
    fresh_part = freshness_boost(video.age_hours)
    lang_part = 1.0 if video.language == user_language else 0.0
    fair_part = creator_fairness_floor(video.views, video.creator_followers)

    return (
        weight_tag * tag_part
        + weight_freshness * fresh_part
        + weight_language * lang_part
        + weight_fairness * fair_part
    )


def score_breakdown(
    user_interest_tags: tuple[str, ...],
    user_language: str,
    video: VideoMeta,
) -> dict[str, float]:
    """Returns the per-component contribution for explainability."""
    return {
        "tag_overlap": jaccard(user_interest_tags, video.tags),
        "freshness": freshness_boost(video.age_hours),
        "language_match": 1.0 if video.language == user_language else 0.0,
        "creator_fairness": creator_fairness_floor(
            video.views, video.creator_followers
        ),
    }
