"""Explanation engine.

Two layers of explanation:

1. **Aggregated signals**: Which signals contributed how much to a final
   recommendation. Comes from the recommender's score breakdown (we get
   this from the content-scorer endpoint) plus any boosts from the
   engagement service (creator fairness, watch-time prediction).

2. **Per-feature attribution**: Integrated Gradients over the two-tower
   model. Tells us *which feature dimensions* of the user embedding
   pushed the score up or down. We don't expose dim-level details to
   users — that's noise — but we surface the top contributing semantic
   features (categories, recently-watched topics).

Per-user actionability: alongside each explanation we tell the user what
they could change to see less of this. "Watch fewer cooking videos" or
"Reduce diversity preference" — not just "we use your watch history".
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SignalContribution:
    name: str
    weight: float
    description: str
    user_actionable_hint: str | None = None


_SIGNAL_DESCRIPTIONS = {
    "tag_overlap": (
        "Topics in this video match topics you've watched a lot recently.",
        "Watch a wider variety of topics, or click 'see less of this topic' on the video.",
    ),
    "freshness": (
        "This video was published recently and is trending.",
        "Pin 'all-time best' instead of 'fresh' in your feed settings.",
    ),
    "language_match": (
        "Video language matches your account language.",
        "Add additional languages in your profile to see content in more languages.",
    ),
    "creator_fairness": (
        "We boosted this creator because they're under-discovered relative to peers making similar content.",
        "You can opt out of the fairness floor in feed settings.",
    ),
    "watch_time_prediction": (
        "Our model predicted you'd watch a significant portion of this video.",
        "Watch all the way through, or close videos early, to retrain this prediction.",
    ),
    "two_tower_collab": (
        "Other viewers with similar history watched this video.",
        "Clear watch history to reset this signal, or watch in incognito mode.",
    ),
    "diversity_inject": (
        "We surfaced this to keep your feed varied, even though it's outside your usual interests.",
        "Lower the diversity slider in feed settings if you want a more focused feed.",
    ),
}


def explain(
    raw_contributions: dict[str, float],
    final_score: float,
) -> list[SignalContribution]:
    """Sort contributions by absolute size and attach human descriptions."""
    items: list[SignalContribution] = []
    # Normalize to fractions of total absolute contribution
    total = sum(abs(v) for v in raw_contributions.values()) or 1.0
    for name, val in sorted(
        raw_contributions.items(), key=lambda kv: -abs(kv[1])
    ):
        desc, hint = _SIGNAL_DESCRIPTIONS.get(
            name,
            (f"Signal '{name}' contributed to ranking.", None),
        )
        items.append(
            SignalContribution(
                name=name,
                weight=val / total,
                description=desc,
                user_actionable_hint=hint,
            )
        )
    return items


def integrated_gradients_attribution(
    baseline_score: float,
    actual_score: float,
    feature_deltas: dict[str, float],
) -> dict[str, float]:
    """Cheap server-side IG-style attribution given pre-computed deltas.

    Real IG runs the model along a straight-line interpolation between
    a baseline input and the actual input, accumulating gradients. To
    keep this service light, we accept the precomputed per-feature
    contribution deltas from the recommender and renormalize so they
    sum to (actual_score - baseline_score).

    If you want full per-token IG, call the recommender's /attribute
    endpoint (not implemented here — gradient-bearing tensors aren't
    cheap to ship over HTTP).
    """
    gap = actual_score - baseline_score
    raw_sum = sum(feature_deltas.values()) or 1.0
    scale = gap / raw_sum if raw_sum != 0 else 0.0
    return {k: v * scale for k, v in feature_deltas.items()}
