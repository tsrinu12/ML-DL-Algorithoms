"""Automatic chapter boundary detection.

Idea: transcribe the video → split transcript into ~5-second chunks → embed
each chunk → walk through consecutive chunks looking for **drops** in
cosine similarity. A drop below threshold = topic shift = chapter
boundary.

Why this works without a dedicated boundary-detection model:
  - Topic shifts in spoken language reliably cause embedding distance jumps.
  - It's language-agnostic if the embedding model is (multilingual MiniLM,
    LaBSE, etc.).
  - It's cheap — no extra model beyond the one we already use for search.

This module is pure-Python on numeric input so it's testable in isolation:
pass it a list of (start_seconds, embedding) tuples and it returns chapter
spans. The transcript + embedding pipeline lives in `engine.py`.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chapter:
    start: float
    end: float
    label: str  # short summary; filled in by an LLM/keyword step


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def detect_boundaries(
    chunks: list[tuple[float, list[float]]],
    *,
    similarity_drop_threshold: float = 0.55,
    min_chapter_seconds: float = 20.0,
    smoothing_window: int = 2,
) -> list[float]:
    """Return the start-times (in seconds) of detected chapters, including 0.

    - similarity_drop_threshold: if smoothed cosine between consecutive
      chunks falls below this, mark a boundary.
    - min_chapter_seconds: suppress boundaries closer than this to the
      previous one. Prevents fragmenting on minor pauses.
    - smoothing_window: average similarity over this many neighbors to
      kill single-chunk noise (laughs, "umm").
    """
    if len(chunks) < 2:
        return [chunks[0][0]] if chunks else []

    # Pairwise similarity between consecutive chunks
    sims: list[float] = []
    for i in range(len(chunks) - 1):
        sims.append(_cosine(chunks[i][1], chunks[i + 1][1]))

    # Simple boxcar smoothing
    smoothed: list[float] = []
    for i in range(len(sims)):
        lo = max(0, i - smoothing_window // 2)
        hi = min(len(sims), i + smoothing_window // 2 + 1)
        window = sims[lo:hi]
        smoothed.append(sum(window) / len(window))

    boundaries = [chunks[0][0]]
    for i, s in enumerate(smoothed):
        # boundary lives between chunk i and chunk i+1 → start = chunks[i+1].start
        if s < similarity_drop_threshold:
            candidate = chunks[i + 1][0]
            if candidate - boundaries[-1] >= min_chapter_seconds:
                boundaries.append(candidate)
    return boundaries


def assemble_chapters(
    chunks: list[tuple[float, list[float]]],
    boundaries: list[float],
    transcripts: list[str],
    end_time: float,
) -> list[Chapter]:
    """Glue boundaries + transcript text into chapters with short labels."""
    assert len(chunks) == len(transcripts)
    if not boundaries:
        return []

    chapters: list[Chapter] = []
    for i, start in enumerate(boundaries):
        end = boundaries[i + 1] if i + 1 < len(boundaries) else end_time
        # Gather transcripts that fall in [start, end)
        text_parts = [
            t for (s, _), t in zip(chunks, transcripts) if start <= s < end
        ]
        joined = " ".join(text_parts).strip()
        label = _label_from_text(joined)
        chapters.append(Chapter(start=start, end=end, label=label))
    return chapters


def _label_from_text(text: str, max_words: int = 6) -> str:
    """Cheap chapter label: first N content words, title-cased.

    Real implementation would call a small LLM to summarize. This
    fallback is good enough that you can ship without depending on
    an LLM being reachable from the ingest worker.
    """
    if not text:
        return "Chapter"
    # Strip ultra-common filler at the start
    fillers = {"so", "okay", "alright", "and", "uh", "um", "like", "you", "know"}
    words = [w for w in text.split() if w.lower().strip(".,?!") not in fillers]
    snippet = " ".join(words[:max_words])
    snippet = snippet.strip(".,?! ")
    return snippet.title() if snippet else "Chapter"
