"""AI-generated content detection.

We combine a learned classifier (loaded lazily, see engine.py) with a
bag of cheap heuristics. The heuristics alone catch a surprising amount
of low-effort AI content; the classifier handles the harder cases.

This module is the *heuristics* — pure Python on simple numeric input
so it's unit-testable with no model weights. The classifier itself lives
behind a lazy getter in engine.py.

Signals:
  - Transcript / caption regularity: AI voiceovers have very uniform
    sentence length and low filler-word rate.
  - Visual frame entropy: low entropy + high temporal smoothness is a
    classic stable-diffusion / "AI shorts" tell.
  - Audio waveform: a real microphone has noise floor variance; some
    TTS engines have suspicious silence between phonemes.
  - Caption / on-screen text mismatch: AI tools often produce captions
    that exactly match the audio because the audio *is* TTS.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AIDetectionInput:
    # Transcript stats
    transcript_word_count: int
    transcript_sentence_count: int
    transcript_filler_word_count: int
    transcript_caption_exact_match_ratio: float  # 0..1, ratio of captions identical to TTS transcript

    # Visual stats (computed offline by ffmpeg + a frame-stats pass)
    mean_frame_entropy: float          # bits, ~6-8 for natural footage, lower for AI
    temporal_smoothness: float         # 0..1, high = unnaturally smooth
    face_consistency_dropouts: int     # number of single-frame face shape jumps

    # Audio stats
    noise_floor_variance: float        # natural mic >0.001 typically
    silence_phoneme_ratio: float       # 0..1, suspicious if >0.4


def heuristic_score(features: AIDetectionInput) -> tuple[float, dict[str, float]]:
    """Return (probability_ai, contributions).

    contributions is per-signal so transparency service can show *which*
    signal flagged a video. We try not to ship a black-box AI-detection
    score — creators deserve to know what triggered the label.
    """
    contribs: dict[str, float] = {}

    # 1. Transcript regularity ------------------------------------------------
    if features.transcript_sentence_count > 0:
        words_per_sentence = (
            features.transcript_word_count / features.transcript_sentence_count
        )
        # Real speakers: high variance, often 5-25 words/sentence. AI: usually
        # 12-18 with low variance. We don't have variance here; use *closeness
        # to AI median* as a soft signal.
        contribs["sentence_length_regularity"] = _bell(
            words_per_sentence, center=15.0, width=4.0, height=0.15
        )
    else:
        contribs["sentence_length_regularity"] = 0.0

    if features.transcript_word_count > 0:
        filler_rate = features.transcript_filler_word_count / features.transcript_word_count
        # Natural speech: ~3-8% filler. AI: ~0%.
        contribs["low_filler_rate"] = max(0.0, 0.25 * (0.03 - filler_rate) / 0.03)
    else:
        contribs["low_filler_rate"] = 0.0

    contribs["captions_match_tts_exactly"] = (
        0.20 if features.transcript_caption_exact_match_ratio > 0.95 else 0.0
    )

    # 2. Visual signals -------------------------------------------------------
    # Natural footage: entropy ~6.5-7.5 bits/pixel-channel. AI image gen
    # often around 5-6.
    if features.mean_frame_entropy < 6.0:
        contribs["low_frame_entropy"] = min(0.20, (6.0 - features.mean_frame_entropy) * 0.15)
    else:
        contribs["low_frame_entropy"] = 0.0

    contribs["unnatural_smoothness"] = (
        max(0.0, (features.temporal_smoothness - 0.8) * 0.5)
    )

    contribs["face_jumps"] = min(0.25, features.face_consistency_dropouts * 0.025)

    # 3. Audio ----------------------------------------------------------------
    if features.noise_floor_variance < 0.0005:
        contribs["clean_audio_no_noise_floor"] = 0.10
    else:
        contribs["clean_audio_no_noise_floor"] = 0.0

    contribs["suspicious_silence_in_phonemes"] = (
        0.15 if features.silence_phoneme_ratio > 0.4 else 0.0
    )

    # Combine. Cap at 1.0; this is just the heuristic — the model head
    # provides a separate, calibrated probability.
    total = min(1.0, sum(contribs.values()))
    return total, contribs


def _bell(x: float, center: float, width: float, height: float) -> float:
    """Bell curve centered at `center`, half-width `width`, peak `height`."""
    if width <= 0:
        return 0.0
    z = (x - center) / width
    import math

    return height * math.exp(-(z * z))


def classify_label(probability_ai: float) -> str:
    """Public-facing label tier."""
    if probability_ai >= 0.75:
        return "ai_generated"
    if probability_ai >= 0.45:
        return "likely_ai_assisted"
    if probability_ai >= 0.20:
        return "possibly_ai_assisted"
    return "no_indication"
