"""FastAPI surface for the video-understanding service.

Endpoints:
  GET  /health
  POST /chapters/from-chunks         — boundary detection from pre-embedded chunks
  POST /transcribe                   — full audio → transcript via Whisper (lazy load)
  POST /chapters/from-audio          — transcribe + embed + detect, end-to-end
  POST /tags                         — auto-tags from transcript
  POST /ai-detect                    — AI-generated content heuristic + classifier
"""

from __future__ import annotations

import os
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .ai_detect import AIDetectionInput, classify_label, heuristic_score
from .chapters import Chapter, assemble_chapters, detect_boundaries
from .tagging import auto_tag, detect_language

app = FastAPI(
    title="distrebute · video-understanding",
    description=(
        "Multi-modal video understanding: transcript, chapters, auto-tags, "
        "AI-content detection. Heavy models (CLIP, Whisper) load lazily."
    ),
    version="0.1.0",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "video-understanding"}


# ----------------------------------------------- /chapters/from-chunks
class Chunk(BaseModel):
    start: float
    embedding: list[float]
    text: str = ""


class ChaptersFromChunksRequest(BaseModel):
    chunks: list[Chunk]
    end_time: float
    similarity_drop_threshold: float = 0.55
    min_chapter_seconds: float = 20.0


class ChapterOut(BaseModel):
    start: float
    end: float
    label: str


@app.post("/chapters/from-chunks", response_model=list[ChapterOut])
def chapters_from_chunks(req: ChaptersFromChunksRequest) -> list[ChapterOut]:
    chunks_tuples = [(c.start, c.embedding) for c in req.chunks]
    boundaries = detect_boundaries(
        chunks_tuples,
        similarity_drop_threshold=req.similarity_drop_threshold,
        min_chapter_seconds=req.min_chapter_seconds,
    )
    chapters: list[Chapter] = assemble_chapters(
        chunks=chunks_tuples,
        boundaries=boundaries,
        transcripts=[c.text for c in req.chunks],
        end_time=req.end_time,
    )
    return [
        ChapterOut(start=c.start, end=c.end, label=c.label) for c in chapters
    ]


# ------------------------------------------------------------- /transcribe
class TranscribeRequest(BaseModel):
    audio_path: str = Field(
        description="Path inside the container. In prod, mount a volume or "
        "pass a presigned URL via a separate ingest worker."
    )


class TranscribeSegment(BaseModel):
    start: float
    end: float
    text: str


class TranscribeResponse(BaseModel):
    segments: list[TranscribeSegment]
    language: str


@app.post("/transcribe", response_model=TranscribeResponse)
def transcribe(req: TranscribeRequest) -> TranscribeResponse:
    if not os.path.exists(req.audio_path):
        raise HTTPException(status_code=404, detail="audio_path not found in container")
    from .engine import engine

    segments = engine().transcribe(req.audio_path)
    full_text = " ".join(s["text"] for s in segments)
    return TranscribeResponse(
        segments=[TranscribeSegment(**s) for s in segments],
        language=detect_language(full_text),
    )


# ------------------------------------------------- /chapters/from-audio
class ChaptersFromAudioRequest(BaseModel):
    audio_path: str
    similarity_drop_threshold: float = 0.55
    min_chapter_seconds: float = 20.0


@app.post("/chapters/from-audio", response_model=list[ChapterOut])
def chapters_from_audio(req: ChaptersFromAudioRequest) -> list[ChapterOut]:
    if not os.path.exists(req.audio_path):
        raise HTTPException(status_code=404, detail="audio_path not found in container")
    from .engine import engine

    segments = engine().transcribe(req.audio_path)
    if not segments:
        return []
    texts = [s["text"] for s in segments]
    embs = engine().embed_texts(texts)
    chunks = [(s["start"], e) for s, e in zip(segments, embs)]
    end = segments[-1]["end"]
    boundaries = detect_boundaries(
        chunks,
        similarity_drop_threshold=req.similarity_drop_threshold,
        min_chapter_seconds=req.min_chapter_seconds,
    )
    chapters = assemble_chapters(chunks, boundaries, texts, end)
    return [ChapterOut(start=c.start, end=c.end, label=c.label) for c in chapters]


# ------------------------------------------------------------------ /tags
class TagsRequest(BaseModel):
    transcript: str
    top_k: int = 8


class TagsResponse(BaseModel):
    tags: list[str]
    language: str


@app.post("/tags", response_model=TagsResponse)
def tags(req: TagsRequest) -> TagsResponse:
    return TagsResponse(
        tags=auto_tag(req.transcript, top_k=req.top_k),
        language=detect_language(req.transcript),
    )


# -------------------------------------------------------------- /ai-detect
class AIDetectResponse(BaseModel):
    probability_ai: float
    label: str
    contributions: dict[str, float]


@app.post("/ai-detect", response_model=AIDetectResponse)
def ai_detect(req: AIDetectionInput) -> AIDetectResponse:
    prob, contribs = heuristic_score(req)
    return AIDetectResponse(
        probability_ai=prob,
        label=classify_label(prob),
        contributions=contribs,
    )
