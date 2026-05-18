"""Video understanding engine.

Owns the heavy models:
  - CLIP for visual embeddings
  - Whisper for audio → transcript
  - A sentence-transformer for text → embedding (re-used by chapters)

Everything is loaded behind `engine()` so the FastAPI app boots in
seconds without GPU / model download. First call to an endpoint that
needs a model triggers the download and caches it.
"""

from __future__ import annotations

import os
import threading
from typing import Optional


class _VUEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._clip = None
        self._clip_preprocess = None
        self._whisper = None
        self._sentence_model = None

    # ---------- CLIP -----------------------------------------------------
    def clip(self):
        if self._clip is not None:
            return self._clip, self._clip_preprocess
        with self._lock:
            if self._clip is None:
                import clip  # type: ignore  # from openai/CLIP or open_clip_torch
                import torch

                model_name = os.environ.get("CLIP_MODEL", "ViT-B/32")
                model, preprocess = clip.load(model_name, device="cpu", jit=False)
                model.eval()
                self._clip = model
                self._clip_preprocess = preprocess
        return self._clip, self._clip_preprocess

    # ---------- Whisper --------------------------------------------------
    def whisper(self):
        if self._whisper is not None:
            return self._whisper
        with self._lock:
            if self._whisper is None:
                import whisper  # type: ignore

                model_size = os.environ.get("WHISPER_MODEL", "small")
                self._whisper = whisper.load_model(model_size)
        return self._whisper

    # ---------- Sentence encoder ----------------------------------------
    def sentence_encoder(self):
        if self._sentence_model is not None:
            return self._sentence_model
        with self._lock:
            if self._sentence_model is None:
                from sentence_transformers import SentenceTransformer  # type: ignore

                model_name = os.environ.get(
                    "SENTENCE_MODEL",
                    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                )
                self._sentence_model = SentenceTransformer(model_name)
        return self._sentence_model

    # -------- High-level ops --------------------------------------------
    def transcribe(self, audio_path: str) -> list[dict]:
        """Return Whisper segments: [{start, end, text}, ...]."""
        model = self.whisper()
        result = model.transcribe(audio_path, word_timestamps=False)
        return [
            {"start": s["start"], "end": s["end"], "text": s["text"].strip()}
            for s in result.get("segments", [])
        ]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        model = self.sentence_encoder()
        embs = model.encode(texts, normalize_embeddings=True)
        return [list(map(float, e)) for e in embs]


_singleton: Optional[_VUEngine] = None


def engine() -> _VUEngine:
    global _singleton
    if _singleton is None:
        _singleton = _VUEngine()
    return _singleton
