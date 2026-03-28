"""Transcriber module using mlx-whisper for Apple Silicon-native speech-to-text."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .whisper_cpp_transcriber import TranscriptionResult, HALLUCINATION_PATTERNS


# Model repo mapping
MODEL_REPOS = {
    "tiny": "mlx-community/whisper-tiny",
    "base": "mlx-community/whisper-base",
    "small": "mlx-community/whisper-small",
    "medium": "mlx-community/whisper-medium",
    "large-v3": "mlx-community/whisper-large-v3",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
    "large": "mlx-community/whisper-large-v3",
}


@dataclass
class MlxWhisperConfig:
    """Configuration for the mlx-whisper transcriber."""

    model: str = "large-v3-turbo"
    language: Optional[str] = None  # None = auto-detect
    initial_prompt: Optional[str] = None  # Domain hints for better accuracy
    condition_on_previous: bool = False  # Disabled: causes over-fragmentation with short chunks


class MlxWhisperTranscriber:
    """Speech-to-text transcriber using mlx-whisper (Apple Silicon native)."""

    def __init__(self, config: MlxWhisperConfig):
        self.config = config
        self._model_repo = MODEL_REPOS.get(config.model)
        if not self._model_repo:
            raise ValueError(f"Unknown model: {config.model}. Available: {list(MODEL_REPOS.keys())}")
        self._previous_text: str = ""  # Last transcription for context

    def _is_hallucination(self, text: str) -> bool:
        """Check if text is a Whisper hallucination."""
        if not text or len(text.strip()) == 0:
            return True

        import re
        import string
        text_clean = text.strip().rstrip(string.punctuation).lower()

        if len(text_clean) < 2:
            return True

        for pattern in HALLUCINATION_PATTERNS:
            if text_clean == pattern.lower() or text_clean.startswith(pattern.lower()):
                return True

        # Strip annotations
        without_annotations = re.sub(r'\([^)]*\)', '', text_clean)
        without_annotations = re.sub(r'\[[^\]]*\]', '', without_annotations).strip()
        if not without_annotations or len(without_annotations) < 3:
            return True

        # Repeated phrase detection
        stripped = re.sub(r'[,\.!?;:、。，]+', ' ', text_clean)
        words = stripped.split()
        if len(words) > 2:
            unique_words = set(words)
            if len(unique_words) <= 2:
                return True
            from collections import Counter
            counts = Counter(words)
            top_word, top_count = counts.most_common(1)[0]
            if top_count >= 3 and top_count / len(words) > 0.4:
                return True

        return False

    def _detect_language_from_text(self, text: str) -> str:
        """Detect language from text characters."""
        if not text:
            return "en"

        japanese_chars = sum(
            1 for c in text
            if 0x3040 <= ord(c) <= 0x309F  # Hiragana
            or 0x30A0 <= ord(c) <= 0x30FF  # Katakana
            or 0x4E00 <= ord(c) <= 0x9FFF  # Kanji
        )
        return "ja" if japanese_chars > 0 else "en"

    def transcribe(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
    ) -> TranscriptionResult:
        """Transcribe audio to text.

        Args:
            audio: Audio data as numpy array (float32, mono, 16kHz).
            language: Optional language hint.

        Returns:
            TranscriptionResult with text and metadata.
        """
        import mlx_whisper

        # Ensure audio is float32 and 1D
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        if audio.ndim > 1:
            audio = audio.flatten()

        # Build options
        lang = language or self.config.language
        decode_options = {
            "condition_on_previous_text": self.config.condition_on_previous,
        }
        if lang:
            decode_options["language"] = lang

        # Use previous transcription as prompt for better coherence
        if self.config.condition_on_previous and self._previous_text:
            decode_options["initial_prompt"] = self._previous_text[-200:]
        elif self.config.initial_prompt:
            decode_options["initial_prompt"] = self.config.initial_prompt

        # Transcribe directly from numpy array — no temp file needed
        result = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=self._model_repo,
            **decode_options,
        )

        full_text = (result.get("text") or "").strip()

        # Build segments
        segments = []
        for seg in result.get("segments", []):
            seg_text = seg.get("text", "").strip()
            if seg_text:
                segments.append({
                    "start": seg.get("start", 0.0),
                    "end": seg.get("end", 0.0),
                    "text": seg_text,
                })

        # Filter hallucinations
        if self._is_hallucination(full_text):
            full_text = ""
            segments = []

        # Store for next chunk's context (only non-empty, non-hallucinated)
        if full_text:
            self._previous_text = full_text

        # Language detection
        detected_lang = result.get("language", "")
        if not detected_lang or detected_lang not in ("en", "ja"):
            detected_lang = self._detect_language_from_text(full_text)

        return TranscriptionResult(
            text=full_text,
            language=detected_lang,
            confidence=0.9,
            segments=segments,
        )

    def detect_language(self, audio: np.ndarray) -> tuple[str, float]:
        """Detect the language of audio."""
        result = self.transcribe(audio, language=None)
        return result.language, result.confidence


def create_mlx_config(
    model: str = "large-v3-turbo",
    language: Optional[str] = None,
    initial_prompt: Optional[str] = None,
) -> MlxWhisperConfig:
    """Create MlxWhisperConfig from pipeline settings."""
    return MlxWhisperConfig(
        model=model,
        language=language,
        initial_prompt=initial_prompt,
    )
