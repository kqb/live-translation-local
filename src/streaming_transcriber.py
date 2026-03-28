"""Streaming transcriber using WhisperLiveKit with AlignAtt policy.

Replaces chunked transcription with continuous streaming ASR.
Audio flows in small increments, text is emitted as it stabilizes.
"""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .whisper_cpp_transcriber import TranscriptionResult


@dataclass
class StreamingConfig:
    """Configuration for streaming transcriber."""

    model: str = "large-v3-turbo"
    language: Optional[str] = None  # None = auto-detect
    backend: str = "mlx-whisper"  # mlx-whisper, faster-whisper
    min_chunk_size: float = 0.5  # Seconds between processing attempts
    buffer_trimming_sec: float = 15.0  # Max audio buffer before trimming
    initial_prompt: Optional[str] = None


class StreamingTranscriber:
    """Streaming speech-to-text using WhisperLiveKit's AlignAtt policy.

    Runs an async AudioProcessor internally. Audio is fed via feed_audio(),
    and confirmed transcriptions are delivered via a callback.
    """

    def __init__(
        self,
        config: StreamingConfig,
        on_confirmed: Optional[Callable[[str, str], None]] = None,
        on_hypothesis: Optional[Callable[[str, str], None]] = None,
    ):
        """Initialize streaming transcriber.

        Args:
            config: Streaming configuration.
            on_confirmed: Callback for confirmed text: (text, language).
            on_hypothesis: Callback for hypothesis text: (text, language).
        """
        self.config = config
        self.on_confirmed = on_confirmed
        self.on_hypothesis = on_hypothesis

        self._processor = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._results_task = None
        self._last_confirmed = ""  # Track last confirmed text for diffing

    def start(self) -> None:
        """Start the streaming transcriber in a background thread."""
        if self._running:
            return

        self._running = True
        self._thread = threading.Thread(target=self._run_async_loop, daemon=True)
        self._thread.start()

        # Wait for the event loop to be ready
        while self._loop is None and self._running:
            time.sleep(0.05)

    def stop(self) -> None:
        """Stop the streaming transcriber."""
        self._running = False
        if self._processor:
            asyncio.run_coroutine_threadsafe(
                self._cleanup(), self._loop
            ).result(timeout=5.0)
        if self._loop and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread:
            self._thread.join(timeout=3.0)

    async def _cleanup(self):
        """Clean up processor."""
        if self._processor:
            await self._processor.cleanup() if asyncio.iscoroutinefunction(self._processor.cleanup) else self._processor.cleanup()

    def feed_audio(self, audio: np.ndarray) -> None:
        """Feed audio data to the streaming processor.

        Args:
            audio: Audio as float32 numpy array, 16kHz mono.
        """
        if not self._running or not self._loop or not self._processor:
            return

        # Convert float32 to int16 PCM bytes (WhisperLiveKit expects PCM)
        audio_int16 = (audio * 32767).astype(np.int16)
        pcm_bytes = audio_int16.tobytes()

        asyncio.run_coroutine_threadsafe(
            self._feed(pcm_bytes), self._loop
        )

    async def _feed(self, pcm_bytes: bytes) -> None:
        """Feed PCM bytes to the processor."""
        if self._processor:
            await self._processor.process_audio(pcm_bytes)

    def _run_async_loop(self) -> None:
        """Run the async event loop in a background thread."""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)

        try:
            self._loop.run_until_complete(self._run_streaming())
        except Exception as e:
            print(f"[streaming] Error: {e}")
        finally:
            self._loop.close()

    async def _run_streaming(self) -> None:
        """Initialize and run the streaming processor."""
        from whisperlivekit import AudioProcessor, WhisperLiveKitConfig

        # Build config
        wlk_config = WhisperLiveKitConfig(
            backend=self.config.backend,
            model_size=self.config.model,
            lan=self.config.language or "auto",
            min_chunk_size=self.config.min_chunk_size,
            buffer_trimming="segment",
            buffer_trimming_sec=self.config.buffer_trimming_sec,
            vad=True,
            pcm_input=True,  # We send raw PCM
            transcription=True,
            diarization=False,
            backend_policy="simulstreaming",
            init_prompt=self.config.initial_prompt,
        )

        self._processor = AudioProcessor(config=wlk_config)

        # Start the results consumer (must await create_tasks)
        results_gen = await self._processor.create_tasks()

        async for front_data in results_gen:
            if not self._running:
                break

            self._process_front_data(front_data)

    def _process_front_data(self, front_data) -> None:
        """Process streaming results and dispatch callbacks.

        WhisperLiveKit emits growing confirmed text (each line contains the
        full confirmed text so far). We diff against the last confirmed text
        to extract only the newly confirmed portion.
        """
        if front_data.lines:
            for segment in front_data.lines:
                if not segment.text or not segment.text.strip():
                    continue

                current = segment.text.strip()
                lang = segment.detected_language or "en"

                # Diff: extract only the new text since last confirmed
                if current.startswith(self._last_confirmed):
                    new_text = current[len(self._last_confirmed):].strip()
                else:
                    new_text = current

                if new_text and self.on_confirmed:
                    self.on_confirmed(new_text, lang)

                self._last_confirmed = current

        # Hypothesis (buffer, not yet confirmed)
        if front_data.buffer_transcription and front_data.buffer_transcription.strip():
            if self.on_hypothesis:
                self.on_hypothesis(front_data.buffer_transcription.strip(), "")

    def transcribe(self, audio: np.ndarray, language: Optional[str] = None) -> TranscriptionResult:
        """Compatibility method for chunked pipeline.

        Feeds audio to the streaming processor and returns empty result.
        The actual results come via callbacks.
        """
        self.feed_audio(audio)
        return TranscriptionResult(
            text="",
            language=language or "",
            confidence=0.0,
            segments=[],
        )
