"""Streaming transcriber using WhisperLiveKit with AlignAtt policy.

Replaces chunked transcription with continuous streaming ASR.
Both audio sources share a SINGLE async event loop and thread to avoid
Metal GPU conflicts (two MLX instances crash the GPU driver).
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


class DualStreamingTranscriber:
    """Dual-source streaming ASR using a single event loop and Metal context.

    Runs two WhisperLiveKit AudioProcessors in the SAME async event loop
    on the SAME thread, so they share the Metal GPU context and don't crash.
    """

    def __init__(
        self,
        primary_config: StreamingConfig,
        secondary_config: StreamingConfig,
        on_primary_confirmed: Optional[Callable[[str, str], None]] = None,
        on_secondary_confirmed: Optional[Callable[[str, str], None]] = None,
    ):
        self.primary_config = primary_config
        self.secondary_config = secondary_config
        self.on_primary_confirmed = on_primary_confirmed
        self.on_secondary_confirmed = on_secondary_confirmed

        self._primary_processor = None
        self._secondary_processor = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False

        # Track last confirmed text for diffing
        self._primary_last_confirmed = ""
        self._secondary_last_confirmed = ""

        # Audio queues (thread-safe) — audio is pushed from main thread
        self._primary_audio_queue: asyncio.Queue = None
        self._secondary_audio_queue: asyncio.Queue = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_async_loop, daemon=True)
        self._thread.start()
        while self._loop is None and self._running:
            time.sleep(0.05)

    def stop(self) -> None:
        self._running = False
        if self._loop and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread:
            self._thread.join(timeout=5.0)

    def feed_primary(self, audio: np.ndarray) -> None:
        """Feed audio from primary source (mic)."""
        if not self._running or not self._loop or not self._primary_audio_queue:
            return
        pcm = (audio * 32767).astype(np.int16).tobytes()
        self._loop.call_soon_threadsafe(self._primary_audio_queue.put_nowait, pcm)

    def feed_secondary(self, audio: np.ndarray) -> None:
        """Feed audio from secondary source (BlackHole)."""
        if not self._running or not self._loop or not self._secondary_audio_queue:
            return
        pcm = (audio * 32767).astype(np.int16).tobytes()
        self._loop.call_soon_threadsafe(self._secondary_audio_queue.put_nowait, pcm)

    def _run_async_loop(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._run_both())
        except Exception as e:
            print(f"[streaming] Error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self._loop.close()

    async def _run_both(self) -> None:
        """Initialize both processors in the same event loop."""
        from whisperlivekit import AudioProcessor, WhisperLiveKitConfig

        self._primary_audio_queue = asyncio.Queue()
        self._secondary_audio_queue = asyncio.Queue()

        # Create both processors sequentially (same thread = same Metal context)
        primary_wlk = WhisperLiveKitConfig(
            backend=self.primary_config.backend,
            model_size=self.primary_config.model,
            lan=self.primary_config.language or "auto",
            min_chunk_size=self.primary_config.min_chunk_size,
            buffer_trimming="segment",
            buffer_trimming_sec=self.primary_config.buffer_trimming_sec,
            vad=True, pcm_input=True, transcription=True,
            diarization=False, backend_policy="simulstreaming",
            init_prompt=self.primary_config.initial_prompt,
        )

        secondary_wlk = WhisperLiveKitConfig(
            backend=self.secondary_config.backend,
            model_size=self.secondary_config.model,
            lan=self.secondary_config.language or "auto",
            min_chunk_size=self.secondary_config.min_chunk_size,
            buffer_trimming="segment",
            buffer_trimming_sec=self.secondary_config.buffer_trimming_sec,
            vad=True, pcm_input=True, transcription=True,
            diarization=False, backend_policy="simulstreaming",
            init_prompt=self.secondary_config.initial_prompt,
        )

        self._primary_processor = AudioProcessor(config=primary_wlk)
        self._secondary_processor = AudioProcessor(config=secondary_wlk)

        primary_gen = await self._primary_processor.create_tasks()
        secondary_gen = await self._secondary_processor.create_tasks()

        # Run all tasks concurrently in the same event loop
        await asyncio.gather(
            self._feed_loop(self._primary_audio_queue, self._primary_processor),
            self._feed_loop(self._secondary_audio_queue, self._secondary_processor),
            self._results_loop(primary_gen, "primary"),
            self._results_loop(secondary_gen, "secondary"),
        )

    async def _feed_loop(self, audio_queue: asyncio.Queue, processor) -> None:
        """Feed audio from queue to processor."""
        while self._running:
            try:
                pcm = await asyncio.wait_for(audio_queue.get(), timeout=0.1)
                await processor.process_audio(pcm)
            except asyncio.TimeoutError:
                continue

    async def _results_loop(self, results_gen, source: str) -> None:
        """Consume results from a processor."""
        async for front_data in results_gen:
            if not self._running:
                break

            if source == "primary":
                self._process_results(front_data, source, self.on_primary_confirmed)
            else:
                self._process_results(front_data, source, self.on_secondary_confirmed)

    def _process_results(self, front_data, source: str, callback) -> None:
        """Process results and emit new confirmed text via diff."""
        if not front_data.lines:
            return

        last = self._primary_last_confirmed if source == "primary" else self._secondary_last_confirmed

        for segment in front_data.lines:
            if not segment.text or not segment.text.strip():
                continue

            current = segment.text.strip()
            lang = segment.detected_language or "en"

            if current.startswith(last):
                new_text = current[len(last):].strip()
            else:
                new_text = current

            if new_text and callback:
                callback(new_text, lang)

            if source == "primary":
                self._primary_last_confirmed = current
            else:
                self._secondary_last_confirmed = current
