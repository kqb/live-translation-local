"""Streaming transcriber using WhisperLiveKit with AlignAtt policy.

Single-source streaming ASR. Uses one MLX model instance to avoid
Metal GPU conflicts.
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
    language: Optional[str] = None
    backend: str = "mlx-whisper"
    min_chunk_size: float = 0.5
    buffer_trimming_sec: float = 15.0
    initial_prompt: Optional[str] = None


class StreamingTranscriber:
    """Single-source streaming ASR using WhisperLiveKit."""

    def __init__(
        self,
        config: StreamingConfig,
        on_confirmed: Optional[Callable[[str, str], None]] = None,
    ):
        self.config = config
        self.on_confirmed = on_confirmed

        self._processor = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._audio_queue: Optional[asyncio.Queue] = None
        self._last_confirmed = ""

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

    def feed_audio(self, audio: np.ndarray) -> None:
        """Feed audio data to the streaming processor."""
        if not self._running or not self._loop or not self._audio_queue:
            return
        pcm = (audio * 32767).astype(np.int16).tobytes()
        self._loop.call_soon_threadsafe(self._audio_queue.put_nowait, pcm)

    def _run_async_loop(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._run_streaming())
        except Exception as e:
            print(f"[streaming] Error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self._loop.close()

    async def _run_streaming(self) -> None:
        from whisperlivekit import AudioProcessor, WhisperLiveKitConfig

        self._audio_queue = asyncio.Queue()

        wlk_config = WhisperLiveKitConfig(
            backend=self.config.backend,
            model_size=self.config.model,
            lan=self.config.language or "auto",
            min_chunk_size=self.config.min_chunk_size,
            buffer_trimming="segment",
            buffer_trimming_sec=self.config.buffer_trimming_sec,
            vad=True,
            pcm_input=True,
            transcription=True,
            diarization=False,
            backend_policy="simulstreaming",
            init_prompt=self.config.initial_prompt,
        )

        self._processor = AudioProcessor(config=wlk_config)
        results_gen = await self._processor.create_tasks()

        await asyncio.gather(
            self._feed_loop(),
            self._results_loop(results_gen),
        )

    async def _feed_loop(self) -> None:
        while self._running:
            try:
                pcm = await asyncio.wait_for(self._audio_queue.get(), timeout=0.1)
                await self._processor.process_audio(pcm)
            except asyncio.TimeoutError:
                continue

    async def _results_loop(self, results_gen) -> None:
        async for front_data in results_gen:
            if not self._running:
                break

            if not front_data.lines:
                continue

            for segment in front_data.lines:
                if not segment.text or not segment.text.strip():
                    continue

                current = segment.text.strip()
                lang = segment.detected_language or "en"

                # Diff: extract only new text
                if current.startswith(self._last_confirmed):
                    new_text = current[len(self._last_confirmed):].strip()
                else:
                    new_text = current

                if new_text and self.on_confirmed:
                    self.on_confirmed(new_text, lang)

                self._last_confirmed = current
