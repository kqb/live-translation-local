"""Streaming transcriber using WhisperLiveKit with AlignAtt policy.

Uses AudioProcessor per source. Lines in FrontData contain ALL committed
segments — we track which ones have been processed and only emit new ones.
Each line is a segment split by punctuation/silence — roughly sentence-level.
"""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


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
    """Single-source streaming ASR using WhisperLiveKit.

    Tracks committed lines and emits only NEW text segments via callback.
    Each line is a segment split by punctuation/silence — roughly sentence-level.
    """

    def __init__(
        self,
        config: StreamingConfig,
        on_segment: Optional[Callable[[str, str, float, float], None]] = None,
    ):
        """Initialize streaming transcriber.

        Args:
            config: Streaming configuration.
            on_segment: Callback for new finalized segments:
                        (text, language, start_time, end_time)
        """
        self.config = config
        self.on_segment = on_segment

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._audio_queue: Optional[asyncio.Queue] = None

        # Track which lines we've already processed
        self._processed_line_count = 0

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
        """Feed audio data (float32, 16kHz mono) to the processor."""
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

        processor = AudioProcessor(config=wlk_config)
        results_gen = await processor.create_tasks()

        await asyncio.gather(
            self._feed_loop(processor),
            self._results_loop(results_gen),
        )

    async def _feed_loop(self, processor) -> None:
        """Feed audio from queue to processor."""
        while self._running:
            try:
                pcm = await asyncio.wait_for(self._audio_queue.get(), timeout=0.1)
                await processor.process_audio(pcm)
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                print(f"[streaming] Feed error: {e}")

    async def _results_loop(self, results_gen) -> None:
        """Consume results — emit only NEW committed line segments."""
        async for front_data in results_gen:
            if not self._running:
                break

            if not front_data.lines:
                continue

            # lines contains ALL committed segments (not incremental)
            # Process only new ones since last check
            current_count = len(front_data.lines)
            if current_count <= self._processed_line_count:
                continue

            new_lines = front_data.lines[self._processed_line_count:]
            self._processed_line_count = current_count

            for line in new_lines:
                # Skip silence segments (empty text)
                if not line.text or not line.text.strip():
                    continue

                text = line.text.strip()
                lang = line.detected_language or self.config.language or "ja"
                start = line.start or 0.0
                end = line.end or 0.0

                if self.on_segment:
                    self.on_segment(text, lang, start, end)
