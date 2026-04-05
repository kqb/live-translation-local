"""Streaming transcriber using WhisperLiveKit with text-diff approach.

Uses AudioProcessor per source. FrontData.lines is a GROWING sliding window —
each update contains ALL committed segments, and text within lines grows
token-by-token. We diff the full concatenated text to extract newly confirmed
portions, then split at sentence boundaries before emitting to translation.
"""

from __future__ import annotations

import asyncio
import re
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

# Monkey-patch torchaudio for speechbrain/diart compatibility
# (torchaudio 2.11 removed deprecated APIs that these libs still use)
import types
import sys
import torchaudio
if not hasattr(torchaudio, "list_audio_backends"):
    torchaudio.list_audio_backends = lambda: ["soundfile"]
if not hasattr(torchaudio, "set_audio_backend"):
    torchaudio.set_audio_backend = lambda backend: None
if "torchaudio.io" not in sys.modules:
    _io_mod = types.ModuleType("torchaudio.io")
    # Stub StreamReader used by diart.sources (we feed PCM directly, not via StreamReader)
    _io_mod.StreamReader = type("StreamReader", (), {"__init__": lambda self, *a, **kw: None})
    sys.modules["torchaudio.io"] = _io_mod


@dataclass
class StreamingConfig:
    """Configuration for streaming transcriber."""

    model: str = "large-v3-turbo"
    language: Optional[str] = None
    backend: str = "mlx-whisper"
    min_chunk_size: float = 0.5
    buffer_trimming_sec: float = 15.0
    initial_prompt: Optional[str] = None
    diarization: bool = False
    diarization_backend: str = "sortformer"


# Sentence-ending punctuation for splitting
_JA_SENTENCE_ENDS = re.compile(r"[。？！?!]")
_EN_SENTENCE_ENDS = re.compile(r"(?<=[.?!])\s")


class StreamingTranscriber:
    """Single-source streaming ASR using WhisperLiveKit.

    Diffs the growing committed text to extract new portions,
    accumulates until sentence boundary, then emits via callback.
    Includes repetition filtering to reject hallucinated loops.
    """

    def __init__(
        self,
        config: StreamingConfig,
        on_segment: Optional[Callable[[str, str, float, float, Optional[int]], None]] = None,
    ):
        """Initialize streaming transcriber.

        Args:
            config: Streaming configuration.
            on_segment: Callback for new finalized segments:
                        (text, language, start_time, end_time, speaker_id)
        """
        self.config = config
        self.on_segment = on_segment

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._audio_queue: Optional[asyncio.Queue] = None

        # Text-diff state: track the full committed text from all lines
        self._prev_committed_text = ""
        # Pending text buffer: accumulates new text until sentence boundary
        self._pending_text = ""
        # Track timing from the last line that contributed new text
        self._pending_start: Optional[float] = None
        self._pending_end: Optional[float] = None
        self._pending_speaker: Optional[int] = None

        # Hallucination detection: recent emitted sentences
        self._recent_sentences: list[str] = []
        self._max_recent_sentences = 5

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
        # Flush any remaining pending text (with hallucination check)
        remaining = self._pending_text.strip()
        if remaining and self.on_segment and not self._is_hallucination(remaining):
            self.on_segment(
                remaining,
                self.config.language or "ja",
                self._pending_start or 0.0,
                self._pending_end or 0.0,
                self._pending_speaker,
            )
        self._pending_text = ""

        if self._loop and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread:
            self._thread.join(timeout=5.0)

    def feed_audio(self, audio: np.ndarray) -> None:
        """Feed audio data (float32, 16kHz mono) to the processor."""
        if not self._running or not self._loop or not self._audio_queue:
            return
        if self._loop.is_closed():
            return
        pcm = (audio * 32767).astype(np.int16).tobytes()
        try:
            self._loop.call_soon_threadsafe(self._audio_queue.put_nowait, pcm)
        except RuntimeError:
            # Event loop was closed between our check and the call
            return

    def _run_async_loop(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._run_streaming())
        except Exception as e:
            print(f"[streaming] Fatal error in async loop: {e}")
            import traceback
            traceback.print_exc()
        finally:
            if not self._loop.is_closed():
                self._loop.close()
            self._running = False

    async def _run_streaming(self) -> None:
        from whisperlivekit import AudioProcessor, WhisperLiveKitConfig

        self._audio_queue = asyncio.Queue()

        use_diarization = self.config.diarization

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
            diarization=use_diarization,
            diarization_backend=self.config.diarization_backend,
            backend_policy="simulstreaming",
            init_prompt=self.config.initial_prompt,
        )

        try:
            processor = AudioProcessor(config=wlk_config)
        except Exception as e:
            if use_diarization:
                print(f"[streaming] Diarization failed to init ({e}), falling back to transcription-only")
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
            else:
                raise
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
        """Consume results — diff growing committed text and emit sentences."""
        async for front_data in results_gen:
            if not self._running:
                break

            if not front_data.lines:
                continue

            # Concatenate ALL committed line texts
            current_committed = ""
            last_line_with_text = None
            for line in front_data.lines:
                if line.text and line.text.strip():
                    current_committed += line.text
                    last_line_with_text = line

            if not current_committed:
                continue

            # Diff: find newly added text since last update
            if current_committed == self._prev_committed_text:
                continue  # No change

            new_text = ""
            if current_committed.startswith(self._prev_committed_text):
                # Common case: text grew at the end
                new_text = current_committed[len(self._prev_committed_text):]
            elif len(current_committed) > len(self._prev_committed_text):
                # Fallback: text was modified (e.g., correction) — take the diff
                # Find common prefix length
                common_len = 0
                for i in range(min(len(self._prev_committed_text), len(current_committed))):
                    if self._prev_committed_text[i] == current_committed[i]:
                        common_len = i + 1
                    else:
                        break
                new_text = current_committed[common_len:]

            self._prev_committed_text = current_committed

            if not new_text or not new_text.strip():
                continue

            # Update timing/speaker from the last contributing line
            if last_line_with_text:
                if self._pending_start is None:
                    self._pending_start = last_line_with_text.start or 0.0
                self._pending_end = last_line_with_text.end or 0.0
                speaker = getattr(last_line_with_text, "speaker", None)
                if speaker is not None and speaker >= 0:
                    self._pending_speaker = int(speaker)

            # Accumulate into pending buffer
            self._pending_text += new_text

            # Try to extract complete sentences
            self._emit_complete_sentences()

            # Force flush if buffer is too long without boundaries
            if len(self._pending_text) > 120:
                forced = self._pending_text.strip()
                if forced and not self._is_hallucination(forced) and self.on_segment:
                    print(f"[streaming] Force-flushing long buffer ({len(forced)} chars)")
                    self.on_segment(
                        forced,
                        self.config.language or "ja",
                        self._pending_start or 0.0,
                        self._pending_end or 0.0,
                        self._pending_speaker,
                    )
                    self._recent_sentences.append(forced)
                    if len(self._recent_sentences) > self._max_recent_sentences:
                        self._recent_sentences.pop(0)
                self._pending_text = ""
                self._pending_start = None
                self._pending_end = None

    # Known Whisper hallucination substrings (YouTube artifacts, etc.)
    _KNOWN_HALLUCINATION_SUBSTRINGS = [
        "ご視聴",           # "Thank you for watching" variations
        "チャンネル登録",    # "Please subscribe" variations
        "Thank you for watching",
        "Thanks for watching",
        "Please subscribe",
        "Don't forget to like",
    ]

    def _is_hallucination(self, text: str) -> bool:
        """Detect hallucinated repetitive text.

        Catches patterns like "おやすみ" repeated with varying particles,
        or any single token dominating >50% of the sentence.
        """
        # Filter bare punctuation (residual after splitting)
        stripped = re.sub(r"[。？！?!…、,.\s]+", "", text)
        if len(stripped) < 2:
            return True

        # Check known hallucination substrings
        for phrase in self._KNOWN_HALLUCINATION_SUBSTRINGS:
            if phrase in text:
                print(f"[streaming] Filtered known hallucination: \"{text}\"")
                return True

        # Strip punctuation for analysis
        clean = re.sub(r"[。？！?!、,.\s…]+", "", text)
        if len(clean) < 2:
            return False

        # Check if a short substring (2-5 chars) repeats excessively
        for window in range(2, min(6, len(clean) // 2 + 1)):
            counts: dict[str, int] = {}
            for i in range(len(clean) - window + 1):
                gram = clean[i:i + window]
                counts[gram] = counts.get(gram, 0) + 1
            if not counts:
                continue
            top_gram = max(counts, key=counts.get)
            top_count = counts[top_gram]
            # If a 2-5 char pattern covers >50% of the text, it's a hallucination
            coverage = (top_count * window) / len(clean)
            if top_count >= 2 and coverage > 0.6:
                print(f"[streaming] Filtered hallucination: \"{text}\" ('{top_gram}' x{top_count})")
                return True

        # Cross-sentence: check if a dominant 3-4 char phrase appears in recent sentences
        if len(self._recent_sentences) >= 2:
            # Extract the dominant 3-4 char gram from this sentence
            for window in (4, 3):
                if len(clean) < window:
                    continue
                grams: dict[str, int] = {}
                for i in range(len(clean) - window + 1):
                    gram = clean[i:i + window]
                    grams[gram] = grams.get(gram, 0) + 1
                if not grams:
                    continue
                dominant = max(grams, key=grams.get)
                # Check if this dominant gram appears in most recent sentences
                recent_with_gram = sum(
                    1 for prev in self._recent_sentences[-4:]
                    if dominant in re.sub(r"[。？！?!、,.\s…]+", "", prev)
                )
                if recent_with_gram >= 2:
                    print(f"[streaming] Filtered repetitive: \"{text}\" ('{dominant}' in {recent_with_gram} recent)")
                    return True

        return False

    @staticmethod
    def _text_similarity(a: str, b: str) -> float:
        """Simple character overlap similarity between two strings."""
        if not a or not b:
            return 0.0
        chars_a = set(a)
        chars_b = set(b)
        intersection = chars_a & chars_b
        union = chars_a | chars_b
        return len(intersection) / len(union) if union else 0.0

    def _emit_complete_sentences(self) -> None:
        """Split pending text at sentence boundaries and emit each sentence."""
        if not self._pending_text:
            return

        text = self._pending_text
        lang = self.config.language or "ja"

        # Split into individual sentences
        if lang == "ja":
            # Japanese: split at 。？！?! and also at … when buffer is long
            # Use … as boundary only when pending text is getting long (>60 chars)
            if len(text) > 60:
                sentences = re.split(r"(?<=[。？！?!…])", text)
            else:
                sentences = re.split(r"(?<=[。？！?!])", text)
        else:
            # English: split at .?! followed by space
            sentences = re.split(r"(?<=[.?!])\s+", text)

        # Check if the last piece is incomplete (no sentence-ending punctuation)
        if sentences:
            last = sentences[-1]
            if lang == "ja" and len(text) > 60:
                has_ending = bool(re.search(r"[。？！?!…]$", last.strip()))
            else:
                has_ending = bool(re.search(r"[。？！?!.]$", last.strip()))
            if not has_ending:
                # Last piece is incomplete — keep it as pending
                remainder = sentences.pop()
            else:
                remainder = ""
        else:
            return

        if not sentences:
            return  # No complete sentences yet

        # Emit each complete sentence
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            # Filter hallucinations
            if self._is_hallucination(sentence):
                continue

            if self.on_segment:
                self.on_segment(
                    sentence,
                    lang,
                    self._pending_start or 0.0,
                    self._pending_end or 0.0,
                    self._pending_speaker,
                )

            self._recent_sentences.append(sentence)
            if len(self._recent_sentences) > self._max_recent_sentences:
                self._recent_sentences.pop(0)

        # Keep remainder as pending
        self._pending_text = remainder
        if not remainder:
            self._pending_start = None
            self._pending_end = None
