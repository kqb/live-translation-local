"""Main pipeline connecting audio capture, transcription, translation, and OBS output."""

from __future__ import annotations

import queue
import re
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import yaml
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from silero_vad import load_silero_vad, get_speech_timestamps

from .audio_capture import AudioCapture, AudioConfig
from .obs_output import OBSOutput, OutputConfig
from .transcriber import Transcriber, TranscriberConfig
from .translator import Translator, TranslatorConfig
from .whisper_cpp_transcriber import WhisperCppTranscriber, create_whisper_cpp_config
from .mlx_transcriber import MlxWhisperTranscriber, create_mlx_config
from .streaming_transcriber import DualStreamingTranscriber, StreamingConfig
from .g2_output import G2Output, G2Config
from .omi_input import OmiAudioCapture, OmiConfig


console = Console()


@dataclass
class PipelineConfig:
    """Complete pipeline configuration."""

    audio: AudioConfig = field(default_factory=AudioConfig)
    secondary_audio: Optional[AudioConfig] = None  # Second audio input (e.g., system audio via BlackHole)
    primary_language: Optional[str] = None  # Pin language for primary mic (e.g., "en")
    secondary_language: Optional[str] = None  # Pin language for secondary input (e.g., "ja")
    omi: OmiConfig = field(default_factory=OmiConfig)
    audio_source: str = "microphone"  # "microphone" or "omi"
    transcriber: TranscriberConfig = field(default_factory=TranscriberConfig)
    translator: TranslatorConfig = field(default_factory=TranslatorConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    g2: G2Config = field(default_factory=G2Config)
    backend: str = "mlx-whisper"  # "mlx-whisper", "whisper-cpp", or "faster-whisper"
    translated_only: bool = False  # Only show translated text in console output

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PipelineConfig":
        """Create config from dictionary.

        Args:
            data: Configuration dictionary.

        Returns:
            PipelineConfig instance.
        """
        audio_data = data.get("audio", {})
        secondary_data = audio_data.get("secondary", {})
        omi_data = audio_data.get("omi", {})
        whisper_data = data.get("whisper", {})
        translation_data = data.get("translation", {})
        output_data = data.get("output", {})
        g2_data = data.get("g2", {})

        secondary_audio = None
        if secondary_data.get("enabled", False):
            secondary_audio = AudioConfig(
                device=secondary_data.get("device"),
                sample_rate=secondary_data.get("sample_rate", 16000),
                chunk_duration=audio_data.get("chunk_duration", 3.0),
            )

        return cls(
            audio_source=audio_data.get("source", "microphone"),
            audio=AudioConfig(
                device=audio_data.get("device"),
                sample_rate=audio_data.get("sample_rate", 16000),
                chunk_duration=audio_data.get("chunk_duration", 3.0),
            ),
            secondary_audio=secondary_audio,
            primary_language=audio_data.get("language"),
            secondary_language=secondary_data.get("language"),
            omi=OmiConfig(
                mac_address=omi_data.get("mac_address"),
                auto_connect=omi_data.get("auto_connect", True),
                auto_reconnect=omi_data.get("auto_reconnect", True),
                reconnect_delay=omi_data.get("reconnect_delay", 5.0),
                battery_monitoring=omi_data.get("battery_monitoring", True),
                chunk_duration=audio_data.get("chunk_duration", 3.0),
            ),
            transcriber=TranscriberConfig(
                model=whisper_data.get("model", "base"),
                device=whisper_data.get("device", "auto"),
                compute_type=whisper_data.get("compute_type", "int8"),
                language=whisper_data.get("language"),
                no_speech_threshold=whisper_data.get("no_speech_threshold", 0.6),
                logprob_threshold=whisper_data.get("logprob_threshold", -1.0),
                compression_ratio_threshold=whisper_data.get("compression_ratio_threshold", 2.4),
            ),
            translator=TranslatorConfig(
                enabled=translation_data.get("enabled", True),
                backend=translation_data.get("backend", "nllb"),
                source_lang=translation_data.get("source_lang"),
                target_lang=translation_data.get("target_lang", "es"),
                glossary_path=translation_data.get("glossary_path"),
            ),
            output=OutputConfig(
                text_file=output_data.get("text_file", "./subtitles.txt"),
                websocket_enabled=output_data.get("websocket_enabled", True),
                websocket_port=output_data.get("websocket_port", 8765),
                http_port=output_data.get("http_port", 8766),
                max_lines=output_data.get("max_lines", 2),
                clear_after=output_data.get("clear_after", 5.0),
                scrolling_mode=output_data.get("scrolling_mode", True),
                history_lines=output_data.get("history_lines", 10),
                display_format=output_data.get("display_format", "both"),
            ),
            g2=G2Config(
                enabled=g2_data.get("enabled", False),
                mode=g2_data.get("mode", "teleprompter"),
                auto_connect=g2_data.get("auto_connect", True),
                use_right=g2_data.get("use_right", False),
                display_format=g2_data.get("display_format", "both"),
            ),
        )

    @classmethod
    def from_yaml(cls, path: Path) -> "PipelineConfig":
        """Load config from YAML file.

        Args:
            path: Path to YAML config file.

        Returns:
            PipelineConfig instance.
        """
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data or {})


class Pipeline:
    """Main pipeline connecting all components for live translation."""

    def __init__(self, config: PipelineConfig):
        """Initialize the pipeline.

        Args:
            config: Pipeline configuration.
        """
        self.config = config

        # For streaming mode, both sources use small chunks (200ms)
        is_streaming = config.backend == "streaming"
        audio_config = config.audio
        secondary_config = config.secondary_audio
        if is_streaming:
            audio_config = AudioConfig(
                device=config.audio.device,
                sample_rate=config.audio.sample_rate,
                chunk_duration=0.2,
                overlap_duration=0.0,
            )
            if secondary_config:
                secondary_config = AudioConfig(
                    device=secondary_config.device,
                    sample_rate=secondary_config.sample_rate,
                    chunk_duration=0.2,
                    overlap_duration=0.0,
                )

        # Initialize audio capture based on source
        if config.audio_source == "omi":
            console.print("[dim]→ Using Omi wearable as audio source[/dim]")
            self.audio_capture = OmiAudioCapture(config.omi)
        else:
            console.print("[dim]→ Using microphone as audio source[/dim]")
            self.audio_capture = AudioCapture(audio_config)

        # Secondary audio capture (e.g., system audio via BlackHole)
        self.secondary_capture: Optional[AudioCapture] = None
        if secondary_config:
            console.print(f"[dim]→ Using secondary audio source (device {secondary_config.device})[/dim]")
            self.secondary_capture = AudioCapture(secondary_config)

        # Choose transcriber backend
        self._streaming_mode = config.backend == "streaming"
        self._dual_streamer: Optional[DualStreamingTranscriber] = None

        if self._streaming_mode:
            # Both sources use streaming in a SINGLE thread/event loop
            # to share the Metal GPU context and avoid crashes
            primary_st = StreamingConfig(
                model=config.transcriber.model,
                language=config.primary_language,
                backend="mlx-whisper",
                min_chunk_size=0.5,
            )
            secondary_st = StreamingConfig(
                model=config.transcriber.model,
                language=config.secondary_language,
                backend="mlx-whisper",
                min_chunk_size=0.5,
            )
            self._dual_streamer = DualStreamingTranscriber(
                primary_config=primary_st,
                secondary_config=secondary_st,
                on_primary_confirmed=lambda text, lang: self._on_streaming_confirmed(text, lang, "primary"),
                on_secondary_confirmed=lambda text, lang: self._on_streaming_confirmed(text, lang, "secondary"),
            )
            self.transcriber = None  # Not used in streaming mode
        elif config.backend == "mlx-whisper":
            # mlx-whisper: native Apple Silicon, no subprocess overhead
            mlx_config = create_mlx_config(
                model=config.transcriber.model,
                language=config.transcriber.language,
            )
            self.transcriber = MlxWhisperTranscriber(mlx_config)
        elif config.backend == "whisper-cpp":
            # whisper.cpp: subprocess-based, GGML models
            whisper_cpp_config = create_whisper_cpp_config(
                model=config.transcriber.model,
                language=config.transcriber.language,
                threads=10,
            )
            self.transcriber = WhisperCppTranscriber(whisper_cpp_config)
        else:
            # faster-whisper (default for CUDA/CPU)
            self.transcriber = Transcriber(config.transcriber)

        self.translator = Translator(config.translator)
        self.output = OBSOutput(config.output)

        # G2 smart glasses output (optional)
        self.g2_output: Optional[G2Output] = None
        if config.g2.enabled:
            try:
                self.g2_output = G2Output(config.g2)
            except ImportError as e:
                console.print(f"[yellow]G2 output disabled: {e}[/yellow]")

        # Pipeline state
        self._running = False
        self._processing_thread: Optional[threading.Thread] = None
        self._translation_thread: Optional[threading.Thread] = None
        self._translation_queue: queue.Queue[tuple[str, str]] = queue.Queue()  # (text, source_lang)
        self._stop_event = threading.Event()

        # Silero VAD model
        self._vad_model = load_silero_vad()

        # Statistics
        self._stats = {
            "chunks_processed": 0,
            "transcriptions": 0,
            "translations": 0,
            "errors": 0,
        }

        # Sentence buffering for better translation context (per source)
        self._sentence_buffer = ""
        self._buffer_language = None
        self._last_update_time = time.time()

        # Secondary source has its own buffer
        self._secondary_sentence_buffer = ""
        self._secondary_buffer_language = None
        self._secondary_last_update_time = time.time()

        # Cross-chunk hallucination detection (per source)
        self._recent_transcriptions: list[str] = []
        self._secondary_recent_transcriptions: list[str] = []
        self._max_recent = 5  # Track last 5 chunks

        # Track which source is being processed
        self._current_source = "primary"

        # Previous transcription per source (for overlap deduplication)
        self._prev_transcription = ""
        self._prev_secondary_transcription = ""

        # Separate context history for each direction
        self._translation_context_en_ja = []  # EN->JA context
        self._translation_context_ja_en = []  # JA->EN context
        self._max_context_sentences = 3

    def _build_translation_context(self, new_text: str, direction: str = "en_to_ja") -> str:
        """Build translation context from recent sentences.

        Disabled: context prepending caused repeated translations in output.
        Translate each chunk independently for clean results.
        """
        return new_text

    def _extract_new_translation(self, full_translation: str, original_text: str) -> str:
        """Extract the translation of the new sentence from full context translation.

        Args:
            full_translation: Translation that may include context.
            original_text: The new sentence that was being translated.

        Returns:
            Just the translation of the new sentence.
        """
        # Clean up the translation
        result = full_translation.strip()
        # Strip trailing Japanese period from English translations
        result = result.rstrip('。')
        return result

    def _update_translation_context(self, original: str, translated: str, direction: str = "en_to_ja") -> None:
        """Update the translation context with a new sentence pair.

        Args:
            original: Original text.
            translated: Translated text.
            direction: Translation direction.
        """
        context = self._translation_context_en_ja if direction == "en_to_ja" else self._translation_context_ja_en
        context.append((original, translated))
        # Keep only last N sentences
        if len(context) > self._max_context_sentences:
            del context[:-self._max_context_sentences]

    def _find_ja_semantic_boundary(self, text: str) -> int:
        """Find a semantic sentence boundary in Japanese text.

        Looks for complete-thought markers: verb endings, sentence-final
        particles, and transition words that signal the start of a new clause.

        Args:
            text: Buffered Japanese text.

        Returns:
            Index after the boundary, or -1 if no boundary found.
        """
        # Verb endings that signal a complete thought (ordered longest first)
        complete_endings = [
            "しました", "ました", "います", "ています", "ません",
            "ください", "します", "です", "ある", "った",
            "した", "ない", "たい", "れる", "せる",
        ]

        # Transition words that signal start of a NEW clause
        # If these appear mid-buffer, the text BEFORE them is complete
        transition_words = [
            "まず", "次に", "最後に", "また", "そして",
            "しかし", "ただし", "さらに", "つまり", "なお",
            "第二に", "第三に",
        ]

        best_boundary = -1

        # Check for verb endings
        for ending in complete_endings:
            idx = text.find(ending)
            while idx != -1:
                boundary = idx + len(ending)
                if boundary > best_boundary:
                    best_boundary = boundary
                idx = text.find(ending, idx + 1)

        # Check for transition words (boundary is BEFORE the transition)
        for word in transition_words:
            idx = text.find(word)
            if idx > 10:  # Must have some content before the transition
                # Boundary is just before the transition word
                if best_boundary == -1 or idx > best_boundary:
                    best_boundary = idx

        return best_boundary

    def _extract_complete_sentences(self, text: str, language: str) -> tuple[str, str]:
        """Extract complete sentences from text, leaving partial sentence in buffer.

        Args:
            text: Text to process.
            language: Language code (ja or en).

        Returns:
            Tuple of (complete_sentences, partial_sentence).
        """
        if not text:
            return "", ""

        # Sentence ending punctuation by language
        if language == "ja":
            sentence_ends = {"。", "！", "？", ".", "!", "?"}
        else:
            sentence_ends = {".", "!", "?"}

        # Find the last sentence boundary
        last_boundary = -1
        for i in range(len(text) - 1, -1, -1):
            if text[i] in sentence_ends:
                last_boundary = i
                break

        if last_boundary == -1:
            # No complete sentence found
            return "", text

        # Split into complete and partial
        complete = text[:last_boundary + 1].strip()
        partial = text[last_boundary + 1:].strip()

        return complete, partial

    def _process_audio_chunk(self, audio: np.ndarray) -> None:
        """Process an audio chunk through the pipeline.

        Args:
            audio: Audio chunk as numpy array.
        """
        try:
            is_secondary = self._current_source == "secondary"
            source_label = "2nd" if is_secondary else "mic"

            # Select per-source state
            recent_transcriptions = self._secondary_recent_transcriptions if is_secondary else self._recent_transcriptions

            self._stats["chunks_processed"] += 1

            # Silero VAD: skip chunks with no speech
            audio_tensor = torch.from_numpy(audio).float()
            speech_timestamps = get_speech_timestamps(audio_tensor, self._vad_model, sampling_rate=16000, threshold=0.3)
            if not speech_timestamps:
                # No speech — flush buffers on timeout
                if is_secondary:
                    if self._secondary_sentence_buffer and (time.time() - self._secondary_last_update_time) > self.config.audio.chunk_duration * 2:
                        self._process_complete_sentence(self._secondary_sentence_buffer, self._secondary_buffer_language)
                        self._secondary_sentence_buffer = ""
                        self._secondary_buffer_language = None
                else:
                    if self._sentence_buffer and (time.time() - self._last_update_time) > self.config.audio.chunk_duration * 2:
                        self._process_complete_sentence(self._sentence_buffer, self._buffer_language)
                        self._sentence_buffer = ""
                        self._buffer_language = None
                recent_transcriptions.clear()
                return

            console.print(f"[dim]Processing chunk {self._stats['chunks_processed']} [{source_label}] (speech segments: {len(speech_timestamps)})[/dim]")

            # Transcribe with timing
            t_start = time.time()
            console.print(f"[dim]→ [{source_label}] Transcribing...[/dim]")
            transcription = self.transcriber.transcribe(audio)
            t_transcribe = time.time() - t_start

            # Strip closed-caption noise: [Music], (upbeat music), etc.
            clean_text = re.sub(r'\[.*?\]', '', transcription.text)
            clean_text = re.sub(r'\(.*?\)', '', clean_text)
            clean_text = clean_text.strip()

            # Pipeline-level repetition filter (safety net)
            words_check = re.sub(r'[,\.!?;:、。，]+', ' ', clean_text.lower()).split()
            if len(words_check) > 2:
                from collections import Counter
                wc = Counter(words_check)
                top_word, top_count = wc.most_common(1)[0]
                if top_count >= 3 and top_count / len(words_check) > 0.4:
                    clean_text = ""

            # Cross-chunk hallucination filter (per-source)
            if clean_text:
                normalized = clean_text.lower().strip()
                recent_transcriptions.append(normalized)
                if len(recent_transcriptions) > self._max_recent:
                    recent_transcriptions.pop(0)

                if (len(normalized.split()) <= 2
                        and len(recent_transcriptions) >= 3
                        and all(t == normalized for t in recent_transcriptions[-3:])):
                    console.print(f"[dim]← [{source_label}] Filtered hallucination: \"{clean_text}\"[/dim]")
                    clean_text = ""
                    # Flush the correct buffer
                    if is_secondary:
                        self._secondary_sentence_buffer = ""
                        self._secondary_buffer_language = None
                    else:
                        self._sentence_buffer = ""
                        self._buffer_language = None
            else:
                recent_transcriptions.clear()

            if not clean_text:
                console.print(f"[dim]← [{source_label}] No speech detected[/dim]")

                # Check if the correct buffer has timed out
                if is_secondary:
                    if self._secondary_sentence_buffer and (time.time() - self._secondary_last_update_time) > self.config.audio.chunk_duration * 2:
                        console.print(f"[dim]→ [{source_label}] Processing buffered partial (timeout)...[/dim]")
                        self._process_complete_sentence(self._secondary_sentence_buffer, self._secondary_buffer_language)
                        self._secondary_sentence_buffer = ""
                        self._secondary_buffer_language = None
                else:
                    if self._sentence_buffer and (time.time() - self._last_update_time) > self.config.audio.chunk_duration * 2:
                        console.print(f"[dim]→ [{source_label}] Processing buffered partial (timeout)...[/dim]")
                        self._process_complete_sentence(self._sentence_buffer, self._buffer_language)
                        self._sentence_buffer = ""
                        self._buffer_language = None
                return

            # Use cleaned text from here on
            transcription_text = clean_text

            # Overlap deduplication: strip repeated prefix from chunk overlap
            prev = self._prev_secondary_transcription if is_secondary else self._prev_transcription
            if prev and transcription_text:
                # Find longest common overlap between end of prev and start of current
                prev_words = prev.split()
                curr_words = transcription_text.split()
                # Check if the first N words of current match the last N words of previous
                max_overlap = min(len(prev_words), len(curr_words), 5)
                for n in range(max_overlap, 0, -1):
                    if prev_words[-n:] == curr_words[:n]:
                        transcription_text = " ".join(curr_words[n:])
                        break

            # Store for next chunk's dedup
            if is_secondary:
                self._prev_secondary_transcription = clean_text
            else:
                self._prev_transcription = clean_text

            if not transcription_text:
                return

            self._stats["transcriptions"] += 1
            if not self.config.translated_only:
                console.print(f"[dim]← [{source_label}] Transcribed ({t_transcribe:.2f}s): \"{transcription_text}\" (lang: {transcription.language})[/dim]")

            # Use pinned language if configured, otherwise use Whisper's detection
            pinned_lang = self.config.secondary_language if is_secondary else self.config.primary_language
            source_lang = pinned_lang or transcription.language

            # Skip non-English/non-Japanese languages
            if source_lang not in ("en", "ja"):
                if not self.config.translated_only:
                    console.print(f"[yellow]⚠ [{source_label}] Skipping non-EN/JA language: {source_lang}[/yellow]")
                return

            if self.config.translator.source_lang:
                source_lang = self.config.translator.source_lang

            direction = "en_to_ja" if source_lang == "en" else "ja_to_en"

            # Select per-source buffer
            if is_secondary:
                sentence_buffer = self._secondary_sentence_buffer
                buffer_language = self._secondary_buffer_language
            else:
                sentence_buffer = self._sentence_buffer
                buffer_language = self._buffer_language

            # Flush buffer on language change
            if buffer_language and buffer_language != source_lang:
                if sentence_buffer:
                    if not self.config.translated_only:
                        console.print(f"[dim]→ [{source_label}] Processing buffered text (language change)...[/dim]")
                    self._process_complete_sentence(sentence_buffer, buffer_language)
                sentence_buffer = ""

            sentence_buffer += " " + transcription_text if sentence_buffer else transcription_text
            buffer_language = source_lang

            # Write back to the correct source buffer
            if is_secondary:
                self._secondary_sentence_buffer = sentence_buffer
                self._secondary_buffer_language = buffer_language
                self._secondary_last_update_time = time.time()
            else:
                self._sentence_buffer = sentence_buffer
                self._buffer_language = buffer_language
                self._last_update_time = time.time()

            # Extract complete sentences
            complete_text, partial_text = self._extract_complete_sentences(sentence_buffer, source_lang)

            # Force flush if buffer is too long
            # Japanese needs slightly more buffer (SOV: verb at end)
            # But too long causes NLLB to choke (8-16s translations)
            max_buffer_chars = 150
            if len(sentence_buffer) > max_buffer_chars and not complete_text:
                if not self.config.translated_only:
                    console.print(f"[dim]→ [{source_label}] Buffer size limit ({len(sentence_buffer)} chars), forcing translation...[/dim]")
                self._process_complete_sentence(sentence_buffer, source_lang)
                if is_secondary:
                    self._secondary_sentence_buffer = ""
                else:
                    self._sentence_buffer = ""
            elif complete_text:
                if not self.config.translated_only:
                    console.print(f"[dim]→ [{source_label}] Complete sentence: \"{complete_text}\"[/dim]")
                self._process_complete_sentence(complete_text, source_lang)
                if is_secondary:
                    self._secondary_sentence_buffer = partial_text
                else:
                    self._sentence_buffer = partial_text
            elif source_lang == "ja" and len(sentence_buffer) > 20:
                # Japanese semantic boundary: flush at verb endings or before transitions
                boundary = self._find_ja_semantic_boundary(sentence_buffer)
                if boundary > 10:
                    complete = sentence_buffer[:boundary].strip()
                    remainder = sentence_buffer[boundary:].strip()
                    if not self.config.translated_only:
                        console.print(f"[dim]→ [{source_label}] JA semantic boundary: \"{complete}\"[/dim]")
                    self._process_complete_sentence(complete, source_lang)
                    if is_secondary:
                        self._secondary_sentence_buffer = remainder
                    else:
                        self._sentence_buffer = remainder
                else:
                    if not self.config.translated_only:
                        console.print(f"[dim]← [{source_label}] Buffering partial: \"{sentence_buffer}\" ({len(sentence_buffer)} chars)[/dim]")
            else:
                # Translate buffered partial text (progressive translation)
                if not self.config.translated_only:
                    console.print(f"[dim]← [{source_label}] Buffering partial: \"{sentence_buffer}\" ({len(sentence_buffer)} chars)[/dim]")

                # Determine target language based on direction
                if source_lang == "en":
                    target_lang = self.config.translator.target_lang  # "ja"
                else:
                    target_lang = "en"

                # Skip progressive translation for SOV languages (source or target)
                # SOV source (JA→EN): verb comes last, partial translation is meaningless
                # SOV target (EN→JA): word order changes drastically, partial is misleading
                sov_languages = {"ja", "ko"}
                is_sov_involved = (target_lang in sov_languages) or (source_lang in sov_languages)

                min_progressive_chars = 80
                if (sentence_buffer and
                    self.config.translator.enabled and
                    (not is_sov_involved or len(sentence_buffer) >= min_progressive_chars)):

                    if not self.config.translated_only:
                        console.print(f"[dim]→ [{source_label}] Translating partial buffer ({direction})...[/dim]")

                    context_text = self._build_translation_context(sentence_buffer, direction)

                    partial_translation = self.translator.translate(
                        context_text,
                        source_lang=source_lang,
                        target_lang=target_lang,
                    )

                    translated_partial = self._extract_new_translation(
                        partial_translation.translated_text,
                        sentence_buffer
                    )

                    if not self.config.translated_only:
                        console.print(f"[dim]← [{source_label}] Partial translation: \"{translated_partial}\"[/dim]")
                    self.output.update(sentence_buffer, translated_partial, direction=direction)
                    if self.g2_output:
                        self.g2_output.update(sentence_buffer, translated_partial)
                elif is_sov_involved:
                    if not self.config.translated_only:
                        console.print(f"[dim]  [{source_label}] (waiting for more context before SOV translation)[/dim]")

        except Exception as e:
            self._stats["errors"] += 1
            console.print(f"[red]Error processing audio: {e}[/red]")
            import traceback
            console.print(f"[red]{traceback.format_exc()}[/red]")

    def _process_complete_sentence(self, text: str, source_lang: str) -> None:
        """Enqueue a complete sentence for async translation.

        Non-blocking: puts the sentence on the translation queue so the
        transcription thread can immediately process the next audio chunk.
        Drops oldest items if queue is backed up.
        """
        # Drop stale items if queue is backed up (keep only last 3)
        while self._translation_queue.qsize() > 3:
            try:
                dropped = self._translation_queue.get_nowait()
                console.print(f"[yellow]⚠ Dropping stale translation: \"{dropped[0][:30]}...\"[/yellow]")
            except queue.Empty:
                break

        self._translation_queue.put((text, source_lang, time.time()))

    def _translation_worker(self) -> None:
        """Translation thread: dequeues sentences and translates them."""
        while not self._stop_event.is_set():
            try:
                item = self._translation_queue.get(timeout=0.5)
                text, source_lang, enqueued_at = item
            except queue.Empty:
                continue

            # Skip if too stale (>10s old)
            age = time.time() - enqueued_at
            if age > 10.0:
                console.print(f"[yellow]⚠ Skipping stale translation ({age:.1f}s old): \"{text[:30]}...\"[/yellow]")
                continue

            try:
                self._translate_and_output(text, source_lang)
            except Exception as e:
                self._stats["errors"] += 1
                console.print(f"[red]Translation error: {e}[/red]")

    def _translate_and_output(self, text: str, source_lang: str) -> None:
        """Translate a sentence and send to outputs."""
        if source_lang == "en":
            direction = "en_to_ja"
            target_lang = self.config.translator.target_lang
        elif source_lang == "ja":
            direction = "ja_to_en"
            target_lang = "en"
        else:
            direction = "en_to_ja"
            target_lang = self.config.translator.target_lang

        if self.config.translator.enabled:
            context_text = self._build_translation_context(text, direction)

            if not self.config.translated_only:
                console.print(f"[dim]→ Translating {source_lang} → {target_lang}...[/dim]")

            t_translate_start = time.time()
            translation = self.translator.translate(
                context_text,
                source_lang=source_lang,
                target_lang=target_lang,
            )
            t_translate = time.time() - t_translate_start
            self._stats["translations"] += 1

            translated_text = self._extract_new_translation(translation.translated_text, text)
            if not self.config.translated_only:
                console.print(f"[dim]← Translated ({t_translate:.2f}s): \"{translated_text}\"[/dim]")

            self._update_translation_context(text, translated_text, direction)
        else:
            translated_text = ""

        if not self.config.translated_only:
            console.print(f"[dim]→ Updating output ({direction})...[/dim]")
        self.output.update(text, translated_text, direction=direction)
        if self.g2_output:
            self.g2_output.update(text, translated_text)

        self._display_subtitle(text, translated_text, source_lang)

    def _on_streaming_confirmed(self, text: str, language: str, source: str) -> None:
        """Callback when streaming transcriber confirms new text.

        Accumulates confirmed text into the sentence buffer and uses
        the same boundary detection (punctuation + JA semantic) to decide
        when to translate. This avoids translating tiny fragments.
        """
        if not text or not text.strip():
            return

        pinned = self.config.secondary_language if source == "secondary" else self.config.primary_language
        lang = pinned or language or "en"

        if lang not in ("en", "ja"):
            return

        self._stats["transcriptions"] += 1
        source_label = "2nd" if source == "secondary" else "mic"
        is_secondary = source == "secondary"

        # Accumulate into the correct per-source buffer
        if is_secondary:
            self._secondary_sentence_buffer += text
            self._secondary_buffer_language = lang
            self._secondary_last_update_time = time.time()
            buf = self._secondary_sentence_buffer
        else:
            self._sentence_buffer += text
            self._buffer_language = lang
            self._last_update_time = time.time()
            buf = self._sentence_buffer

        # Check for sentence boundaries
        complete, partial = self._extract_complete_sentences(buf, lang)

        if complete:
            console.print(f"[dim]← [{source_label}] Streaming sentence: \"{complete}\" (lang: {lang})[/dim]")
            self._process_complete_sentence(complete, lang)
            if is_secondary:
                self._secondary_sentence_buffer = partial
            else:
                self._sentence_buffer = partial
        elif lang == "ja" and len(buf) > 20:
            boundary = self._find_ja_semantic_boundary(buf)
            if boundary > 10:
                complete = buf[:boundary].strip()
                remainder = buf[boundary:].strip()
                console.print(f"[dim]← [{source_label}] Streaming JA semantic: \"{complete}\" (lang: {lang})[/dim]")
                self._process_complete_sentence(complete, lang)
                if is_secondary:
                    self._secondary_sentence_buffer = remainder
                else:
                    self._sentence_buffer = remainder

    def _streaming_processing_loop(self) -> None:
        """Processing loop for streaming mode.

        Both sources feed into DualStreamingTranscriber (single thread, single Metal context).
        Confirmed text arrives via callbacks → sentence buffer → translation queue.
        """
        while not self._stop_event.is_set():
            # Feed primary audio (mic)
            audio = self.audio_capture.get_chunk(timeout=0.1)
            if audio is not None and self._dual_streamer:
                self._dual_streamer.feed_primary(audio)

            # Feed secondary audio (BlackHole)
            if self.secondary_capture and self._dual_streamer:
                audio2 = self.secondary_capture.get_chunk_nowait()
                if audio2 is not None:
                    self._dual_streamer.feed_secondary(audio2)

            # Flush stale sentence buffers
            self._flush_stale_buffers()

    def _display_subtitle(
        self, original: str, translated: str, language: str
    ) -> None:
        """Display subtitle in console.

        Args:
            original: Original text.
            translated: Translated text.
            language: Detected language.
        """
        # Skip empty display (immediate transcription already shown via output.update)
        if not translated:
            return

        # Display subtitle
        text = Text()
        if not self.config.translated_only:
            text.append(f"[{language}] ", style="dim")
            text.append(original, style="white")
            text.append("\n")
            text.append("→ ", style="dim")
        text.append(translated, style="cyan bold")
        console.print(Panel(text, border_style="cyan", padding=(0, 1)))
        console.print()  # Add spacing

    def _flush_stale_buffers(self) -> None:
        """Flush sentence buffers that have been idle for too long.

        Timeout must exceed chunk_duration + processing time to avoid
        premature flushing between chunks. Using 2x chunk_duration as threshold.
        """
        now = time.time()
        flush_timeout = self.config.audio.chunk_duration * 2  # e.g., 6.0s for 3.0s chunks
        if self._sentence_buffer and (now - self._last_update_time) > flush_timeout:
            self._process_complete_sentence(self._sentence_buffer, self._buffer_language)
            self._sentence_buffer = ""
            self._buffer_language = None
        if self._secondary_sentence_buffer and (now - self._secondary_last_update_time) > flush_timeout:
            self._process_complete_sentence(self._secondary_sentence_buffer, self._secondary_buffer_language)
            self._secondary_sentence_buffer = ""
            self._secondary_buffer_language = None

    def _processing_loop(self) -> None:
        """Main processing loop running in a separate thread."""
        while not self._stop_event.is_set():
            # Check primary audio source (mic)
            audio = self.audio_capture.get_chunk(timeout=0.25)
            if audio is not None:
                self._current_source = "primary"
                self._process_audio_chunk(audio)

            # Check secondary audio source (BlackHole)
            if self.secondary_capture:
                audio2 = self.secondary_capture.get_chunk_nowait()
                if audio2 is not None:
                    self._current_source = "secondary"
                    self._process_audio_chunk(audio2)

            # Flush stale buffers even when no audio arrives
            self._flush_stale_buffers()

            if audio is None and self.output.should_clear():
                self.output.clear()

    def _preload_models(self) -> None:
        """Preload all models to avoid delays during processing."""
        import numpy as np

        console.print("[bold yellow]Preloading models...[/bold yellow]")
        console.print()

        # Preload Whisper model
        with console.status(f"[bold blue]Loading Whisper model ({self.config.transcriber.model})...", spinner="dots"):
            # Create dummy audio to trigger model loading
            dummy_audio = np.zeros(16000, dtype=np.float32)
            self.transcriber.transcribe(dummy_audio)
        console.print(f"[green]✓ Whisper model loaded ({self.config.transcriber.model})[/green]")

        # Preload translation model if enabled
        if self.config.translator.enabled:
            with console.status("[bold blue]Loading NLLB translation model...", spinner="dots"):
                # Trigger model loading with a test translation
                self.translator.translate(
                    "Hello",
                    source_lang="en",
                    target_lang=self.config.translator.target_lang,
                )
            console.print(f"[green]✓ Translation model loaded (en → {self.config.translator.target_lang})[/green]")

        console.print()
        console.print("[bold green]All models loaded and ready![/bold green]")
        console.print()

    def start(self) -> None:
        """Start the pipeline."""
        if self._running:
            return

        console.print("[bold green]Starting Live Translator...[/bold green]")
        console.print()

        # Preload models
        if self._streaming_mode:
            # Streaming: only preload translation model, Whisper loads on first audio
            console.print("[bold yellow]Preloading models...[/bold yellow]")
            if self.config.translator.enabled:
                self.translator.translate("Hello", source_lang="en", target_lang=self.config.translator.target_lang)
                console.print(f"[green]✓ Translation model loaded[/green]")
            console.print("[dim]Streaming Whisper models load on first audio[/dim]")
        else:
            self._preload_models()

        # Start components
        console.print("[dim]→ Starting output servers...[/dim]")
        self.output.start()
        if self.g2_output:
            console.print("[dim]→ Starting G2 glasses output...[/dim]")
            self.g2_output.start()
            console.print()
            console.print("[bold yellow]G2 glasses connected![/bold yellow]")
            console.print("[yellow]Activate Even AI on your glasses, then press Enter to start...[/yellow]")
            input()
        console.print("[dim]→ Starting audio capture...[/dim]")
        self.audio_capture.start()
        if self.secondary_capture:
            console.print("[dim]→ Starting secondary audio capture...[/dim]")
            self.secondary_capture.start()

        # Start processing threads
        self._running = True
        self._stop_event.clear()

        # Translation worker thread (consumes from translation queue)
        self._translation_thread = threading.Thread(
            target=self._translation_worker,
            daemon=True,
        )
        self._translation_thread.start()

        if self._streaming_mode and self._dual_streamer:
            console.print("[dim]→ Starting dual streaming transcriber...[/dim]")
            self._dual_streamer.start()

            # Audio feeder thread (sends small chunks to streaming transcribers)
            self._processing_thread = threading.Thread(
                target=self._streaming_processing_loop,
                daemon=True,
            )
        else:
            # Chunked transcription thread
            self._processing_thread = threading.Thread(
                target=self._processing_loop,
                daemon=True,
            )
        self._processing_thread.start()

        # Display status
        if self.config.output.websocket_enabled:
            console.print(
                f"[blue]Browser source URL:[/blue] {self.output.overlay_url}"
            )
            console.print(
                f"[blue]WebSocket URL:[/blue] {self.output.websocket_url}"
            )
        console.print(
            f"[blue]Text file:[/blue] {self.config.output.text_file}"
        )
        console.print()
        console.print("[bold green]✓ Ready - Listening for audio...[/bold green]")
        console.print("[dim]Press Ctrl+C to stop[/dim]")
        console.print()

    def stop(self) -> None:
        """Stop the pipeline."""
        if not self._running:
            return

        console.print("\n[yellow]Stopping Live Translator...[/yellow]")

        # Signal processing thread to stop
        self._stop_event.set()

        # Stop streaming transcriber
        if self._dual_streamer:
            self._dual_streamer.stop()

        # Stop components
        self.audio_capture.stop()
        if self.secondary_capture:
            self.secondary_capture.stop()
        if self.g2_output:
            self.g2_output.stop()
        self.output.stop()

        # Wait for processing thread
        if self._processing_thread is not None:
            self._processing_thread.join(timeout=2.0)
            self._processing_thread = None

        # Wait for translation queue to drain
        if self._translation_thread is not None:
            self._translation_thread.join(timeout=5.0)
            self._translation_thread = None

        self._running = False

        # Display statistics
        console.print()
        console.print("[bold]Session Statistics:[/bold]")
        console.print(f"  Chunks processed: {self._stats['chunks_processed']}")
        console.print(f"  Transcriptions: {self._stats['transcriptions']}")
        console.print(f"  Translations: {self._stats['translations']}")
        console.print(f"  Errors: {self._stats['errors']}")

    def run(self) -> None:
        """Run the pipeline with graceful shutdown on Ctrl+C."""
        # Set up signal handlers
        def signal_handler(sig, frame):
            self.stop()
            sys.exit(0)

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

        # Start pipeline
        self.start()

        # Keep main thread alive
        try:
            while self._running:
                time.sleep(0.1)
        except KeyboardInterrupt:
            self.stop()

    @property
    def is_running(self) -> bool:
        """Check if pipeline is running."""
        return self._running

    def __enter__(self) -> "Pipeline":
        """Context manager entry."""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self.stop()


def load_config(config_path: Optional[Path] = None) -> PipelineConfig:
    """Load pipeline configuration.

    Args:
        config_path: Optional path to config file.

    Returns:
        PipelineConfig instance.
    """
    # Default config locations
    default_paths = [
        Path("config.yaml"),
        Path("config.yml"),
        Path.home() / ".config" / "live-translator" / "config.yaml",
    ]

    if config_path:
        paths = [config_path]
    else:
        paths = default_paths

    for path in paths:
        if path.exists():
            console.print(f"[dim]Loading config from: {path}[/dim]")
            return PipelineConfig.from_yaml(path)

    # Return default config
    console.print("[dim]Using default configuration[/dim]")
    return PipelineConfig()


def run_pipeline(config_path: Optional[Path] = None) -> None:
    """Run the live translation pipeline.

    Args:
        config_path: Optional path to config file.
    """
    config = load_config(config_path)
    pipeline = Pipeline(config)
    pipeline.run()
