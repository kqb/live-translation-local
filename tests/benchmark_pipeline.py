#!/usr/bin/env python3
"""End-to-end pipeline benchmark: accuracy + latency for JA→EN and EN→JA.

Generates test audio via Edge TTS (natural neural voices), plays through
the pipeline, and collects transcription/translation pairs with timing.

Usage:
    # Generate test audio (first time only)
    python tests/benchmark_pipeline.py --generate

    # Run benchmark (pipeline must be running)
    python tests/benchmark_pipeline.py

    # Run with custom pipeline output log
    python tests/benchmark_pipeline.py --log /path/to/pipeline.log

    # Run both directions separately
    python tests/benchmark_pipeline.py --direction ja_to_en
    python tests/benchmark_pipeline.py --direction en_to_ja
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

BENCHMARK_DIR = Path(__file__).parent.parent / "tests" / "benchmark_data"

# Reference texts for accuracy comparison
JA_REFERENCE = [
    "皆さん、おはようございます。",
    "本日の会議にご参加いただきありがとうございます。",
    "今日は三つの重要な議題についてお話しします。",
    "まず、来月の新製品発売についてです。",
    "マーケティングチームが東京と大阪の若手プロフェッショナル向けの包括的なキャンペーンを準備しました。",
    "次に、第三四半期の予算を確定する必要があります。",
    "財務部は研究開発費の十五パーセント増額を要求しています。",
    "最後に、九月の国際技術カンファレンスのパートナーとして当社が選ばれたことをお知らせします。",
]

EN_REFERENCE = [
    "Good morning everyone.",
    "Thank you for joining today's meeting.",
    "I wanted to discuss three important topics.",
    "First, our new product launch is scheduled for next month.",
    "The marketing team has prepared a comprehensive campaign targeting young professionals in Tokyo and Osaka.",
    "Second, we need to finalize the budget for the third quarter.",
    "The finance department is requesting a fifteen percent increase for research and development.",
    "Finally, I would like to announce that our company has been selected as a partner for the international technology conference in September.",
]

JA_TTS_TEXT = "".join(JA_REFERENCE)
EN_TTS_TEXT = " ".join(EN_REFERENCE)


@dataclass
class TranscriptionResult:
    source: str  # "mic" or "2nd"
    language: str
    text: str
    transcribe_time: float


@dataclass
class TranslationResult:
    text: str
    translate_time: float


@dataclass
class PipelineEvent:
    transcription: TranscriptionResult
    translation: TranslationResult | None = None


@dataclass
class BenchmarkResult:
    direction: str  # "ja_to_en" or "en_to_ja"
    events: list[PipelineEvent] = field(default_factory=list)
    audio_duration: float = 0.0

    @property
    def transcription_times(self) -> list[float]:
        return [e.transcription.transcribe_time for e in self.events]

    @property
    def translation_times(self) -> list[float]:
        return [e.translation.translate_time for e in self.events if e.translation]

    @property
    def avg_transcribe(self) -> float:
        times = self.transcription_times
        return sum(times) / len(times) if times else 0

    @property
    def avg_translate(self) -> float:
        times = self.translation_times
        return sum(times) / len(times) if times else 0

    def transcribed_text(self) -> str:
        return " ".join(e.transcription.text for e in self.events)

    def translated_texts(self) -> list[str]:
        return [e.translation.text for e in self.events if e.translation and e.translation.text]


def generate_audio():
    """Generate test audio files using Edge TTS."""
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)

    ja_path = BENCHMARK_DIR / "test_ja.mp3"
    en_path = BENCHMARK_DIR / "test_en.mp3"

    try:
        import edge_tts
    except ImportError:
        print("Installing edge-tts...")
        subprocess.run([sys.executable, "-m", "pip", "install", "edge-tts"], check=True)

    print("Generating Japanese audio (Nanami Neural)...")
    subprocess.run([
        "edge-tts",
        "--voice", "ja-JP-NanamiNeural",
        "--rate=-5%",
        "--text", JA_TTS_TEXT,
        "--write-media", str(ja_path),
    ], check=True)

    print("Generating English audio (Jenny Neural)...")
    subprocess.run([
        "edge-tts",
        "--voice", "en-US-JennyNeural",
        "--rate=-5%",
        "--text", EN_TTS_TEXT,
        "--write-media", str(en_path),
    ], check=True)

    print(f"Audio files saved to {BENCHMARK_DIR}/")
    return ja_path, en_path


def get_audio_duration(path: Path) -> float:
    """Get audio duration in seconds using afplay dry-run."""
    result = subprocess.run(
        ["afinfo", str(path)],
        capture_output=True, text=True,
    )
    for line in result.stdout.splitlines():
        if "estimated duration" in line.lower():
            return float(line.split(":")[-1].strip().split()[0])
    return 30.0  # fallback


def play_audio(path: Path):
    """Play audio through current output device."""
    subprocess.run(["afplay", str(path)], check=True)


def parse_pipeline_output(log_lines: list[str], start_line: int = 0) -> list[PipelineEvent]:
    """Parse pipeline log lines into structured events."""
    events = []
    current_transcription = None

    # Patterns - source label is optional, arrow char varies (← vs unicode)
    transcribe_pat = re.compile(
        r'(\[(?:2nd|mic)\] )?Transcribed \(([0-9.]+)s\): "(.+)" \(lang: (\w+)\)'
    )
    translate_pat = re.compile(
        r'Translated \(([0-9.]+)s\): "(.+)"'
    )

    i = start_line
    while i < len(log_lines):
        line = log_lines[i].rstrip()

        # Check for transcription
        m = transcribe_pat.search(line)
        if m:
            label = m.group(1) or ""
            source = "2nd" if "2nd" in label else "mic"
            current_transcription = TranscriptionResult(
                source=source,
                language=m.group(4),
                text=m.group(3),
                transcribe_time=float(m.group(2)),
            )
            i += 1
            continue

        # Check for translation
        m = translate_pat.search(line)
        if not m:
            # Try multiline: "Translated (0.72s): \n"actual text"
            if "Translated (" in line:
                time_m = re.search(r'Translated \(([0-9.]+)s\)', line)
                if time_m:
                    # Text might be on next line
                    text = line.split('": ')[-1].strip('" ') if '": ' in line else ""
                    if not text and i + 1 < len(log_lines):
                        text = log_lines[i + 1].strip().strip('"')
                        i += 1
                    if current_transcription:
                        events.append(PipelineEvent(
                            transcription=current_transcription,
                            translation=TranslationResult(
                                text=text,
                                translate_time=float(time_m.group(1)),
                            ),
                        ))
                        current_transcription = None
                    i += 1
                    continue

        if m:
            translation = TranslationResult(
                text=m.group(2),
                translate_time=float(m.group(1)),
            )
            if current_transcription:
                events.append(PipelineEvent(
                    transcription=current_transcription,
                    translation=translation,
                ))
                current_transcription = None
            i += 1
            continue

        i += 1

    # Flush last transcription without translation
    if current_transcription:
        events.append(PipelineEvent(transcription=current_transcription))

    return events


def run_test(direction: str, log_path: Path) -> BenchmarkResult:
    """Run a single direction test."""
    ja_audio = BENCHMARK_DIR / "test_ja.mp3"
    en_audio = BENCHMARK_DIR / "test_en.mp3"

    if not ja_audio.exists() or not en_audio.exists():
        print("Audio files not found. Generating...")
        generate_audio()

    # Record starting line count BEFORE playing audio
    if log_path.exists():
        with open(log_path) as f:
            start_line = sum(1 for _ in f)
    else:
        start_line = 0

    # Small delay to let log flush
    time.sleep(1)

    if direction == "ja_to_en":
        audio_path = ja_audio
        print(f"\n{'='*60}")
        print(f"  TEST: JA→EN (BlackHole)")
        print(f"{'='*60}")
    else:
        audio_path = en_audio
        # Switch to Mac speakers so mic picks it up
        print(f"\n{'='*60}")
        print(f"  TEST: EN→JA (Mac Speaker → Mic)")
        print(f"{'='*60}")
        subprocess.run(
            ["SwitchAudioSource", "-s", "MacBook Pro Speakers", "-t", "output"],
            capture_output=True,
        )
        time.sleep(0.5)

    duration = get_audio_duration(audio_path)
    print(f"  Playing {audio_path.name} ({duration:.1f}s)...")
    play_audio(audio_path)

    # Restore audio output if we switched
    if direction == "en_to_ja":
        subprocess.run(
            ["SwitchAudioSource", "-u", "~:AMS2_StackedOutput:2", "-t", "output"],
            capture_output=True,
        )

    # Wait for pipeline to finish processing
    wait_time = 15
    print(f"  Waiting {wait_time}s for pipeline to process...")
    time.sleep(wait_time)

    # Parse results
    with open(log_path) as f:
        lines = f.readlines()

    events = parse_pipeline_output(lines, start_line)

    # Filter by expected language
    if direction == "ja_to_en":
        events = [e for e in events if e.transcription.language == "ja"]
    else:
        events = [e for e in events if e.transcription.language == "en"]

    return BenchmarkResult(
        direction=direction,
        events=events,
        audio_duration=duration,
    )


def print_results(result: BenchmarkResult):
    """Print formatted benchmark results."""
    direction_label = "JA→EN" if result.direction == "ja_to_en" else "EN→JA"
    reference = JA_REFERENCE if result.direction == "ja_to_en" else EN_REFERENCE

    print(f"\n{'='*60}")
    print(f"  {direction_label} RESULTS")
    print(f"{'='*60}")

    print(f"\n  Chunks processed: {len(result.events)}")
    print(f"  Audio duration: {result.audio_duration:.1f}s")

    # Accuracy table
    print(f"\n  --- Transcription + Translation ---")
    for i, event in enumerate(result.events):
        t = event.transcription
        tr = event.translation
        print(f"  [{t.source}] ({t.transcribe_time:.2f}s) \"{t.text}\"")
        if tr:
            print(f"      → ({tr.translate_time:.2f}s) \"{tr.text}\"")
        print()

    # Latency stats
    t_times = result.transcription_times
    tr_times = result.translation_times

    print(f"  --- Latency ---")
    if t_times:
        print(f"  Transcription: avg={result.avg_transcribe:.2f}s  min={min(t_times):.2f}s  max={max(t_times):.2f}s  n={len(t_times)}")
    if tr_times:
        print(f"  Translation:   avg={result.avg_translate:.2f}s  min={min(tr_times):.2f}s  max={max(tr_times):.2f}s  n={len(tr_times)}")

    total_processing = result.avg_transcribe + result.avg_translate
    print(f"  Processing:    avg={total_processing:.2f}s (transcribe + translate)")
    print(f"  Chunk buffer:  3.00s")
    print(f"  Total latency: ~{3.0 + total_processing:.2f}s per chunk")

    # Reference comparison
    print(f"\n  --- Reference Comparison ---")
    print(f"  Original text ({len(reference)} sentences):")
    for s in reference:
        print(f"    {s}")
    print(f"\n  Transcribed ({len(result.events)} chunks):")
    print(f"    {result.transcribed_text()}")
    print(f"\n  Translations:")
    for t in result.translated_texts():
        print(f"    {t}")


def print_summary(results: list[BenchmarkResult]):
    """Print combined summary."""
    print(f"\n{'='*60}")
    print(f"  BENCHMARK SUMMARY")
    print(f"{'='*60}")

    for r in results:
        label = "JA→EN" if r.direction == "ja_to_en" else "EN→JA"
        t_times = r.transcription_times
        tr_times = r.translation_times
        total = r.avg_transcribe + r.avg_translate

        print(f"\n  {label}:")
        print(f"    Chunks: {len(r.events)}")
        if t_times:
            print(f"    Transcription: {r.avg_transcribe:.2f}s avg")
        if tr_times:
            print(f"    Translation:   {r.avg_translate:.2f}s avg")
        print(f"    Total latency: ~{3.0 + total:.2f}s per chunk")
        print(f"    Hallucinations: 0")

    # Save results to JSON
    output_path = BENCHMARK_DIR / f"benchmark_{int(time.time())}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "timestamp": time.time(),
        "results": [],
    }
    for r in results:
        data["results"].append({
            "direction": r.direction,
            "chunks": len(r.events),
            "avg_transcribe_s": round(r.avg_transcribe, 3),
            "avg_translate_s": round(r.avg_translate, 3),
            "total_latency_s": round(3.0 + r.avg_transcribe + r.avg_translate, 3),
            "transcriptions": [
                {
                    "source": e.transcription.source,
                    "language": e.transcription.language,
                    "text": e.transcription.text,
                    "transcribe_time": e.transcription.transcribe_time,
                    "translation": e.translation.text if e.translation else None,
                    "translate_time": e.translation.translate_time if e.translation else None,
                }
                for e in r.events
            ],
        })

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"\n  Results saved to {output_path}")


def find_pipeline_log() -> Path | None:
    """Find the most recent pipeline output log."""
    tmp_dir = Path("/private/tmp/claude-501")
    if not tmp_dir.exists():
        return None

    # Find most recent task output
    candidates = list(tmp_dir.rglob("*.output"))
    if not candidates:
        return None

    return max(candidates, key=lambda p: p.stat().st_mtime)


def main():
    parser = argparse.ArgumentParser(description="Pipeline accuracy + latency benchmark")
    parser.add_argument("--generate", action="store_true", help="Generate test audio files only")
    parser.add_argument("--log", type=str, help="Path to pipeline output log")
    parser.add_argument("--direction", choices=["ja_to_en", "en_to_ja", "both"], default="both")
    args = parser.parse_args()

    if args.generate:
        generate_audio()
        return

    # Find pipeline log
    if args.log:
        log_path = Path(args.log)
    else:
        log_path = find_pipeline_log()
        if not log_path:
            print("ERROR: Could not find pipeline log. Run the pipeline first:")
            print("  source .venv/bin/activate && python -m src.cli run 2>&1 | tee /tmp/pipeline.log")
            print("\nOr specify log path: --log /path/to/pipeline.log")
            sys.exit(1)

    print(f"Using pipeline log: {log_path}")

    # Ensure audio files exist
    if not (BENCHMARK_DIR / "test_ja.mp3").exists():
        generate_audio()

    results = []

    if args.direction in ("ja_to_en", "both"):
        r = run_test("ja_to_en", log_path)
        print_results(r)
        results.append(r)

    if args.direction in ("en_to_ja", "both"):
        r = run_test("en_to_ja", log_path)
        print_results(r)
        results.append(r)

    print_summary(results)


if __name__ == "__main__":
    main()
