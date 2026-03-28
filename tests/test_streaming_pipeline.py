"""Integration test: streaming transcriber → NLLB translation pipeline.

Feeds JoJo audio through StreamingTranscriber, captures emitted segments,
translates each one with NLLB, and compares to reference translations.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.streaming_transcriber import StreamingTranscriber, StreamingConfig
from src.translator import Translator, TranslatorConfig


def load_audio(path: str, sr: int = 16000) -> np.ndarray:
    """Load audio file and resample to 16kHz mono float32."""
    import subprocess
    cmd = [
        "ffmpeg", "-i", path, "-f", "f32le",
        "-acodec", "pcm_f32le", "-ar", str(sr), "-ac", "1", "-"
    ]
    result = subprocess.run(cmd, capture_output=True)
    return np.frombuffer(result.stdout, dtype=np.float32)


def main():
    audio_path = Path(__file__).parent / "benchmark_data" / "jojo_scene.mp3"
    ref_path = Path(__file__).parent / "benchmark_data" / "jojo_reference.json"

    print("Loading audio...")
    audio = load_audio(str(audio_path))
    duration = len(audio) / 16000
    print(f"Audio: {duration:.1f}s")

    with open(ref_path) as f:
        reference = json.load(f)

    # Initialize translator
    print("Loading NLLB translator (ja→en)...")
    translator = Translator(TranslatorConfig(
        enabled=True,
        backend="nllb",
        target_lang="en",
    ))
    # Warmup
    translator.translate("テスト", source_lang="ja", target_lang="en")
    print("Translator ready.")

    # Collect results
    results = []

    def on_segment(text, lang, start, end, speaker=None):
        t0 = time.time()
        translation = translator.translate(text, source_lang="ja", target_lang="en")
        t_translate = time.time() - t0
        en_text = translation.translated_text
        results.append({
            "ja": text, "en": en_text,
            "start": start, "end": end,
            "speaker": speaker,
            "translate_time": t_translate,
        })
        print(f"  [{start:5.1f}s] {text}")
        print(f"         → {en_text}  ({t_translate:.2f}s)")

    config = StreamingConfig(
        model="large-v3-turbo",
        language="ja",
        backend="mlx-whisper",
        min_chunk_size=0.5,
    )

    transcriber = StreamingTranscriber(config=config, on_segment=on_segment)
    print("\nStarting streaming pipeline...")
    transcriber.start()
    time.sleep(2)

    chunk_size = int(16000 * 0.2)
    total_fed = 0

    t_pipeline_start = time.time()
    for i in range(0, len(audio), chunk_size):
        chunk = audio[i:i + chunk_size]
        if len(chunk) < chunk_size:
            chunk = np.pad(chunk, (0, chunk_size - len(chunk)))
        transcriber.feed_audio(chunk)
        total_fed += 1
        time.sleep(0.2)

    # Wait for processing
    print("\nWaiting for final processing...")
    time.sleep(10)
    transcriber.stop()
    t_total = time.time() - t_pipeline_start

    # Summary
    print("\n" + "=" * 60)
    print(f"PIPELINE RESULTS")
    print(f"  Audio duration: {duration:.1f}s")
    print(f"  Wall time: {t_total:.1f}s ({t_total/duration:.1f}x realtime)")
    print(f"  Segments: {len(results)}")
    if results:
        avg_translate = sum(r["translate_time"] for r in results) / len(results)
        print(f"  Avg translation time: {avg_translate:.2f}s")

    # Compare to reference
    print(f"\nReference comparison ({len(reference['segments'])} ref segments):")
    for ref in reference["segments"][:8]:
        print(f"\n  REF JA: {ref['ja']}")
        print(f"  REF EN: {ref['en_reference']}")
        # Find best matching result
        best = None
        best_score = 0
        for r in results:
            overlap = sum(1 for c in ref["ja"] if c in r["ja"])
            if overlap > best_score:
                best_score = overlap
                best = r
        if best:
            print(f"  GOT JA: {best['ja']}")
            print(f"  GOT EN: {best['en']}")
        else:
            print(f"  GOT: (no match)")


if __name__ == "__main__":
    main()
