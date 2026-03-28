"""Test streaming transcriber text-diff approach with JoJo scene audio.

Feeds the JoJo audio through StreamingTranscriber and validates:
1. Text-diff extracts new portions correctly (no duplicates, no 1-char fragments)
2. Sentence boundary splitting produces clean sentences
3. Diarization assigns speaker IDs
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.streaming_transcriber import StreamingTranscriber, StreamingConfig


def load_audio(path: str, sr: int = 16000) -> np.ndarray:
    """Load audio file and resample to 16kHz mono float32."""
    try:
        import librosa
        audio, _ = librosa.load(path, sr=sr, mono=True)
        return audio.astype(np.float32)
    except ImportError:
        # Fallback: use ffmpeg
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

    if not audio_path.exists():
        print(f"Audio file not found: {audio_path}")
        return

    # Load reference
    with open(ref_path) as f:
        reference = json.load(f)

    print(f"Loading audio: {audio_path}")
    audio = load_audio(str(audio_path))
    duration = len(audio) / 16000
    print(f"Audio duration: {duration:.1f}s ({len(audio)} samples)")
    print(f"Reference segments: {len(reference['segments'])}")
    print()

    # Collect emitted segments
    segments = []

    def on_segment(text, lang, start, end, speaker=None):
        seg = {"text": text, "lang": lang, "start": start, "end": end, "speaker": speaker}
        segments.append(seg)
        speaker_str = f" [Spk {speaker}]" if speaker is not None else ""
        print(f"  [{start:6.1f}s-{end:6.1f}s]{speaker_str} {text}")

    # Start without diarization to validate text-diff; enable later
    use_diarization = "--diarize" in sys.argv
    print(f"Diarization: {'ON' if use_diarization else 'OFF (pass --diarize to enable)'}")

    config = StreamingConfig(
        model="large-v3-turbo",
        language="ja",
        backend="mlx-whisper",
        min_chunk_size=0.5,
        diarization=use_diarization,
        diarization_backend="sortformer",
    )

    transcriber = StreamingTranscriber(config=config, on_segment=on_segment)

    print("Starting streaming transcriber...")
    transcriber.start()
    time.sleep(2)  # Wait for model to load

    print(f"Feeding {duration:.1f}s of audio in 200ms chunks...")
    print("=" * 60)
    print("Emitted segments:")
    print()

    chunk_size = int(16000 * 0.2)  # 200ms chunks
    total_chunks = len(audio) // chunk_size
    fed = 0

    for i in range(0, len(audio), chunk_size):
        chunk = audio[i:i + chunk_size]
        if len(chunk) < chunk_size:
            chunk = np.pad(chunk, (0, chunk_size - len(chunk)))
        transcriber.feed_audio(chunk)
        fed += 1

        # Feed at roughly real-time pace (200ms per chunk)
        time.sleep(0.2)

        if fed % 50 == 0:
            elapsed = fed * 0.2
            print(f"  --- Fed {elapsed:.0f}s / {duration:.0f}s ---")

    # Wait for processing to finish
    print()
    print("Waiting for remaining processing...")
    time.sleep(10)

    transcriber.stop()

    print()
    print("=" * 60)
    print(f"RESULTS: {len(segments)} segments emitted")
    print()

    # Check quality
    all_text = " ".join(s["text"] for s in segments)
    print(f"Total text length: {len(all_text)} chars")
    print(f"Full transcription: {all_text[:500]}...")
    print()

    # Check for 1-char fragments (the old bug)
    short_segments = [s for s in segments if len(s["text"]) <= 3]
    if short_segments:
        print(f"WARNING: {len(short_segments)} very short segments (<=3 chars):")
        for s in short_segments:
            print(f"  '{s['text']}'")
    else:
        print("OK: No short fragment segments")

    # Check speaker diversity
    speakers = set(s["speaker"] for s in segments if s["speaker"] is not None)
    print(f"Unique speakers detected: {speakers or 'none (diarization may not have assigned yet)'}")

    # Compare against reference
    print()
    print("Reference comparison:")
    for ref_seg in reference["segments"][:5]:
        print(f"  Expected: {ref_seg['ja']}")
        # Find closest match in our output
        best_match = ""
        best_overlap = 0
        for seg in segments:
            # Simple overlap: count matching characters
            overlap = sum(1 for c in ref_seg["ja"] if c in seg["text"])
            if overlap > best_overlap:
                best_overlap = overlap
                best_match = seg["text"]
        if best_match:
            print(f"  Got:      {best_match}")
        else:
            print(f"  Got:      (no match)")
        print()


if __name__ == "__main__":
    main()
