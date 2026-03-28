# Pipeline Optimization Roadmap

**Last updated:** 2026-03-28
**Current latency:** ~2.76s per chunk (2.0s audio + 0.5s transcribe + 0.3s translate, parallel)

## Completed

- [x] **Silero VAD** — Replaced energy-based VAD. 87% TPR, eliminated all hallucinations. Threshold=0.3.
- [x] **Whisper large-v3-turbo** — 6-8x faster than large-v3, ~1% WER tradeoff.
- [x] **NLLB beam_size 4→2, max_length 512→128** — ~40% faster translation.
- [x] **Per-source language pinning** — mic=en, BlackHole=ja. Skips misdetection.
- [x] **Dual audio input isolation** — Separate buffers/hallucination trackers per source.
- [x] **JA sentence buffering** — Buffer JA chunks until sentence boundary or silence. Fixes SOV→SVO fragmentation.
- [x] **Stale buffer flushing** — Flush idle buffers from main loop, not just on audio events.
- [x] **Benchmark test suite** — `tests/benchmark_pipeline.py` with Edge TTS neural voices.
- [x] **mlx-whisper** — Native Apple Silicon inference, 3x faster (0.54s avg vs 1.61s whisper.cpp).
- [x] **Semantic JA boundary detection** — Flush at verb endings (します、ました、です) and transitions (まず、次に、最後に).
- [x] **Parallel translation pipeline** — Translation runs in separate thread via queue. Transcription overlaps with translation.
- [x] **Chunk duration 3s→2s** — 1s less base latency per chunk.
- [x] **Chunk overlap (0.5s)** — Overlapping audio between chunks prevents word cuts at boundaries.
- [x] **Translation caching** — LRU cache (256 entries) for repeated phrases.
- [x] **condition_on_previous_text** — Tested and disabled. Causes over-fragmentation with 2s chunks.

## High Impact

### 1. Switch whisper.cpp → mlx-whisper
**Impact:** ~2x faster transcription + eliminate subprocess/temp file I/O
**Effort:** Medium (rewrite transcriber module)

Current bottleneck: each chunk writes a temp WAV file → spawns `whisper-cli` subprocess → parses JSON stdout. mlx-whisper runs natively in Python on Apple Silicon unified memory with Metal GPU.

- Install: `pip install mlx-whisper`
- Model: `mlx-community/whisper-large-v3-turbo` (MLX-quantized)
- API: `mlx_whisper.transcribe(audio_array, path_or_hf_repo=model)`
- Expected: transcription from ~1.6s → ~0.8s per chunk

### 2. Parallel transcription + translation
**Impact:** ~50% reduction in perceived latency per chunk
**Effort:** Medium (refactor processing loop)

Currently sequential: transcribe chunk N → translate N → transcribe N+1.
With pipelining: translate chunk N while transcribing chunk N+1.

- Use two queues: audio_queue → transcription_queue → output
- Transcription thread reads audio, produces text
- Translation thread reads text, produces translations
- Overlap saves ~0.3-0.5s per chunk

### 3. Reduce chunk_duration 3s → 2s
**Impact:** 1s less base latency per chunk
**Effort:** Trivial (config change)

The 3s audio buffer is the single largest latency contributor. Turbo model handles shorter chunks well. Trade-off: slightly less context per chunk may reduce accuracy for longer phrases.

- Change `config.yaml: audio.chunk_duration: 2.0`
- May need to adjust JA buffer max_chars (currently 250) since chunks carry less text
- Test with benchmark to verify accuracy holds

## Medium Impact

### 4. Whisper initial_prompt
**Impact:** Improved transcription accuracy for domain terms, zero latency cost
**Effort:** Trivial

Prime Whisper with expected vocabulary so it biases toward correct transcriptions:
- JA: "議題、マーケティング、キャンペーン、カンファレンス、四半期、プロフェッショナル"
- EN: "marketing, campaign, quarterly, conference, professionals"

Pass as `--prompt` flag to whisper-cli or `initial_prompt` to mlx-whisper.

### 5. Chunk overlap (1s)
**Impact:** Fewer missed/cut words at chunk boundaries
**Effort:** Low-medium

Keep the last 1s of each audio chunk and prepend to the next. Prevents words getting cut mid-syllable at chunk boundaries.

- Modify `AudioCapture._audio_callback()` to retain trailing audio
- Compare overlapping transcription with previous chunk to deduplicate

### 6. condition_on_previous_text
**Impact:** Better transcription coherence across chunks
**Effort:** Low

Feed the previous chunk's transcription as context for the next Whisper call. Improves continuity but risks hallucination cascading. Safe to enable now that Silero VAD eliminates silence hallucinations.

## Lower Priority

### 7. Translation caching
**Impact:** Avoid redundant NLLB calls for repeated phrases
**Effort:** Low

Simple LRU dict cache keyed on (text, source_lang, target_lang). Common greetings and phrases get cached.

### 8. MADLAD-400-3B translation backend
**Impact:** Potentially better JA quality (NLLB has documented JA issues)
**Effort:** Already implemented, needs quality testing

Backend code exists (`translator.py` backend="madlad") but initial testing showed EN→JA passthrough issues. Needs investigation — may work better with sentence-buffered input.

### 9. Streaming ASR (future)
**Impact:** Sub-second latency
**Effort:** High

SimulStreaming (UFAL) or WhisperKit for native Apple Silicon streaming. Would eliminate the chunk buffer entirely. Major architectural change.

## Benchmark Baseline (2026-03-28)

| Metric | Value |
|---|---|
| Whisper model | large-v3-turbo (whisper.cpp) |
| Translation model | NLLB-200-1.3B (CTranslate2, beam=2) |
| Chunk duration | 3.0s |
| VAD | Silero (threshold=0.3) |
| Avg transcription | 1.61s |
| Avg translation | 0.33s |
| Total per chunk | ~4.94s |
| Hallucinations | 0 |
| JA→EN quality | Coherent paragraphs (sentence-buffered) |
| EN→JA quality | A grade (near-perfect) |
