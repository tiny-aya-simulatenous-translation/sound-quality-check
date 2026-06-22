# QC Pipeline — Speech Dataset Quality Control

A 4-stage pipeline for filtering and scoring speech datasets before ASR fine-tuning. Designed for Turkish speech data from mixed sources (synthetic TTS, phone calls, YouTube, augmented data).

## Why

Raw speech datasets are noisy. Clips may be too short, clipped, silent, or contain synthesis artifacts. Without filtering, these degrade fine-tuning. This pipeline scores every sample on acoustic and transcription quality, applies domain-aware thresholds, and produces a clean train/val/test split.

## Pipeline Overview

```
Stage 1: Ingest    →  Normalize diverse formats into a unified Parquet manifest
Stage 2: Acoustic  →  Duration, clipping, SNR, DNSMOS, VAD — reject bad audio
Stage 3: ASR       →  Gemini transcription + WER/CER/WIL-STEM scoring
Stage 4: Finalize  →  Domain-conditional thresholds, train/val/test split
```

### Stage 1 — Ingest

Converts source datasets into a standardized `SpeechSample` schema (Parquet). Adapters handle format differences:

| Adapter | Source |
|---|---|
| `phone_call_hf` | Phone call HuggingFace dataset |
| `stt_lora_ft` | Existing STT LoRA fine-tune data |
| `nemo_manifest` | NeMo-format JSONL manifests |
| `csv_manifest` | CSV with text + audio path columns |
| `jsonl_manifest` | Generic JSONL manifests |

Each sample carries: audio path, transcript, source type, recording environment, and metadata (speaker ID, TTS engine, augmentation type, etc.).

### Stage 2 — Acoustic Pre-Filter

Fast, cheap filtering that rejects obviously bad audio without ASR. Per sample:

1. **Duration check** — reject if < 100ms or > 45s (header-only, no decode)
2. **Single audio decode** — `librosa.load(path, sr=16000)` once, reuse for all checks
3. **Clipping detection** — reject if > 1% of samples exceed 0.99 peak
4. **SNR estimation** — RMS energy ratio (p10 noise floor / p90 signal peak)
5. **DNSMOS** (optional) — perceptual quality score via `speechmos` ONNX models
6. **VAD** — Silero-VAD speech ratio and confidence

Results are written incrementally (every 200 samples) for crash-safe resumability.

### Stage 3 — ASR Scoring

Transcribes surviving audio with Gemini Flash, then computes text similarity metrics against the reference transcript:

- **WER** — Word Error Rate (unstemmed)
- **CER** — Character Error Rate (stemmed)
- **WIL-STEM** — Word Information Lost with Turkish morphological stemming (Zeyrek)
- **CER-unstemmed** — Raw character error rate

Stemming matters for Turkish because the same word can have many suffixes. WIL-STEM is the primary metric for synthetic TTS quality — it catches hallucinated or dropped words that CER might miss.

Some source types skip ASR entirely (phone calls, augmented data) since their reference transcripts are unreliable or absent.

### Stage 4 — Finalize

Applies domain-conditional rejection thresholds — different source types have different quality expectations:

| Source | Max WER | Max WIL-STEM | Min DNSMOS | Min SNR pctile |
|---|---|---|---|---|
| YouTube | 0.15 | 0.20 | 2.5 | 10th |
| Phone call | — | — | 2.0 | 10th |
| Synthetic TTS | 0.05 | 0.08 | 3.5 | 10th |
| Augmented | — | — | 1.5 | — |

Additional checks for synthetic sources:
- **TTS artifact detection** — reject if WIL-STEM >= 0.08 or CER >= 0.15 (catches hallucinated words, repeated phrases)

Survivors are assigned to train/val/test splits. Outputs: `accepted.parquet`, `rejected.parquet`, `stats.json`.

## Usage

```bash
# Full pipeline
python3 -m qc run-all --adapter nemo_manifest \
    --manifest-path data/manifest.jsonl \
    --audio-base-dir data/audio/ \
    --output-dir qc/output/my_dataset/

# Individual stages
python3 -m qc ingest --adapter csv_manifest --manifest-path data.csv --audio-base-dir audio/
python3 -m qc acoustic --input qc/output/stage1_manifest.parquet --workers 4
python3 -m qc asr --input qc/output/stage2_survivors.parquet --force-asr
python3 -m qc finalize --input qc/output/stage3_scored.parquet
```

Key flags:
- `--workers N` — parallel workers for stage 2 acoustic processing
- `--skip-dnsmos` — skip DNSMOS scoring (faster, if speechmos not installed)
- `--force-asr` — run ASR on all source types (including phone/augmented)
- `--limit N` — process only first N samples (for testing)

## Output Schema

Every sample in the output Parquet files contains:

```
audio__path, audio__duration_ms, text,
source__type, source__dataset,
metadata__sample_rate, metadata__recording_env, metadata__speaker_id, ...
scores__asr__wer, scores__asr__cer, scores__asr__wil_stem,
scores__audio_quality__snr_db, scores__audio_quality__dnsmos,
scores__vad__speech_ratio,
scores__duration_flags__too_short, scores__duration_flags__too_long,
split, rejection_reason
```

## Dependencies

```
librosa, torchaudio, torch          # audio loading, VAD
jiwer, zeyrek                       # text metrics, Turkish stemming
speechmos, onnxruntime              # DNSMOS (optional)
google-generativeai                 # Gemini ASR
pandas, pyarrow, tqdm, numpy
```

See `requirements.txt` for pinned versions.
