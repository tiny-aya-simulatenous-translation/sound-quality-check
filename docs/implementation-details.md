# Speech Dataset Aggregation Pipeline — Implementation

## Overview

This document describes the full implementation plan for aggregating heterogeneous speech datasets into a unified, validated corpus suitable for STT fine-tuning (currently targeting Qwen ASR 1.7B). The pipeline is divided into four stages: ingestion, acoustic pre-filtering, ASR scoring via Gemini, and final manifest construction.

---

## Architecture

```
raw datasets
     │
     ▼
[Stage 1] Ingestion & Manifest Building
     │  walks all dataset folders, resolves audio paths,
     │  reads ground truth transcriptions, emits raw SpeechSample objects
     ▼
[Stage 2] Acoustic Pre-filter
     │  duration flags, SNR, DNSMOS, VAD, clipping — no API calls
     ▼
[Stage 3] ASR Scoring (Gemini)
     │  transcribes survivors, computes WER/CER/WIL-STEM per source type
     ▼
[Stage 4] Manifest Finalisation
     │  domain-conditional thresholding, split assignment, Parquet export
     ▼
final corpus (HuggingFace datasets / Parquet)
```

---

## Technology Stack

### Core Language

Python 3.11+. All pipeline stages are pure Python with the libraries below. No distributed compute framework is assumed at this stage — the pipeline is designed to run on a single machine with optional multiprocessing via `concurrent.futures`.

### Audio I/O and Signal Processing

**`torchaudio`** — primary audio loading library.

```python
import torchaudio
waveform, sr = torchaudio.load(path)
duration_ms = waveform.shape[-1] / sr * 1000
```

Used for: loading WAV files, computing duration, resampling to 16kHz before any signal-level analysis. All downstream processing assumes 16kHz mono.

**`librosa`** — signal-level feature extraction.

```python
import librosa
import numpy as np

y, sr = librosa.load(path, sr=16000, mono=True)

# SNR via energy ratio of voiced vs silent frames
rms = librosa.feature.rms(y=y, frame_length=512, hop_length=256)[0]
noise_floor = np.percentile(rms, 10)   # bottom 10% of frames = noise estimate
signal_peak = np.percentile(rms, 90)
snr_db = 20 * np.log10((signal_peak + 1e-9) / (noise_floor + 1e-9))
```

Used for: SNR estimation, clipping detection (peak amplitude check), basic spectral diagnostics.

Note on SNR: raw dB values are stored per sample. Domain-relative percentile (`within_domain_snr_percentile`) is computed as a post-aggregation pass after the full manifest is built — it cannot be computed per-sample in isolation.

**`DNSMOS`** — Microsoft's no-reference perceptual audio quality model.

Repository: `microsoft/DNSMOS` (ONNX model, runs locally).

```python
from dnsmos import DNSMOS
dnsmos_model = DNSMOS(use_gpu=True)
scores = dnsmos_model(audio_path)
# scores["OVRL"] is the overall MOS (1.0 – 5.0)
dnsmos_score = scores["OVRL"]
```

Used for: cross-domain intelligibility scoring. DNSMOS is robust to codec compression and background noise in ways that raw SNR is not — it is the primary signal for phone call and noisy web audio. SNR and DNSMOS together span the quality space:

```
              DNSMOS low       DNSMOS high
SNR high      unusual          clean studio (easy sample)
SNR low       reject           noisy but intelligible (hard/useful sample)
```

**`silero-vad`** — Voice Activity Detection.

```python
import torch
vad_model, utils = torch.hub.load(
    repo_or_dir='snakers4/silero-vad',
    model='silero_vad',
    force_reload=False
)
(get_speech_timestamps, _, read_audio, *_) = utils

wav = read_audio(path, sampling_rate=16000)
timestamps = get_speech_timestamps(wav, vad_model, sampling_rate=16000)

total_frames = len(wav)
speech_frames = sum(t['end'] - t['start'] for t in timestamps)
speech_ratio = speech_frames / total_frames
```

Used for: speech ratio and silence ratio computation. VAD output is treated as a flag only — not a hard filter. For phone call data, `vad_likely_failed` is set heuristically when `speech_ratio < 0.3` AND `vad_confidence_mean < 0.5` AND `source_type == SourceType.PHONE_CALL`.

### ASR Scoring

**Google Gemini API** (`google-generativeai`) — used as the ASR oracle for transcription generation.

```python
import google.generativeai as genai

genai.configure(api_key=os.environ["GEMINI_API_KEY"])
model = genai.GenerativeModel("gemini-1.5-pro")

def transcribe(audio_path: str) -> str:
    audio_file = genai.upload_file(audio_path)
    response = model.generate_content([
        "Transcribe the following audio exactly as spoken. "
        "Output only the transcription, no punctuation, lowercase.",
        audio_file
    ])
    return response.text.strip()
```

Gemini is used for ALL source types, including synthetic. For synthetic sources, the Gemini hypothesis is compared against the known ground truth text to detect TTS artifacts — not just to measure transcription quality.

Batching strategy: Gemini API calls are parallelised using `concurrent.futures.ThreadPoolExecutor` with `max_workers=8` to respect rate limits. Failed calls are retried up to 3 times with exponential backoff. Samples that exhaust retries are marked `split=rejected`, `rejection_reason=None` (indeterminate), and logged separately.

**`jiwer`** — WER and CER computation.

```python
from jiwer import wer, cer

wer_score = wer(reference, hypothesis)
cer_score = cer(reference, hypothesis)
```

**`zeyrek`** — Turkish morphological analyser, used for stemming in WIL-STEM computation.

```python
import zeyrek
analyser = zeyrek.MorphAnalyzer()

def stem_turkish(text: str) -> str:
    tokens = text.lower().split()
    stemmed = []
    for token in tokens:
        analyses = analyser.lemmatize(token)
        if analyses:
            stemmed.append(analyses[0][1][0])  # first lemma of first analysis
        else:
            stemmed.append(token)              # fallback: keep original
    return " ".join(stemmed)
```

WIL-STEM is then computed as standard WIL (`jiwer.wil`) on the stemmed versions of both reference and hypothesis. This collapses Turkish morphological surface forms so that "kitabı" and "kitap" are not treated as different tokens — the metric focuses on phonetic/semantic deviation rather than morphological inflection.

The unstemmed CER (`cer_unstemmed`) is computed on raw text before stemming and stored alongside `wil_stem`. Together they form a 2×2 diagnostic space for synthetic sources:

```
                  wil_stem low       wil_stem high
cer_unstemmed low   clean audio        real-word hallucination
cer_unstemmed high  morphology drift   full TTS failure / artifact
```

### Dataset Storage

**HuggingFace `datasets`** — the final manifest is stored in Apache Arrow / Parquet format.

```python
from datasets import Dataset, Audio
import pandas as pd

# Build a flat dict from SpeechSample dataclasses, then load
df = pd.DataFrame([flatten_sample(s) for s in samples])
ds = Dataset.from_pandas(df)
ds = ds.cast_column("audio_path", Audio(sampling_rate=16000))
ds.save_to_disk("corpus/final")
```

The audio files themselves stay in their original locations on disk. The manifest stores relative paths. The `Audio` column type enables lazy loading — audio bytes are not loaded into memory until `.map()` or iteration.

Directory layout:

```
corpus/
  final/
    metadata.parquet          # all accepted samples
    rejected.parquet          # rejected samples with reasons
    dataset_info.json
  audio/                      # symlinks or copies, organised by source type
    youtube/
    synthetic/
    phone_call/
    augmented/
```

---

## Stage 1 — Ingestion

Each dataset folder has its own ingestion adapter that maps the folder's internal structure to the common `SpeechSample` schema. Adapters are thin — they only resolve paths and transcriptions. No filtering happens here.

```python
# adapters/phone_call_bench.py  (phone_call phone call data)
def ingest_phone_call_bench(root: str) -> list[SpeechSample]:
    samples = []
    for line in open(f"{root}/manifest.txt"):
        path, text = line.strip().split("\t")
        samples.append(SpeechSample(
            audio=AudioInfo(path=path, duration_ms=get_duration(path)),
            text=text,
            source=SourceInfo(
                type=SourceType.PHONE_CALL,
                dataset=SourceDataset.PHONE_CALL_BENCH
            ),
            metadata=Metadata(
                sample_rate=8000,               # phone calls are 8kHz
                recording_env=RecordingEnv.PHONE,
                channel="mono"
            )
        ))
    return samples
```

One adapter per dataset folder. The `merge_dataset` folder is treated as a union — its samples are re-ingested from their original source folders to preserve provenance metadata. If a sample appears in both a source folder and `merge_dataset`, the source folder version takes precedence (deduplication by audio path hash).

---

## Stage 2 — Acoustic Pre-filter

Runs entirely locally, no API calls. Parallelised with `multiprocessing.Pool`.

Order of checks (short-circuit on first rejection):

1. **Duration** — read from file header via `torchaudio.info()`, no decoding needed. Flag `too_short` if `< 100ms`, `too_long` if `> 45s`, `architecture_warn` if `> 30s`.

2. **Clipping detection** — peak amplitude `> 0.99` on more than 1% of samples in the waveform triggers a clipping flag. Samples with severe clipping are rejected outright.

3. **SNR** — computed as described above via librosa RMS ratio. Stored as raw `snr_db`. No threshold rejection at this stage — the domain-relative percentile threshold is applied in Stage 4.

4. **DNSMOS** — run on all samples that pass clipping check. Stores `dnsmos` score. Samples with `dnsmos < 1.5` are rejected (unintelligible noise floor — no useful signal regardless of domain).

5. **VAD** — speech ratio and confidence computed via Silero-VAD. Stored as flags. No hard rejection from VAD alone.

Samples that pass Stage 2 are written to an intermediate `stage2_survivors.parquet` before proceeding. This allows Stage 3 to be resumed without re-running acoustic checks.

---

## Stage 3 — ASR Scoring

Reads `stage2_survivors.parquet`, calls Gemini, computes metrics.

Source-conditional transcription logic:

```python
def score_sample(sample: SpeechSample) -> AsrScores:
    hyp = transcribe(sample.audio.path)
    ref = sample.text

    # Always compute unstemmed CER — catches phoneme bleed regardless of source
    cer_raw = cer(ref, hyp)

    # Stemmed versions for WIL-STEM
    ref_stemmed = stem_turkish(ref)
    hyp_stemmed = stem_turkish(hyp)
    wil_stem_score = wil(ref_stemmed, hyp_stemmed)

    return AsrScores(
        wer=wer(ref, hyp),
        cer=cer_raw,
        wil_stem=wil_stem_score,
        cer_unstemmed=cer_raw,          # alias — same value, semantic distinction
        asr_hypothesis=hyp
    )
```

For augmented samples (`metadata.is_augmented = True`), scores are computed and stored but the rejection thresholds in Stage 4 are relaxed — high WIL-STEM does not trigger TTS artifact rejection for intentionally degraded audio.

---

## Stage 4 — Manifest Finalisation

### Domain-conditional SNR percentile computation

After all scores are gathered, compute within-domain SNR percentiles:

```python
import numpy as np

for source_type in SourceType:
    mask = [s.source.type == source_type for s in samples]
    snr_values = [s.scores.audio_quality.snr_db for s in samples if s.source.type == source_type]
    p10 = np.percentile(snr_values, 10)
    for s in samples:
        if s.source.type == source_type and s.scores.audio_quality.snr_db is not None:
            pctile = np.mean(np.array(snr_values) <= s.scores.audio_quality.snr_db)
            s.scores.audio_quality.within_domain_snr_percentile = float(pctile)
```

### Rejection thresholds

Thresholds are source-conditional. Values below are starting points — tune against a held-out eval set.

| Source type      | WER    | WIL-STEM | DNSMOS | Domain SNR pctile |
|------------------|--------|----------|--------|-------------------|
| YouTube          | < 0.15 | < 0.20   | > 2.5  | > p10             |
| Phone call       | < 0.20 | < 0.25   | > 2.0  | > p10             |
| Synthetic TTS    | < 0.05 | < 0.08   | > 3.5  | > p10             |
| Synthetic clone  | < 0.05 | < 0.08   | > 3.5  | > p10             |
| Augmented        | —      | —        | > 1.5  | —                 |

For augmented samples: only DNSMOS floor applies. WER/WIL-STEM thresholds are suppressed entirely (`is_augmented = True` bypasses them).

TTS artifact detection (synthetic sources only): if `wil_stem >= 0.08` OR `cer_unstemmed >= 0.15`, set `rejection_reason = RejectionReason.TTS_ARTIFACT`.

### Split assignment

After rejection filtering, remaining samples are assigned to splits:

- Deterministic assignment based on audio path hash modulo 100: `train` if `hash % 100 < 90`, `val` if `< 95`, `test` otherwise. This ensures reproducibility and prevents the same speaker appearing in multiple splits if `speaker_id` is known — in that case, split is assigned at speaker level first.

### Output

```python
from datasets import Dataset
import pandas as pd

accepted = [s for s in samples if s.split != Split.REJECTED]
rejected = [s for s in samples if s.split == Split.REJECTED]

Dataset.from_pandas(to_dataframe(accepted)).save_to_disk("corpus/final")
Dataset.from_pandas(to_dataframe(rejected)).save_to_disk("corpus/rejected")
```

---

## Dependencies Summary

```toml
# pyproject.toml (or requirements.txt equivalents)
[tool.poetry.dependencies]
python        = "^3.11"
torchaudio    = "^2.2"
librosa       = "^0.10"
torch         = "^2.2"           # for silero-vad
jiwer         = "^3.0"
zeyrek        = "^0.1"
google-generativeai = "^0.5"
datasets      = "^2.18"
pandas        = "^2.2"
numpy         = "^1.26"
pyarrow       = "^15.0"
tqdm          = "^4.66"
# DNSMOS: install from https://github.com/microsoft/DNS-Challenge
```

Silero-VAD is loaded via `torch.hub` — no pip install required, model weights are cached locally on first run.

DNSMOS ONNX model must be downloaded separately from the Microsoft DNS-Challenge repository and the path set via `DNSMOS_MODEL_PATH` environment variable.

---

## Environment Variables

```bash
GEMINI_API_KEY=...           # required for Stage 3
DNSMOS_MODEL_PATH=...        # path to DNSMOS ONNX model
DATASET_ROOT=...             # root directory containing all dataset folders
CORPUS_OUTPUT=...            # output directory for final corpus
GEMINI_WORKERS=8             # parallel Gemini API workers (default: 8)
```

---

## Open Questions / Future Work

- **Qwen ASR as secondary oracle**: computing WER/CER against Qwen's own transcription output (not just Gemini's) would give a difficulty score calibrated to the actual deployment model. Useful for curriculum learning — train on easy samples first, introduce hard samples progressively.
- **Speaker diarisation**: for YouTube data with multiple speakers per file, diarisation (e.g. `pyannote.audio`) would allow per-speaker quality scoring and cleaner speaker-level train/val split assignment.
- **Streaming ingestion**: for very large datasets that don't fit in RAM, replace the in-memory `list[SpeechSample]` with a generator-based pipeline writing directly to Parquet in chunks via `pyarrow.RecordBatchWriter`.
