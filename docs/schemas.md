Love the SNR + DNSMOS combination framing — you're essentially spanning a 2D quality space:

$$(\text{SNR}, \text{DNSMOS}) \in \mathbb{R}^2$$

where the interesting training samples aren't just the top-right quadrant (clean + intelligible) but also the bottom-right (noisy environment, still intelligible speech) — that's your hard negative mining for robust STT.

Here's the consolidated schema:Here's the full Python schema:

```python
from dataclasses import dataclass, field
from typing import Optional, Literal
from enum import Enum

# ── Enums ──────────────────────────────────────────────────────────────────────

class SourceType(str, Enum):
    YOUTUBE         = "youtube"
    SYNTHETIC_TTS   = "synthetic_tts"       # data-tts-diffrent
    SYNTHETIC_CLONE = "synthetic_clone"     # data-for-stt (voice cloned)
    AUGMENTED       = "augmented"           # data-augmented-tts
    PHONE_CALL      = "phone_call"          # phone_call_bench (phone_call)

class SourceDataset(str, Enum):
    TTS_DIFFRENT    = "data-tts-diffrent"
    FOR_STT         = "data-for-stt"
    AUGMENTED_TTS   = "data-augmented-tts"
    PHONE_CALL_BENCH        = "phone_call_bench"
    MERGE           = "merge_dataset"

class RecordingEnv(str, Enum):
    STUDIO    = "studio"
    PHONE     = "phone"
    WEB       = "web"
    SYNTHETIC = "synthetic"

class Split(str, Enum):
    TRAIN    = "train"
    VAL      = "val"
    TEST     = "test"
    REJECTED = "rejected"

class RejectionReason(str, Enum):
    HIGH_WER         = "high_wer"
    HIGH_CER         = "high_cer"
    HIGH_WIL_STEM    = "high_wil_stem"
    LOW_SNR          = "low_snr"
    LOW_DNSMOS       = "low_dnsmos"
    DURATION_SHORT   = "duration_too_short"
    DURATION_LONG    = "duration_too_long"
    HIGH_SILENCE     = "high_silence_ratio"
    CLIPPING         = "clipping_detected"
    TTS_ARTIFACT     = "tts_artifact"       # high wil_stem on synthetic

# ── Sub-schemas ────────────────────────────────────────────────────────────────

@dataclass
class AudioInfo:
    path: str                               # relative path to .wav
    duration_ms: float                      # ground truth from file header

@dataclass
class SourceInfo:
    type: SourceType
    dataset: SourceDataset

@dataclass
class Metadata:
    sample_rate: int                        # e.g. 16000
    recording_env: RecordingEnv
    channel: Literal["mono", "stereo"]
    speaker_id: Optional[str]       = None
    voice_clone_source: Optional[str] = None  # for synthetic_clone
    augmentation_type: Optional[str] = None   # for augmented
    tts_engine: Optional[str]       = None    # for any synthetic
    is_augmented: bool              = False   # suppress artifact rejection

@dataclass
class AsrScores:
    """
    Populated by Gemini transcription pass.
    For synthetic sources: WER/CER against ground truth is preferred
    but Gemini output is still stored for artifact detection.
    """
    wer: Optional[float]            = None   # Word Error Rate
    cer: Optional[float]            = None   # Char Error Rate (unstemmed)
    wil_stem: Optional[float]       = None   # WIL on stemmed tokens
    cer_unstemmed: Optional[float]  = None   # raw CER — catches phoneme bleed
    asr_hypothesis: Optional[str]   = None   # Gemini raw output

@dataclass
class AudioQualityScores:
    """
    SNR: domain-relative signal quality.
    DNSMOS: perceptual intelligibility, cross-domain robust (1–5).
    Together they span the (noisy env, intelligible speech) 2D space.
    """
    snr_db: Optional[float]                  = None
    dnsmos: Optional[float]                  = None   # MOS 1.0–5.0
    within_domain_snr_percentile: Optional[float] = None  # 0.0–1.0

@dataclass
class VadInfo:
    speech_ratio: Optional[float]           = None   # fraction of speech frames
    vad_confidence_mean: Optional[float]    = None   # mean posterior over speech
    vad_likely_failed: bool                 = False  # heuristic flag

@dataclass
class DurationFlags:
    too_short: bool         = False          # < 100ms
    too_long: bool          = False          # > 45s
    architecture_warn: bool = False          # > 30s (Qwen context soft limit)

@dataclass
class Scores:
    asr: AsrScores                  = field(default_factory=AsrScores)
    audio_quality: AudioQualityScores = field(default_factory=AudioQualityScores)
    vad: VadInfo                    = field(default_factory=VadInfo)
    duration_flags: DurationFlags   = field(default_factory=DurationFlags)

# ── Root schema ────────────────────────────────────────────────────────────────

@dataclass
class SpeechSample:
    audio: AudioInfo
    text: str                               # ground truth transcription
    source: SourceInfo
    metadata: Metadata
    scores: Scores                          = field(default_factory=Scores)
    split: Optional[Split]                  = None
    rejection_reason: Optional[RejectionReason] = None
```

A few design decisions worth noting:

`is_augmented` lives in `Metadata` rather than `Scores` — it's a property of how the sample was generated, not a quality measurement. The validation pipeline checks this flag to route augmented samples away from artifact-based rejection logic entirely.

`cer_unstemmed` and `wil_stem` form a 2×2 diagnostic space for synthetic sources:

```
              wil_stem low    wil_stem high
cer low       ✓ clean         hallucination (real word artifacts)
cer high      morpho drift    full TTS failure (your "Ooonn-uuoh")
```

And `within_domain_snr_percentile` is left as `Optional[float]` because it can only be computed *after* you've seen the full distribution for that domain — it's a post-aggregation enrichment step, not something computable per-sample in isolation.

Want me to also sketch the validation pipeline class that operates on this schema — the staged filtering logic with source-conditional thresholds?
