"""Core dataclass schemas for the QC pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field, fields, asdict
from typing import Optional, Literal
from enum import Enum


# ── Enums ─────────────────────────────────────────────────────────────────────

class SourceType(str, Enum):
    YOUTUBE = "youtube"
    SYNTHETIC_TTS = "synthetic_tts"
    SYNTHETIC_CLONE = "synthetic_clone"
    AUGMENTED = "augmented"
    PHONE_CALL = "phone_call"


class SourceDataset(str, Enum):
    TTS_DIFFRENT = "data-tts-diffrent"
    FOR_STT = "data-for-stt"
    AUGMENTED_TTS = "data-augmented-tts"
    PHONE_CALL_BENCH = "phone_call_bench"
    MERGE = "merge_dataset"
    PHONE_CALL_BENCHMARK = "phone_call-benchmark"
    STT_LORA_FT = "stt-lora-ft"
    SENTETIC = "sentetic_dataset"


class RecordingEnv(str, Enum):
    STUDIO = "studio"
    PHONE = "phone"
    WEB = "web"
    SYNTHETIC = "synthetic"


class Split(str, Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"
    REJECTED = "rejected"


class RejectionReason(str, Enum):
    HIGH_WER = "high_wer"
    HIGH_CER = "high_cer"
    HIGH_WIL_STEM = "high_wil_stem"
    LOW_SNR = "low_snr"
    LOW_DNSMOS = "low_dnsmos"
    DURATION_SHORT = "duration_too_short"
    DURATION_LONG = "duration_too_long"
    HIGH_SILENCE = "high_silence_ratio"
    CLIPPING = "clipping_detected"
    TTS_ARTIFACT = "tts_artifact"
    API_FAILURE = "api_failure"


# ── Sub-schemas ───────────────────────────────────────────────────────────────

@dataclass
class AudioInfo:
    path: str
    duration_ms: float = 0.0


@dataclass
class SourceInfo:
    type: SourceType
    dataset: SourceDataset


@dataclass
class Metadata:
    sample_rate: int
    recording_env: RecordingEnv
    channel: Literal["mono", "stereo"] = "mono"
    speaker_id: Optional[str] = None
    voice_clone_source: Optional[str] = None
    augmentation_type: Optional[str] = None
    tts_engine: Optional[str] = None
    is_augmented: bool = False


@dataclass
class AsrScores:
    wer: Optional[float] = None
    cer: Optional[float] = None
    wil_stem: Optional[float] = None
    cer_unstemmed: Optional[float] = None
    asr_hypothesis: Optional[str] = None


@dataclass
class AudioQualityScores:
    snr_db: Optional[float] = None
    dnsmos: Optional[float] = None
    within_domain_snr_percentile: Optional[float] = None


@dataclass
class VadInfo:
    speech_ratio: Optional[float] = None
    vad_confidence_mean: Optional[float] = None
    vad_likely_failed: bool = False


@dataclass
class DurationFlags:
    too_short: bool = False
    too_long: bool = False
    architecture_warn: bool = False


@dataclass
class Scores:
    asr: AsrScores = field(default_factory=AsrScores)
    audio_quality: AudioQualityScores = field(default_factory=AudioQualityScores)
    vad: VadInfo = field(default_factory=VadInfo)
    duration_flags: DurationFlags = field(default_factory=DurationFlags)


# ── Root schema ───────────────────────────────────────────────────────────────

@dataclass
class SpeechSample:
    audio: AudioInfo
    text: str
    source: SourceInfo
    metadata: Metadata
    scores: Scores = field(default_factory=Scores)
    split: Optional[Split] = None
    rejection_reason: Optional[RejectionReason] = None

    def to_flat_dict(self) -> dict:
        """Flatten nested dataclasses to a single-level dict for Parquet."""
        d = {}
        d["audio__path"] = self.audio.path
        d["audio__duration_ms"] = self.audio.duration_ms
        d["text"] = self.text
        d["source__type"] = self.source.type.value
        d["source__dataset"] = self.source.dataset.value
        d["metadata__sample_rate"] = self.metadata.sample_rate
        d["metadata__recording_env"] = self.metadata.recording_env.value
        d["metadata__channel"] = self.metadata.channel
        d["metadata__speaker_id"] = self.metadata.speaker_id
        d["metadata__voice_clone_source"] = self.metadata.voice_clone_source
        d["metadata__augmentation_type"] = self.metadata.augmentation_type
        d["metadata__tts_engine"] = self.metadata.tts_engine
        d["metadata__is_augmented"] = self.metadata.is_augmented
        d["scores__asr__wer"] = self.scores.asr.wer
        d["scores__asr__cer"] = self.scores.asr.cer
        d["scores__asr__wil_stem"] = self.scores.asr.wil_stem
        d["scores__asr__cer_unstemmed"] = self.scores.asr.cer_unstemmed
        d["scores__asr__asr_hypothesis"] = self.scores.asr.asr_hypothesis
        d["scores__audio_quality__snr_db"] = self.scores.audio_quality.snr_db
        d["scores__audio_quality__dnsmos"] = self.scores.audio_quality.dnsmos
        d["scores__audio_quality__within_domain_snr_percentile"] = (
            self.scores.audio_quality.within_domain_snr_percentile
        )
        d["scores__vad__speech_ratio"] = self.scores.vad.speech_ratio
        d["scores__vad__vad_confidence_mean"] = self.scores.vad.vad_confidence_mean
        d["scores__vad__vad_likely_failed"] = self.scores.vad.vad_likely_failed
        d["scores__duration_flags__too_short"] = self.scores.duration_flags.too_short
        d["scores__duration_flags__too_long"] = self.scores.duration_flags.too_long
        d["scores__duration_flags__architecture_warn"] = (
            self.scores.duration_flags.architecture_warn
        )
        d["split"] = self.split.value if self.split else None
        d["rejection_reason"] = (
            self.rejection_reason.value if self.rejection_reason else None
        )
        return d

    @classmethod
    def from_flat_dict(cls, d: dict) -> SpeechSample:
        """Reconstruct SpeechSample from a flat dict (Parquet row)."""

        def _get(key: str, default=None):
            v = d.get(key, default)
            # pandas may return nan for missing values
            if v is not None:
                try:
                    import math
                    if isinstance(v, float) and math.isnan(v):
                        return default
                except (TypeError, ValueError):
                    pass
            return v

        return cls(
            audio=AudioInfo(
                path=_get("audio__path", ""),
                duration_ms=_get("audio__duration_ms", 0.0),
            ),
            text=_get("text", ""),
            source=SourceInfo(
                type=SourceType(_get("source__type")),
                dataset=SourceDataset(_get("source__dataset")),
            ),
            metadata=Metadata(
                sample_rate=int(_get("metadata__sample_rate", 16000)),
                recording_env=RecordingEnv(_get("metadata__recording_env", "studio")),
                channel=_get("metadata__channel", "mono"),
                speaker_id=_get("metadata__speaker_id"),
                voice_clone_source=_get("metadata__voice_clone_source"),
                augmentation_type=_get("metadata__augmentation_type"),
                tts_engine=_get("metadata__tts_engine"),
                is_augmented=bool(_get("metadata__is_augmented", False)),
            ),
            scores=Scores(
                asr=AsrScores(
                    wer=_get("scores__asr__wer"),
                    cer=_get("scores__asr__cer"),
                    wil_stem=_get("scores__asr__wil_stem"),
                    cer_unstemmed=_get("scores__asr__cer_unstemmed"),
                    asr_hypothesis=_get("scores__asr__asr_hypothesis"),
                ),
                audio_quality=AudioQualityScores(
                    snr_db=_get("scores__audio_quality__snr_db"),
                    dnsmos=_get("scores__audio_quality__dnsmos"),
                    within_domain_snr_percentile=_get(
                        "scores__audio_quality__within_domain_snr_percentile"
                    ),
                ),
                vad=VadInfo(
                    speech_ratio=_get("scores__vad__speech_ratio"),
                    vad_confidence_mean=_get("scores__vad__vad_confidence_mean"),
                    vad_likely_failed=bool(
                        _get("scores__vad__vad_likely_failed", False)
                    ),
                ),
                duration_flags=DurationFlags(
                    too_short=bool(
                        _get("scores__duration_flags__too_short", False)
                    ),
                    too_long=bool(
                        _get("scores__duration_flags__too_long", False)
                    ),
                    architecture_warn=bool(
                        _get("scores__duration_flags__architecture_warn", False)
                    ),
                ),
            ),
            split=Split(_get("split")) if _get("split") else None,
            rejection_reason=(
                RejectionReason(_get("rejection_reason"))
                if _get("rejection_reason")
                else None
            ),
        )
