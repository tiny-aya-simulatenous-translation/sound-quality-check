"""Stage 4: Manifest finalization — domain-conditional thresholds, splits, export."""
from __future__ import annotations

import json
import logging
import os
from collections import Counter
from typing import List

import numpy as np

from qc.schemas import SpeechSample, Split, RejectionReason, SourceType
from qc.config import (
    THRESHOLDS, TTS_ARTIFACT_WIL_STEM, TTS_ARTIFACT_CER,
)
from qc.utils import assign_split
from qc.io.parquet_io import parquet_to_samples, samples_to_parquet

logger = logging.getLogger(__name__)


def _compute_domain_snr_percentiles(samples: List[SpeechSample]) -> None:
    """Compute within-domain SNR percentile for each sample (in-place)."""
    by_type = {}
    for s in samples:
        st = s.source.type
        if st not in by_type:
            by_type[st] = []
        if s.scores.audio_quality.snr_db is not None:
            by_type[st].append(s)

    for source_type, group in by_type.items():
        snr_values = np.array([s.scores.audio_quality.snr_db for s in group])
        for s in group:
            pctile = float(np.mean(snr_values <= s.scores.audio_quality.snr_db))
            s.scores.audio_quality.within_domain_snr_percentile = round(pctile, 4)


def _apply_thresholds(sample: SpeechSample) -> SpeechSample:
    """Apply domain-conditional rejection thresholds. Returns sample with split/reason set."""
    if sample.split == Split.REJECTED:
        return sample  # already rejected in earlier stage

    source_type = sample.source.type
    cfg = THRESHOLDS.get(source_type)
    if cfg is None:
        return sample  # no thresholds for this type

    asr = sample.scores.asr
    aq = sample.scores.audio_quality

    # WER threshold
    if cfg.max_wer is not None and asr.wer is not None:
        if asr.wer > cfg.max_wer:
            sample.split = Split.REJECTED
            sample.rejection_reason = RejectionReason.HIGH_WER
            return sample

    # WIL-STEM threshold
    if cfg.max_wil_stem is not None and asr.wil_stem is not None:
        if asr.wil_stem > cfg.max_wil_stem:
            sample.split = Split.REJECTED
            sample.rejection_reason = RejectionReason.HIGH_WIL_STEM
            return sample

    # DNSMOS threshold
    if aq.dnsmos is not None and aq.dnsmos < cfg.min_dnsmos:
        sample.split = Split.REJECTED
        sample.rejection_reason = RejectionReason.LOW_DNSMOS
        return sample

    # SNR percentile threshold
    if cfg.min_snr_percentile is not None and aq.within_domain_snr_percentile is not None:
        if aq.within_domain_snr_percentile < cfg.min_snr_percentile:
            sample.split = Split.REJECTED
            sample.rejection_reason = RejectionReason.LOW_SNR
            return sample

    # TTS artifact detection (synthetic sources only)
    if source_type in (SourceType.SYNTHETIC_TTS, SourceType.SYNTHETIC_CLONE):
        if not sample.metadata.is_augmented:
            if asr.wil_stem is not None and asr.wil_stem >= TTS_ARTIFACT_WIL_STEM:
                sample.split = Split.REJECTED
                sample.rejection_reason = RejectionReason.TTS_ARTIFACT
                return sample
            if asr.cer_unstemmed is not None and asr.cer_unstemmed >= TTS_ARTIFACT_CER:
                sample.split = Split.REJECTED
                sample.rejection_reason = RejectionReason.TTS_ARTIFACT
                return sample

    return sample


def run_stage4(args):
    input_path = args.input
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    samples = parquet_to_samples(input_path)
    logger.info("Stage 4: %d samples from %s", len(samples), input_path)

    # Compute domain SNR percentiles
    _compute_domain_snr_percentiles(samples)

    # Apply thresholds
    for s in samples:
        _apply_thresholds(s)

    # Assign splits to survivors
    for s in samples:
        if s.split != Split.REJECTED:
            s.split = assign_split(
                s.audio.path,
                speaker_id=s.metadata.speaker_id,
            )

    # Separate accepted vs rejected
    accepted = [s for s in samples if s.split != Split.REJECTED]
    rejected = [s for s in samples if s.split == Split.REJECTED]

    # Write outputs
    accepted_path = os.path.join(output_dir, "accepted.parquet")
    rejected_path = os.path.join(output_dir, "rejected.parquet")
    stats_path = os.path.join(output_dir, "stats.json")

    if accepted:
        samples_to_parquet(accepted, accepted_path)
    if rejected:
        samples_to_parquet(rejected, rejected_path)

    # Stats
    split_counts = Counter(s.split.value for s in accepted)
    rejection_reasons = Counter(
        s.rejection_reason.value for s in rejected if s.rejection_reason
    )

    stats = {
        "total_input": len(samples),
        "accepted": len(accepted),
        "rejected": len(rejected),
        "keep_rate": round(len(accepted) / len(samples), 4) if samples else 0,
        "split_distribution": dict(split_counts),
        "rejection_reasons": dict(rejection_reasons),
    }

    # Duration stats
    if accepted:
        durs = [s.audio.duration_ms for s in accepted]
        stats["duration_ms"] = {
            "total_hours": round(sum(durs) / 3_600_000, 2),
            "mean": round(np.mean(durs), 0),
            "p50": round(np.median(durs), 0),
            "min": round(min(durs), 0),
            "max": round(max(durs), 0),
        }

    # Per-source-type stats
    by_type = Counter(s.source.type.value for s in accepted)
    stats["accepted_by_source_type"] = dict(by_type)

    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\nStage 4 complete:")
    print(f"  Accepted: {len(accepted)} ({stats['keep_rate']:.1%})")
    print(f"  Rejected: {len(rejected)}")
    if rejection_reasons:
        print(f"  Rejection reasons: {dict(rejection_reasons)}")
    print(f"  Split distribution: {dict(split_counts)}")
    if "duration_ms" in stats:
        print(f"  Total duration: {stats['duration_ms']['total_hours']}h")
    print(f"  Stats written to: {stats_path}")
