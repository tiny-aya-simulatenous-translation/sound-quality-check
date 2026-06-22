"""Stage 2: Acoustic pre-filter — duration, clipping, SNR, DNSMOS, VAD."""
from __future__ import annotations

# Limit thread spawning BEFORE importing numpy/torch/librosa
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import logging
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from typing import List, Tuple

import librosa
import numpy as np
import torch
import torchaudio
from tqdm import tqdm

from qc.schemas import SpeechSample, RejectionReason, Split
from qc.config import (
    DURATION_MIN_MS, DURATION_MAX_MS, DURATION_WARN_MS, DNSMOS_REJECT_FLOOR,
)
from qc.scoring.audio_quality import compute_snr_from_waveform, detect_clipping_from_waveform
from qc.scoring.vad import compute_vad_from_waveform
from qc.scoring import dnsmos as dnsmos_mod
from qc.io.parquet_io import (
    append_to_parquet, parquet_to_samples, load_processed_paths,
)

logger = logging.getLogger(__name__)

CHUNK_SIZE = 200


def _process_one(sample: SpeechSample, use_dnsmos: bool = False) -> SpeechSample:
    """Run all acoustic checks on a single sample (single audio decode)."""
    path = sample.audio.path

    # 1. Duration from file header (no full decode)
    try:
        info = torchaudio.info(path)
        duration_ms = info.num_frames / info.sample_rate * 1000
        sample.audio.duration_ms = duration_ms
    except Exception as e:
        logger.warning("Cannot read audio info for %s: %s", path, e)
        sample.rejection_reason = RejectionReason.DURATION_SHORT
        sample.split = Split.REJECTED
        return sample

    sample.scores.duration_flags.too_short = duration_ms < DURATION_MIN_MS
    sample.scores.duration_flags.too_long = duration_ms > DURATION_MAX_MS
    sample.scores.duration_flags.architecture_warn = duration_ms > DURATION_WARN_MS

    if sample.scores.duration_flags.too_short:
        sample.rejection_reason = RejectionReason.DURATION_SHORT
        sample.split = Split.REJECTED
        return sample

    if sample.scores.duration_flags.too_long:
        sample.rejection_reason = RejectionReason.DURATION_LONG
        sample.split = Split.REJECTED
        return sample

    # 2. Single audio decode for all remaining checks
    try:
        y, sr = librosa.load(path, sr=16000, mono=True)
    except Exception as e:
        logger.warning("Cannot decode audio for %s: %s", path, e)
        sample.rejection_reason = RejectionReason.CLIPPING  # treat as bad audio
        sample.split = Split.REJECTED
        return sample

    # 3. Clipping detection
    try:
        if detect_clipping_from_waveform(y):
            sample.rejection_reason = RejectionReason.CLIPPING
            sample.split = Split.REJECTED
            return sample
    except Exception as e:
        logger.warning("Clipping check failed for %s: %s", path, e)

    # 4. SNR
    try:
        sample.scores.audio_quality.snr_db = round(compute_snr_from_waveform(y, sr), 2)
    except Exception as e:
        logger.warning("SNR computation failed for %s: %s", path, e)

    # 5. DNSMOS (optional)
    if use_dnsmos:
        try:
            dnsmos_score = dnsmos_mod.score_waveform(y, sr)
            if dnsmos_score is not None:
                sample.scores.audio_quality.dnsmos = round(dnsmos_score, 3)
                if dnsmos_score < DNSMOS_REJECT_FLOOR:
                    sample.rejection_reason = RejectionReason.LOW_DNSMOS
                    sample.split = Split.REJECTED
                    return sample
        except Exception as e:
            logger.warning("DNSMOS scoring failed for %s: %s", path, e)

    # 6. VAD
    try:
        wav_tensor = torch.from_numpy(y)
        vad_info = compute_vad_from_waveform(wav_tensor)
        sample.scores.vad = vad_info
    except Exception as e:
        logger.warning("VAD failed for %s: %s", path, e)

    return sample


def _process_batch(batch: List[Tuple[SpeechSample, bool]]) -> List[SpeechSample]:
    """Process a batch of samples (used by worker processes)."""
    torch.set_num_threads(1)
    return [_process_one(sample, use_dnsmos) for sample, use_dnsmos in batch]


def run_stage2(args):
    input_path = args.input
    output_dir = args.output_dir
    skip_dnsmos = getattr(args, "skip_dnsmos", False)
    workers = getattr(args, "workers", 1) or 1

    os.makedirs(output_dir, exist_ok=True)
    survivors_path = os.path.join(output_dir, "stage2_survivors.parquet")
    rejected_path = os.path.join(output_dir, "stage2_rejected.parquet")

    samples = parquet_to_samples(input_path)
    logger.info("Stage 2: %d samples from %s", len(samples), input_path)

    # Resumability: skip already processed
    processed = load_processed_paths(survivors_path) | load_processed_paths(rejected_path)
    to_process = [s for s in samples if s.audio.path not in processed]
    logger.info("Already processed: %d, to process: %d", len(processed), len(to_process))

    # DNSMOS availability
    use_dnsmos = (not skip_dnsmos) and dnsmos_mod.is_available()
    if not skip_dnsmos and not use_dnsmos:
        logger.warning("DNSMOS requested but not available — skipping")

    total_survivors = 0
    total_rejected = 0

    # Process in chunks for incremental writes
    chunks = [to_process[i:i + CHUNK_SIZE] for i in range(0, len(to_process), CHUNK_SIZE)]

    if workers <= 1:
        # Sequential processing
        for chunk in tqdm(chunks, desc="Acoustic pre-filter (chunks)", unit="chunk"):
            survivors: List[SpeechSample] = []
            rejected: List[SpeechSample] = []

            for sample in tqdm(chunk, desc="  samples", unit="sample", leave=False):
                result = _process_one(sample, use_dnsmos=use_dnsmos)
                if result.split == Split.REJECTED:
                    rejected.append(result)
                else:
                    survivors.append(result)

            if survivors:
                append_to_parquet(survivors, survivors_path)
            if rejected:
                append_to_parquet(rejected, rejected_path)
            total_survivors += len(survivors)
            total_rejected += len(rejected)
    else:
        # Multiprocessing
        logger.info("Using %d workers", workers)
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as executor:
            for chunk in tqdm(chunks, desc="Acoustic pre-filter (chunks)", unit="chunk"):
                batches = [
                    [(s, use_dnsmos) for s in chunk[i:i + max(1, len(chunk) // workers)]]
                    for i in range(0, len(chunk), max(1, len(chunk) // workers))
                ]
                # Filter empty batches
                batches = [b for b in batches if b]

                results = list(executor.map(_process_batch, batches))

                survivors: List[SpeechSample] = []
                rejected: List[SpeechSample] = []
                for batch_results in results:
                    for result in batch_results:
                        if result.split == Split.REJECTED:
                            rejected.append(result)
                        else:
                            survivors.append(result)

                if survivors:
                    append_to_parquet(survivors, survivors_path)
                if rejected:
                    append_to_parquet(rejected, rejected_path)
                total_survivors += len(survivors)
                total_rejected += len(rejected)

    total = total_survivors + total_rejected
    print(f"\nStage 2 complete:")
    print(f"  Processed: {total}")
    print(f"  Survivors: {total_survivors}")
    print(f"  Rejected:  {total_rejected}")

    # Stats from all data (including previously processed)
    all_survivors = parquet_to_samples(survivors_path) if os.path.exists(survivors_path) else []
    all_rejected = parquet_to_samples(rejected_path) if os.path.exists(rejected_path) else []

    if all_rejected:
        from collections import Counter
        reasons = Counter(s.rejection_reason.value for s in all_rejected if s.rejection_reason)
        print(f"  Rejection reasons: {dict(reasons)}")

    if all_survivors:
        snr_vals = [s.scores.audio_quality.snr_db for s in all_survivors if s.scores.audio_quality.snr_db is not None]
        if snr_vals:
            print(f"  SNR (survivors): min={min(snr_vals):.1f} p50={np.median(snr_vals):.1f} max={max(snr_vals):.1f} dB")

        dnsmos_vals = [s.scores.audio_quality.dnsmos for s in all_survivors if s.scores.audio_quality.dnsmos is not None]
        if dnsmos_vals:
            print(f"  DNSMOS (survivors): min={min(dnsmos_vals):.2f} p50={np.median(dnsmos_vals):.2f} max={max(dnsmos_vals):.2f}")

        vad_vals = [s.scores.vad.speech_ratio for s in all_survivors if s.scores.vad.speech_ratio is not None]
        if vad_vals:
            print(f"  Speech ratio (survivors): min={min(vad_vals):.2f} p50={np.median(vad_vals):.2f} max={max(vad_vals):.2f}")
