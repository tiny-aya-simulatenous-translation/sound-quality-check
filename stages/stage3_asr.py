"""Stage 3: Gemini ASR scoring — transcribe survivors, compute metrics."""
from __future__ import annotations

import logging
import os
from typing import List

from tqdm import tqdm

from qc.schemas import SpeechSample, Split, RejectionReason
from qc.scoring.gemini_transcribe import transcribe_batch
from qc.scoring.text_metrics import compute_all_metrics
from qc.io.parquet_io import (
    parquet_to_samples, samples_to_parquet, load_processed_paths,
    append_to_parquet,
)
from qc.config import GEMINI_MODEL, GEMINI_WORKERS, ASR_SKIP_SOURCE_TYPES

logger = logging.getLogger(__name__)

# How many samples to transcribe + flush per batch
BATCH_SIZE = 32


def _score_batch(
    batch: List[SpeechSample],
    model_name: str,
    workers: int,
) -> tuple:
    """Transcribe a batch in parallel, compute metrics, return (scored, fail_count)."""
    path_to_sample = {s.audio.path: s for s in batch}
    paths = [s.audio.path for s in batch]

    results = transcribe_batch(paths, model_name=model_name, max_workers=workers)

    scored: List[SpeechSample] = []
    failed = 0

    for audio_path, hyp in results:
        sample = path_to_sample[audio_path]
        if hyp is not None:
            sample.scores.asr = compute_all_metrics(sample.text, hyp)
        else:
            sample.split = Split.REJECTED
            sample.rejection_reason = RejectionReason.API_FAILURE
            failed += 1
        scored.append(sample)

    return scored, failed


def run_stage3(args):
    input_path = args.input
    output_path = args.output
    model_name = getattr(args, "gemini_model", None) or GEMINI_MODEL
    limit = getattr(args, "limit", None)
    workers = getattr(args, "workers", None) or GEMINI_WORKERS
    force_asr = getattr(args, "force_asr", False)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    samples = parquet_to_samples(input_path)
    logger.info("Stage 3: %d samples from %s", len(samples), input_path)

    # Resumability
    already_scored = load_processed_paths(output_path)
    remaining = [s for s in samples if s.audio.path not in already_scored]

    # Partition: skip ASR for certain source types (pass through with None scores)
    if force_asr:
        to_skip = []
        to_score = remaining
        logger.info("--force-asr: scoring ALL source types")
    else:
        to_skip = [s for s in remaining if s.source.type in ASR_SKIP_SOURCE_TYPES]
        to_score = [s for s in remaining if s.source.type not in ASR_SKIP_SOURCE_TYPES]

    if to_skip:
        logger.info("Skipping ASR for %d samples (source types: %s)",
                     len(to_skip), ", ".join(sorted({s.source.type.value for s in to_skip})))
        if already_scored:
            append_to_parquet(to_skip, output_path)
        else:
            samples_to_parquet(to_skip, output_path)
        already_scored.update(s.audio.path for s in to_skip)
        print(f"  Skipped ASR: {len(to_skip)} samples (telephony/augmented)")

    if limit is not None:
        to_score = to_score[:limit]

    logger.info("Already scored: %d, to score: %d, skipped: %d (model=%s, workers=%d)",
                len(already_scored), len(to_score), len(to_skip), model_name, workers)

    if not to_score:
        print(f"Stage 3: Nothing to score. ({len(to_skip)} skipped)")
        return

    all_scored: List[SpeechSample] = []
    total_failed = 0

    # Process in batches for incremental Parquet writes
    for batch_start in range(0, len(to_score), BATCH_SIZE):
        batch = to_score[batch_start:batch_start + BATCH_SIZE]
        batch_num = batch_start // BATCH_SIZE + 1
        total_batches = (len(to_score) + BATCH_SIZE - 1) // BATCH_SIZE
        print(f"  Batch {batch_num}/{total_batches}: transcribing {len(batch)} samples with {workers} workers...")

        scored, failed = _score_batch(batch, model_name, workers)
        all_scored.extend(scored)
        total_failed += failed

        # Incremental write after each batch
        if scored:
            if already_scored or batch_start > 0:
                append_to_parquet(scored, output_path)
            else:
                samples_to_parquet(scored, output_path)

    success = len(all_scored) - total_failed
    print(f"\nStage 3 complete:")
    print(f"  Scored:  {success}")
    print(f"  Skipped: {len(to_skip)} (ASR not applicable)")
    print(f"  Failed:  {total_failed}")
    print(f"  Workers: {workers}")

    # Metric distribution
    wer_vals = [s.scores.asr.wer for s in all_scored if s.scores.asr.wer is not None]
    wil_vals = [s.scores.asr.wil_stem for s in all_scored if s.scores.asr.wil_stem is not None]
    if wer_vals:
        import numpy as np
        print(f"  WER: min={min(wer_vals):.3f} p50={np.median(wer_vals):.3f} max={max(wer_vals):.3f}")
    if wil_vals:
        import numpy as np
        print(f"  WIL-STEM: min={min(wil_vals):.3f} p50={np.median(wil_vals):.3f} max={max(wil_vals):.3f}")
