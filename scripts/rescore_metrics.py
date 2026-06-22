"""Re-score WER/CER/WIL-STEM from stored ASR hypotheses (no Gemini calls).

Usage:
    python3 -m qc.scripts.rescore_metrics qc/output/sentetic_dataset/elevenlabs_emo/stage3_scored.parquet
"""
from __future__ import annotations

import sys
import logging

import pyarrow.parquet as pq
import pandas as pd

from qc.scoring.text_metrics import compute_all_metrics

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def rescore(parquet_path: str):
    logger.info("Loading %s", parquet_path)
    df = pq.read_table(parquet_path).to_pandas()
    logger.info("Total rows: %d", len(df))

    has_hyp = df["scores__asr__asr_hypothesis"].notna() & (df["scores__asr__asr_hypothesis"] != "")
    to_rescore = df[has_hyp]
    logger.info("Rows with ASR hypothesis to rescore: %d", len(to_rescore))

    updated = 0
    for idx, row in to_rescore.iterrows():
        ref = row["text"]
        hyp = row["scores__asr__asr_hypothesis"]
        if not ref or not hyp:
            continue
        scores = compute_all_metrics(ref, hyp)
        df.at[idx, "scores__asr__wer"] = scores.wer
        df.at[idx, "scores__asr__cer"] = scores.cer
        df.at[idx, "scores__asr__wil_stem"] = scores.wil_stem
        df.at[idx, "scores__asr__cer_unstemmed"] = scores.cer_unstemmed
        updated += 1

    logger.info("Re-scored %d rows", updated)

    # Overwrite in place
    df_arrow = pq.Table.from_pandas(df)
    pq.write_table(df_arrow, parquet_path)
    logger.info("Written to %s", parquet_path)

    # Print new stats
    wer = df["scores__asr__wer"].dropna()
    if len(wer) > 0:
        logger.info("New WER: mean=%.3f, median=%.3f, p10=%.3f, p90=%.3f",
                     wer.mean(), wer.median(), wer.quantile(0.1), wer.quantile(0.9))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 -m qc.scripts.rescore_metrics <parquet_path>")
        sys.exit(1)
    rescore(sys.argv[1])
