"""SpeechSample <-> Parquet serialization."""
from __future__ import annotations

import os
from typing import List

import pandas as pd

from qc.schemas import SpeechSample


def samples_to_parquet(samples: List[SpeechSample], path: str) -> None:
    """Write list of SpeechSample to a Parquet file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    flat = [s.to_flat_dict() for s in samples]
    df = pd.DataFrame(flat)
    df.to_parquet(path, index=False)


def parquet_to_samples(path: str) -> List[SpeechSample]:
    """Read Parquet file into list of SpeechSample."""
    df = pd.read_parquet(path)
    return [SpeechSample.from_flat_dict(row) for _, row in df.iterrows()]


def append_to_parquet(samples: List[SpeechSample], path: str) -> None:
    """Append samples to an existing Parquet file (or create new)."""
    if os.path.exists(path):
        existing = pd.read_parquet(path)
        new_df = pd.DataFrame([s.to_flat_dict() for s in samples])
        df = pd.concat([existing, new_df], ignore_index=True)
    else:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        df = pd.DataFrame([s.to_flat_dict() for s in samples])
    df.to_parquet(path, index=False)


def load_processed_paths(path: str) -> set:
    """Load set of audio paths already in a Parquet file (for resumability)."""
    if not os.path.exists(path):
        return set()
    df = pd.read_parquet(path, columns=["audio__path"])
    return set(df["audio__path"].tolist())
