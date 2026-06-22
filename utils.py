"""Shared utilities: hashing, split assignment, logging."""
from __future__ import annotations

import hashlib
import logging
from typing import Optional

from qc.schemas import Split


def deterministic_hash(s: str) -> int:
    """Deterministic hash via MD5 (consistent across runs/machines)."""
    return int(hashlib.md5(s.encode("utf-8")).hexdigest(), 16)


def assign_split(audio_path: str, speaker_id: Optional[str] = None) -> Split:
    """Assign train/val/test split based on hash mod 100."""
    key = speaker_id if speaker_id else audio_path
    h = deterministic_hash(key) % 100
    if h < 90:
        return Split.TRAIN
    elif h < 95:
        return Split.VAL
    else:
        return Split.TEST


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
