"""Pipeline configuration: thresholds, env vars, constants."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from qc.schemas import SourceType


# ── Environment variables ─────────────────────────────────────────────────────

GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "")
DNSMOS_MODEL_PATH: str = os.environ.get("DNSMOS_MODEL_PATH", "models/dnsmos/sig_bak_ovr.onnx")
CORPUS_OUTPUT: str = os.environ.get("CORPUS_OUTPUT", "qc/output")
GEMINI_WORKERS: int = int(os.environ.get("GEMINI_WORKERS", "8"))
GEMINI_MODEL: str = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")


# ── Duration limits (ms) ─────────────────────────────────────────────────────

DURATION_MIN_MS = 100
DURATION_MAX_MS = 45_000
DURATION_WARN_MS = 30_000


# ── Clipping thresholds ──────────────────────────────────────────────────────

CLIPPING_PEAK = 0.99
CLIPPING_FRACTION = 0.01


# ── DNSMOS floor ──────────────────────────────────────────────────────────────

DNSMOS_REJECT_FLOOR = 1.5


# ── Domain-conditional rejection thresholds ───────────────────────────────────

@dataclass
class ThresholdConfig:
    max_wer: Optional[float]
    max_wil_stem: Optional[float]
    min_dnsmos: float
    min_snr_percentile: Optional[float]


THRESHOLDS: dict = {
    SourceType.YOUTUBE: ThresholdConfig(0.15, 0.20, 2.5, 0.10),
    SourceType.PHONE_CALL: ThresholdConfig(None, None, 2.0, 0.10),
    SourceType.SYNTHETIC_TTS: ThresholdConfig(0.05, 0.08, 2.0, 0.10),
    SourceType.SYNTHETIC_CLONE: ThresholdConfig(0.05, 0.08, 2.0, 0.10),
    SourceType.AUGMENTED: ThresholdConfig(None, None, 1.5, None),
}


# ── Source types that skip ASR scoring (acoustic-only filtering) ──────────────

ASR_SKIP_SOURCE_TYPES: frozenset = frozenset({
    SourceType.PHONE_CALL,
    SourceType.AUGMENTED,
})


# ── TTS artifact detection (synthetic only) ──────────────────────────────────

TTS_ARTIFACT_WIL_STEM = 0.08
TTS_ARTIFACT_CER = 0.15
