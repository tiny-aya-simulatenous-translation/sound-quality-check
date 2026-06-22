"""DNSMOS scoring via speechmos package (bundled ONNX models)."""
from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

_available = None


def is_available() -> bool:
    """Check if speechmos is installed."""
    global _available
    if _available is None:
        try:
            import speechmos  # noqa: F401
            _available = True
            logger.info("DNSMOS available via speechmos package")
        except ImportError:
            _available = False
            logger.warning("speechmos not installed — skipping DNSMOS scoring. "
                           "Install with: pip install speechmos onnxruntime")
    return _available


def score_waveform(y, sr: int = 16000) -> Optional[float]:
    """Return overall MOS score (1.0 - 5.0) from a pre-loaded waveform.

    Returns None if speechmos is not available.
    """
    if not is_available():
        return None

    from speechmos import dnsmos

    result = dnsmos.run(y, sr=sr, verbose=False)
    return float(result["ovrl_mos"])


def score(audio_path: str) -> Optional[float]:
    """Return overall MOS score (1.0 - 5.0) for an audio file.

    Returns None if speechmos is not available.
    """
    if not is_available():
        return None

    import librosa

    y, sr = librosa.load(audio_path, sr=16000, mono=True)
    return score_waveform(y, sr)
