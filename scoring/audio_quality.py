"""SNR estimation and clipping detection via librosa."""
from __future__ import annotations

import numpy as np
import librosa

from qc.config import CLIPPING_PEAK, CLIPPING_FRACTION


def compute_snr_from_waveform(y: np.ndarray, sr: int = 16000) -> float:
    """Compute SNR via librosa RMS energy ratio (p10/p90 method) from pre-loaded waveform.

    Returns SNR in dB. Higher = cleaner signal.
    """
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=256)[0]
    noise_floor = np.percentile(rms, 10)
    signal_peak = np.percentile(rms, 90)
    snr_db = 20 * np.log10((signal_peak + 1e-9) / (noise_floor + 1e-9))
    return float(snr_db)


def compute_snr(audio_path: str) -> float:
    """Compute SNR via librosa RMS energy ratio (p10/p90 method).

    Returns SNR in dB. Higher = cleaner signal.
    """
    y, sr = librosa.load(audio_path, sr=16000, mono=True)
    return compute_snr_from_waveform(y, sr)


def detect_clipping_from_waveform(y: np.ndarray) -> bool:
    """Return True if clipping detected from pre-loaded waveform."""
    clipped_fraction = np.mean(np.abs(y) > CLIPPING_PEAK)
    return bool(clipped_fraction > CLIPPING_FRACTION)


def detect_clipping(audio_path: str) -> bool:
    """Return True if clipping detected (> CLIPPING_FRACTION of samples exceed CLIPPING_PEAK)."""
    y, sr = librosa.load(audio_path, sr=16000, mono=True)
    return detect_clipping_from_waveform(y)
