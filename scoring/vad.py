"""Silero-VAD wrapper for speech ratio and confidence."""
from __future__ import annotations

import logging
import torch

from qc.schemas import VadInfo

logger = logging.getLogger(__name__)

_model = None
_utils = None


def _load_vad():
    global _model, _utils
    if _model is None:
        logger.info("Loading Silero-VAD model...")
        _model, _utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            trust_repo=True,
        )
        logger.info("Silero-VAD loaded.")
    return _model, _utils


def compute_vad_from_waveform(wav_tensor: torch.Tensor) -> VadInfo:
    """Compute speech ratio and VAD confidence from a pre-loaded torch tensor at 16kHz."""
    model, utils = _load_vad()
    get_speech_timestamps, *_ = utils

    timestamps = get_speech_timestamps(wav_tensor, model, sampling_rate=16000)

    total_frames = len(wav_tensor)
    if total_frames == 0:
        return VadInfo(speech_ratio=0.0, vad_confidence_mean=0.0, vad_likely_failed=True)

    speech_frames = sum(t["end"] - t["start"] for t in timestamps)
    speech_ratio = speech_frames / total_frames

    vad_confidence = speech_ratio

    return VadInfo(
        speech_ratio=round(float(speech_ratio), 4),
        vad_confidence_mean=round(float(vad_confidence), 4),
        vad_likely_failed=False,
    )


def compute_vad(audio_path: str) -> VadInfo:
    """Compute speech ratio and VAD confidence for an audio file."""
    model, utils = _load_vad()
    get_speech_timestamps, _, read_audio, *_ = utils

    wav = read_audio(audio_path, sampling_rate=16000)
    return compute_vad_from_waveform(wav)
