"""Adapter for NeMo-format JSONL manifest files."""
from __future__ import annotations

import json
import logging
import os
from typing import Iterator, Optional

import soundfile as sf
from tqdm import tqdm

from qc.adapters.base import DatasetAdapter
from qc.schemas import (
    SpeechSample, AudioInfo, SourceInfo, SourceType, SourceDataset,
    Metadata, RecordingEnv,
)

logger = logging.getLogger(__name__)


class NemoManifestAdapter(DatasetAdapter):
    """Generic adapter for NeMo-style JSONL manifests.

    Each line: {"audio_filepath": "...", "text": "...", "duration": float}
    """

    def __init__(
        self,
        manifest_path: str,
        audio_base_dir: str,
        source_type: SourceType = SourceType.PHONE_CALL,
        source_dataset: SourceDataset = SourceDataset.PHONE_CALL_BENCH,
        recording_env: RecordingEnv = RecordingEnv.PHONE,
    ):
        self.manifest_path = manifest_path
        self.audio_base_dir = audio_base_dir
        self.source_type = source_type
        self.source_dataset = source_dataset
        self.recording_env = recording_env

    def name(self) -> str:
        return f"nemo-manifest:{os.path.basename(self.manifest_path)}"

    def _resolve_audio_path(self, audio_filepath: str) -> str:
        """Resolve manifest audio_filepath to a local path.

        NeMo manifests often have paths like
        'cleaned_processed_dataset/dev/audio/xxx.wav'.
        We strip everything up to and including the split directory
        (dev/, test/, train/) and join with audio_base_dir.
        If the path is already just a filename, use it directly.
        """
        # Try using the path as-is relative to audio_base_dir first
        candidate = os.path.join(self.audio_base_dir, audio_filepath)
        if os.path.isfile(candidate):
            return candidate

        # Strip prefix up to audio/ directory
        parts = audio_filepath.replace("\\", "/").split("/")
        # Find the 'audio' component and take everything from there
        for i, part in enumerate(parts):
            if part == "audio":
                relative = os.path.join(*parts[i:])
                candidate = os.path.join(self.audio_base_dir, relative)
                if os.path.isfile(candidate):
                    return candidate

        # Fallback: just use the filename
        basename = os.path.basename(audio_filepath)
        candidate = os.path.join(self.audio_base_dir, "audio", basename)
        if os.path.isfile(candidate):
            return candidate

        # Last resort: join base_dir + original path
        return os.path.join(self.audio_base_dir, audio_filepath)

    def ingest(self, limit: Optional[int] = None) -> Iterator[SpeechSample]:
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        if limit is not None:
            lines = lines[:limit]

        count = 0
        missing = 0
        for line in tqdm(lines, desc="NeMo ingest", unit="sample"):
            line = line.strip()
            if not line:
                continue

            entry = json.loads(line)
            audio_filepath = entry["audio_filepath"]
            text = entry.get("text", "")
            duration = entry.get("duration", 0.0)

            wav_path = self._resolve_audio_path(audio_filepath)

            if not os.path.isfile(wav_path):
                missing += 1
                if missing <= 5:
                    logger.warning("Audio not found: %s -> %s", audio_filepath, wav_path)
                elif missing == 6:
                    logger.warning("Suppressing further missing-file warnings...")
                continue

            # Read sample rate from WAV header
            try:
                info = sf.info(wav_path)
                sample_rate = info.samplerate
                duration_ms = info.duration * 1000
            except Exception as e:
                logger.warning("Failed to read WAV info for %s: %s", wav_path, e)
                sample_rate = 8000
                duration_ms = duration * 1000

            yield SpeechSample(
                audio=AudioInfo(path=wav_path, duration_ms=duration_ms),
                text=text,
                source=SourceInfo(
                    type=self.source_type,
                    dataset=self.source_dataset,
                ),
                metadata=Metadata(
                    sample_rate=sample_rate,
                    recording_env=self.recording_env,
                    channel="mono",
                ),
            )
            count += 1

        if missing:
            logger.warning("Total missing audio files: %d", missing)
        logger.info("Ingested %d samples from %s", count, self.manifest_path)
