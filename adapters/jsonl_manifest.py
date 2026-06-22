"""Adapter for generic JSONL manifest files."""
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


class JsonlManifestAdapter(DatasetAdapter):
    """Generic adapter for JSONL manifest files.

    Supports various JSONL formats by auto-detecting text/audio fields.
    """

    def __init__(
        self,
        manifest_path: str,
        audio_base_dir: str,
        source_type: SourceType = SourceType.SYNTHETIC_TTS,
        source_dataset: SourceDataset = SourceDataset.TTS_DIFFRENT,
        recording_env: RecordingEnv = RecordingEnv.SYNTHETIC,
    ):
        self.manifest_path = manifest_path
        self.audio_base_dir = audio_base_dir
        self.source_type = source_type
        self.source_dataset = source_dataset
        self.recording_env = recording_env

    def name(self) -> str:
        return f"jsonl-manifest:{os.path.basename(self.manifest_path)}"

    def _extract_text(self, entry: dict) -> str:
        for key in ["text", "sentence", "transcript", "transcription"]:
            if key in entry:
                return str(entry[key]).strip()
        return ""

    def _extract_audio_path(self, entry: dict) -> str:
        # Nested: {"audio": {"path": "..."}}
        if "audio" in entry and isinstance(entry["audio"], dict):
            return entry["audio"].get("path", "")
        # Flat keys
        for key in ["audio_filepath", "audio_path", "audio", "path", "file_name"]:
            if key in entry and isinstance(entry[key], str):
                return entry[key]
        return ""

    def _resolve_audio_path(self, raw_path: str) -> str:
        basename = os.path.basename(raw_path)
        candidate = os.path.join(self.audio_base_dir, basename)
        if os.path.isfile(candidate):
            return candidate
        candidate = os.path.join(self.audio_base_dir, raw_path)
        if os.path.isfile(candidate):
            return candidate
        # Try stripping prefix up to audio/
        parts = raw_path.replace("\\", "/").split("/")
        for i, part in enumerate(parts):
            if part == "audio":
                relative = os.path.join(*parts[i:])
                candidate = os.path.join(self.audio_base_dir, relative)
                if os.path.isfile(candidate):
                    return candidate
        return os.path.join(self.audio_base_dir, basename)

    def ingest(self, limit: Optional[int] = None) -> Iterator[SpeechSample]:
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        if limit is not None:
            lines = lines[:limit]

        count = 0
        missing = 0
        for line in tqdm(lines, desc="JSONL ingest", unit="sample"):
            line = line.strip()
            if not line:
                continue

            entry = json.loads(line)
            text = self._extract_text(entry)
            raw_audio = self._extract_audio_path(entry)

            if not text or not raw_audio:
                continue

            wav_path = self._resolve_audio_path(raw_audio)

            if not os.path.isfile(wav_path):
                missing += 1
                if missing <= 5:
                    logger.warning("Audio not found: %s -> %s", raw_audio, wav_path)
                elif missing == 6:
                    logger.warning("Suppressing further missing-file warnings...")
                continue

            try:
                info = sf.info(wav_path)
                sample_rate = info.samplerate
                duration_ms = info.duration * 1000
            except Exception as e:
                logger.warning("Failed to read WAV info for %s: %s", wav_path, e)
                sample_rate = 16000
                duration_ms = entry.get("duration", 0.0) * 1000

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
