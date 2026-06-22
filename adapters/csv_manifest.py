"""Adapter for CSV-based manifest files (various formats)."""
from __future__ import annotations

import csv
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


class CsvManifestAdapter(DatasetAdapter):
    """Generic adapter for CSV manifest files.

    Supports formats:
    - file_name,text  (HF-style metadata.csv)
    - index,text,audio,success  (checkpoint CSVs)
    - audio_path,text,...  (various)
    """

    def __init__(
        self,
        manifest_path: str,
        audio_base_dir: str,
        source_type: SourceType = SourceType.SYNTHETIC_TTS,
        source_dataset: SourceDataset = SourceDataset.TTS_DIFFRENT,
        recording_env: RecordingEnv = RecordingEnv.SYNTHETIC,
        text_col: str | None = None,
        audio_col: str | None = None,
    ):
        self.manifest_path = manifest_path
        self.audio_base_dir = audio_base_dir
        self.source_type = source_type
        self.source_dataset = source_dataset
        self.recording_env = recording_env
        self._text_col = text_col
        self._audio_col = audio_col

    def name(self) -> str:
        return f"csv-manifest:{os.path.basename(self.manifest_path)}"

    def _detect_columns(self, header: list[str]) -> tuple[str, str]:
        """Auto-detect text and audio columns from header."""
        text_col = self._text_col
        audio_col = self._audio_col

        if not text_col:
            for candidate in ["text", "sentence", "transcript", "metin"]:
                if candidate in header:
                    text_col = candidate
                    break
            if not text_col:
                raise ValueError(f"Cannot detect text column from: {header}")

        if not audio_col:
            for candidate in ["file_name", "audio", "audio_path", "audio_file", "path"]:
                if candidate in header:
                    audio_col = candidate
                    break
            if not audio_col:
                raise ValueError(f"Cannot detect audio column from: {header}")

        return text_col, audio_col

    def _resolve_audio_path(self, raw_path: str) -> str:
        """Resolve audio path to local file."""
        # If it's an absolute path, extract just the filename
        basename = os.path.basename(raw_path)

        # Try audio_base_dir/basename directly
        candidate = os.path.join(self.audio_base_dir, basename)
        if os.path.isfile(candidate):
            return candidate

        # Try audio_base_dir/raw_path (relative)
        candidate = os.path.join(self.audio_base_dir, raw_path)
        if os.path.isfile(candidate):
            return candidate

        # Try stripping common prefixes and joining
        parts = raw_path.replace("\\", "/").split("/")
        for i, part in enumerate(parts):
            if part in ("audio", "audio_24khz"):
                relative = os.path.join(*parts[i:])
                candidate = os.path.join(self.audio_base_dir, relative)
                if os.path.isfile(candidate):
                    return candidate

        # Fallback
        return os.path.join(self.audio_base_dir, basename)

    def ingest(self, limit: Optional[int] = None) -> Iterator[SpeechSample]:
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            header = reader.fieldnames
            text_col, audio_col = self._detect_columns(header)
            logger.info("CSV columns: text=%s, audio=%s (from %s)", text_col, audio_col, header)

            rows = list(reader)

        if limit is not None:
            rows = rows[:limit]

        count = 0
        missing = 0
        for row in tqdm(rows, desc="CSV ingest", unit="sample"):
            text = row.get(text_col, "").strip()
            raw_audio = row.get(audio_col, "").strip()

            if not text or not raw_audio:
                continue

            # Skip failed generations (checkpoint CSVs)
            success = row.get("success", "True")
            if success and str(success).strip().lower() == "false":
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
                duration_ms = 0.0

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
