"""Adapter for YOUR_ORG/stt-lora-ft HuggingFace dataset (synthetic short utterances)."""
from __future__ import annotations

import io
import os
import wave
import logging
from typing import Iterator, Optional

import numpy as np
import soundfile as sf
from huggingface_hub import HfApi
import pyarrow.parquet as pq
from tqdm import tqdm

from qc.adapters.base import DatasetAdapter
from qc.schemas import (
    SpeechSample, AudioInfo, SourceInfo, SourceType, SourceDataset,
    Metadata, RecordingEnv,
)
from qc.config import CORPUS_OUTPUT

logger = logging.getLogger(__name__)

DATASET_ID = "YOUR_ORG/stt-lora-ft"


def _save_wav(path: str, data: np.ndarray, sample_rate: int) -> None:
    """Save audio as 16-bit PCM mono WAV."""
    if data.dtype in (np.float32, np.float64):
        data = np.clip(data, -1.0, 1.0)
        data = (data * 32767).astype(np.int16)
    elif data.dtype != np.int16:
        data = data.astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(data.tobytes())


def _decode_audio_bytes(audio_bytes: bytes) -> tuple:
    """Decode audio bytes to float32 array + sample rate."""
    buf = io.BytesIO(audio_bytes)
    data, sr = sf.read(buf, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data[:, 0]
    return data, sr


class SttLoraFtAdapter(DatasetAdapter):
    def __init__(self, audio_dir: Optional[str] = None, token: Optional[str] = None):
        self.audio_dir = audio_dir or os.path.join(CORPUS_OUTPUT, "audio", "synthetic", "stt_lora_ft")
        self.token = token

    def name(self) -> str:
        return "stt-lora-ft"

    def ingest(self, limit: Optional[int] = None) -> Iterator[SpeechSample]:
        os.makedirs(self.audio_dir, exist_ok=True)

        api = HfApi()
        files = api.list_repo_files(DATASET_ID, repo_type="dataset", token=self.token)
        parquet_files = sorted([f for f in files if f.endswith(".parquet")])
        logger.info("Found %d parquet shards in %s", len(parquet_files), DATASET_ID)

        count = 0
        for shard_path in parquet_files:
            local_path = api.hf_hub_download(
                DATASET_ID, shard_path,
                repo_type="dataset", token=self.token,
            )
            table = pq.read_table(local_path)
            n_rows = len(table)
            logger.info("Shard %s: %d rows", shard_path, n_rows)

            columns = table.column_names

            for row_idx in tqdm(range(n_rows), desc=f"  {shard_path}", unit="row"):
                if limit is not None and count >= limit:
                    return

                text = table.column("text")[row_idx].as_py()

                # Audio
                audio_struct = table.column("audio")[row_idx].as_py()
                audio_bytes = audio_struct["bytes"]

                # Duration from dataset if available
                duration_s = None
                if "audio_duration_s" in columns:
                    duration_s = table.column("audio_duration_s")[row_idx].as_py()

                wav_filename = f"stt_lora_{count:06d}.wav"
                wav_path = os.path.join(self.audio_dir, wav_filename)

                try:
                    data, sr = _decode_audio_bytes(audio_bytes)
                    _save_wav(wav_path, data, sr)
                    duration_ms = len(data) / sr * 1000
                except Exception as e:
                    logger.warning("Decode failed for row %d: %s, writing raw bytes", row_idx, e)
                    with open(wav_path, "wb") as f:
                        f.write(audio_bytes)
                    sr = 22050
                    duration_ms = (duration_s or 0) * 1000

                yield SpeechSample(
                    audio=AudioInfo(path=wav_path, duration_ms=duration_ms),
                    text=text,
                    source=SourceInfo(
                        type=SourceType.SYNTHETIC_TTS,
                        dataset=SourceDataset.STT_LORA_FT,
                    ),
                    metadata=Metadata(
                        sample_rate=sr,
                        recording_env=RecordingEnv.SYNTHETIC,
                        channel="mono",
                    ),
                )
                count += 1

            del table
