"""Stage 1: Ingest dataset into standardized manifest."""
from __future__ import annotations

import logging
import os

from qc.io.parquet_io import samples_to_parquet

logger = logging.getLogger(__name__)


def get_adapter(adapter_name: str, audio_dir=None, manifest_path=None, audio_base_dir=None,
                 source_type=None, source_dataset=None, recording_env=None,
                 text_col=None, audio_col=None):
    if adapter_name == "phone_call_hf":
        from qc.adapters.phone_call_hf import phone-call-benchmarkHFAdapter
        return phone-call-benchmarkHFAdapter(audio_dir=audio_dir)
    elif adapter_name == "stt_lora_ft":
        from qc.adapters.stt_lora_ft import SttLoraFtAdapter
        return SttLoraFtAdapter(audio_dir=audio_dir)
    elif adapter_name == "nemo_manifest":
        from qc.adapters.nemo_manifest import NemoManifestAdapter
        if not manifest_path or not audio_base_dir:
            raise ValueError("nemo_manifest adapter requires --manifest-path and --audio-base-dir")
        return NemoManifestAdapter(manifest_path=manifest_path, audio_base_dir=audio_base_dir)
    elif adapter_name == "csv_manifest":
        from qc.adapters.csv_manifest import CsvManifestAdapter
        from qc.schemas import SourceType, SourceDataset, RecordingEnv
        if not manifest_path or not audio_base_dir:
            raise ValueError("csv_manifest adapter requires --manifest-path and --audio-base-dir")
        kwargs = dict(manifest_path=manifest_path, audio_base_dir=audio_base_dir)
        if source_type:
            kwargs["source_type"] = SourceType(source_type)
        if source_dataset:
            kwargs["source_dataset"] = SourceDataset(source_dataset)
        if recording_env:
            kwargs["recording_env"] = RecordingEnv(recording_env)
        if text_col:
            kwargs["text_col"] = text_col
        if audio_col:
            kwargs["audio_col"] = audio_col
        return CsvManifestAdapter(**kwargs)
    elif adapter_name == "jsonl_manifest":
        from qc.adapters.jsonl_manifest import JsonlManifestAdapter
        from qc.schemas import SourceType, SourceDataset, RecordingEnv
        if not manifest_path or not audio_base_dir:
            raise ValueError("jsonl_manifest adapter requires --manifest-path and --audio-base-dir")
        kwargs = dict(manifest_path=manifest_path, audio_base_dir=audio_base_dir)
        if source_type:
            kwargs["source_type"] = SourceType(source_type)
        if source_dataset:
            kwargs["source_dataset"] = SourceDataset(source_dataset)
        if recording_env:
            kwargs["recording_env"] = RecordingEnv(recording_env)
        return JsonlManifestAdapter(**kwargs)
    else:
        raise ValueError(f"Unknown adapter: {adapter_name}")


def run_stage1(args):
    output_path = args.output
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    audio_dir = getattr(args, "audio_dir", None)
    manifest_path = getattr(args, "manifest_path", None)
    audio_base_dir = getattr(args, "audio_base_dir", None)
    source_type = getattr(args, "source_type", None)
    source_dataset = getattr(args, "source_dataset", None)
    recording_env = getattr(args, "recording_env", None)
    text_col = getattr(args, "text_col", None)
    audio_col = getattr(args, "audio_col", None)
    adapter = get_adapter(args.adapter, audio_dir=audio_dir,
                          manifest_path=manifest_path, audio_base_dir=audio_base_dir,
                          source_type=source_type, source_dataset=source_dataset,
                          recording_env=recording_env,
                          text_col=text_col, audio_col=audio_col)

    logger.info("Stage 1: Ingesting %s (limit=%s)", adapter.name(), args.limit)

    samples = list(adapter.ingest(limit=args.limit))
    samples_to_parquet(samples, output_path)

    print(f"\nStage 1 complete: {len(samples)} samples -> {output_path}")

    # Quick sanity check
    if samples:
        s = samples[0]
        print(f"  First sample: {s.source.type.value} | sr={s.metadata.sample_rate} | "
              f"dur={s.audio.duration_ms:.0f}ms | text={s.text[:60]}...")
