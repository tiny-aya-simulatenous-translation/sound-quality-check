"""CLI dispatcher for the QC pipeline."""
from __future__ import annotations

import argparse
import sys

from qc.utils import setup_logging


def main():
    parser = argparse.ArgumentParser(
        prog="qc",
        description="Speech dataset quality control pipeline",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging")

    sub = parser.add_subparsers(dest="command")

    # Stage 1 — ingest
    p1 = sub.add_parser("ingest", help="Stage 1: Ingest dataset into manifest")
    p1.add_argument("--adapter", required=True, choices=["phone_call_hf", "stt_lora_ft", "nemo_manifest", "csv_manifest", "jsonl_manifest"])
    p1.add_argument("--limit", type=int, default=None, help="Max samples to ingest")
    p1.add_argument("--output", default="qc/output/stage1_manifest.parquet")
    p1.add_argument("--audio-dir", default=None, help="Directory to save audio files")
    p1.add_argument("--manifest-path", default=None, help="NeMo manifest JSONL path (for nemo_manifest adapter)")
    p1.add_argument("--audio-base-dir", default=None, help="Base dir for resolving audio paths (for nemo_manifest adapter)")
    p1.add_argument("--source-type", default=None, help="Override source type (e.g. synthetic_tts, phone_call)")
    p1.add_argument("--source-dataset", default=None, help="Override source dataset enum value")
    p1.add_argument("--recording-env", default=None, help="Override recording env (e.g. synthetic, phone)")
    p1.add_argument("--text-col", default=None, help="CSV text column name (for csv_manifest)")
    p1.add_argument("--audio-col", default=None, help="CSV audio column name (for csv_manifest)")

    # Stage 2 — acoustic pre-filter
    p2 = sub.add_parser("acoustic", help="Stage 2: Acoustic pre-filter")
    p2.add_argument("--input", required=True, help="stage1 parquet")
    p2.add_argument("--output-dir", default="qc/output/")
    p2.add_argument("--skip-dnsmos", action="store_true", help="Skip DNSMOS scoring")
    p2.add_argument("--workers", type=int, default=1, help="Parallel workers for multiprocessing (default: 1)")

    # Stage 3 — ASR scoring
    p3 = sub.add_parser("asr", help="Stage 3: Gemini ASR scoring")
    p3.add_argument("--input", required=True, help="stage2 survivors parquet")
    p3.add_argument("--output", default="qc/output/stage3_scored.parquet")
    p3.add_argument("--gemini-model", default=None, help="Gemini model name")
    p3.add_argument("--workers", type=int, default=None, help="Parallel workers")
    p3.add_argument("--limit", type=int, default=None, help="Max samples to score")
    p3.add_argument("--force-asr", action="store_true", help="Force ASR on all source types (ignore skip list)")

    # Stage 4 — finalize
    p4 = sub.add_parser("finalize", help="Stage 4: Domain-conditional thresholding")
    p4.add_argument("--input", required=True, help="stage3 scored parquet")
    p4.add_argument("--output-dir", default="qc/output/final/")

    # Full pipeline
    pf = sub.add_parser("run-all", help="Run all stages sequentially")
    pf.add_argument("--adapter", required=True, choices=["phone_call_hf", "stt_lora_ft", "nemo_manifest", "csv_manifest", "jsonl_manifest"])
    pf.add_argument("--limit", type=int, default=None)
    pf.add_argument("--output-dir", default="qc/output/")
    pf.add_argument("--skip-dnsmos", action="store_true")
    pf.add_argument("--workers", type=int, default=1, help="Parallel workers for stage 2")
    pf.add_argument("--manifest-path", default=None, help="NeMo manifest JSONL path")
    pf.add_argument("--audio-base-dir", default=None, help="Base dir for audio paths")
    pf.add_argument("--force-asr", action="store_true", help="Force ASR on all source types")

    args = parser.parse_args()
    setup_logging(args.verbose)

    if not args.command:
        parser.print_help()
        sys.exit(1)

    if args.command == "ingest":
        from qc.stages.stage1_ingest import run_stage1
        run_stage1(args)
    elif args.command == "acoustic":
        from qc.stages.stage2_acoustic import run_stage2
        run_stage2(args)
    elif args.command == "asr":
        from qc.stages.stage3_asr import run_stage3
        run_stage3(args)
    elif args.command == "finalize":
        from qc.stages.stage4_finalize import run_stage4
        run_stage4(args)
    elif args.command == "run-all":
        from qc.stages.stage1_ingest import run_stage1
        from qc.stages.stage2_acoustic import run_stage2
        from qc.stages.stage3_asr import run_stage3
        from qc.stages.stage4_finalize import run_stage4

        import os
        out = args.output_dir
        os.makedirs(out, exist_ok=True)

        # Stage 1
        class S1Args:
            adapter = args.adapter
            limit = args.limit
            output = os.path.join(out, "stage1_manifest.parquet")
            audio_dir = None
            manifest_path = getattr(args, "manifest_path", None)
            audio_base_dir = getattr(args, "audio_base_dir", None)
            verbose = args.verbose
        run_stage1(S1Args())

        # Stage 2
        class S2Args:
            input = S1Args.output
            output_dir = out
            skip_dnsmos = args.skip_dnsmos
            workers = getattr(args, "workers", 1)
            verbose = args.verbose
        run_stage2(S2Args())

        # Stage 3
        class S3Args:
            input = os.path.join(out, "stage2_survivors.parquet")
            output = os.path.join(out, "stage3_scored.parquet")
            gemini_model = None
            workers = None
            limit = args.limit
            force_asr = getattr(args, "force_asr", False)
            verbose = args.verbose
        run_stage3(S3Args())

        # Stage 4
        class S4Args:
            input = S3Args.output
            output_dir = os.path.join(out, "final")
            verbose = args.verbose
        run_stage4(S4Args())

        print("\nFull pipeline complete.")
