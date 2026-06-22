# QC Pipeline — Tooling & Commands

## Remote Setup (tts-8gpu)

```bash
# SSH
ssh claude-agent@tts-8gpu

# Workspace
cd ~/workspace/qwen-stt

# Activate venv
source qc_venv/bin/activate

# Set Gemini API key
export GEMINI_API_KEY=AIzaSyA9CPaZmfHz2qrqDOiR_69CDHwMRqcq9z4
```

## Push Code to Remote

```bash
# From local machine
scp -r qc/ claude-agent@tts-8gpu:~/workspace/qwen-stt/qc/
```

## Pipeline Commands

```bash
# Stage 1 — Ingest dataset
python3 -m qc ingest --adapter phone_call_hf --limit 20 --output qc/output/stage1_manifest.parquet
python3 -m qc ingest --adapter stt_lora_ft --limit 20 --output qc/output/stage1_manifest.parquet

# Stage 2 — Acoustic pre-filter (DNSMOS enabled by default)
python3 -m qc acoustic --input qc/output/stage1_manifest.parquet --output-dir qc/output/
# To skip DNSMOS: add --skip-dnsmos

# Stage 3 — Gemini ASR scoring
python3 -m qc asr --input qc/output/stage2_survivors.parquet --output qc/output/stage3_scored.parquet --limit 10

# Stage 4 — Finalize (thresholds + splits)
python3 -m qc finalize --input qc/output/stage3_scored.parquet --output-dir qc/output/final/

# Full pipeline (DNSMOS enabled)
python3 -m qc run-all --adapter phone_call_hf --limit 20 --output-dir qc/output/
```

## Available Adapters

| Adapter | HF Dataset | Source Type | Notes |
|---|---|---|---|
| `phone_call_hf` | `YOUR_ORG/phone-call-benchmark` | PHONE_CALL | 6307 samples, 16kHz, μ-law encoded |
| `stt_lora_ft` | `YOUR_ORG/stt-lora-ft` | SYNTHETIC_TTS | ~250k samples, 22kHz, short utterances |

## Rejection Thresholds

| Source type | WER | WIL-STEM | DNSMOS | Domain SNR pctile |
|---|---|---|---|---|
| Phone call | < 0.20 | < 0.25 | > 2.0 | > p10 |
| Synthetic TTS | < 0.05 | < 0.08 | > 3.5 | > p10 |

## Dependencies

Install on remote:
```bash
python3 -m venv qc_venv
source qc_venv/bin/activate
pip install -r qc/requirements.txt
```

Notes:
- `datasets>=3.0,<4.0` — datasets 4.x requires torchcodec which has FFmpeg issues on this server. datasets 3.x uses soundfile instead.
- DNSMOS uses the `speechmos` package (bundled ONNX models, no separate model download needed)
- DNSMOS synthetic threshold (3.5) may be too strict for some TTS voices — tune in `qc/config.py`
