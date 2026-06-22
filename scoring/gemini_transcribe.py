"""Gemini API transcription with retry and batching.

Uses inline audio (Part.from_bytes) instead of upload_file() to avoid
the extra HTTP round-trip per sample. Requires google-genai>=1.0.
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional, List, Tuple

from qc.config import GEMINI_API_KEY, GEMINI_MODEL, GEMINI_WORKERS

logger = logging.getLogger(__name__)

MAX_RETRIES = 3
RETRY_BACKOFF = 2.0

_client = None


def _get_client():
    """Lazy-init Gemini client singleton."""
    global _client
    if _client is None:
        from google import genai
        _client = genai.Client(api_key=GEMINI_API_KEY)
        logger.info("Gemini client initialized")
    return _client


def transcribe_one(audio_path: str, model_name: Optional[str] = None) -> Optional[str]:
    """Transcribe a single audio file via Gemini. Returns transcription or None on failure."""
    from google.genai import types

    client = _get_client()
    name = model_name or GEMINI_MODEL

    with open(audio_path, "rb") as f:
        audio_bytes = f.read()

    prompt = (
        "Transcribe the following Turkish audio exactly as spoken. "
        "Output only the transcription text, no punctuation, all lowercase. "
        "If you cannot understand the audio, output an empty string."
    )

    for attempt in range(MAX_RETRIES):
        try:
            response = client.models.generate_content(
                model=name,
                contents=[
                    prompt,
                    types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"),
                ],
            )
            text = response.text.strip() if response.text else ""
            return text
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                wait = RETRY_BACKOFF * (attempt + 1)
                logger.warning(
                    "Gemini attempt %d failed for %s: %s (retrying in %.1fs)",
                    attempt + 1, audio_path, e, wait,
                )
                time.sleep(wait)
            else:
                logger.error(
                    "Gemini failed after %d attempts for %s: %s",
                    MAX_RETRIES, audio_path, e,
                )
                return None


def transcribe_batch(
    audio_paths: List[str],
    model_name: Optional[str] = None,
    max_workers: Optional[int] = None,
) -> List[Tuple[str, Optional[str]]]:
    """Transcribe multiple files in parallel.

    Returns list of (audio_path, transcription_or_none) tuples.
    """
    workers = max_workers or GEMINI_WORKERS
    results: List[Tuple[str, Optional[str]]] = []

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(transcribe_one, path, model_name): path
            for path in audio_paths
        }
        for future in as_completed(futures):
            path = futures[future]
            try:
                text = future.result()
                results.append((path, text))
            except Exception as e:
                logger.error("Unexpected error transcribing %s: %s", path, e)
                results.append((path, None))

    return results
