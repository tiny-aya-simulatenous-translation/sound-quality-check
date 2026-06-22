"""WER, CER, WIL-STEM computation with Turkish morphological stemming."""
from __future__ import annotations

import re
import logging

from jiwer import wer as compute_wer, cer as compute_cer, wil as compute_wil

from qc.schemas import AsrScores

logger = logging.getLogger(__name__)

_analyzer = None


def _get_analyzer():
    """Lazy-load Zeyrek morphological analyzer (heavyweight — ~2s init)."""
    global _analyzer
    if _analyzer is None:
        import nltk
        nltk.download("punkt_tab", quiet=True)
        logging.getLogger("zeyrek").setLevel(logging.ERROR)
        from zeyrek import MorphAnalyzer
        logger.info("Loading Zeyrek morphological analyzer...")
        _analyzer = MorphAnalyzer()
        logger.info("Zeyrek loaded.")
    return _analyzer


_BRACKET_TAG_RE = re.compile(r"\[.*?\]")


def strip_bracket_tags(text: str) -> str:
    """Remove bracketed filler/emotion tags like [breath], [laughter], [pause]."""
    return _BRACKET_TAG_RE.sub("", text)


def normalize_turkish(text: str) -> str:
    """Strip punctuation, lowercase, lemmatize with Zeyrek."""
    analyzer = _get_analyzer()
    text = re.sub(r"[^\w\s]", "", text)
    text = text.lower()
    words = text.split()
    lemmas = []
    for w in words:
        results = analyzer.lemmatize(w)
        lemmas.append(results[0][1][0] if results else w)
    return " ".join(lemmas)


def compute_all_metrics(reference: str, hypothesis: str) -> AsrScores:
    """Compute WER, CER, WIL-STEM, CER-unstemmed from reference and hypothesis."""
    if not reference.strip():
        return AsrScores(
            wer=1.0 if hypothesis.strip() else 0.0,
            cer=1.0 if hypothesis.strip() else 0.0,
            wil_stem=1.0 if hypothesis.strip() else 0.0,
            cer_unstemmed=1.0 if hypothesis.strip() else 0.0,
            asr_hypothesis=hypothesis,
        )

    if not hypothesis.strip():
        return AsrScores(
            wer=1.0, cer=1.0, wil_stem=1.0, cer_unstemmed=1.0,
            asr_hypothesis=hypothesis,
        )

    # Strip bracketed filler/emotion tags before metric computation
    reference = strip_bracket_tags(reference)
    hypothesis = strip_bracket_tags(hypothesis)

    # Unstemmed CER
    ref_clean = re.sub(r"[^\w\s]", "", reference).lower()
    hyp_clean = re.sub(r"[^\w\s]", "", hypothesis).lower()
    cer_unstemmed = compute_cer(ref_clean, hyp_clean)

    # Unstemmed WER
    wer_score = compute_wer(ref_clean, hyp_clean)

    # Stemmed versions for WIL-STEM
    ref_stemmed = normalize_turkish(reference)
    hyp_stemmed = normalize_turkish(hypothesis)
    wil_stem = compute_wil(ref_stemmed, hyp_stemmed) if ref_stemmed.strip() else 1.0

    # CER on stemmed (for additional diagnostic)
    cer_score = compute_cer(ref_stemmed, hyp_stemmed) if ref_stemmed.strip() else 1.0

    return AsrScores(
        wer=round(float(wer_score), 4),
        cer=round(float(cer_score), 4),
        wil_stem=round(float(wil_stem), 4),
        cer_unstemmed=round(float(cer_unstemmed), 4),
        asr_hypothesis=hypothesis,
    )
