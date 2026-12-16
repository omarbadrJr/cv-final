"""Tesseract OCR wrapper (OMP_THREAD_LIMIT=1) and CER / WER / Word-F1 metrics."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import os
import re
import time
from typing import Any
import unicodedata

import cv2
import numpy as np
import pytesseract
from pytesseract import Output
from rapidfuzz.distance import Levenshtein

_ALPHA_RE = re.compile(r"[A-Za-z]{2,}")
_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True, slots=True)
class OcrResult:
    """Extracted text and reference-free quality signals from Tesseract."""

    text: str
    word_count: int
    alpha_word_count: int
    mean_confidence: float
    elapsed_ms: float


def run_tesseract_ocr(
    image: np.ndarray,
    lang: str = "eng",
    psm: int = 3,
    oem: int = 3,
    timeout_s: int = 30,
) -> OcrResult:
    """Run Tesseract OCR on a BGR, grayscale, or binary uint8 array."""
    os.environ["OMP_THREAD_LIMIT"] = "1"
    t0 = time.perf_counter()

    arr = image
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)

    try:
        data = pytesseract.image_to_data(
            arr,
            lang=lang,
            config=f"--oem {oem} --psm {psm}",
            output_type=Output.DICT,
            timeout=timeout_s,
        )
    except RuntimeError:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return OcrResult(text="", word_count=0, alpha_word_count=0, mean_confidence=0.0, elapsed_ms=round(elapsed_ms, 1))

    lines: list[str] = []
    current_tokens: list[str] = []
    prev_line_key: tuple[int, int, int] | None = None
    words: list[str] = []
    alpha_words = 0
    confs: list[float] = []

    texts = data.get("text", [])
    raw_confs = data.get("conf", [])
    blocks = data.get("block_num", [])
    pars = data.get("par_num", [])
    line_nums = data.get("line_num", [])

    for idx, raw_tok in enumerate(texts):
        tok = (raw_tok or "").strip()
        if not tok:
            continue
        key = (int(blocks[idx]), int(pars[idx]), int(line_nums[idx]))
        if prev_line_key is not None and key != prev_line_key and current_tokens:
            lines.append(" ".join(current_tokens))
            current_tokens = []
        current_tokens.append(tok)
        prev_line_key = key

        words.append(tok)
        if _ALPHA_RE.search(tok):
            alpha_words += 1
        try:
            conf_val = float(raw_confs[idx])
        except (TypeError, ValueError):
            conf_val = -1.0
        if conf_val >= 0.0:
            confs.append(conf_val)

    if current_tokens:
        lines.append(" ".join(current_tokens))

    mean_conf = float(sum(confs) / len(confs)) if confs else 0.0
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return OcrResult(
        text="\n".join(lines).strip(),
        word_count=len(words),
        alpha_word_count=alpha_words,
        mean_confidence=round(mean_conf, 2),
        elapsed_ms=round(elapsed_ms, 1),
    )


def normalize_ocr_text(text: str) -> str:
    """Normalize Unicode width/compatibility, lowercase, and collapse whitespace."""
    norm = unicodedata.normalize("NFKC", text).lower()
    return " ".join(norm.split())


def compute_cer(ref: str, hyp: str) -> float:
    """Character Error Rate via Levenshtein distance with empty-reference guard."""
    ref_n = normalize_ocr_text(ref)
    hyp_n = normalize_ocr_text(hyp)
    if not ref_n:
        return 0.0 if not hyp_n else 1.0
    return float(Levenshtein.distance(ref_n, hyp_n) / len(ref_n))


def compute_wer(ref: str, hyp: str) -> float:
    """Word Error Rate via token-level Levenshtein distance with empty-reference guard."""
    ref_t = normalize_ocr_text(ref).split()
    hyp_t = normalize_ocr_text(hyp).split()
    if not ref_t:
        return 0.0 if not hyp_t else 1.0
    return float(Levenshtein.distance(ref_t, hyp_t) / len(ref_t))


def compute_word_f1(ref: str, hyp: str) -> tuple[float, float, float]:
    """Order-agnostic bag-of-words (precision, recall, F1) over alphanumeric tokens."""
    ref_t = _WORD_RE.findall(normalize_ocr_text(ref))
    hyp_t = _WORD_RE.findall(normalize_ocr_text(hyp))
    if not ref_t and not hyp_t:
        return 1.0, 1.0, 1.0
    if not ref_t or not hyp_t:
        return 0.0, 0.0, 0.0
    common = sum((Counter(ref_t) & Counter(hyp_t)).values())
    precision = float(common / len(hyp_t))
    recall = float(common / len(ref_t))
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    return precision, recall, f1


def evaluate_pair(ref_text: str, raw_text: str, enhanced_text: str) -> dict[str, Any]:
    """Compare raw and enhanced OCR text against digital reference text."""
    empty_ref = not bool(normalize_ocr_text(ref_text))
    raw_cer = compute_cer(ref_text, raw_text)
    enh_cer = compute_cer(ref_text, enhanced_text)
    raw_wer = compute_wer(ref_text, raw_text)
    enh_wer = compute_wer(ref_text, enhanced_text)
    _, _, raw_f1 = compute_word_f1(ref_text, raw_text)
    _, _, enh_f1 = compute_word_f1(ref_text, enhanced_text)
    return {
        "raw_cer": round(raw_cer, 5),
        "enhanced_cer": round(enh_cer, 5),
        "cer_improvement": round(raw_cer - enh_cer, 5),
        "raw_wer": round(raw_wer, 5),
        "enhanced_wer": round(enh_wer, 5),
        "wer_improvement": round(raw_wer - enh_wer, 5),
        "raw_word_f1": round(raw_f1, 5),
        "enhanced_word_f1": round(enh_f1, 5),
        "f1_improvement": round(enh_f1 - raw_f1, 5),
        "empty_reference": empty_ref,
    }
