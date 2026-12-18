"""Stages 4–6: Illumination/contrast normalization, noise-gated bilateral/USM, and adaptive binarization."""

from __future__ import annotations

import math
from typing import Any, Literal

import cv2
import numpy as np

from cv_doc_ocr.frequency import apply_homomorphic_filter


def _odd_int(value: float, low: int, high: int) -> int:
    val = max(low, min(high, int(round(value))))
    return val if val % 2 == 1 else val + 1


def _estimate_background_surface(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    scale = min(1.0, 800.0 / float(max(h, w)))
    work = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
    k = _odd_int(min(work.shape) * 0.045, 25, 75)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(work, cv2.MORPH_CLOSE, kernel)
    blurred = cv2.GaussianBlur(closed, (0, 0), sigmaX=k / 3.0)
    if scale < 1.0:
        return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)
    return blurred


def normalize_illumination(
    gray: np.ndarray,
    method: Literal["background_division", "homomorphic"] = "background_division",
    spread_threshold: float = 18.0,
    max_clahe_clip: float = 2.2,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Normalize shadows/uneven lighting and adaptively enhance contrast."""
    bg = _estimate_background_surface(gray)
    p5, p95 = np.percentile(bg, (5, 95))
    illumination_spread = float(p95 - p5)
    p2, p98 = np.percentile(gray, (2, 98))
    dynamic_range = float(p98 - p2)

    if method == "homomorphic":
        norm = apply_homomorphic_filter(gray)
    else:
        divided = np.clip((gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)) * 245.0, 0.0, 255.0)
        alpha = float(np.clip(illumination_spread / max(spread_threshold, 1.0), 0.35, 1.0))
        norm = np.clip(alpha * divided + (1.0 - alpha) * gray.astype(np.float32), 0.0, 255.0).astype(np.uint8)

    p1, p99 = np.percentile(norm, (1, 99))
    if p99 > p1:
        norm = np.clip((norm.astype(np.float32) - p1) / (p99 - p1) * 255.0, 0.0, 255.0).astype(np.uint8)

    clahe_applied = False
    if illumination_spread >= spread_threshold:
        clip_limit = float(np.clip(1.0 + (illumination_spread - spread_threshold) / 60.0, 1.0, max_clahe_clip))
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        norm = clahe.apply(norm)
        clahe_applied = True

    return norm, {
        "illumination_method": method,
        "illumination_spread": round(illumination_spread, 3),
        "dynamic_range": round(dynamic_range, 3),
        "clahe_applied": clahe_applied,
    }


def estimate_noise_sigma(gray: np.ndarray) -> float:
    """Estimate additive Gaussian noise std dev via Immerkaer's 3x3 Laplacian operator."""
    h, w = gray.shape
    if h < 4 or w < 4:
        return 0.0
    kernel = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float32)
    conv = cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, kernel)[1:-1, 1:-1]
    total = float(np.sum(np.abs(conv)))
    return float(total * math.sqrt(0.5 * math.pi) / (6.0 * (w - 2) * (h - 2)))


def median_denoise_impulse(
    gray: np.ndarray,
    impulse_threshold: float = 0.008,
    impulse_diff: int = 60,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Symptom-gated switching-median removal of salt-and-pepper noise.

    A pixel counts as an impulse only if it is near-black or near-white AND
    far from its 3x3 median, so real text strokes (dark pixels surrounded by
    dark pixels) are never counted. The stage runs only when the impulse
    fraction exceeds the threshold, and replaces only the detected pixels
    with their local median, leaving every other pixel untouched.
    """
    median = cv2.medianBlur(gray, 3)
    diff = cv2.absdiff(gray, median)
    impulse_mask = ((gray <= 10) | (gray >= 245)) & (diff > impulse_diff)
    impulse_fraction = float(np.mean(impulse_mask))

    median_applied = impulse_fraction > impulse_threshold
    if median_applied:
        cleaned = gray.copy()
        cleaned[impulse_mask] = median[impulse_mask]
    else:
        cleaned = gray

    return cleaned, {
        "impulse_fraction": round(impulse_fraction, 5),
        "median_applied": median_applied,
    }


def denoise_and_sharpen(
    gray: np.ndarray,
    noise_threshold: float = 2.5,
    sharpen_range: tuple[float, float] = (0.25, 1.1),
    impulse_threshold: float = 0.008,
    impulse_diff: int = 60,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply gated median + noise-gated bilateral filtering and Unsharp Masking."""
    gray, median_diag = median_denoise_impulse(
        gray,
        impulse_threshold=impulse_threshold,
        impulse_diff=impulse_diff,
    )
    noise_sigma = estimate_noise_sigma(gray)
    denoise_applied = noise_sigma > noise_threshold
    if denoise_applied:
        sigma_color = min(35.0, max(12.0, 2.5 * noise_sigma))
        denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=sigma_color, sigmaSpace=25.0)
    else:
        denoised = gray

    lap_var = float(cv2.Laplacian(denoised, cv2.CV_64F).var())
    t = float(np.clip((math.log1p(max(0.0, lap_var)) - 4.0) / 4.5, 0.0, 1.0))
    min_amt, max_amt = sharpen_range
    sharpen_amount = float(max_amt - t * (max_amt - min_amt))

    denoised_f = denoised.astype(np.float32)
    blurred = cv2.GaussianBlur(denoised_f, (0, 0), sigmaX=1.0)
    sharpened = np.clip((1.0 + sharpen_amount) * denoised_f - sharpen_amount * blurred, 0.0, 255.0).astype(np.uint8)

    return sharpened, {
        **median_diag,
        "noise_sigma": round(noise_sigma, 3),
        "laplacian_var": round(lap_var, 2),
        "denoise_applied": denoise_applied,
        "sharpen_amount": round(sharpen_amount, 3),
    }


def sauvola_binarize(gray: np.ndarray, window_size: int = 31, k: float = 0.2, r: float = 128.0) -> np.ndarray:
    """Vectorized O(N) Sauvola local adaptive thresholding using integral box filters."""
    win = window_size if window_size >= 3 and window_size % 2 == 1 else max(3, window_size | 1)
    g = gray.astype(np.float64)
    mean = cv2.boxFilter(g, -1, (win, win), borderType=cv2.BORDER_REPLICATE)
    mean_sq = cv2.boxFilter(g * g, -1, (win, win), borderType=cv2.BORDER_REPLICATE)
    std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    thresh = mean * (1.0 + k * (std / r - 1.0))
    return np.where(g > thresh, np.uint8(255), np.uint8(0))


def gaussian_adaptive_binarize(gray: np.ndarray, block_size: int = 31, c: int = 10) -> np.ndarray:
    """Gaussian-weighted adaptive binarization."""
    blk = block_size if block_size >= 3 and block_size % 2 == 1 else max(3, block_size | 1)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, blk, c)


def binarize_for_ocr(
    gray: np.ndarray,
    mode: Literal["grayscale", "sauvola", "gaussian_adaptive"] = "grayscale",
    sauvola_window: int = 31,
    sauvola_k: float = 0.2,
    gaussian_block_size: int = 31,
    gaussian_c: int = 10,
    min_speckle_area: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Produce adaptive binary image with speckle cleanup and select final OCR input."""
    if mode == "gaussian_adaptive":
        binary = gaussian_adaptive_binarize(gray, block_size=gaussian_block_size, c=gaussian_c)
    else:
        binary = sauvola_binarize(gray, window_size=sauvola_window, k=sauvola_k)

    if min_speckle_area > 1:
        inv = np.where(binary == 0, np.uint8(255), np.uint8(0))
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
        if num_labels > 1:
            areas = stats[:, cv2.CC_STAT_AREA]
            small_mask = (areas < min_speckle_area)
            small_mask[0] = False
            if np.any(small_mask):
                binary = binary.copy()
                binary[small_mask[labels]] = 255

    ocr_input = gray if mode == "grayscale" else binary
    return binary, ocr_input
