"""Stage 3: 2D FFT periodic noise detection, smooth Gaussian notch filtering, and homomorphic filtering."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.ndimage import maximum_filter, median_filter

_ANALYSIS_SIZE = 512


def detect_and_filter_periodic_noise(
    gray: np.ndarray,
    peak_z_threshold: float = 7.0,
    notch_sigma: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Detect off-axis periodic spikes via 2D FFT MAD z-score and apply smooth Gaussian notches if found."""
    patch = cv2.resize(gray, (_ANALYSIS_SIZE, _ANALYSIS_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
    patch -= float(patch.mean())
    hann = np.outer(np.hanning(_ANALYSIS_SIZE), np.hanning(_ANALYSIS_SIZE)).astype(np.float32)
    f_patch = np.fft.fftshift(np.fft.fft2(patch * hann))
    mag = np.log1p(np.abs(f_patch))

    spec_min, spec_max = float(mag.min()), float(mag.max())
    if spec_max > spec_min:
        spectrum_preview = ((mag - spec_min) / (spec_max - spec_min) * 255.0).astype(np.uint8)
    else:
        spectrum_preview = np.zeros((_ANALYSIS_SIZE, _ANALYSIS_SIZE), dtype=np.uint8)

    local_med = median_filter(mag, size=15)
    resid = mag - local_med
    half = _ANALYSIS_SIZE // 2
    yy, xx = np.ogrid[:_ANALYSIS_SIZE, :_ANALYSIS_SIZE]
    dy = yy - half
    dx = xx - half
    radius = np.hypot(dy, dx)
    # Exclude DC neighborhood and on-axis horizontal/vertical text-line spectral streaks
    valid = (radius >= 14.0) & (np.abs(dy) > 5) & (np.abs(dx) > 5)

    valid_resid = resid[valid]
    mad = float(np.median(np.abs(valid_resid - np.median(valid_resid))))
    sigma = 1.4826 * mad + 1e-6
    z_map = np.where(valid, resid / sigma, 0.0)
    peak_prominence = float(z_map.max()) if z_map.size else 0.0

    local_max = (maximum_filter(z_map, size=9) == z_map) & (z_map >= peak_z_threshold)
    cand_coords = np.argwhere(local_max)

    selected_peaks: list[tuple[int, int, float]] = []
    seen: set[tuple[int, int]] = set()
    for r_idx, c_idx in sorted(cand_coords, key=lambda rc: -float(z_map[rc[0], rc[1]])):
        r_i, c_i = int(r_idx), int(c_idx)
        conj_r, conj_c = _ANALYSIS_SIZE - r_i, _ANALYSIS_SIZE - c_i
        if not (1 <= conj_r < _ANALYSIS_SIZE - 1 and 1 <= conj_c < _ANALYSIS_SIZE - 1):
            continue
        conj_z = float(z_map[conj_r - 1 : conj_r + 2, conj_c - 1 : conj_c + 2].max())
        if conj_z < 0.8 * peak_z_threshold:
            continue
        pair_key = min((r_i, c_i), (conj_r, conj_c))
        if pair_key in seen:
            continue
        seen.add(pair_key)
        selected_peaks.append((r_i - half, c_i - half, float(z_map[r_i, c_i])))
        if len(selected_peaks) >= 6:
            break

    if not selected_peaks:
        return gray, spectrum_preview, {
            "periodic_noise_detected": False,
            "fft_filter_applied": False,
            "peak_prominence": round(peak_prominence, 3),
            "peak_coords": [],
        }

    h, w = gray.shape
    mean_val = float(gray.mean())
    centered = gray.astype(np.float32) - mean_val
    f_full = np.fft.fftshift(np.fft.fft2(centered))

    fy, fx = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    sig_y = max(3.0, float(notch_sigma))
    sig_x = max(3.0, float(notch_sigma))
    notch_mask = np.ones((h, w), dtype=np.float32)

    for du, dv, _ in selected_peaks:
        # Spatial cycles across the full image are invariant to resizing to _ANALYSIS_SIZE
        u_full = float(du)
        v_full = float(dv)
        for sign in (1.0, -1.0):
            py = cy + sign * u_full
            px = cx + sign * v_full
            d2 = ((fy - py) / sig_y) ** 2 + ((fx - px) / sig_x) ** 2
            notch_mask *= (1.0 - np.exp(-0.5 * d2)).astype(np.float32)

    filtered = np.fft.ifft2(np.fft.ifftshift(f_full * notch_mask)).real + mean_val
    out = np.clip(filtered, 0, 255).astype(np.uint8)
    return out, spectrum_preview, {
        "periodic_noise_detected": True,
        "fft_filter_applied": True,
        "peak_prominence": round(peak_prominence, 3),
        "peak_coords": [(int(du), int(dv)) for du, dv, _ in selected_peaks],
    }


def apply_homomorphic_filter(
    gray: np.ndarray,
    gamma_low: float = 0.45,
    gamma_high: float = 1.6,
    cutoff_sigma: float = 25.0,
) -> np.ndarray:
    """Apply smooth Gaussian homomorphic high-emphasis illumination normalization without ringing."""
    h, w = gray.shape
    pad_h = next_fast_len(h)
    pad_w = next_fast_len(w)
    log_img = np.log1p(gray.astype(np.float32))
    padded = np.pad(log_img, ((0, pad_h - h), (0, pad_w - w)), mode="edge")

    freq = rfft2(padded)
    u = np.fft.fftfreq(pad_h)[:, None] * pad_h
    v = np.fft.rfftfreq(pad_w)[None, :] * pad_w
    d2 = (u * u + v * v).astype(np.float32)
    sigma = max(4.0, cutoff_sigma * (min(pad_h, pad_w) / 1000.0))
    h_filt = (gamma_high - gamma_low) * (1.0 - np.exp(-d2 / (2.0 * sigma * sigma))) + gamma_low

    restored = np.expm1(irfft2(freq * h_filt, s=(pad_h, pad_w))[:h, :w])
    p1, p99 = np.percentile(restored, (1, 99))
    if p99 > p1:
        scaled = (restored - p1) / (p99 - p1) * 255.0
    else:
        scaled = restored
    return np.clip(scaled, 0, 255).astype(np.uint8)
