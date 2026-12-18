"""Gated switching-median stage: fires on salt-and-pepper, skips clean pages."""

import numpy as np

from cv_doc_ocr.enhance import median_denoise_impulse


def _page() -> np.ndarray:
    img = np.full((400, 600), 245, dtype=np.uint8)
    for y in range(40, 380, 28):
        img[y : y + 8, 40:560] = 30
    return img


def test_clean_page_is_skipped_unchanged() -> None:
    page = _page()
    cleaned, diag = median_denoise_impulse(page)
    assert diag["median_applied"] is False
    assert np.array_equal(cleaned, page)


def test_salt_and_pepper_is_detected_and_removed() -> None:
    page = _page()
    rng = np.random.default_rng(20261218)
    noisy = page.copy()
    mask = rng.random(page.shape)
    noisy[mask < 0.02] = 0
    noisy[(mask >= 0.02) & (mask < 0.04)] = 255

    cleaned, diag = median_denoise_impulse(noisy)

    assert diag["median_applied"] is True
    assert diag["impulse_fraction"] > 0.008
    mae_noisy = np.abs(noisy.astype(int) - page.astype(int)).mean()
    mae_cleaned = np.abs(cleaned.astype(int) - page.astype(int)).mean()
    assert mae_cleaned < mae_noisy * 0.25
