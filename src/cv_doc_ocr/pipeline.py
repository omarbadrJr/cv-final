"""Single linear symptom-gated classical preprocessing backbone."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Literal

import numpy as np

from cv_doc_ocr.enhance import binarize_for_ocr, denoise_and_sharpen, normalize_illumination
from cv_doc_ocr.frequency import detect_and_filter_periodic_noise
from cv_doc_ocr.geometry import extract_paper_cue, rectify_page


@dataclass
class PipelineConfig:
    """Flat configuration covering all 6 classical preprocessing stages."""

    max_output_dim: int = 2400
    skew_threshold_deg: float = 0.5
    peak_z_threshold: float = 7.0
    notch_sigma: float = 5.0
    illumination_method: Literal["background_division", "homomorphic"] = "background_division"
    spread_threshold: float = 18.0
    max_clahe_clip: float = 2.2
    noise_threshold: float = 2.5
    impulse_threshold: float = 0.008
    impulse_diff: int = 60
    sharpen_min: float = 0.25
    sharpen_max: float = 1.1
    ocr_output_mode: Literal["grayscale", "sauvola", "gaussian_adaptive"] = "grayscale"
    sauvola_window: int = 31
    sauvola_k: float = 0.2
    gaussian_block_size: int = 31
    gaussian_c: int = 10
    min_speckle_area: int = 4

    def to_json(self, path: Path | str) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=2)

    @classmethod
    def from_json(cls, path: Path | str) -> PipelineConfig:
        with Path(path).open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls(**data)


@dataclass(slots=True)
class PipelineResult:
    """Outputs, intermediate views, and symptom diagnostics from one pipeline pass."""

    ocr_input: np.ndarray
    enhanced_gray: np.ndarray
    binarized: np.ndarray
    stages: dict[str, np.ndarray]
    diagnostics: dict[str, object]


def run_pipeline(
    bgr: np.ndarray,
    config: PipelineConfig | None = None,
    capture_stages: bool = True,
) -> PipelineResult:
    """Execute the 6-stage symptom-gated classical document enhancement pipeline."""
    cfg = config or PipelineConfig()

    luminance_y, paper_cue, color_cast_mean = extract_paper_cue(bgr)
    geo_stages: dict[str, np.ndarray] | None = {} if capture_stages else None
    rect_y, _, geo_diag = rectify_page(
        bgr,
        luminance_y,
        paper_cue,
        max_output_dim=cfg.max_output_dim,
        skew_threshold_deg=cfg.skew_threshold_deg,
        debug_stages=geo_stages,
    )
    freq_y, spectrum_preview, fft_diag = detect_and_filter_periodic_noise(
        rect_y,
        peak_z_threshold=cfg.peak_z_threshold,
        notch_sigma=cfg.notch_sigma,
    )
    illum_y, illum_diag = normalize_illumination(
        freq_y,
        method=cfg.illumination_method,
        spread_threshold=cfg.spread_threshold,
        max_clahe_clip=cfg.max_clahe_clip,
    )
    enhanced_gray, sharp_diag = denoise_and_sharpen(
        illum_y,
        noise_threshold=cfg.noise_threshold,
        sharpen_range=(cfg.sharpen_min, cfg.sharpen_max),
        impulse_threshold=cfg.impulse_threshold,
        impulse_diff=cfg.impulse_diff,
    )
    binarized, ocr_input = binarize_for_ocr(
        enhanced_gray,
        mode=cfg.ocr_output_mode,
        sauvola_window=cfg.sauvola_window,
        sauvola_k=cfg.sauvola_k,
        gaussian_block_size=cfg.gaussian_block_size,
        gaussian_c=cfg.gaussian_c,
        min_speckle_area=cfg.min_speckle_area,
    )

    applied = ["luminance_ycrcb", geo_diag["geometry_mode"]]
    skipped = []
    if abs(float(geo_diag["applied_rotation_deg"])) > 0.0:
        applied.append("deskew_rotation")
    else:
        skipped.append("deskew_rotation")
    if geo_diag.get("curvature_applied"):
        applied.append("curvature_dewarp")
    else:
        skipped.append("curvature_dewarp")
    if fft_diag["fft_filter_applied"]:
        applied.append("frequency_notch")
    else:
        skipped.append("frequency_notch")
    applied.append(f"illumination_{cfg.illumination_method}")
    if illum_diag["clahe_applied"]:
        applied.append("clahe")
    else:
        skipped.append("clahe")
    if sharp_diag["median_applied"]:
        applied.append("median_impulse_denoise")
    else:
        skipped.append("median_impulse_denoise")
    if sharp_diag["denoise_applied"]:
        applied.append("bilateral_denoise")
    else:
        skipped.append("bilateral_denoise")
    applied.extend(["unsharp_mask", f"ocr_mode_{cfg.ocr_output_mode}"])

    diagnostics: dict[str, object] = {
        "color_cast_mean": round(color_cast_mean, 4),
        **geo_diag,
        **fft_diag,
        **illum_diag,
        **sharp_diag,
        "ocr_output_mode": cfg.ocr_output_mode,
        "stages_applied": applied,
        "stages_skipped": skipped,
    }

    stages: dict[str, np.ndarray] = {}
    if capture_stages:
        stages = {
            "raw": bgr,
            "luminance": luminance_y,
            "geometry": rect_y,
            **(geo_stages or {}),
            "fft_spectrum": spectrum_preview,
            "frequency": freq_y,
            "illumination": illum_y,
            "denoise_sharpen": enhanced_gray,
            "binarized": binarized,
            "ocr_input": ocr_input,
        }

    return PipelineResult(
        ocr_input=ocr_input,
        enhanced_gray=enhanced_gray,
        binarized=binarized,
        stages=stages,
        diagnostics=diagnostics,
    )
