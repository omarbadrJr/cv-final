from pathlib import Path
import cv2
import numpy as np
from cv_doc_ocr.enhance import binarize_for_ocr, denoise_and_sharpen, estimate_noise_sigma, normalize_illumination, sauvola_binarize
from cv_doc_ocr.frequency import apply_homomorphic_filter, detect_and_filter_periodic_noise
from cv_doc_ocr.geometry import estimate_skew_angle, extract_paper_cue, order_quad_points, rectify_page
from cv_doc_ocr.pipeline import PipelineConfig, PipelineResult, run_pipeline


def test_paper_cue_and_perspective_quad_warp(synthetic_perspective_scene):
    bgr, page_mask = synthetic_perspective_scene
    y, cue, _ = extract_paper_cue(bgr)
    assert float(cue[page_mask > 0].mean()) > float(cue[page_mask == 0].mean()) + 0.25
    rect_y, _, diag = rectify_page(bgr, y, cue)
    assert diag["geometry_mode"] == "perspective_warp"
    assert rect_y.shape[0] > rect_y.shape[1]


def test_45_deg_rotation_preserves_portrait_and_exact_skew_sign(synthetic_rotated_scene, synthetic_text_page):
    bgr, _ = synthetic_rotated_scene(angle_deg=-38.0)
    y, cue, _ = extract_paper_cue(bgr)
    rect_y, _, _ = rectify_page(bgr, y, cue)
    assert rect_y.shape[0] > rect_y.shape[1]
    residual, _ = estimate_skew_angle(rect_y)
    assert abs(residual) < 2.5

    # Exact sign check: rotating by returned correction angle must level the lines (not double the tilt)
    h, w = synthetic_text_page.shape
    for tilt in (-32.0, 7.5):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), tilt, 1.0)
        rot = cv2.warpAffine(synthetic_text_page, M, (w, h), borderValue=255)
        corr, ratio = estimate_skew_angle(rot)
        assert abs(corr - (-tilt)) < 1.5 and ratio >= 1.35
        M_fix = cv2.getRotationMatrix2D((w / 2, h / 2), corr, 1.0)
        fixed = cv2.warpAffine(rot, M_fix, (w, h), borderValue=255)
        after, _ = estimate_skew_angle(fixed)
        assert abs(after) < 1.5


def test_incomplete_page_falls_back_without_clipping_and_masks_clutter(synthetic_incomplete_scene):
    bgr, text_mask, clutter_mask = synthetic_incomplete_scene
    y, cue, _ = extract_paper_cue(bgr)
    _, paper_mask, diag = rectify_page(bgr, y, cue)
    assert diag["geometry_mode"] == "masked_bbox_crop"
    assert (paper_mask[text_mask > 0] > 0).mean() > 0.92
    assert (paper_mask[clutter_mask > 0] > 0).mean() < 0.05


def test_order_quad_points_clockwise_tl_tr_br_bl():
    pts = np.array([[500, 120], [110, 100], [130, 820], [520, 800]], dtype=np.float32)
    ordered = order_quad_points(pts)
    assert np.allclose(ordered, [[110, 100], [500, 120], [520, 800], [130, 820]])


def test_fft_skips_clean_text_and_suppresses_sinusoidal_stripes(synthetic_text_page, add_sinusoidal_stripes):
    clean_out, spec, clean_diag = detect_and_filter_periodic_noise(synthetic_text_page)
    assert clean_diag["periodic_noise_detected"] is False and clean_diag["fft_filter_applied"] is False
    assert np.array_equal(clean_out, synthetic_text_page) and spec.dtype == np.uint8

    striped = add_sinusoidal_stripes(synthetic_text_page, freq_x=28, freq_y=18, amplitude=38.0)
    filt, _, diag = detect_and_filter_periodic_noise(striped)
    assert diag["periodic_noise_detected"] is True and diag["fft_filter_applied"] is True
    mse_before = float(np.mean((striped.astype(np.float32) - synthetic_text_page.astype(np.float32)) ** 2))
    mse_after = float(np.mean((filt.astype(np.float32) - synthetic_text_page.astype(np.float32)) ** 2))
    assert mse_after < mse_before * 0.45


def test_illumination_denoise_sharpen_and_binarization(synthetic_shadowed_page, synthetic_text_page):
    shadowed, clean = synthetic_shadowed_page
    bg_mask = clean > 200
    norm_bg, illum_diag = normalize_illumination(shadowed, method="background_division")
    assert illum_diag["illumination_spread"] > 40.0
    gap_before = abs(float(shadowed[:, :300][bg_mask[:, :300]].mean()) - float(shadowed[:, -300:][bg_mask[:, -300:]].mean()))
    gap_after = abs(float(norm_bg[:, :300][bg_mask[:, :300]].mean()) - float(norm_bg[:, -300:][bg_mask[:, -300:]].mean()))
    assert gap_after < gap_before * 0.25
    assert apply_homomorphic_filter(shadowed).shape == shadowed.shape

    rng = np.random.default_rng(42)
    noisy = np.clip(synthetic_text_page.astype(np.float32) + rng.normal(0, 12.0, synthetic_text_page.shape), 0, 255).astype(np.uint8)
    assert estimate_noise_sigma(noisy) > estimate_noise_sigma(synthetic_text_page) + 5.0
    _, clean_d = denoise_and_sharpen(synthetic_text_page)
    _, noisy_d = denoise_and_sharpen(noisy)
    _, blur_d = denoise_and_sharpen(cv2.GaussianBlur(synthetic_text_page, (5, 5), 1.4))
    assert clean_d["denoise_applied"] is False and noisy_d["denoise_applied"] is True
    assert blur_d["sharpen_amount"] > clean_d["sharpen_amount"]

    s_bin = sauvola_binarize(shadowed)
    assert set(np.unique(s_bin)).issubset({0, 255}) and float((s_bin[clean < 80] == 0).mean()) > 0.65
    _, ocr_gray = binarize_for_ocr(clean, mode="grayscale")
    bin_s, ocr_s = binarize_for_ocr(clean, mode="sauvola")
    assert np.array_equal(ocr_gray, clean) and np.array_equal(ocr_s, bin_s)


def test_run_pipeline_end_to_end_and_config_json(synthetic_perspective_scene, tmp_path: Path):
    cfg = PipelineConfig()
    cfg.to_json(tmp_path / "cfg.json")
    assert PipelineConfig.from_json(tmp_path / "cfg.json") == cfg

    bgr, _ = synthetic_perspective_scene
    res = run_pipeline(bgr, cfg, capture_stages=True)
    assert isinstance(res, PipelineResult)
    assert {"raw", "luminance", "geometry", "fft_spectrum", "illumination", "denoise_sharpen", "binarized", "ocr_input"}.issubset(res.stages)
    assert res.diagnostics["geometry_mode"] == "perspective_warp"
    assert res.diagnostics["fft_filter_applied"] is False


def test_masked_bbox_crop_preserves_interior_holes_and_real_warpdoc_regressions():
    # 1. Synthetic page with a dark interior photo/callout box + notched edge forcing masked_bbox_crop
    H, W = 1200, 900
    scene = np.full((H, W, 3), (45, 75, 45), dtype=np.uint8)
    scene[120:1060, 120:780] = (242, 242, 242)
    # Deep edge notch forcing masked_bbox_crop
    cv2.fillPoly(scene, [np.array([[110, 400], [380, 480], [360, 740], [110, 800]])], (45, 75, 45))
    # Dark interior figure/box inside the page
    scene[320:620, 420:700] = (30, 30, 30)
    y, cue, _ = extract_paper_cue(scene)
    rect_y, paper_mask, diag = rectify_page(scene, y, cue)
    assert diag["geometry_mode"] == "masked_bbox_crop"
    # Interior dark figure must remain filled in paper_mask (not erased as an exterior background hole)
    assert float((paper_mask[340:600, 440:680] > 0).mean()) > 0.99
    assert float(rect_y.min()) < 60.0

    # 2. Real WarpDoc regression guards
    warpdoc = Path(__file__).resolve().parents[1] / "WarpDoc" / "image"
    # random/0094 (EXIF-6): solid mask across lower-left text (no interior hole punch)
    bgr_94 = load_image_bgr_helper(warpdoc / "random" / "0094.jpg")
    y94, cue94, _ = extract_paper_cue(bgr_94)
    _, mask94, _ = rectify_page(bgr_94, y94, cue94)
    assert float((mask94[int(y94.shape[0] * 0.65) : int(y94.shape[0] * 0.85), int(y94.shape[1] * 0.25) : int(y94.shape[1] * 0.45)] > 0).mean()) > 0.98

    # random/0143: bright sky outside must not discard gray newsprint page
    bgr_143 = load_image_bgr_helper(warpdoc / "random" / "0143.jpg")
    y143, cue143, _ = extract_paper_cue(bgr_143)
    _, mask143, _ = rectify_page(bgr_143, y143, cue143)
    assert float((mask143 > 0).mean()) > 0.45

    # rotate/0140: dark cover must stay centered (never cropped to corner plate)
    bgr_140 = load_image_bgr_helper(warpdoc / "rotate" / "0140.jpg")
    y140, cue140, _ = extract_paper_cue(bgr_140)
    rect140, mask140, _ = rectify_page(bgr_140, y140, cue140)
    assert float((mask140[int(y140.shape[0] * 0.35) : int(y140.shape[0] * 0.65), int(y140.shape[1] * 0.35) : int(y140.shape[1] * 0.65)] > 0).mean()) > 0.70

    # curved/0077 & incomplete/0049 must fall back safely rather than slicing text columns
    for rel in ("curved/0077.jpg", "incomplete/0049.jpg"):
        bgr = load_image_bgr_helper(warpdoc / rel)
        y, cue, _ = extract_paper_cue(bgr)
        _, _, d = rectify_page(bgr, y, cue)
        assert d["geometry_mode"] != "perspective_warp"


def load_image_bgr_helper(path: Path) -> np.ndarray:
    from cv_doc_ocr.io_utils import load_image_bgr

    return load_image_bgr(path)


def test_estimate_skew_angle_mild_tilts_without_dead_zone(synthetic_text_page):
    h, w = synthetic_text_page.shape
    for tilt, max_ang in ((-1.75, 80.0), (1.75, 80.0), (-1.75, 15.0), (1.75, 15.0)):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), tilt, 1.0)
        rot = cv2.warpAffine(synthetic_text_page, M, (w, h), borderValue=255)
        corr, _ = estimate_skew_angle(rot, max_angle_deg=max_ang)
        assert abs(corr - (-tilt)) < 0.75, f"tilt={tilt}, max_ang={max_ang}, got corr={corr}"
