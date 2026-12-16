from __future__ import annotations

import cv2
import numpy as np
import pytest


def _make_text_page(width: int = 800, height: int = 1100) -> np.ndarray:
    page = np.full((height, width), 246, dtype=np.uint8)
    cv2.putText(page, "CLASSICAL DOCUMENT ENHANCEMENT", (70, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.95, 18, 2, cv2.LINE_AA)
    cv2.line(page, (70, 130), (width - 70, 130), 30, 2)
    lines = [
        "1. Introduction to Computer Vision Preprocessing",
        "Camera captured book pages exhibit uneven lighting,",
        "geometric perspective distortion, and camera grain.",
        "Symptom-gated pipelines measure illumination spread,",
        "text-line orientation, noise sigma, and blur variance",
        "before choosing spatial or frequency-domain filters.",
        "Adaptive binarization separates foreground ink strokes",
        "cleanly from paper backgrounds under harsh shadows.",
        "Tesseract OCR evaluates raw versus enhanced pages",
        "across Character Error Rate, Word Error Rate, and F1.",
        "Reference digital renders serve solely as evaluation",
        "ground truth and never enter the preprocessing path.",
    ]
    y = 200
    for idx, line in enumerate(lines):
        cv2.putText(page, line, (75, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, 22, 2, cv2.LINE_AA)
        y += 66 if idx % 4 != 3 else 82
    return page


@pytest.fixture()
def synthetic_text_page() -> np.ndarray:
    return _make_text_page()


@pytest.fixture()
def synthetic_perspective_scene() -> tuple[np.ndarray, np.ndarray]:
    page_gray = _make_text_page(760, 1060)
    page_bgr = cv2.cvtColor(page_gray, cv2.COLOR_GRAY2BGR)

    rng = np.random.default_rng(7)
    H, W = 1350, 1050
    bg = np.zeros((H, W, 3), dtype=np.uint8)
    bg[:, :, 0] = rng.integers(25, 65, size=(H, W), dtype=np.uint8)
    bg[:, :, 1] = rng.integers(75, 125, size=(H, W), dtype=np.uint8)
    bg[:, :, 2] = rng.integers(45, 90, size=(H, W), dtype=np.uint8)

    src = np.array([[0, 0], [759, 0], [759, 1059], [0, 1059]], dtype=np.float32)
    dst = np.array([[160, 170], [875, 195], [905, 1185], [135, 1155]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)

    warped_page = cv2.warpPerspective(page_bgr, M, (W, H), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillConvexPoly(mask, dst.astype(np.int32), 255)
    scene = np.where(mask[:, :, None] > 0, warped_page, bg)
    return scene, mask


@pytest.fixture()
def synthetic_rotated_scene():
    def _factory(angle_deg: float = -38.0) -> tuple[np.ndarray, float]:
        page_gray = _make_text_page(620, 880)
        page_bgr = cv2.cvtColor(page_gray, cv2.COLOR_GRAY2BGR)
        H, W = 1300, 1200
        rng = np.random.default_rng(11)
        bg = np.zeros((H, W, 3), dtype=np.uint8)
        bg[:, :, 0] = rng.integers(40, 75, size=(H, W), dtype=np.uint8)
        bg[:, :, 1] = rng.integers(55, 90, size=(H, W), dtype=np.uint8)
        bg[:, :, 2] = rng.integers(85, 125, size=(H, W), dtype=np.uint8)

        # Place page centered and rotate by angle_deg
        canvas = np.zeros((H, W, 3), dtype=np.uint8)
        mask = np.zeros((H, W), dtype=np.uint8)
        ox, oy = (W - 620) // 2, (H - 880) // 2
        canvas[oy : oy + 880, ox : ox + 620] = page_bgr
        mask[oy : oy + 880, ox : ox + 620] = 255

        M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle_deg, 1.0)
        rot_page = cv2.warpAffine(canvas, M, (W, H), flags=cv2.INTER_CUBIC)
        rot_mask = cv2.warpAffine(mask, M, (W, H), flags=cv2.INTER_NEAREST)
        scene = np.where(rot_mask[:, :, None] > 0, rot_page, bg)
        return scene, angle_deg

    return _factory


@pytest.fixture()
def synthetic_incomplete_scene() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    page_gray = _make_text_page(760, 1000)
    page_bgr = cv2.cvtColor(page_gray, cv2.COLOR_GRAY2BGR)
    H, W = 1400, 1080
    rng = np.random.default_rng(19)
    bg = np.zeros((H, W, 3), dtype=np.uint8)
    bg[:, :, 0] = rng.integers(35, 70, size=(H, W), dtype=np.uint8)
    bg[:, :, 1] = rng.integers(60, 95, size=(H, W), dtype=np.uint8)
    bg[:, :, 2] = rng.integers(80, 115, size=(H, W), dtype=np.uint8)

    ox, oy = 160, 100
    scene = bg.copy()
    scene[oy : oy + 1000, ox : ox + 760] = page_bgr

    # Carve a deep hand/torn-corner occlusion on the lower-left and upper-right edges
    # so the convex hull quad over-covers >1.25x the visible paper mask, forcing safe fallback.
    paper_mask = np.zeros((H, W), dtype=np.uint8)
    paper_mask[oy : oy + 1000, ox : ox + 760] = 255
    bite_1 = np.array([[ox - 10, oy + 420], [ox + 330, oy + 520], [ox + 310, oy + 780], [ox - 10, oy + 860]])
    bite_2 = np.array([[ox + 420, oy - 10], [ox + 770, oy - 10], [ox + 770, oy + 260], [ox + 560, oy + 190]])
    cv2.fillPoly(paper_mask, [bite_1, bite_2], 0)
    scene[paper_mask == 0] = bg[paper_mask == 0]

    # Mask covering the intact main text block on the right/center of the page
    text_mask = np.zeros((H, W), dtype=np.uint8)
    text_mask[oy + 270 : oy + 940, ox + 350 : ox + 720] = 255

    # Colored red banner sign clutter below the page (like WarpDoc incomplete/0000.jpg)
    clutter_mask = np.zeros((H, W), dtype=np.uint8)
    cv2.rectangle(scene, (200, 1170), (880, 1340), (35, 35, 195), -1)
    cv2.putText(scene, "SAFE DINING NOTICE", (250, 1275), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (240, 240, 240), 3, cv2.LINE_AA)
    clutter_mask[1170:1340, 200:880] = 255
    return scene, text_mask, clutter_mask


@pytest.fixture()
def synthetic_shadowed_page() -> tuple[np.ndarray, np.ndarray]:
    clean = _make_text_page()
    h, w = clean.shape
    ramp = np.linspace(0.35, 0.98, w, dtype=np.float32)[None, :]
    shadowed = np.clip(clean.astype(np.float32) * ramp, 0, 255).astype(np.uint8)
    return shadowed, clean


@pytest.fixture()
def add_sinusoidal_stripes():
    def _add(gray: np.ndarray, freq_x: int = 28, freq_y: int = 18, amplitude: float = 38.0) -> np.ndarray:
        h, w = gray.shape
        yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
        wave = amplitude * np.sin(2.0 * np.pi * (freq_x * xx / w + freq_y * yy / h))
        return np.clip(gray.astype(np.float32) + wave, 0, 255).astype(np.uint8)

    return _add


@pytest.fixture()
def synthetic_scanner_scene() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Document photographed on a flatbed scanner with metallic supports and textured desk surround."""
    H, W = 1400, 1100
    rng = np.random.default_rng(123)
    scene = np.zeros((H, W, 3), dtype=np.uint8)
    tex = rng.integers(150, 195, size=(H, W), dtype=np.uint8)
    scene[:, :, 0] = tex
    scene[:, :, 1] = np.clip(tex.astype(np.int32) + 4, 0, 255).astype(np.uint8)
    scene[:, :, 2] = np.clip(tex.astype(np.int32) + 8, 0, 255).astype(np.uint8)

    # Outer scanner housing frame (larger than the document)
    cv2.rectangle(scene, (60, 70), (W - 60, H - 70), (52, 55, 58), -1)
    cv2.rectangle(scene, (60, 70), (W - 60, H - 70), (175, 178, 182), 14)
    # Brushed metallic aluminum scanner support arms
    for x0, x1 in ((90, 175), (W - 185, W - 95)):
        grad = np.linspace(155, 215, x1 - x0, dtype=np.uint8)[None, :, None]
        scene[110 : H - 110, x0:x1] = np.repeat(grad, 3, axis=2)
        cv2.rectangle(scene, (x0, 110), (x1, H - 110), (95, 98, 102), 3)
    scene[95:165, 150 : W - 150] = (188, 192, 196)
    cv2.rectangle(scene, (150, 95), (W - 150, 165), (80, 84, 88), 3)
    cv2.rectangle(scene, (180, 170), (W - 190, H - 120), (35, 38, 42), -1)
    scene[165:290, W - 290 : W - 180] = (195, 198, 200)

    pw, ph = 640, 900
    page = np.full((ph, pw, 3), (242, 244, 246), dtype=np.uint8)
    cv2.putText(page, "SCANNER ISOLATION TEST", (55, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2, cv2.LINE_AA)
    for i in range(14):
        cv2.putText(
            page,
            f"Line {i + 1:02d}: Classical CV isolates paper from metal hardware.",
            (50, 165 + i * 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (25, 25, 25),
            2,
            cv2.LINE_AA,
        )
    src = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], dtype=np.float32)
    dst = np.array([[220, 250], [835, 195], [900, 1135], [275, 1210]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(page, M, (W, H))
    page_mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillConvexPoly(page_mask, dst.astype(np.int32), 255)
    scene = np.where(page_mask[:, :, None] > 0, warped, scene)
    return scene, page_mask, dst


@pytest.fixture()
def synthetic_curved_page() -> tuple[np.ndarray, np.ndarray]:
    """Single-column printed page with smooth cylindrical 40 px baseline bow."""
    H, W = 1100, 820
    clean = np.full((H, W), 245, dtype=np.uint8)
    for i in range(14):
        cv2.putText(
            clean,
            f"Paragraph line {i + 1:02d}: Classical computer vision baseline dewarping check.",
            (55, 110 + i * 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            20,
            2,
            cv2.LINE_AA,
        )
    xx = np.linspace(0.0, 1.0, W, dtype=np.float32)
    map_x = np.broadcast_to(np.arange(W, dtype=np.float32)[None, :], (H, W)).copy()
    bow = 160.0 * ((xx - 0.5) ** 2) - 10.0
    map_y = np.arange(H, dtype=np.float32)[:, None] - bow[None, :]
    curved = cv2.remap(clean, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return curved, clean
