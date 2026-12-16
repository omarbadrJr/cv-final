"""Stages 1 & 2: Color-space luminance/paper cue, safe page rectification, and deskew."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def _odd_int(value: float, low: int, high: int) -> int:
    val = max(low, min(high, int(round(value))))
    return val if val % 2 == 1 else val + 1


def extract_paper_cue(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Extract YCrCb luminance and a chroma-suppressed paper-likelihood map in [0, 1]."""
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    luminance_y = ycrcb[:, :, 0]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)

    l_norm = lab[:, :, 0].astype(np.float32) / 255.0
    a_off = lab[:, :, 1].astype(np.float32) - 128.0
    b_off = lab[:, :, 2].astype(np.float32) - 128.0
    chroma = np.hypot(a_off, b_off) / 128.0
    paper_cue = np.clip(0.65 * l_norm + 0.35 * (1.0 - np.clip(chroma, 0.0, 1.0)), 0.0, 1.0).astype(np.float32)

    sub_cue = paper_cue[::4, ::4]
    sub_chroma = chroma[::4, ::4]
    thresh = np.percentile(sub_cue, 60)
    color_cast_mean = float(sub_chroma[sub_cue >= thresh].mean()) if np.any(sub_cue >= thresh) else 0.0
    return luminance_y, paper_cue, color_cast_mean


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 quad points clockwise as [top-left, top-right, bottom-right, bottom-left]."""
    pts_f = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts_f.mean(axis=0)
    angles = np.arctan2(pts_f[:, 1] - center[1], pts_f[:, 0] - center[0])
    ring = pts_f[np.argsort(angles)]

    best_shift = 0
    best_score = -1e9
    for shift in range(4):
        v0, v1, _, v3 = ring[shift], ring[(shift + 1) % 4], ring[(shift + 2) % 4], ring[(shift + 3) % 4]
        top_vec = v1 - v0
        left_vec = v3 - v0
        top_len = float(np.hypot(top_vec[0], top_vec[1]))
        left_len = float(np.hypot(left_vec[0], left_vec[1]))
        if top_len < 1e-3 or left_len < 1e-3:
            continue
        dx_norm = float(top_vec[0] / top_len)
        dy_norm = float(left_vec[1] / left_len)
        # Disambiguate ~45 deg tilted portrait pages from 90 deg landscape rotation
        portrait_bonus = 0.25 if (dx_norm > 0.45 and dy_norm > 0.45 and top_len < left_len) else 0.0
        score = dx_norm + 0.2 * dy_norm + portrait_bonus
        if score > best_score:
            best_score = score
            best_shift = shift

    return np.roll(ring, -best_shift, axis=0).astype(np.float32)


def _find_best_component_mask(binary: np.ndarray, min_area_ratio: float = 0.08) -> np.ndarray | None:
    h, w = binary.shape
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    total_area = float(h * w)
    best_idx = -1
    best_score = -1.0
    for idx in range(1, num_labels):
        area = float(stats[idx, cv2.CC_STAT_AREA])
        if area / total_area < min_area_ratio:
            continue
        cx, cy = centroids[idx]
        dist = math.hypot((cx - w * 0.5) / max(w, 1), (cy - h * 0.5) / max(h, 1))
        score = area * max(0.25, 1.0 - 0.65 * dist)
        if score > best_score:
            best_score = score
            best_idx = idx
    if best_idx < 0:
        return None
    comp = np.where(labels == best_idx, np.uint8(255), np.uint8(0))
    # Fill enclosed interior holes (dark figures/callout boxes) without bridging exterior concavities
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return comp
    filled = np.zeros_like(comp)
    cv2.drawContours(filled, [max(cnts, key=cv2.contourArea)], -1, 255, thickness=-1)
    return filled


def _quad_interior_angles(quad: np.ndarray) -> list[float]:
    angles: list[float] = []
    for i in range(4):
        p_prev = quad[(i - 1) % 4]
        p_curr = quad[i]
        p_next = quad[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom < 1e-6:
            return []
        cos_a = float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
        angles.append(math.degrees(math.acos(cos_a)))
    return angles


def _validate_quad(mask: np.ndarray) -> np.ndarray | None:
    h, w = mask.shape
    img_area = float(h * w)
    mask_area = float(np.count_nonzero(mask))
    if mask_area <= 0:
        return None

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(largest)
    hull_area = float(cv2.contourArea(hull))
    if hull_area <= 0 or (mask_area / hull_area) < 0.86:
        return None
    peri = cv2.arcLength(hull, True)
    if peri <= 0:
        return None

    for eps_frac in (0.01, 0.015, 0.02, 0.025, 0.03, 0.04):
        approx = cv2.approxPolyDP(hull, eps_frac * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        quad = order_quad_points(approx.reshape(4, 2))
        quad_area = float(cv2.contourArea(quad))
        if not (0.10 * img_area <= quad_area <= 0.86 * img_area):
            continue
        angles = _quad_interior_angles(quad)
        if not angles or any(a < 55.0 or a > 125.0 for a in angles):
            continue

        quad_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(quad_mask, quad.astype(np.int32), 255)
        inter_area = float(np.count_nonzero(cv2.bitwise_and(quad_mask, mask)))
        if inter_area / mask_area < 0.94 or quad_area / mask_area > 1.10:
            continue

        tl, tr, br, bl = quad
        top_w = float(np.linalg.norm(tr - tl))
        bot_w = float(np.linalg.norm(br - bl))
        left_h = float(np.linalg.norm(bl - tl))
        right_h = float(np.linalg.norm(br - tr))
        est_w = 0.5 * (top_w + bot_w)
        est_h = 0.5 * (left_h + right_h)
        if est_h < 1e-3 or not (0.45 <= est_w / est_h <= 2.2):
            continue
        return quad
    return None


def _edge_fallback_mask(bgr_small: np.ndarray) -> np.ndarray | None:
    lab = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2LAB)
    edges = np.zeros(lab.shape[:2], dtype=np.uint8)
    for ch in range(3):
        blur = cv2.GaussianBlur(lab[:, :, ch], (5, 5), 0)
        edges = cv2.bitwise_or(edges, cv2.Canny(blur, 40, 120))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    h, w = lab.shape[:2]
    if cv2.contourArea(largest) / float(h * w) < 0.08:
        return None
    out = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(out, [largest], -1, 255, thickness=-1)
    return out


def _ink_mask_for_skew(gray: np.ndarray, max_dim: int, mask: np.ndarray | None = None) -> np.ndarray:
    h, w = gray.shape
    scale = min(1.0, max_dim / float(max(h, w)))
    wh, ww = max(1, int(h * scale)), max(1, int(w * scale))
    work = cv2.resize(gray, (ww, wh), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
    k = _odd_int(min(work.shape) * 0.025, 9, 21)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    blackhat = cv2.morphologyEx(work, cv2.MORPH_BLACKHAT, kernel)
    if mask is not None:
        mask_work = cv2.resize(mask, (ww, wh), interpolation=cv2.INTER_NEAREST) if scale < 1.0 else mask
        erode_k = _odd_int(min(work.shape) * 0.02, 5, 19)
        eroded = cv2.erode(mask_work, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_k, erode_k)))
        blackhat = np.where(eroded > 0, blackhat, np.uint8(0))
    otsu_val, _ = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = max(16.0, float(otsu_val))
    ink = (blackhat > thresh).astype(np.uint8)
    # Pad inside diagonal square canvas so rotation never clips text lines
    diag = int(math.ceil(math.hypot(*ink.shape)))
    pad_y = (diag - ink.shape[0]) // 2
    pad_x = (diag - ink.shape[1]) // 2
    canvas = np.zeros((diag, diag), dtype=np.uint8)
    canvas[pad_y : pad_y + ink.shape[0], pad_x : pad_x + ink.shape[1]] = ink
    return canvas


def estimate_skew_angle(gray: np.ndarray, max_angle_deg: float = 80.0, mask: np.ndarray | None = None) -> tuple[float, float]:
    """Estimate correction angle (OpenCV CCW degrees) to level text lines horizontally."""
    coarse_canvas = _ink_mask_for_skew(gray, max_dim=400, mask=mask)
    if int(coarse_canvas.sum()) < 20:
        return 0.0, 1.0

    ch, cw = coarse_canvas.shape
    c_center = (cw * 0.5, ch * 0.5)
    half_steps = max(1, int(max_angle_deg // 4.0))
    coarse_angles = np.arange(-half_steps * 4.0, half_steps * 4.0 + 0.01, 4.0)
    coarse_scores: list[float] = []
    for ang in coarse_angles:
        M = cv2.getRotationMatrix2D(c_center, float(ang), 1.0)
        rot = cv2.warpAffine(coarse_canvas, M, (cw, ch), flags=cv2.INTER_NEAREST, borderValue=0)
        row_sum = rot.sum(axis=1, dtype=np.int32)
        coarse_scores.append(float(np.sum(np.diff(row_sum).astype(np.float64) ** 2)))

    best_coarse_idx = int(np.argmax(coarse_scores))
    best_coarse = float(coarse_angles[best_coarse_idx])
    median_score = float(np.median(coarse_scores)) if coarse_scores else 1.0

    fine_canvas = _ink_mask_for_skew(gray, max_dim=700, mask=mask)
    fh, fw = fine_canvas.shape
    f_center = (fw * 0.5, fh * 0.5)
    fine_lo = max(-max_angle_deg, best_coarse - 4.0)
    fine_hi = min(max_angle_deg, best_coarse + 4.0)
    fine_angles = np.arange(fine_lo, fine_hi + 0.001, 0.25)

    best_angle = best_coarse
    best_fine_score = -1.0
    for ang in fine_angles:
        M = cv2.getRotationMatrix2D(f_center, float(ang), 1.0)
        rot = cv2.warpAffine(fine_canvas, M, (fw, fh), flags=cv2.INTER_NEAREST, borderValue=0)
        row_sum = rot.sum(axis=1, dtype=np.int32)
        score = float(np.sum(np.diff(row_sum).astype(np.float64) ** 2))
        if score > best_fine_score:
            best_fine_score = score
            best_angle = float(ang)

    zero_row_sum = fine_canvas.sum(axis=1, dtype=np.int32)
    fine_zero_score = float(np.sum(np.diff(zero_row_sum).astype(np.float64) ** 2))
    peak_ratio = float(coarse_scores[best_coarse_idx] / max(median_score, 1e-6))
    # Avoid spurious flips only when fine-resolution 0 deg is tied with the best candidate
    if abs(best_angle) > 0.5 and fine_zero_score > 0.98 * best_fine_score:
        return 0.0, 1.0
    return float(best_angle), peak_ratio


def _rotate_expand_gray(gray: np.ndarray, angle_deg: float, border_val: int) -> np.ndarray:
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, 1.0)
    cos_a = abs(M[0, 0])
    sin_a = abs(M[0, 1])
    new_w = int(math.ceil(h * sin_a + w * cos_a))
    new_h = int(math.ceil(h * cos_a + w * sin_a))
    M[0, 2] += (new_w * 0.5) - (w * 0.5)
    M[1, 2] += (new_h * 0.5) - (h * 0.5)
    return cv2.warpAffine(gray, M, (new_w, new_h), flags=cv2.INTER_CUBIC, borderValue=border_val)


def _clamp_max_dim(gray: np.ndarray, max_dim: int) -> np.ndarray:
    h, w = gray.shape
    longest = max(h, w)
    if longest <= max_dim:
        return gray
    scale = max_dim / float(longest)
    return cv2.resize(gray, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)


def rectify_page(
    bgr: np.ndarray,
    luminance_y: np.ndarray,
    paper_cue: np.ndarray,
    max_output_dim: int = 2400,
    skew_threshold_deg: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Localize page ROI, perform quad perspective warp or masked crop fallback, and deskew."""
    h, w = luminance_y.shape
    work_scale = min(1.0, 800.0 / float(max(h, w)))
    wh, ww = max(1, int(round(h * work_scale))), max(1, int(round(w * work_scale)))
    cue_u8 = np.clip(paper_cue * 255.0, 0, 255).astype(np.uint8)
    cue_small = cv2.resize(cue_u8, (ww, wh), interpolation=cv2.INTER_AREA) if work_scale < 1.0 else cue_u8
    bgr_small = cv2.resize(bgr, (ww, wh), interpolation=cv2.INTER_AREA) if work_scale < 1.0 else bgr

    _, otsu = cv2.threshold(cue_small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k_close = _odd_int(min(wh, ww) * 0.03, 9, 25)
    k_open = _odd_int(min(wh, ww) * 0.01, 3, 9)
    closed = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)))
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)))

    cand1_mask = _find_best_component_mask(opened, min_area_ratio=0.08)
    cand1_ratio = float(np.count_nonzero(cand1_mask)) / float(wh * ww) if cand1_mask is not None else 0.0
    off_center = False
    if cand1_mask is not None:
        ys_c, xs_c = np.where(cand1_mask > 0)
        off_center = abs(float(xs_c.mean()) / ww - 0.5) > 0.20 or abs(float(ys_c.mean()) / wh - 0.5) > 0.20

    if cand1_mask is None or cand1_ratio < 0.16 or (off_center and cand1_ratio < 0.30):
        edge_mask = _edge_fallback_mask(bgr_small)
        if edge_mask is not None:
            edge_ratio = float(np.count_nonzero(edge_mask)) / float(wh * ww)
            if 0.10 <= edge_ratio <= 0.80:
                cand1_mask = edge_mask

    quad_small = _validate_quad(cand1_mask) if cand1_mask is not None else None

    if cand1_mask is not None:
        full_mask = cv2.resize(cand1_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        full_mask = np.full((h, w), 255, dtype=np.uint8)

    applied_rot = 0.0
    detected_skew = 0.0
    quad_area_ratio = 1.0

    if quad_small is not None:
        quad_full = quad_small / float(work_scale)
        quad_area_ratio = float(cv2.contourArea(quad_full) / float(h * w))
        tl, tr, br, bl = quad_full
        out_w = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
        out_h = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
        if max(out_w, out_h) > max_output_dim:
            s = max_output_dim / float(max(out_w, out_h))
            out_w, out_h = max(1, int(round(out_w * s))), max(1, int(round(out_h * s)))
        dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
        M_warp = cv2.getPerspectiveTransform(quad_full, dst)
        rect_y = cv2.warpPerspective(luminance_y, M_warp, (out_w, out_h), flags=cv2.INTER_CUBIC, borderValue=255)
        geo_mode = "perspective_warp"

        detected_skew, peak_ratio = estimate_skew_angle(rect_y, max_angle_deg=15.0)
        if abs(detected_skew) > skew_threshold_deg and peak_ratio >= 1.35:
            rect_y = _rotate_expand_gray(rect_y, detected_skew, border_val=int(np.percentile(rect_y, 75)))
            applied_rot = detected_skew
    elif cand1_mask is not None and 0.08 <= (np.count_nonzero(full_mask) / float(h * w)) <= 0.96:
        dil_k = _odd_int(min(h, w) * 0.006, 3, 21)
        dil_mask = cv2.dilate(full_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k)))
        paper_pixels = luminance_y[full_mask > 0]
        median_bg = int(np.median(paper_pixels)) if paper_pixels.size else 235
        masked_y = np.where(dil_mask > 0, luminance_y, np.uint8(median_bg))

        ys, xs = np.where(dil_mask > 0)
        pad_y, pad_x = int(0.02 * h), int(0.02 * w)
        y0, y1 = max(0, int(ys.min()) - pad_y), min(h, int(ys.max()) + pad_y + 1)
        x0, x1 = max(0, int(xs.min()) - pad_x), min(w, int(xs.max()) + pad_x + 1)
        rect_y = masked_y[y0:y1, x0:x1]
        crop_mask = full_mask[y0:y1, x0:x1]
        geo_mode = "masked_bbox_crop"
        quad_area_ratio = float(np.count_nonzero(full_mask) / float(h * w))

        detected_skew, peak_ratio = estimate_skew_angle(rect_y, max_angle_deg=60.0, mask=crop_mask)
        min_ratio = 2.6 if abs(detected_skew) > 25.0 else 1.35
        if abs(detected_skew) > skew_threshold_deg and peak_ratio >= min_ratio:
            rect_y = _rotate_expand_gray(rect_y, detected_skew, border_val=median_bg)
            applied_rot = detected_skew
    else:
        rect_y = luminance_y.copy()
        geo_mode = "full_frame"
        detected_skew, peak_ratio = estimate_skew_angle(rect_y, max_angle_deg=60.0)
        min_ratio = 2.6 if abs(detected_skew) > 25.0 else 1.35
        if abs(detected_skew) > skew_threshold_deg and peak_ratio >= min_ratio:
            rect_y = _rotate_expand_gray(rect_y, detected_skew, border_val=int(np.percentile(rect_y, 75)))
            applied_rot = detected_skew

    rect_y = _clamp_max_dim(rect_y, max_output_dim)
    return rect_y, full_mask, {
        "geometry_mode": geo_mode,
        "quad_area_ratio": round(quad_area_ratio, 4),
        "detected_skew_deg": round(float(detected_skew), 3),
        "applied_rotation_deg": round(float(applied_rot), 3),
    }
