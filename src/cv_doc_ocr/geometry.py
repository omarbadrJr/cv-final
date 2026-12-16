"""Stages 1 & 2: Color-space paper cue, multi-evidence segmentation, perspective validation, deskew, and curvature handling."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree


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


def _text_ink_mask(gray_u8: np.ndarray, surf_cue: np.ndarray | None = None) -> np.ndarray:
    """Extract character-scale dark foreground ink components while suppressing long lines and large clutter."""
    h, w = gray_u8.shape
    if h < 12 or w < 12:
        return np.zeros((h, w), dtype=np.uint8)
    k = _odd_int(min(h, w) * 0.022, 9, 19)
    bh = cv2.morphologyEx(gray_u8, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    otsu_t, _ = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    raw = (bh > max(18.0, float(otsu_t))).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(raw, connectivity=8)

    out = np.zeros((h, w), dtype=np.uint8)
    max_dim_c = min(h, w) * 0.08
    max_area_c = 0.0045 * float(h * w)
    for idx in range(1, num_labels):
        ar = float(stats[idx, cv2.CC_STAT_AREA])
        bw_c = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh_c = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if ar < 4.0 or ar > max_area_c or bw_c > max_dim_c or bh_c > max_dim_c:
            continue
        if max(bw_c, bh_c) / max(1, min(bw_c, bh_c)) > 5.5:
            continue
        if surf_cue is not None:
            cx = min(w - 1, max(0, int(round(centroids[idx][0]))))
            cy = min(h - 1, max(0, int(round(centroids[idx][1]))))
            if surf_cue[cy, cx] < 0.42:
                continue
        out[labels == idx] = 255
    return out


def _clean_components(bin_img: np.ndarray, wh: int, ww: int, k_close: int = 7, k_open: int = 5) -> list[np.ndarray]:
    """Extract hole-filled candidate page components within a valid area range."""
    cl = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)))
    op = cv2.morphologyEx(cl, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(op, connectivity=8)
    total = float(wh * ww)
    out: list[np.ndarray] = []
    for idx in range(1, num_labels):
        ar = float(stats[idx, cv2.CC_STAT_AREA]) / max(total, 1.0)
        if 0.08 <= ar <= 0.94:
            comp = np.where(labels == idx, np.uint8(255), np.uint8(0))
            cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                filled = np.zeros_like(comp)
                cv2.drawContours(filled, [max(cnts, key=cv2.contourArea)], -1, 255, thickness=-1)
                out.append(filled)
    return out


def _detect_document_mask(
    bgr: np.ndarray,
    paper_cue: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, dict[str, Any]]:
    """Multi-evidence classical document detector separating paper from scanner hardware & background."""
    h, w = paper_cue.shape
    scale = min(1.0, 640.0 / float(max(h, w)))
    wh, ww = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    small = cv2.resize(bgr, (ww, wh), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
    cue_u8_full = np.clip(paper_cue * 255.0, 0, 255).astype(np.uint8)
    cue_u8 = cv2.resize(cue_u8_full, (ww, wh), interpolation=cv2.INTER_AREA) if scale < 1.0 else cue_u8_full

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    k_txt = _odd_int(min(wh, ww) * 0.022, 9, 17)
    l_surf = cv2.morphologyEx(lab[:, :, 0], cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_txt, k_txt)))
    a_surf = cv2.medianBlur(lab[:, :, 1], 7)
    b_surf = cv2.medianBlur(lab[:, :, 2], 7)
    closed_lab = cv2.merge([l_surf, a_surf, b_surf])

    chroma_surf = np.hypot(a_surf.astype(np.float32) - 128.0, b_surf.astype(np.float32) - 128.0) / 128.0
    surf_cue = np.clip(0.65 * (l_surf.astype(np.float32) / 255.0) + 0.35 * (1.0 - np.clip(chroma_surf, 0.0, 1.0)), 0.0, 1.0)

    ink_bin = _text_ink_mask(lab[:, :, 0], surf_cue=surf_cue)
    ink_blur = cv2.GaussianBlur(ink_bin.astype(np.float32) / 255.0, (0, 0), sigmaX=max(12.0, min(wh, ww) * 0.04))
    if float(ink_blur.max()) > 1e-4:
        ink_blur /= float(ink_blur.max())

    yy, xx = np.mgrid[0:wh, 0:ww]
    prior = np.clip(1.0 - 0.8 * np.hypot((xx - ww * 0.5) / max(ww, 1), (yy - wh * 0.5) / max(wh, 1)), 0.25, 1.0).astype(
        np.float32
    )
    seed_score = surf_cue * prior * (0.60 + 0.40 * ink_blur)
    seed_mask = seed_score >= np.percentile(seed_score, 78)

    lp = float(np.median(l_surf[seed_mask]))
    ap = float(np.median(a_surf[seed_mask]))
    bp = float(np.median(b_surf[seed_mask]))

    sig_l_ti = max(24.0, 1.4826 * float(np.median(np.abs(l_surf[seed_mask].astype(np.float32) - lp))) * 2.5)
    sig_l_sh = max(48.0, sig_l_ti * 1.75)
    sig_a = max(7.5, 1.4826 * float(np.median(np.abs(a_surf[seed_mask].astype(np.float32) - ap))) * 2.5)
    sig_b_w = max(8.5, 1.4826 * float(np.median(np.abs(b_surf[seed_mask].astype(np.float32) - bp))) * 2.5)
    sig_b_c = max(16.0, sig_b_w * 1.8)

    l_f = l_surf.astype(np.float32)
    dl_ti = np.maximum(0.0, lp - l_f) / sig_l_ti
    dl_sh = np.maximum(0.0, lp - l_f) / sig_l_sh
    dl_br = np.maximum(0.0, l_f - lp) / max(sig_l_ti * 1.8, 38.0)
    da = (a_surf.astype(np.float32) - ap) / sig_a
    db_raw = b_surf.astype(np.float32) - bp
    db = np.where(db_raw < 0.0, db_raw / sig_b_c, db_raw / sig_b_w)

    paper_sim_ti = np.exp(-0.5 * (dl_ti**2 + dl_br**2 + 1.4 * da**2 + 1.4 * db**2)).astype(np.float32)
    paper_sim = np.exp(-0.5 * (dl_sh**2 + dl_br**2 + 1.4 * da**2 + 1.4 * db**2)).astype(np.float32)

    smooth_lab = cv2.bilateralFilter(closed_lab, d=7, sigmaColor=25, sigmaSpace=25)
    grad_sq = np.zeros((wh, ww), dtype=np.float32)
    edges_all = np.zeros((wh, ww), dtype=np.uint8)
    for ch_i, w_ch in ((0, 1.0), (1, 1.5), (2, 1.5)):
        gx = cv2.Sobel(smooth_lab[:, :, ch_i], cv2.CV_32F, 1, 0, ksize=3) / 4.0
        gy = cv2.Sobel(smooth_lab[:, :, ch_i], cv2.CV_32F, 0, 1, ksize=3) / 4.0
        grad_sq += (w_ch**2) * (gx * gx + gy * gy)
        edges_all = cv2.bitwise_or(edges_all, cv2.Canny(smooth_lab[:, :, ch_i], 28, 85))
    lab_grad = np.sqrt(grad_sq)

    border_mask = np.zeros((wh, ww), dtype=np.uint8)
    border_mask[:4, :] = 255
    border_mask[-4:, :] = 255
    border_mask[:, :4] = 255
    border_mask[:, -4:] = 255

    candidates: list[tuple[str, np.ndarray]] = []
    edge_bar = cv2.dilate(edges_all, np.ones((3, 3), np.uint8))

    otsu_t, _ = cv2.threshold(cue_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m_otsu = np.where(cue_u8 >= int(otsu_t), np.uint8(255), np.uint8(0))
    for m in _clean_components(m_otsu, wh, ww, k_close=9, k_open=5):
        candidates.append(("cue_otsu", m))
    for m in _clean_components(cv2.bitwise_and(m_otsu, cv2.bitwise_not(edge_bar)), wh, ww, k_close=5, k_open=5):
        candidates.append(("cue_otsu_ecut", cv2.dilate(m, np.ones((3, 3), np.uint8))))

    for mask_bin, name in ((np.where(paper_sim >= 0.36, np.uint8(255), np.uint8(0)), "lab_shadow"),
                           (np.where(paper_sim_ti >= 0.42, np.uint8(255), np.uint8(0)), "lab_tight")):
        for m in _clean_components(mask_bin, wh, ww, k_close=7, k_open=5):
            candidates.append((name, m))
        for m in _clean_components(cv2.bitwise_and(mask_bin, cv2.bitwise_not(edge_bar)), wh, ww, k_close=5, k_open=5):
            candidates.append((f"{name}_ecut", cv2.dilate(m, np.ones((3, 3), np.uint8))))

    e_closed = cv2.morphologyEx(edges_all, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cnts_list, _ = cv2.findContours(e_closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in sorted(cnts_list, key=cv2.contourArea, reverse=True)[:10]:
        ar = float(cv2.contourArea(cnt)) / float(max(wh * ww, 1))
        if 0.10 <= ar <= 0.88:
            filled = np.zeros((wh, ww), dtype=np.uint8)
            cv2.drawContours(filled, [cnt], -1, 255, thickness=-1)
            candidates.append(("edge_list", filled))

    gc_scale = min(1.0, 300.0 / float(max(wh, ww)))
    gh, gw = max(16, int(round(wh * gc_scale))), max(16, int(round(ww * gc_scale)))
    gc_mask = np.full((gh, gw), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_sim = cv2.resize(paper_sim, (gw, gh), interpolation=cv2.INTER_AREA)
    gc_seed = cv2.resize(seed_score, (gw, gh), interpolation=cv2.INTER_AREA)
    gc_mask[gc_sim >= 0.42] = cv2.GC_PR_FGD
    gc_mask[gc_seed >= np.percentile(gc_seed, 88)] = cv2.GC_FGD
    gc_mask[gc_sim < 0.12] = cv2.GC_BGD
    gc_mask[:3, :] = cv2.GC_BGD
    gc_mask[-3:, :] = cv2.GC_BGD
    gc_mask[:, :3] = cv2.GC_BGD
    gc_mask[:, -3:] = cv2.GC_BGD
    if np.any(gc_mask == cv2.GC_FGD) and np.any(gc_mask == cv2.GC_BGD):
        try:
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            cv2.grabCut(
                cv2.resize(small, (gw, gh), interpolation=cv2.INTER_AREA),
                gc_mask,
                None,
                bgd_model,
                fgd_model,
                3,
                cv2.GC_INIT_WITH_MASK,
            )
            fg_bin = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), np.uint8(255), np.uint8(0))
            fg_up = cv2.resize(fg_bin, (ww, wh), interpolation=cv2.INTER_NEAREST)
            for m in _clean_components(fg_up, wh, ww, k_close=7, k_open=5):
                candidates.append(("grabcut", m))
        except cv2.error:
            pass

    total_ink = float(np.count_nonzero(ink_bin))
    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    best_score = -1e9
    best_name = "none"
    best_mask: np.ndarray | None = None
    best_meta: dict[str, float] = {}

    for name, m in candidates:
        area_px = float(np.count_nonzero(m))
        area_ratio = area_px / float(max(wh * ww, 1))
        if not (0.08 <= area_ratio <= 0.94):
            continue
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        hull_area = float(cv2.contourArea(cv2.convexHull(c)))
        solidity = area_px / max(hull_area, 1.0)
        ink_cap = float(np.count_nonzero(cv2.bitwise_and(ink_bin, m))) / max(total_ink, 1.0) if total_ink >= 40.0 else 1.0
        purity = float(paper_sim[m > 0].mean())
        non_paper = float((paper_sim[m > 0] < 0.22).mean())

        in_ring = cv2.subtract(m, cv2.erode(m, k_ring))
        out_ring = cv2.subtract(cv2.dilate(m, k_ring), m)
        in_sim = float(paper_sim[in_ring > 0].mean()) if np.any(in_ring > 0) else purity
        out_sim = float(paper_sim[out_ring > 0].mean()) if np.any(out_ring > 0) else 0.0
        sim_jump = max(0.0, in_sim - out_sim)

        perim = cv2.subtract(m, cv2.erode(m, np.ones((3, 3), np.uint8)))
        eband = cv2.bitwise_and(cv2.dilate(perim, np.ones((5, 5), np.uint8)), cv2.bitwise_not(border_mask))
        grad_edge = float(lab_grad[eband > 0].mean()) if np.any(eband > 0) else 0.0
        grad_norm = min(1.0, grad_edge / 35.0)
        border_touch = float(np.count_nonzero(cv2.bitwise_and(perim, border_mask))) / max(float(np.count_nonzero(perim)), 1.0)

        ys, xs = np.where(m > 0)
        dist = math.hypot(float(xs.mean()) / max(ww, 1) - 0.5, float(ys.mean()) / max(wh, 1) - 0.5)
        center_prior = max(0.3, 1.0 - 0.8 * dist)
        sprawl = 1.5 * max(0.0, area_ratio - 0.72) if border_touch > 0.25 else 0.0

        score = (
            3.2 * ink_cap
            + 1.2 * purity
            + 1.2 * sim_jump
            + 1.2 * grad_norm
            + 1.0 * solidity
            + 0.35 * center_prior
            - 2.0 * non_paper
            - 2.2 * max(0.0, border_touch - 0.18)
            - sprawl
        )
        if score > best_score:
            best_score = score
            best_name = name
            best_mask = m
            best_meta = {
                "score": score,
                "area_ratio": area_ratio,
                "solidity": solidity,
                "ink_cap": ink_cap,
                "purity": purity,
                "sim_jump": sim_jump,
                "grad_norm": grad_norm,
                "border_touch": border_touch,
            }

    if best_mask is None:
        return None, lab_grad, ink_bin, {
            "detection_method": "none",
            "boundary_status": "fallback_full_frame",
            "boundary_confidence": 0.0,
            "detection_reason": "no_valid_candidate_component",
            "work_scale": scale,
        }

    if best_meta["sim_jump"] < 0.08 and best_meta["grad_norm"] < 0.20:
        return None, lab_grad, ink_bin, {
            "detection_method": best_name,
            "boundary_status": "fallback_full_frame",
            "boundary_confidence": 0.0,
            "detection_reason": f"rejected_low_contrast(jump={best_meta['sim_jump']:.2f},grad={best_meta['grad_norm']:.2f})",
            "work_scale": scale,
        }

    # Normalized confidence in [0, 1] reflecting contrast jump, edge gradient, purity, and solidity
    conf = float(
        np.clip(
            0.30 * best_meta["ink_cap"]
            + 0.25 * min(1.0, best_meta["sim_jump"] / 0.55)
            + 0.20 * best_meta["grad_norm"]
            + 0.15 * best_meta["purity"]
            + 0.10 * best_meta["solidity"],
            0.0,
            1.0,
        )
    )
    return best_mask, lab_grad, ink_bin, {
        "detection_method": best_name,
        "boundary_status": "detected",
        "boundary_confidence": round(conf, 3),
        "detection_reason": "accepted_document_mask",
        "work_scale": scale,
    }


def _extract_and_validate_quad(
    mask: np.ndarray,
    lab_grad: np.ndarray,
    ink_bin: np.ndarray,
) -> tuple[np.ndarray | None, str]:
    """Propose and strictly validate a 4-corner planar page quad from mask contours and edge gradients."""
    h, w = mask.shape
    img_area = float(h * w)
    mask_area = float(np.count_nonzero(mask))
    if mask_area <= 0:
        return None, "empty_mask"

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, "no_contour"
    largest = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(largest)
    hull_area = float(cv2.contourArea(hull))
    solidity = mask_area / max(hull_area, 1.0)
    if solidity < 0.86:
        return None, f"low_solidity({solidity:.2f})"

    proposals: list[np.ndarray] = []
    peri_h = cv2.arcLength(hull, True)
    if peri_h > 0:
        for eps_frac in (0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05):
            approx = cv2.approxPolyDP(hull, eps_frac * peri_h, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                proposals.append(approx.reshape(4, 2))

    # Secondary proposal: robust Huber 4-line fit along minAreaRect sides
    pts_c = largest.reshape(-1, 2).astype(np.float32)
    box = order_quad_points(cv2.boxPoints(cv2.minAreaRect(largest)))
    box_edges = [(box[0], box[1]), (box[1], box[2]), (box[2], box[3]), (box[3], box[0])]
    edge_dists = []
    for p0, p1 in box_edges:
        vec = p1 - p0
        l2 = max(float(np.dot(vec, vec)), 1e-3)
        t = np.clip(((pts_c - p0) @ vec) / l2, 0.0, 1.0)
        edge_dists.append(np.linalg.norm(pts_c - (p0 + t[:, None] * vec[None, :]), axis=1))
    edge_mat = np.stack(edge_dists, axis=1)
    assign = np.argmin(edge_mat, axis=1)

    fitted_lines: list[tuple[float, float, float, float]] = []
    lines_ok = True
    for side_idx in range(4):
        sel = pts_c[assign == side_idx]
        if len(sel) < 8:
            lines_ok = False
            break
        d_sel = edge_mat[assign == side_idx, side_idx]
        sel = sel[d_sel <= np.percentile(d_sel, 80) + 1.0]
        if len(sel) < 6:
            lines_ok = False
            break
        vx, vy, x0, y0 = cv2.fitLine(sel, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
        fitted_lines.append((float(vx), float(vy), float(x0), float(y0)))

    if lines_ok and len(fitted_lines) == 4:
        corners: list[list[float]] = []
        for i in range(4):
            vx1, vy1, x1, y1 = fitted_lines[i]
            vx2, vy2, x2, y2 = fitted_lines[(i + 1) % 4]
            det = vx1 * (-vy2) - vy1 * (-vx2)
            if abs(det) < 1e-4:
                lines_ok = False
                break
            t1 = ((x2 - x1) * (-vy2) - (y2 - y1) * (-vx2)) / det
            corners.append([x1 + t1 * vx1, y1 + t1 * vy1])
        if lines_ok:
            c_arr = np.array(corners, dtype=np.float32)
            if (
                np.all(c_arr[:, 0] >= -w * 0.04)
                and np.all(c_arr[:, 0] <= w * 1.04)
                and np.all(c_arr[:, 1] >= -h * 0.04)
                and np.all(c_arr[:, 1] <= h * 1.04)
            ):
                c_arr[:, 0] = np.clip(c_arr[:, 0], 0.0, float(w - 1))
                c_arr[:, 1] = np.clip(c_arr[:, 1], 0.0, float(h - 1))
                if cv2.isContourConvex(c_arr.astype(np.int32)):
                    proposals.append(c_arr)

    best_score = -1e9
    best_quad: np.ndarray | None = None
    last_reason = "no_4pt_polygon"
    ink_in_mask = float(np.count_nonzero(cv2.bitwise_and(ink_bin, mask)))

    for raw_pts in proposals:
        quad = order_quad_points(raw_pts)
        quad_area = float(cv2.contourArea(quad))
        if not (0.10 * img_area <= quad_area <= 0.88 * img_area):
            last_reason = "area_out_of_range"
            continue
        angles = _quad_interior_angles(quad)
        if not angles or any(a < 55.0 or a > 125.0 for a in angles):
            last_reason = "bad_corner_angles"
            continue

        tl, tr, br, bl = quad
        top_w, bot_w = float(np.linalg.norm(tr - tl)), float(np.linalg.norm(br - bl))
        left_h, right_h = float(np.linalg.norm(bl - tl)), float(np.linalg.norm(br - tr))
        if min(top_w, bot_w) / max(top_w, bot_w, 1e-3) < 0.50 or min(left_h, right_h) / max(left_h, right_h, 1e-3) < 0.50:
            last_reason = "extreme_foreshortening"
            continue
        est_w, est_h = 0.5 * (top_w + bot_w), 0.5 * (left_h + right_h)
        if est_h < 1e-3 or not (0.45 <= est_w / est_h <= 2.25):
            last_reason = "bad_aspect_ratio"
            continue

        quad_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(quad_mask, quad.astype(np.int32), 255)
        inter_area = float(np.count_nonzero(cv2.bitwise_and(quad_mask, mask)))
        cov = inter_area / mask_area
        over = quad_area / mask_area
        if cov < 0.92 or over > 1.11:
            last_reason = f"mask_mismatch(cov={cov:.2f},over={over:.2f})"
            continue

        if ink_in_mask >= 30.0:
            ink_in_quad = float(np.count_nonzero(cv2.bitwise_and(ink_bin, quad_mask)))
            if ink_in_quad / ink_in_mask < 0.94:
                last_reason = "clips_text"
                continue

        # Planarity check: non-planar curved/folded pages bow away from straight quad edges
        min_dists = np.full(len(pts_c), 1e9, dtype=np.float32)
        q_edges = [(tl, tr), (tr, br), (br, bl), (bl, tl)]
        for p0, p1 in q_edges:
            vec = p1 - p0
            l2 = max(float(np.dot(vec, vec)), 1e-3)
            t = np.clip(((pts_c - p0) @ vec) / l2, 0.0, 1.0)
            min_dists = np.minimum(min_dists, np.linalg.norm(pts_c - (p0 + t[:, None] * vec[None, :]), axis=1))
        p90_bow = float(np.percentile(min_dists, 90)) / max(min(est_w, est_h), 1.0)
        if p90_bow > 0.019:
            last_reason = f"non_planar_bow({p90_bow:.3f})"
            continue

        # Border-hugging and real LAB edge gradient support check
        side_supports: list[float] = []
        border_sides = 0
        for p0, p1 in q_edges:
            ts = np.linspace(0.08, 0.92, 32)
            pts_e = p0[None, :] * (1.0 - ts[:, None]) + p1[None, :] * ts[:, None]
            xs_e = np.clip(np.round(pts_e[:, 0]).astype(int), 0, w - 1)
            ys_e = np.clip(np.round(pts_e[:, 1]).astype(int), 0, h - 1)
            on_border = (xs_e < 4) | (xs_e >= w - 4) | (ys_e < 4) | (ys_e >= h - 4)
            if float(on_border.mean()) > 0.70:
                border_sides += 1
                side_supports.append(0.35)
                continue
            vals = [
                float(lab_grad[max(0, y0 - 3) : min(h, y0 + 4), max(0, x0 - 3) : min(w, x0 + 4)].max())
                for x0, y0 in zip(xs_e[~on_border], ys_e[~on_border])
            ]
            side_supports.append(float(np.mean([v >= 16.0 for v in vals])) if vals else 0.0)

        if border_sides >= 3:
            last_reason = "hugs_image_border"
            continue
        mean_sup = float(np.mean(side_supports))
        if sum(s >= 0.45 for s in side_supports) < 3 or mean_sup < 0.48:
            last_reason = f"weak_edge_support(mean={mean_sup:.2f})"
            continue

        qscore = cov - 0.5 * abs(over - 1.0) + 0.5 * mean_sup - 2.0 * p90_bow
        if qscore > best_score:
            best_score = qscore
            best_quad = quad

    if best_quad is None:
        return None, last_reason
    return best_quad, "accepted"


def _ink_mask_for_skew(gray: np.ndarray, max_dim: int, mask: np.ndarray | None = None) -> np.ndarray:
    """Build text-filtered blackhat ink canvas padded onto a square diagonal buffer for rotation."""
    h, w = gray.shape
    scale = min(1.0, max_dim / float(max(h, w)))
    wh, ww = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    work = cv2.resize(gray, (ww, wh), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
    k = _odd_int(min(work.shape) * 0.025, 9, 21)
    blackhat = cv2.morphologyEx(work, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    if mask is not None:
        mask_work = cv2.resize(mask, (ww, wh), interpolation=cv2.INTER_NEAREST) if scale < 1.0 else mask
        erode_k = _odd_int(min(work.shape) * 0.022, 5, 21)
        eroded = cv2.erode(mask_work, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_k, erode_k)))
        blackhat = np.where(eroded > 0, blackhat, np.uint8(0))
    otsu_val, _ = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    raw = (blackhat > max(16.0, float(otsu_val))).astype(np.uint8)

    # Filter out long straight hardware/scanner/grout lines and large dark blotches
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    ink = np.zeros_like(raw)
    max_len = 0.25 * max(wh, ww)
    max_area = 0.012 * float(wh * ww)
    for idx in range(1, num_labels):
        ar = float(stats[idx, cv2.CC_STAT_AREA])
        bw_c = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh_c = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if ar < 3.0 or ar > max_area:
            continue
        if max(bw_c, bh_c) > max_len and max(bw_c, bh_c) / max(1, min(bw_c, bh_c)) > 4.0:
            continue
        ink[labels == idx] = 1
    if int(ink.sum()) < 20:
        ink = raw

    diag = int(math.ceil(math.hypot(*ink.shape)))
    pad_y = (diag - ink.shape[0]) // 2
    pad_x = (diag - ink.shape[1]) // 2
    canvas = np.zeros((diag, diag), dtype=np.uint8)
    canvas[pad_y : pad_y + ink.shape[0], pad_x : pad_x + ink.shape[1]] = ink
    return canvas


def _docstrum_orientation(gray: np.ndarray, mask: np.ndarray | None = None) -> tuple[float | None, float, int]:
    """Estimate dominant text-line angle (OpenCV CCW degrees) via Docstrum nearest-neighbor centroids."""
    h, w = gray.shape
    scale = min(1.0, 850.0 / float(max(h, w)))
    wh, ww = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    work = cv2.resize(gray, (ww, wh), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
    k = _odd_int(min(wh, ww) * 0.024, 9, 21)
    bh = cv2.morphologyEx(work, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    if mask is not None:
        mw = cv2.resize(mask, (ww, wh), interpolation=cv2.INTER_NEAREST)
        ek = _odd_int(min(wh, ww) * 0.025, 5, 25)
        mw = cv2.erode(mw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ek, ek)))
        bh = np.where(mw > 0, bh, np.uint8(0))
    otsu_t, _ = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    raw = (bh > max(18.0, float(otsu_t))).astype(np.uint8)

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(raw, connectivity=8)
    pts: list[np.ndarray] = []
    heights: list[int] = []
    max_dim_c = min(wh, ww) * 0.08
    for idx in range(1, num_labels):
        ar = float(stats[idx, cv2.CC_STAT_AREA])
        bw_c = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh_c = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if ar < 5.0 or ar > 0.005 * wh * ww or bw_c > max_dim_c or bh_c > max_dim_c:
            continue
        if max(bw_c, bh_c) / max(1, min(bw_c, bh_c)) > 5.0:
            continue
        pts.append(centroids[idx])
        heights.append(max(bw_c, bh_c))

    if len(pts) < 25:
        return None, 0.0, len(pts)

    pts_arr = np.asarray(pts, dtype=np.float32)
    med_h = float(np.median(heights))
    tree = cKDTree(pts_arr)
    dists, idxs = tree.query(pts_arr, k=min(4, len(pts_arr)))
    max_d = max(18.0, 2.5 * med_h)

    angles: list[float] = []
    for i in range(len(pts_arr)):
        for j in range(1, dists.shape[1]):
            d = float(dists[i, j])
            if d < 1.5 or d > max_d:
                continue
            dx, dy = pts_arr[idxs[i, j]] - pts_arr[i]
            ang = math.degrees(math.atan2(float(dy), float(dx)))
            if ang >= 90.0:
                ang -= 180.0
            if ang < -90.0:
                ang += 180.0
            angles.append(ang)

    if len(angles) < 30:
        return None, 0.0, len(pts)

    bins = np.linspace(-90.0, 90.0, 181)
    hist, _ = np.histogram(angles, bins=bins)
    kern = np.exp(-0.5 * (np.arange(-4, 5) / 1.5) ** 2)
    kern /= kern.sum()
    smooth = np.convolve(np.concatenate([hist[-4:], hist, hist[:4]]), kern, mode="valid")

    idx = int(np.argmax(smooth))
    y0, y1, y2 = float(smooth[(idx - 1) % 180]), float(smooth[idx]), float(smooth[(idx + 1) % 180])
    denom = y0 - 2.0 * y1 + y2
    delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-6 else 0.0
    peak_ang = -90.0 + idx + 0.5 + float(np.clip(delta, -0.5, 0.5))
    conf = float(y1 / max(float(np.median(smooth)), 1e-6))
    return round(peak_ang, 3), round(conf, 2), len(pts)


def _projection_score(canvas: np.ndarray, angle_deg: float) -> float:
    h, w = canvas.shape
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), float(angle_deg), 1.0)
    rot = cv2.warpAffine(canvas, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    row_sum = rot.sum(axis=1, dtype=np.int32)
    return float(np.sum(np.diff(row_sum).astype(np.float64) ** 2))


def estimate_verified_skew(
    gray: np.ndarray,
    max_angle_deg: float = 60.0,
    skew_threshold_deg: float = 0.5,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Estimate and cross-validate document skew using text-filtered projection profiles and Docstrum orientation."""
    coarse = _ink_mask_for_skew(gray, max_dim=400, mask=mask)
    if int(coarse.sum()) < 20:
        return {
            "estimated_angle_deg": 0.0,
            "applied_angle_deg": 0.0,
            "peak_ratio": 1.0,
            "docstrum_angle_deg": None,
            "accepted": False,
            "reason": "insufficient_ink",
        }

    half_steps = max(1, int(max_angle_deg // 4.0))
    coarse_angles = np.arange(-half_steps * 4.0, half_steps * 4.0 + 0.01, 4.0)
    coarse_scores = [_projection_score(coarse, float(ang)) for ang in coarse_angles]
    best_ci = int(np.argmax(coarse_scores))
    best_coarse = float(coarse_angles[best_ci])
    median_score = float(np.median(coarse_scores)) if coarse_scores else 1.0
    peak_ratio = float(coarse_scores[best_ci] / max(median_score, 1e-6))

    fine = _ink_mask_for_skew(gray, max_dim=700, mask=mask)
    fine_lo = max(-max_angle_deg, best_coarse - 4.0)
    fine_hi = min(max_angle_deg, best_coarse + 4.0)
    fine_angles = np.arange(fine_lo, fine_hi + 0.001, 0.25)

    best_angle = best_coarse
    best_fine_score = -1.0
    for ang in fine_angles:
        sc = _projection_score(fine, float(ang))
        if sc > best_fine_score:
            best_fine_score = sc
            best_angle = float(ang)

    zero_score = _projection_score(fine, 0.0)
    doc_ang, doc_conf, doc_n = _docstrum_orientation(gray, mask=mask)

    if abs(best_angle) <= skew_threshold_deg:
        return {
            "estimated_angle_deg": round(best_angle, 3),
            "applied_angle_deg": 0.0,
            "peak_ratio": round(peak_ratio, 3),
            "docstrum_angle_deg": doc_ang,
            "accepted": False,
            "reason": "below_threshold",
        }

    if zero_score > 0.98 * best_fine_score:
        return {
            "estimated_angle_deg": round(best_angle, 3),
            "applied_angle_deg": 0.0,
            "peak_ratio": round(peak_ratio, 3),
            "docstrum_angle_deg": doc_ang,
            "accepted": False,
            "reason": "rejected_no_projection_gain",
        }

    chosen_angle: float | None = None
    reason = "accepted_projection"
    min_ratio = 2.4 if abs(best_angle) > 25.0 else 1.35

    if doc_ang is not None and doc_conf >= 3.0 and doc_n >= 60:
        diff = min(abs(best_angle - doc_ang), abs(abs(best_angle - doc_ang) - 90.0))
        if diff > 5.0 and abs(best_angle) > 4.0:
            if abs(doc_ang) <= max_angle_deg:
                doc_score = _projection_score(fine, float(doc_ang))
                if abs(doc_ang) > skew_threshold_deg and doc_score > 1.15 * zero_score and doc_conf >= 4.0:
                    chosen_angle = float(doc_ang)
                    reason = "accepted_docstrum_override"
                else:
                    return {
                        "estimated_angle_deg": round(best_angle, 3),
                        "applied_angle_deg": 0.0,
                        "peak_ratio": round(peak_ratio, 3),
                        "docstrum_angle_deg": doc_ang,
                        "accepted": False,
                        "reason": f"rejected_docstrum_disagreement(doc={doc_ang:.1f})",
                    }
            else:
                return {
                    "estimated_angle_deg": round(best_angle, 3),
                    "applied_angle_deg": 0.0,
                    "peak_ratio": round(peak_ratio, 3),
                    "docstrum_angle_deg": doc_ang,
                    "accepted": False,
                    "reason": f"rejected_docstrum_disagreement(doc={doc_ang:.1f})",
                }
        elif diff <= 3.5 and peak_ratio >= 1.35:
            chosen_angle = float(best_angle)
            reason = "accepted_consensus"

    if chosen_angle is None:
        if peak_ratio < min_ratio:
            return {
                "estimated_angle_deg": round(best_angle, 3),
                "applied_angle_deg": 0.0,
                "peak_ratio": round(peak_ratio, 3),
                "docstrum_angle_deg": doc_ang,
                "accepted": False,
                "reason": f"rejected_low_peak_ratio({peak_ratio:.2f})",
            }
        chosen_angle = float(best_angle)

    # Final verification: confirm the chosen angle strictly sharpens horizontal text lines over 0 deg
    post_score = _projection_score(fine, chosen_angle)
    if post_score <= 1.02 * zero_score:
        return {
            "estimated_angle_deg": round(best_angle, 3),
            "applied_angle_deg": 0.0,
            "peak_ratio": round(peak_ratio, 3),
            "docstrum_angle_deg": doc_ang,
            "accepted": False,
            "reason": "rejected_worse_alignment",
        }

    return {
        "estimated_angle_deg": round(best_angle, 3),
        "applied_angle_deg": round(chosen_angle, 3),
        "peak_ratio": round(peak_ratio, 3),
        "docstrum_angle_deg": doc_ang,
        "accepted": True,
        "reason": reason,
    }


def estimate_skew_angle(gray: np.ndarray, max_angle_deg: float = 80.0, mask: np.ndarray | None = None) -> tuple[float, float]:
    """Estimate correction angle (OpenCV CCW degrees) to level text lines horizontally."""
    res = estimate_verified_skew(gray, max_angle_deg=max_angle_deg, skew_threshold_deg=0.5, mask=mask)
    return float(res["estimated_angle_deg"] if abs(res["applied_angle_deg"]) == 0.0 and res["reason"] == "below_threshold" else res["applied_angle_deg"] or res["estimated_angle_deg"]), float(res["peak_ratio"])


def dewarp_curved_page(gray: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Independent classical curvature correction via quadratic baseline fitting and guarded vertical remap."""
    h, w = gray.shape
    if h < 120 or w < 120:
        return gray, {
            "curvature_attempted": False,
            "curvature_applied": False,
            "curvature_lines": 0,
            "curvature_reason": "image_too_small",
        }

    scale = min(1.0, 900.0 / float(max(h, w)))
    wh, ww = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    work = cv2.resize(gray, (ww, wh), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
    k = _odd_int(min(wh, ww) * 0.022, 9, 19)
    bh = cv2.morphologyEx(work, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    if mask is not None:
        mw = cv2.resize(mask, (ww, wh), interpolation=cv2.INTER_NEAREST)
        ek = _odd_int(min(wh, ww) * 0.025, 5, 25)
        mw = cv2.erode(mw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ek, ek)))
        bh = np.where(mw > 0, bh, np.uint8(0))

    otsu_t, _ = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = (bh > max(18.0, float(otsu_t))).astype(np.uint8) * 255
    dk_w = _odd_int(ww * 0.028, 11, 27)
    lines_bin = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (dk_w, 3)))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(lines_bin, connectivity=8)

    fits: list[tuple[float, np.ndarray, float]] = []
    for idx in range(1, num_labels):
        bw_c = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh_c = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if bw_c < 0.42 * ww or bh_c > 0.10 * wh or bw_c / max(1, bh_c) < 5.0:
            continue
        ys, xs = np.where(labels == idx)
        if xs.size < 80:
            continue
        x_min, x_max = int(xs.min()), int(xs.max())
        step = max(2, (x_max - x_min) // 40)
        bx: list[float] = []
        by: list[float] = []
        for x0 in range(x_min, x_max, step):
            sel = ys[(xs >= x0) & (xs < x0 + step)]
            if sel.size >= 3:
                bx.append(x0 + step * 0.5)
                by.append(float(np.median(sel)))
        if len(bx) < 12:
            continue
        bx_arr = np.asarray(bx, dtype=np.float64) / float(ww)
        by_arr = np.asarray(by, dtype=np.float64)
        coef = np.polyfit(bx_arr, by_arr, 2)
        resid = float(np.sqrt(np.mean((by_arr - np.polyval(coef, bx_arr)) ** 2)))
        if resid > max(3.5, bh_c * 0.18):
            continue
        span = float(bx_arr[-1] - bx_arr[0])
        sag_norm = float(coef[0]) * ((span * 0.5) ** 2) / float(wh)
        fits.append((float(np.mean(by_arr)) / float(wh), coef, sag_norm))

    if len(fits) < 5:
        return gray, {
            "curvature_attempted": False,
            "curvature_applied": False,
            "curvature_lines": len(fits),
            "curvature_reason": "insufficient_long_text_baselines",
        }

    sags = np.array([f[2] for f in fits], dtype=np.float64)
    med_sag = float(np.median(np.abs(sags)))
    if med_sag < 0.006:
        return gray, {
            "curvature_attempted": False,
            "curvature_applied": False,
            "curvature_lines": len(fits),
            "curvature_reason": f"negligible_curvature(sag={med_sag:.4f})",
        }

    med_signed = float(np.median(sags))
    sign_agree = float(np.mean(np.sign(sags) == np.sign(med_signed)))
    if sign_agree < 0.75:
        return gray, {
            "curvature_attempted": True,
            "curvature_applied": False,
            "curvature_lines": len(fits),
            "curvature_reason": f"inconsistent_baseline_curvature(agree={sign_agree:.2f})",
        }

    y_norms = np.array([f[0] for f in fits], dtype=np.float64)
    a_lin = np.polyfit(y_norms, np.array([f[1][0] / float(scale) for f in fits]), 1)
    b_lin = np.polyfit(y_norms, np.array([f[1][1] / float(scale) for f in fits]), 1)

    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)
    a_y = np.polyval(a_lin, yy).astype(np.float32)
    b_y = np.polyval(b_lin, yy).astype(np.float32)
    dy_field = a_y[:, None] * (xx * xx - 0.25)[None, :] + b_y[:, None] * (xx - 0.5)[None, :]

    if float(np.max(np.abs(np.gradient(dy_field, axis=0)))) > 0.28 or float(np.max(np.abs(dy_field))) > 0.15 * h:
        return gray, {
            "curvature_attempted": True,
            "curvature_applied": False,
            "curvature_lines": len(fits),
            "curvature_reason": "unsafe_warp_jacobian",
        }

    map_x = np.broadcast_to(np.arange(w, dtype=np.float32)[None, :], (h, w)).copy()
    map_y = np.arange(h, dtype=np.float32)[:, None] + dy_field
    dewarped = cv2.remap(gray, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return dewarped, {
        "curvature_attempted": True,
        "curvature_applied": True,
        "curvature_lines": len(fits),
        "curvature_reason": f"applied_baseline_remap(sag={med_sag:.4f})",
    }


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


def _draw_boundary_overlay(
    bgr: np.ndarray,
    full_mask: np.ndarray | None,
    quad_full: np.ndarray | None,
) -> np.ndarray:
    """Render detected document contour and ordered 4-corner quad overlay onto original BGR image."""
    overlay = bgr.copy()
    thick = max(3, int(round(min(bgr.shape[:2]) * 0.004)))
    if full_mask is not None and np.any(full_mask > 0):
        cnts, _ = cv2.findContours(full_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            cv2.drawContours(overlay, [max(cnts, key=cv2.contourArea)], -1, (0, 220, 80), thick)
    if quad_full is not None:
        pts = np.round(quad_full).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(overlay, [pts], True, (255, 190, 0), thick + 1)
        radius = max(7, thick * 2)
        for label, pt in zip(("TL", "TR", "BR", "BL"), quad_full):
            px, py = int(round(float(pt[0]))), int(round(float(pt[1])))
            cv2.circle(overlay, (px, py), radius, (0, 120, 255), -1)
            cv2.putText(
                overlay,
                label,
                (max(4, px + radius + 3), max(24, py - radius)),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.65, min(bgr.shape[:2]) / 1200.0),
                (0, 120, 255),
                max(2, thick - 1),
                cv2.LINE_AA,
            )
    return overlay


def rectify_page(
    bgr: np.ndarray,
    luminance_y: np.ndarray,
    paper_cue: np.ndarray,
    max_output_dim: int = 2400,
    skew_threshold_deg: float = 0.5,
    debug_stages: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Localize document paper, apply validated perspective warp or safe crop, deskew, and log all decisions."""
    h, w = luminance_y.shape
    mask_small, lab_grad, ink_bin, det_info = _detect_document_mask(bgr, paper_cue)
    work_scale = float(det_info["work_scale"])
    geo_log: list[str] = [
        f"detection: method={det_info['detection_method']}, status={det_info['boundary_status']}, "
        f"conf={det_info['boundary_confidence']:.3f} ({det_info['detection_reason']})"
    ]

    quad_small: np.ndarray | None = None
    persp_reason = "no_document_mask"
    if mask_small is not None:
        quad_small, persp_reason = _extract_and_validate_quad(mask_small, lab_grad, ink_bin)
        full_mask = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        full_mask = np.full((h, w), 255, dtype=np.uint8)

    quad_full: np.ndarray | None = (quad_small / work_scale) if quad_small is not None else None
    detected_corners = [[round(float(x), 1), round(float(y), 1)] for x, y in quad_full] if quad_full is not None else []
    geo_log.append(f"perspective: accepted={quad_full is not None}, reason={persp_reason}")

    mask_ratio = float(np.count_nonzero(full_mask)) / float(max(h * w, 1))
    curvature_info: dict[str, Any] = {
        "curvature_attempted": False,
        "curvature_applied": False,
        "curvature_lines": 0,
        "curvature_reason": "skipped_planar_perspective",
    }

    if quad_full is not None:
        quad_area_ratio = float(cv2.contourArea(quad_full) / float(max(h * w, 1)))
        tl, tr, br, bl = quad_full
        out_w = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
        out_h = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
        if max(out_w, out_h) > max_output_dim:
            s = max_output_dim / float(max(out_w, out_h))
            out_w, out_h = max(1, int(round(out_w * s))), max(1, int(round(out_h * s)))
        dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
        M_warp = cv2.getPerspectiveTransform(quad_full.astype(np.float32), dst)
        warped_y = cv2.warpPerspective(luminance_y, M_warp, (out_w, out_h), flags=cv2.INTER_CUBIC, borderValue=255)
        cropped_view = warped_y
        perspective_view = warped_y
        geo_mode = "perspective_warp"

        skew_info = estimate_verified_skew(warped_y, max_angle_deg=15.0, skew_threshold_deg=skew_threshold_deg)
        applied_rot = float(skew_info["applied_angle_deg"])
        rect_y = (
            _rotate_expand_gray(warped_y, applied_rot, border_val=int(np.percentile(warped_y, 75)))
            if abs(applied_rot) > 0.0
            else warped_y
        )
    elif mask_small is not None and 0.08 <= mask_ratio <= 0.96:
        dil_k = _odd_int(min(h, w) * 0.006, 3, 21)
        dil_mask = cv2.dilate(full_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k)))
        paper_pixels = luminance_y[full_mask > 0]
        median_bg = int(np.median(paper_pixels)) if paper_pixels.size else 235
        masked_y = np.where(dil_mask > 0, luminance_y, np.uint8(median_bg))

        ys, xs = np.where(dil_mask > 0)
        pad_y, pad_x = int(0.02 * h), int(0.02 * w)
        y0, y1 = max(0, int(ys.min()) - pad_y), min(h, int(ys.max()) + pad_y + 1)
        x0, x1 = max(0, int(xs.min()) - pad_x), min(w, int(xs.max()) + pad_x + 1)
        cropped_view = masked_y[y0:y1, x0:x1]
        crop_mask = full_mask[y0:y1, x0:x1]
        perspective_view = cropped_view
        geo_mode = "masked_bbox_crop"
        quad_area_ratio = mask_ratio

        skew_info = estimate_verified_skew(
            cropped_view,
            max_angle_deg=60.0,
            skew_threshold_deg=skew_threshold_deg,
            mask=crop_mask,
        )
        applied_rot = float(skew_info["applied_angle_deg"])
        if abs(applied_rot) > 0.0:
            rect_y = _rotate_expand_gray(cropped_view, applied_rot, border_val=median_bg)
            rot_mask = _rotate_expand_gray(crop_mask, applied_rot, border_val=0)
        else:
            rect_y = cropped_view
            rot_mask = crop_mask
        rect_y, curvature_info = dewarp_curved_page(rect_y, mask=rot_mask)
    else:
        cropped_view = luminance_y.copy()
        perspective_view = cropped_view
        geo_mode = "full_frame"
        quad_area_ratio = 1.0

        skew_info = estimate_verified_skew(cropped_view, max_angle_deg=60.0, skew_threshold_deg=skew_threshold_deg)
        applied_rot = float(skew_info["applied_angle_deg"])
        rect_y = (
            _rotate_expand_gray(cropped_view, applied_rot, border_val=int(np.percentile(cropped_view, 75)))
            if abs(applied_rot) > 0.0
            else cropped_view
        )
        rect_y, curvature_info = dewarp_curved_page(rect_y, mask=None)

    geo_log.append(
        f"deskew: est={skew_info['estimated_angle_deg']:+.2f} deg, docstrum={skew_info['docstrum_angle_deg']}, "
        f"applied={skew_info['applied_angle_deg']:+.2f} deg, accepted={skew_info['accepted']} ({skew_info['reason']})"
    )
    geo_log.append(
        f"curvature: attempted={curvature_info['curvature_attempted']}, applied={curvature_info['curvature_applied']}, "
        f"lines={curvature_info['curvature_lines']} ({curvature_info['curvature_reason']})"
    )

    rect_y = _clamp_max_dim(rect_y, max_output_dim)
    if debug_stages is not None:
        debug_stages.update(
            {
                "geo_original": bgr,
                "geo_boundary_overlay": _draw_boundary_overlay(bgr, full_mask if mask_small is not None else None, quad_full),
                "geo_mask": full_mask if mask_small is not None else np.zeros((h, w), dtype=np.uint8),
                "geo_cropped": _clamp_max_dim(cropped_view, max_output_dim),
                "geo_perspective": _clamp_max_dim(perspective_view, max_output_dim),
                "geo_deskewed": rect_y,
            }
        )

    return rect_y, full_mask, {
        "geometry_mode": geo_mode,
        "detection_method": det_info["detection_method"],
        "boundary_status": det_info["boundary_status"],
        "boundary_confidence": det_info["boundary_confidence"],
        "detection_reason": det_info["detection_reason"],
        "detected_corners": detected_corners,
        "perspective_accepted": quad_full is not None,
        "perspective_reason": persp_reason,
        "quad_area_ratio": round(quad_area_ratio, 4),
        "detected_skew_deg": float(skew_info["estimated_angle_deg"]),
        "estimated_rotation_deg": float(skew_info["estimated_angle_deg"]),
        "applied_rotation_deg": float(skew_info["applied_angle_deg"]),
        "docstrum_angle_deg": skew_info["docstrum_angle_deg"],
        "deskew_accepted": bool(skew_info["accepted"]),
        "deskew_reason": str(skew_info["reason"]),
        "curvature_attempted": bool(curvature_info["curvature_attempted"]),
        "curvature_applied": bool(curvature_info["curvature_applied"]),
        "curvature_reason": str(curvature_info["curvature_reason"]),
        "geometry_log": geo_log,
    }
