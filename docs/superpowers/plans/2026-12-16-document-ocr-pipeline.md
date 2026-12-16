# WarpDoc Classical CV Document Preprocessing, OCR Evaluation & Desktop GUI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a lean, symptom-gated classical Computer Vision (`OpenCV`, `NumPy`, `SciPy`) preprocessing pipeline, full 1,020-image Tesseract OCR evaluation on `WarpDoc/image/`, native PySide6 desktop GUI, and executed walkthrough Jupyter notebook.

**Architecture:** One linear 6-stage classical pipeline (`geometry` -> `frequency` -> `illumination` -> `denoise/sharpen` -> `binarization`) lives in 4 focused modules (`geometry.py`, `frequency.py`, `enhance.py`, `pipeline.py`) driven by a single flat `PipelineConfig` and returning one `PipelineResult`. A stratified 60-image ablation locks the winning illumination/output config before a resume-safe multiprocessed (`OMP_THREAD_LIMIT=1`) batch runner evaluates all 1,020 pages against `WarpDoc/digital/` ground truth and feeds a single-file PySide6 desktop app and an executed notebook.

**Tech Stack:** Python 3.12 (`uv`), `opencv-python-headless`, `numpy`, `scipy`, `Pillow`, `pytesseract` (Tesseract 5.5.4 `eng`), `rapidfuzz`, `matplotlib`, `PySide6`, `jupyter`/`nbconvert`, `pytest`.

**Spec:** `Computer Vision Final Project.pdf` + `/grill-me` decisions + Ponytail (`full`) lean-scope rules.

## Global Constraints

- **Python & Packaging:** Python 3.12 via `uv` (`.venv`), `pyproject.toml`, and exported `requirements.txt` for cross-platform macOS/Windows runs.
- **No Qt/OpenCV Conflict:** Install `opencv-python-headless` (never `opencv-python`) alongside `PySide6`.
- **Pure Classical Phase 2:** `geometry.py`, `frequency.py`, `enhance.py`, and `pipeline.py` use only `OpenCV`, `NumPy`, and `SciPy` — no ML models or Tesseract inside preprocessing.
- **Strict Dataset Separation:** Process all **1,020** real photos in `WarpDoc/image/` across all 6 categories (`curved`, `fold`, `incomplete`, `perspective`, `random`, `rotate`). Use `WarpDoc/digital/` **strictly** as evaluation OCR ground truth (never pipeline input). Leave `WarpDoc/digital_margin/` untouched and excluded.
- **Degradation-Alignment Rubric Rule:** Every default filter must match real WarpDoc degradations. Do NOT apply Salt & Pepper median filtering by default; 2D FFT notch filtering is symptom-gated (logged as skipped on WarpDoc, active on striped uploads).
- **Parallel OCR Hygiene:** Set `OMP_THREAD_LIMIT=1` in Tesseract subprocesses when using `ProcessPoolExecutor`.
- **Compact Outputs:** Save enhanced outputs as lossless 8-bit grayscale (`L`) or 1-bit (`1`) PNGs under `outputs/enhanced/<category>/<stem>.png`.
- **Deferred / Skipped Scope:** Technical Report PDF is deferred until after Tasks 1–5 are verified. GUI manual filter-override sliders/toggles are skipped (auto symptom-gated pipeline runs end-to-end).

## Review Focus

1. **Hidden OS files & mixed modes/EXIF:** `WarpDoc/image/` contains `.DS_Store`, `WarpDoc/image/random/0094.jpg` has EXIF orientation `6`, and 306 `WarpDoc/digital/` files are `L` or `CMYK` — `index_warpdoc` must skip non-images/margins and `load_image_bgr` must normalize EXIF and color modes cleanly. *(Pinned in Task 1)*
2. **Occluded, torn, dark-cover, or 45°-rotated pages & skew sign:** Naive quad detection clips `incomplete/0000.jpg` (hand + background sign), misses dark covers (`rotate/0140.jpg`), flips portrait pages on 45° tilts (`rotate/0000.jpg`), or doubles tilt if skew sign is inverted — `rectify_page` and `estimate_skew_angle` must guard quad coverage/angles, keep portrait orientation, mask clutter, and recover exact-sign skew. *(Pinned in Task 2)*
3. **FFT false triggers vs. real sinusoidal stripes:** Horizontal text lines create strong on-axis FFT streaks that must NOT trigger notch filtering on clean/WarpDoc pages, while off-axis sinusoidal stripes MUST be suppressed smoothly without ringing. *(Pinned in Task 2)*
4. **Empty / figure-only OCR outputs:** Diagram-heavy pages (`random/0000.jpg`) or blank uploads can yield empty reference or hypothesis strings — metrics must avoid `ZeroDivisionError`/`NaN`, and the GUI must show a clean empty-text state. *(Pinned in Tasks 3 and 5)*
5. **Corrupt uploads & rapid switches in PySide6 GUI:** Corrupt files must surface a non-blocking error banner, and loading a new image while `QThread` is busy must ignore stale results without freezing or crashing Qt. *(Pinned in Tasks 1 and 5)*

---

## File Structure

```text
Final-Project/
├── pyproject.toml                   # Python 3.12 (uv), deps, CLI entrypoints, pytest config
├── requirements.txt                 # Exported cross-platform deps
├── .gitignore
├── README.md
├── configs/
│   └── locked_config.json           # Winning PipelineConfig written by Task 3 ablation
├── src/cv_doc_ocr/
│   ├── __init__.py
│   ├── io_utils.py                  # Safe EXIF/CMYK loader, compact PNG writer, WarpDoc indexer & metadata audit
│   ├── geometry.py                  # Stage 1–2: YCrCb/LAB paper cue, quad warp/masked crop fallback, deskew
│   ├── frequency.py                 # Stage 3: 2D FFT peak detector, smooth Gaussian notch & homomorphic filter
│   ├── enhance.py                   # Stages 4–6: illumination, contrast, denoise/sharpen, Sauvola/Gaussian binarize
│   ├── pipeline.py                  # Flat PipelineConfig (JSON I/O), PipelineResult, run_pipeline()
│   ├── ocr.py                       # Tesseract wrapper (OMP_THREAD_LIMIT=1) & CER/WER/Word-F1 metrics
│   ├── eval.py                      # 60-image ablation, 1,020-image resume-safe batch, visuals & CLI
│   └── gui.py                       # Native PySide6 desktop app (QThread worker, Before/After, stages, copyable OCR)
├── notebooks/
│   └── walkthrough.ipynb            # Executed Phase 1–4 walkthrough notebook
└── tests/
    ├── conftest.py                  # Synthetic degraded book-page generators
    ├── test_io.py
    ├── test_pipeline.py
    ├── test_ocr_and_eval.py
    └── test_gui.py
```

---

### Task 1: Environment, Safe I/O & Phase 1 Dataset Metadata Audit

**Files:**
- Create: `pyproject.toml`, `requirements.txt`
- Modify: `.gitignore`
- Create: `src/cv_doc_ocr/__init__.py`, `src/cv_doc_ocr/io_utils.py`
- Test: `tests/test_io.py`

**Interfaces:**
- Consumes: `WarpDoc/image/<category>/*.jpg`, `WarpDoc/digital/<category>/*.jpg`
- Produces in `cv_doc_ocr.io_utils`:
  - `WARPDOC_CATEGORIES: tuple[str, ...] = ("curved", "fold", "incomplete", "perspective", "random", "rotate")`
  - `DocumentRecord(category: str, stem: str, image_path: Path, digital_path: Path)`
  - `load_image_bgr(path: Path) -> np.ndarray`
  - `save_compact_output(image: np.ndarray, path: Path, is_binary: bool = False) -> Path`
  - `index_warpdoc(warpdoc_root: Path) -> list[DocumentRecord]`
  - `audit_metadata(records: list[DocumentRecord], output_dir: Path, max_workers: int = 8) -> dict`

- [ ] **Step 1: Create `pyproject.toml`, update `.gitignore`, sync Python 3.12 env**

Create `pyproject.toml` with `requires-python = ">=3.12,<3.13"`, `src`-layout package `cv_doc_ocr`, dependencies `opencv-python-headless>=4.10`, `numpy>=2.0`, `scipy>=1.14`, `pillow>=10.4`, `pytesseract>=0.3.13`, `rapidfuzz>=3.9`, `matplotlib>=3.9`, `PySide6>=6.7`, `jupyter>=1.1`, `nbconvert>=7.16`, `ipykernel>=6.29`, dev dependency `pytest>=8.3`, and `[project.scripts]` (`cv-eval = "cv_doc_ocr.eval:main"`, `cv-gui = "cv_doc_ocr.gui:main"`). Update `.gitignore` to ignore `.venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `outputs/`, `.ipynb_checkpoints/`. Run `uv sync --python 3.12` and `uv export --no-hashes --no-dev -o requirements.txt`.

Verify: `uv run python -c "import cv2, numpy, scipy, PIL, pytesseract, rapidfuzz, matplotlib, PySide6; print(cv2.__version__, PySide6.__version__)"` exits 0 with no Qt plugin warnings.

- [ ] **Step 2: Write failing tests in `tests/test_io.py`**

```python
from pathlib import Path
import numpy as np
import pytest
from PIL import Image

from cv_doc_ocr.io_utils import audit_metadata, index_warpdoc, load_image_bgr, save_compact_output

WARPDOC_ROOT = Path(__file__).resolve().parents[1] / "WarpDoc"


def test_index_warpdoc_skips_ds_store_and_digital_margin():
    records = index_warpdoc(WARPDOC_ROOT)
    assert len(records) == 1020
    assert {r.category for r in records} == {"curved", "fold", "incomplete", "perspective", "random", "rotate"}
    assert all("digital_margin" not in str(r.digital_path) for r in records)
    assert all(r.image_path.suffix.lower() == ".jpg" and r.digital_path.exists() for r in records)


def test_load_image_bgr_handles_exif6_cmyk_grayscale_and_rgba(tmp_path: Path):
    exif_img = load_image_bgr(WARPDOC_ROOT / "image" / "random" / "0094.jpg")
    assert exif_img.dtype == np.uint8 and exif_img.ndim == 3 and exif_img.shape[2] == 3
    assert exif_img.shape[0] > exif_img.shape[1]

    for mode, ext in [("CMYK", "jpg"), ("L", "png"), ("RGBA", "png")]:
        p = tmp_path / f"sample_{mode}.{ext}"
        Image.new(mode, (32, 24)).save(p)
        arr = load_image_bgr(p)
        assert arr.shape == (24, 32, 3) and arr.dtype == np.uint8


def test_load_image_bgr_errors_on_corrupt_or_missing_file(tmp_path: Path):
    bad = tmp_path / "corrupt.jpg"
    bad.write_bytes(b"not-a-valid-image")
    with pytest.raises(ValueError, match="Failed to load image"):
        load_image_bgr(bad)
    with pytest.raises(FileNotFoundError):
        load_image_bgr(tmp_path / "missing.jpg")


def test_save_compact_output_and_audit_metadata(tmp_path: Path):
    gray = np.full((64, 48), 240, dtype=np.uint8)
    gray[10:20, 10:30] = 0
    with Image.open(save_compact_output(gray, tmp_path / "bin.png", is_binary=True)) as im:
        assert im.mode == "1"
    with Image.open(save_compact_output(gray, tmp_path / "gray.png", is_binary=False)) as im:
        assert im.mode == "L"

    summary = audit_metadata(index_warpdoc(WARPDOC_ROOT)[:6], output_dir=tmp_path / "audit", max_workers=2)
    assert summary["total_images"] == 6
    assert (tmp_path / "audit" / "dataset_audit.csv").exists()
    assert (tmp_path / "audit" / "dataset_summary.json").exists()
    assert (tmp_path / "audit" / "category_overview.png").exists()
```

- [ ] **Step 3: Run test to verify failure**

Run: `uv run pytest tests/test_io.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 4: Implement `src/cv_doc_ocr/__init__.py` and `src/cv_doc_ocr/io_utils.py`**

- `load_image_bgr`: `PIL.Image.open` -> `ImageOps.exif_transpose` -> `.convert("RGB")` -> BGR `uint8` `np.ndarray`; raises `FileNotFoundError` if missing and `ValueError(f"Failed to load image: {path}")` on decode/PIL errors.
- `index_warpdoc`: iterates only `WARPDOC_CATEGORIES`, ignores dotfiles/non-image extensions (`.DS_Store`), verifies paired `WarpDoc/digital/<cat>/<stem>` exists, sorts by `(category, stem)`.
- `save_compact_output`: writes `mode="1"` PNG (`>= 128`) if `is_binary=True` else `mode="L"` PNG (`optimize=True`).
- `audit_metadata`: multiprocessed scan of width, height, EXIF orientation, mean luminance, luminance std, and dynamic range (`P98 - P2`) across all records (no duplicated FFT/noise math — those come from the real pipeline in Tasks 3–4); writes `dataset_audit.csv`, `dataset_summary.json`, and `category_overview.png`. Add a tiny `if __name__ == "__main__":` CLI block to run the 1,020-image Phase 1 audit.

- [ ] **Step 5: Verify tests and run Phase 1 audit on all 1,020 WarpDoc images**

Run:
1. `uv run pytest tests/test_io.py -v` -> Expected: 4 PASS.
2. `uv run python -m cv_doc_ocr.io_utils --warpdoc-root WarpDoc --output-dir outputs/audit` -> Expected: completes in <30 s, writes `outputs/audit/dataset_summary.json` with `"total_images": 1020` and `170` per category.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml requirements.txt .gitignore src/cv_doc_ocr/__init__.py src/cv_doc_ocr/io_utils.py tests/test_io.py
git commit -m "feat: set up Python 3.12 env, safe I/O, and Phase 1 metadata audit"
```

---

### Task 2: Classical Symptom-Gated Pipeline (Stages 1–6)

**Files:**
- Create: `src/cv_doc_ocr/geometry.py`, `src/cv_doc_ocr/frequency.py`, `src/cv_doc_ocr/enhance.py`, `src/cv_doc_ocr/pipeline.py`
- Create: `tests/conftest.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `load_image_bgr` from `cv_doc_ocr.io_utils`
- Produces:
  - `geometry.py`:
    - `extract_paper_cue(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]` *(returns `(luminance_y, paper_cue_f32, color_cast_mean)`)*
    - `order_quad_points(pts: np.ndarray) -> np.ndarray`
    - `estimate_skew_angle(gray: np.ndarray, max_angle_deg: float = 80.0) -> tuple[float, float]` *(returns `(correction_angle_deg, peak_ratio)` where rotating image by `correction_angle_deg` aligns text horizontally)*
    - `rectify_page(bgr: np.ndarray, luminance_y: np.ndarray, paper_cue: np.ndarray, max_output_dim: int = 2400, skew_threshold_deg: float = 0.5) -> tuple[np.ndarray, np.ndarray, dict]` *(returns `(rectified_y, paper_mask, geo_diag)`)*
  - `frequency.py`:
    - `detect_and_filter_periodic_noise(gray: np.ndarray, peak_z_threshold: float = 7.0, notch_sigma: float = 5.0) -> tuple[np.ndarray, np.ndarray, dict]` *(returns `(filtered_gray, spectrum_preview_u8, fft_diag)`)*
    - `apply_homomorphic_filter(gray: np.ndarray, gamma_low: float = 0.45, gamma_high: float = 1.6, cutoff_sigma: float = 25.0) -> np.ndarray`
  - `enhance.py`:
    - `normalize_illumination(gray: np.ndarray, method: Literal["background_division", "homomorphic"] = "background_division", spread_threshold: float = 18.0, max_clahe_clip: float = 2.2) -> tuple[np.ndarray, dict]`
    - `estimate_noise_sigma(gray: np.ndarray) -> float`
    - `denoise_and_sharpen(gray: np.ndarray, noise_threshold: float = 2.5, sharpen_range: tuple[float, float] = (0.25, 1.1)) -> tuple[np.ndarray, dict]`
    - `sauvola_binarize(gray: np.ndarray, window_size: int = 31, k: float = 0.2, r: float = 128.0) -> np.ndarray`
    - `gaussian_adaptive_binarize(gray: np.ndarray, block_size: int = 31, c: int = 10) -> np.ndarray`
    - `binarize_for_ocr(gray: np.ndarray, mode: Literal["grayscale", "sauvola", "gaussian_adaptive"] = "grayscale", sauvola_window: int = 31, sauvola_k: float = 0.2, gaussian_block_size: int = 31, gaussian_c: int = 10, min_speckle_area: int = 4) -> tuple[np.ndarray, np.ndarray]`
  - `pipeline.py`:
    - `PipelineConfig` (flat dataclass with `to_json(path: Path) -> None` and `PipelineConfig.from_json(path: Path) -> PipelineConfig`)
    - `PipelineResult(ocr_input: np.ndarray, enhanced_gray: np.ndarray, binarized: np.ndarray, stages: dict[str, np.ndarray], diagnostics: dict[str, object])`
    - `run_pipeline(bgr: np.ndarray, config: PipelineConfig | None = None, capture_stages: bool = True) -> PipelineResult`

- [ ] **Step 1: Create synthetic fixtures in `tests/conftest.py` and write failing tests in `tests/test_pipeline.py`**

In `tests/conftest.py`, provide deterministic synthetic 800×1100 book-page fixtures (clean text lines, perspective scene on colored clutter, arbitrary-angle rotated scene, torn/incomplete page with colored background sign, shadow-gradient page, and sinusoidal stripe helper).

Create `tests/test_pipeline.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/test_pipeline.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `geometry.py`, `frequency.py`, `enhance.py`, and `pipeline.py`**

- **`geometry.py`:**
  - `extract_paper_cue`: `Y` from `BGR2YCrCb`, `LAB` (`L, a, b`), `chroma = hypot(a-128, b-128) / 128`, `paper_cue = clip(0.65*(L/255) + 0.35*(1 - clip(chroma, 0, 1)), 0, 1)`.
  - `rectify_page`: Downscale to max 800 px; Candidate 1 = Otsu on `paper_cue` + morph close (3% min dim, bridges grass blades) + open (1%) + largest interior-weighted component (`area >= 0.08`). Candidate 2 (fallback for dark covers like `rotate/0140.jpg`) = LAB multi-channel Canny + close + largest contour. Convex hull + `approxPolyDP` (`eps = 0.01..0.06 * perimeter`) accepted ONLY if convex 4-gon, `0.10 <= area_ratio <= 0.99`, interior angles in `[55°, 125°]`, `intersection/mask >= 0.85`, `quad/mask <= 1.25`, rectified aspect in `[0.45, 2.2]`.
  - `order_quad_points`: Sort clockwise around centroid; pick top edge `(v0 -> v1)` maximizing `dx / edge_len` with portrait-aspect tie-breaker near ±45° so tilted portrait pages never flip 90°.
  - Valid quad -> `cv2.warpPerspective(..., INTER_CUBIC, borderValue=255)` clamped to `max_output_dim` (`perspective_warp`). Else if valid paper mask (`0.08..0.96`) -> dilate 1.5%, fill background with median paper luminance (removes clutter/signs), tight bbox crop + 2% pad (`masked_bbox_crop`). Else `full_frame`.
  - `estimate_skew_angle`: Inverted adaptive/blackhat ink mask -> coarse sweep `[-max_angle_deg, +max_angle_deg]` step `4°` at 400 px maximizing `sum(diff(row_sum)^2)` -> fine sweep `[best-4°, best+4°]` step `0.25°` at 700 px. Uses OpenCV `getRotationMatrix2D` sign convention so rotating by returned `correction_angle_deg` levels text lines horizontally. Apply expanded-canvas `warpAffine` (`INTER_CUBIC`, white border) only when `|angle| > skew_threshold_deg` and `peak_ratio >= 1.35`.
- **`frequency.py`:**
  - `detect_and_filter_periodic_noise`: `512×512` Hann-windowed 2D FFT `log1p(|F|)`; local median (`scipy.ndimage.median_filter(size=15)`) + robust MAD over off-axis domain (`r >= 14` AND `|u| > 5` AND `|v| > 5`, ignoring text-line spectral axes). Trigger only on conjugate peak pairs `(u,v)` & `(-u,-v)` exceeding `peak_z_threshold`; if triggered, apply multiplicative smooth Gaussian notch mask (`notch_sigma`) on full-image FFT (zero ringing); else return `gray` untouched (`fft_filter_applied=False`).
  - `apply_homomorphic_filter`: `log1p(float32)` -> 2D FFT -> smooth Gaussian high-emphasis filter `(gamma_high - gamma_low) * (1 - exp(-D^2 / (2*cutoff_sigma^2))) + gamma_low` -> `ifft2` -> `expm1` -> `[P1, P99]` rescale to `uint8`.
- **`enhance.py`:**
  - `normalize_illumination`: Estimate smooth background `bg` via elliptical morph close (`clamp_odd(0.035 * min(h, w), 31, 101)`) + Gaussian blur (`sigma = k/3`), measure `illumination_spread = P95(bg) - P5(bg)` and `dynamic_range = P98 - P2`. Run either `"background_division"` (symptom-blended `alpha = clip(spread / spread_threshold, 0.35, 1.0)`) or `"homomorphic"`, followed by `P1..P99` stretch and mild CLAHE (`clipLimit` in `[1.0, max_clahe_clip]`, `tileGridSize=(8,8)`) only when `spread >= spread_threshold`.
  - `estimate_noise_sigma`: Immerkaer 3×3 Laplacian formula.
  - `denoise_and_sharpen`: Edge-preserving `cv2.bilateralFilter(d=5, sigmaColor=min(35, 2.5*sigma), sigmaSpace=25)` only when `noise_sigma > noise_threshold` (never S&P median by default); Unsharp Masking `amount` scaled inversely with `log1p(laplacian_var)` clamped to `sharpen_range`.
  - `sauvola_binarize`: Pure OpenCV O(N) vectorized `cv2.boxFilter` on `float64` `gray` and `gray**2`; `gaussian_adaptive_binarize` via `cv2.adaptiveThreshold`; drop dark speckles `< min_speckle_area`; `binarize_for_ocr` returns `(binary, ocr_input)`.
- **`pipeline.py`:** Flat `PipelineConfig` with `to_json` / `from_json`, `PipelineResult`, and `run_pipeline()` chaining Stages 1–6 and merging stage diagnostics + `stages_applied` / `stages_skipped`.

- [ ] **Step 4: Run unit tests and smoke-check all 6 real WarpDoc categories**

Run:
1. `uv run pytest tests/test_pipeline.py -v` -> Expected: 7 PASS.
2. `uv run python -c "from pathlib import Path; from cv_doc_ocr.io_utils import load_image_bgr, WARPDOC_CATEGORIES; from cv_doc_ocr.pipeline import run_pipeline
for c in WARPDOC_CATEGORIES:
    r = run_pipeline(load_image_bgr(Path('WarpDoc/image')/c/'0000.jpg'), capture_stages=False)
    d = r.diagnostics
    print(f'{c:12s} geo={d[\"geometry_mode\"]:17s} skew={d[\"applied_rotation_deg\"]:+6.2f} spread={d[\"illumination_spread\"]:5.1f} fft={d[\"fft_filter_applied\"]} out={r.ocr_input.shape}')"`
Expected: exit 0, portrait outputs across all 6 categories, `fft=False` on all 6.

- [ ] **Step 5: Commit**

```bash
git add src/cv_doc_ocr/geometry.py src/cv_doc_ocr/frequency.py src/cv_doc_ocr/enhance.py src/cv_doc_ocr/pipeline.py tests/conftest.py tests/test_pipeline.py
git commit -m "feat: implement 6-stage symptom-gated classical CV pipeline"
```

---

### Task 3: Tesseract OCR, Metrics & Stratified 60-Image Ablation Gate

**Files:**
- Create: `src/cv_doc_ocr/ocr.py`
- Create: `src/cv_doc_ocr/eval.py` *(ablation + CLI `benchmark`)*
- Test: `tests/test_ocr_and_eval.py`

**Interfaces:**
- Consumes: `DocumentRecord`, `index_warpdoc`, `load_image_bgr`, `PipelineConfig`, `run_pipeline`
- Produces:
  - `ocr.py`: `OcrResult(text: str, word_count: int, alpha_word_count: int, mean_confidence: float, elapsed_ms: float)`, `run_tesseract_ocr(image: np.ndarray, lang: str = "eng", psm: int = 3, oem: int = 3, timeout_s: int = 30) -> OcrResult`, `normalize_ocr_text(text: str) -> str`, `compute_cer(ref: str, hyp: str) -> float`, `compute_wer(ref: str, hyp: str) -> float`, `compute_word_f1(ref: str, hyp: str) -> tuple[float, float, float]`, `evaluate_pair(ref_text: str, raw_text: str, enhanced_text: str) -> dict`
  - `eval.py`: `select_stratified_dev_slice(records: list[DocumentRecord], per_category: int = 10) -> list[DocumentRecord]`, `candidate_ablation_configs() -> dict[str, PipelineConfig]`, `run_dev_ablation(records: list[DocumentRecord], output_dir: Path, locked_config_path: Path, max_workers: int = 8) -> dict`
  - Artifacts: `configs/locked_config.json`, `outputs/benchmark/ablation_summary.json`, `outputs/benchmark/ablation_per_image.csv`, `outputs/benchmark/ablation_chart.png`

- [ ] **Step 1: Write failing tests in `tests/test_ocr_and_eval.py`**

```python
from pathlib import Path
import cv2
import numpy as np
from cv_doc_ocr.eval import candidate_ablation_configs, run_dev_ablation, select_stratified_dev_slice
from cv_doc_ocr.io_utils import WARPDOC_CATEGORIES, index_warpdoc
from cv_doc_ocr.ocr import OcrResult, compute_cer, compute_wer, compute_word_f1, evaluate_pair, normalize_ocr_text, run_tesseract_ocr
from cv_doc_ocr.pipeline import PipelineConfig

WARPDOC_ROOT = Path(__file__).resolve().parents[1] / "WarpDoc"


def test_metrics_and_empty_string_safety():
    assert normalize_ocr_text("  Hello,\n  WORLD!  ") == "hello, world!"
    assert compute_cer("Computer Vision", "Computer Vision") == 0.0
    assert compute_wer("one two three four", "one two X four") == 0.25
    p, r, f1 = compute_word_f1("alpha beta gamma", "gamma alpha delta")
    assert abs(p - 2 / 3) < 1e-6 and abs(f1 - 2 / 3) < 1e-6

    # Empty reference / hypothesis must never raise ZeroDivisionError or NaN
    assert compute_cer("", "") == 0.0 and compute_cer("", "noise") == 1.0
    assert compute_wer("", "") == 0.0 and compute_wer("", "noise") == 1.0
    assert compute_word_f1("", "") == (1.0, 1.0, 1.0) and compute_word_f1("", "noise") == (0.0, 0.0, 0.0)
    pair = evaluate_pair("", "garbage", "")
    assert pair["empty_reference"] is True and pair["enhanced_cer"] == 0.0


def test_tesseract_ocr_and_blank_image():
    canvas = np.full((240, 900), 255, dtype=np.uint8)
    cv2.putText(canvas, "Computer Vision OCR Test 2026", (30, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 3, cv2.LINE_AA)
    res = run_tesseract_ocr(canvas)
    assert isinstance(res, OcrResult) and "vision" in res.text.lower() and res.alpha_word_count >= 3

    blank = run_tesseract_ocr(np.full((200, 200), 255, dtype=np.uint8))
    assert blank.text == "" and blank.word_count == 0 and blank.mean_confidence == 0.0


def test_stratified_slice_and_ablation_smoke(tmp_path: Path):
    records = index_warpdoc(WARPDOC_ROOT)
    dev = select_stratified_dev_slice(records, per_category=10)
    assert len(dev) == 60
    assert all(sum(1 for r in dev if r.category == c) == 10 for c in WARPDOC_CATEGORIES)
    assert {"spatial_gray", "spatial_sauvola", "spatial_gaussian", "homomorphic_gray", "homomorphic_sauvola"}.issubset(candidate_ablation_configs())

    locked = tmp_path / "locked_config.json"
    summary = run_dev_ablation(select_stratified_dev_slice(records, per_category=1), tmp_path / "bench", locked, max_workers=2)
    assert locked.exists() and PipelineConfig.from_json(locked) is not None
    assert summary["winner"] in candidate_ablation_configs()
    assert (tmp_path / "bench" / "ablation_chart.png").exists()
```

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/test_ocr_and_eval.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `src/cv_doc_ocr/ocr.py` and ablation/CLI in `src/cv_doc_ocr/eval.py`**

- `ocr.py`: Sets `os.environ["OMP_THREAD_LIMIT"] = "1"`, converts 3-channel BGR to RGB before `pytesseract.image_to_data(..., config=f"--oem {oem} --psm {psm}", output_type=Output.DICT, timeout=timeout_s)`, reconstructs line breaks by `(block_num, par_num, line_num)`, computes `word_count`, `alpha_word_count` (`[A-Za-z]{2,}`), `mean_confidence` (ignoring `conf < 0`), `elapsed_ms`. Metrics use `rapidfuzz.distance.Levenshtein` with NFKC lowercase normalization and multiset Word F1.
- `eval.py`: `select_stratified_dev_slice` picks `per_category` evenly spaced indices per category (`np.linspace`). `candidate_ablation_configs` returns the 5 spatial/homomorphic × gray/sauvola/gaussian configs. `run_dev_ablation` runs multiprocessed Tesseract once on `digital_path` (GT) and raw `image_path` per record, then each candidate config; picks lowest mean CER (tie-break highest Word F1); saves `ablation_summary.json`, `ablation_per_image.csv`, `ablation_chart.png`, and `configs/locked_config.json`. Wire `argparse` subcommands in `main()` (`benchmark`, plus `batch`/`visuals` in Task 4).

- [ ] **Step 4: Run tests, execute 60-image ablation, and enforce the improvement gate**

Run:
1. `uv run pytest tests/test_ocr_and_eval.py -v` -> Expected: 3 PASS.
2. `uv run python -m cv_doc_ocr.eval benchmark --workers 8` -> Expected: completes in ~1–3 min, writes `configs/locked_config.json`.
   - **Hard Gate:** Winner MUST beat `raw` overall on mean CER, WER, and Word F1, with no catastrophic regression on `incomplete` or `fold`. If any category regresses systematically, tune thresholds in `geometry.py` / `enhance.py` / `pipeline.py`, re-run unit tests, and re-run `benchmark` until the gate passes before Task 4.

- [ ] **Step 5: Commit**

```bash
git add src/cv_doc_ocr/ocr.py src/cv_doc_ocr/eval.py configs/locked_config.json tests/test_ocr_and_eval.py
git commit -m "feat: add Tesseract OCR metrics and 60-image stratified ablation gate"
```

---

### Task 4: Full 1,020-Image Batch Evaluation, Compact Outputs & Report-Ready Visuals

**Files:**
- Modify: `src/cv_doc_ocr/eval.py` *(add `run_full_batch`, `generate_visuals`, CLI `batch`/`visuals`)*
- Modify: `tests/test_ocr_and_eval.py`

**Interfaces:**
- Consumes: `DocumentRecord`, `load_image_bgr`, `save_compact_output`, `PipelineConfig`, `run_pipeline`, `run_tesseract_ocr`, `evaluate_pair`
- Produces in `cv_doc_ocr.eval`:
  - `run_full_batch(records: list[DocumentRecord], config: PipelineConfig, enhanced_dir: Path, eval_dir: Path, max_workers: int = 8, resume: bool = True) -> dict`
  - `generate_visuals(metrics_csv: Path, enhanced_dir: Path, warpdoc_root: Path, output_dir: Path, config: PipelineConfig) -> list[Path]`
- Artifacts:
  - `outputs/enhanced/<category>/<stem>.png` (1,020 compact outputs)
  - `outputs/eval/per_image_metrics.csv`, `summary_metrics.json`, `results.jsonl`, `digital_gt_cache.jsonl`
  - `outputs/eval/figures/cer_wer_by_category.png`, `word_f1_by_category.png`, `stage_progression_samples.png`, `fft_spectral_proof.png`
  - `outputs/eval/representative_samples/<category>_best.png` + `.txt`, `outputs/eval/failure_cases/failure_01..06.png` + `.txt`

- [ ] **Step 1: Append failing test for resume-safe batch and visuals to `tests/test_ocr_and_eval.py`**

```python
from cv_doc_ocr.eval import generate_visuals, run_full_batch


def test_full_batch_resume_safe_and_visuals(tmp_path: Path):
    records = select_stratified_dev_slice(index_warpdoc(WARPDOC_ROOT), per_category=1)
    cfg = PipelineConfig()
    enh_dir, eval_dir = tmp_path / "enhanced", tmp_path / "eval"

    assert run_full_batch(records[:3], cfg, enh_dir, eval_dir, max_workers=2, resume=True)["total_images"] == 3
    summary = run_full_batch(records, cfg, enh_dir, eval_dir, max_workers=2, resume=True)
    assert summary["total_images"] == 6
    assert len(list(enh_dir.rglob("*.png"))) == 6
    assert (eval_dir / "per_image_metrics.csv").exists() and (eval_dir / "summary_metrics.json").exists()

    figs = generate_visuals(eval_dir / "per_image_metrics.csv", enh_dir, WARPDOC_ROOT, eval_dir, cfg)
    assert len(figs) >= 4
    assert (eval_dir / "figures" / "cer_wer_by_category.png").exists()
    assert (eval_dir / "figures" / "fft_spectral_proof.png").exists()
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/test_ocr_and_eval.py::test_full_batch_resume_safe_and_visuals -v`
Expected: FAIL (`ImportError`).

- [ ] **Step 3: Implement `run_full_batch` and `generate_visuals` in `src/cv_doc_ocr/eval.py`**

- `run_full_batch`: Resumes from `eval_dir / "results.jsonl"` skipping items whose enhanced PNG already exists; caches `WarpDoc/digital/` GT OCR in `digital_gt_cache.jsonl` (tagged `role="evaluation_reference_only"`); saves compact PNGs (`is_binary=(config.ocr_output_mode != "grayscale")`); aggregates overall & per-category mean/median CER, WER, Word F1, confidence, alpha word count, % improved, % FFT skipped, and total output MB into `per_image_metrics.csv` and `summary_metrics.json`.
- `generate_visuals`: Generates `cer_wer_by_category.png`, `word_f1_by_category.png`, `stage_progression_samples.png` (6-stage visual strip on representative WarpDoc samples), `fft_spectral_proof.png` (real WarpDoc clean spectrum vs. synthetic sinusoidal-stripe peak & Gaussian notch removal), per-category best Before/After image+text pairs in `representative_samples/`, and worst 6 cases in `failure_cases/`.

- [ ] **Step 4: Run tests and execute the full 1,020-image evaluation**

Run:
1. `uv run pytest tests/test_ocr_and_eval.py -v` -> Expected: 4 PASS.
2. `uv run python -m cv_doc_ocr.eval batch --config configs/locked_config.json --workers 8` -> Expected: completes in ~6–12 min, writes exactly `1,020` PNGs under `outputs/enhanced/`, `summary_metrics.json` reports `"total_images": 1020` with net improvement over Raw, and all figures/samples/failure cases exist.

- [ ] **Step 5: Commit**

```bash
git add src/cv_doc_ocr/eval.py tests/test_ocr_and_eval.py
git commit -m "feat: add resume-safe 1,020-image batch evaluation and report visuals"
```

---

### Task 5: Native PySide6 Desktop GUI, Walkthrough Notebook & README

**Files:**
- Create: `src/cv_doc_ocr/gui.py`
- Create: `notebooks/walkthrough.ipynb`
- Create: `README.md`
- Test: `tests/test_gui.py`

**Interfaces:**
- Consumes: `load_image_bgr`, `save_compact_output`, `PipelineConfig`, `run_pipeline`, `PipelineResult`, `run_tesseract_ocr`, `OcrResult`, `configs/locked_config.json`
- Produces in `cv_doc_ocr.gui`:
  - `JobOutput(job_id: int, image_path: Path, raw_bgr: np.ndarray, pipeline_result: PipelineResult, raw_ocr: OcrResult, enhanced_ocr: OcrResult)`
  - `PipelineWorker(QObject)` with signals `finished(JobOutput)`, `failed(int, str)`
  - `ImageCanvas(QGraphicsView)` (scroll zoom, fit, drag pan, contiguous-copy `ndarray -> QImage`)
  - `DocumentOcrWindow(QMainWindow)` with `open_image_path(path: Path) -> None`, `copy_extracted_text() -> str`, `export_enhanced_image(dest: Path) -> Path`, `export_extracted_text(dest: Path) -> Path`
  - `main()` CLI supporting `--image <path> --screenshot <out.png>`

- [ ] **Step 1: Write failing headless Qt tests in `tests/test_gui.py`**

```python
import os, time
from pathlib import Path
import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication
from cv_doc_ocr.gui import DocumentOcrWindow


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _wait_idle(win: DocumentOcrWindow, app: QApplication, timeout_s: float = 15.0):
    deadline = time.monotonic() + timeout_s
    while win.is_busy and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.02)
    app.processEvents()
    assert not win.is_busy, "GUI worker timed out"


def test_gui_end_to_end_pipeline_ocr_and_copy(qapp, tmp_path: Path):
    canvas = np.full((300, 900, 3), 255, dtype=np.uint8)
    cv2.putText(canvas, "Desktop GUI Verification 2026", (30, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (15, 15, 15), 3, cv2.LINE_AA)
    p = tmp_path / "doc.png"
    cv2.imwrite(str(p), canvas)

    win = DocumentOcrWindow()
    win.open_image_path(p)
    _wait_idle(win, qapp)

    extracted = win.enhanced_text_edit.toPlainText()
    assert "verification" in extracted.lower()
    assert win.copy_extracted_text() == extracted
    assert QApplication.clipboard().text() == extracted
    assert win.stage_tabs.count() >= 6
    win.close()


def test_gui_blank_corrupt_and_rapid_reload(qapp, tmp_path: Path):
    blank = tmp_path / "blank.png"
    cv2.imwrite(str(blank), np.full((240, 240, 3), 255, dtype=np.uint8))
    bad = tmp_path / "broken.jpg"
    bad.write_bytes(b"corrupt-bytes")
    good = tmp_path / "good.png"
    img = np.full((260, 700, 3), 255, dtype=np.uint8)
    cv2.putText(img, "Valid Page Text", (30, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.imwrite(str(good), img)

    win = DocumentOcrWindow()
    win.open_image_path(blank)
    _wait_idle(win, qapp)
    assert win.error_banner.isHidden() and win.enhanced_text_edit.toPlainText() == ""

    win.open_image_path(bad)
    _wait_idle(win, qapp)
    assert not win.error_banner.isHidden()

    win.open_image_path(good)
    win.open_image_path(good)
    _wait_idle(win, qapp)
    assert win.error_banner.isHidden() and "valid" in win.enhanced_text_edit.toPlainText().lower()
    win.close()
```

- [ ] **Step 2: Run GUI tests to verify failure**

Run: `QT_QPA_PLATFORM=offscreen uv run pytest tests/test_gui.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `src/cv_doc_ocr/gui.py` and capture desktop screenshot**

Single clean PySide6 module loading `configs/locked_config.json` (fallback `PipelineConfig()`):
- Toolbar (`Open Image...`, `Copy Enhanced Text`, `Save Enhanced...`, `Export Text...`, status label, collapsible `error_banner`) + drag-and-drop support.
- `PipelineWorker` in a dedicated `QThread` with monotonic `job_id` generation guard ignoring superseded results and catching decode/Tesseract errors cleanly.
- Main splitter: visual tabs (**Before vs. After** side-by-side zoomable `ImageCanvas` pair + **Stage Inspector** tabs for Luminance, Geometry, FFT Spectrum, Illumination, Denoise/Sharpen, Binarized, Final OCR Input) alongside **Detected Symptoms** readout and tabbed **Enhanced OCR** (copyable read-only `QPlainTextEdit`) / **Raw OCR** comparison with word count & confidence delta.

Run:
1. `QT_QPA_PLATFORM=offscreen uv run pytest tests/test_gui.py -v` -> Expected: 2 PASS with zero Qt warnings.
2. `QT_QPA_PLATFORM=offscreen uv run python -m cv_doc_ocr.gui --image WarpDoc/image/rotate/0000.jpg --screenshot outputs/eval/figures/gui_screenshot.png` -> Expected: exits 0 and saves valid screenshot PNG.

- [ ] **Step 4: Author and execute `notebooks/walkthrough.ipynb`, write `README.md`, run full test suite**

- `notebooks/walkthrough.ipynb`: 5 crisp sections importing from `cv_doc_ocr` and rendering saved artifacts inline (Phase 1 audit table + 6-category grid; Phase 2 live stage strips + diagnostics; FFT degradation-alignment proof; Phase 3 ablation + 1,020-image CER/WER/Word-F1 tables, charts, text diffs, failure cases; Phase 4 GUI screenshot + launch command).
- Execute: `uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 notebooks/walkthrough.ipynb` -> Expected: exit 0, zero tracebacks.
- Write concise `README.md` (Tesseract + `uv`/`pip` setup, CLI commands `audit`/`benchmark`/`batch`/`gui`, notebook & test commands).
- Full verification: `QT_QPA_PLATFORM=offscreen uv run pytest -v` -> Expected: 100% PASS, and `find outputs/enhanced -name '*.png' | wc -l` equals `1020`.

- [ ] **Step 5: Commit**

```bash
git add src/cv_doc_ocr/gui.py notebooks/walkthrough.ipynb README.md tests/test_gui.py
git commit -m "feat: add PySide6 desktop GUI, executed walkthrough notebook, and README"
```
