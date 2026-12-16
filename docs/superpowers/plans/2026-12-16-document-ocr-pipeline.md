# WarpDoc Classical CV Document Preprocessing, OCR Evaluation & Desktop GUI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a modular, symptom-gated classical Computer Vision (`OpenCV`, `NumPy`, `SciPy`) document preprocessing pipeline, full 1,020-image Tesseract OCR evaluation suite on `WarpDoc/image/`, native PySide6 desktop application, and executable walkthrough Jupyter notebook.

**Architecture:** A single linear 6-stage classical preprocessing backbone (`color_space` -> `geometry` -> `frequency` -> `illumination` -> `denoise_sharpen` -> `binarization`) measures explicit per-image symptom metrics to gate and scale filter strength without ML preprocessing models. A stratified 60-image WarpDoc dev slice benchmarks candidate illumination and output modes before a multiprocessed (`OMP_THREAD_LIMIT=1`) batch runner evaluates all 1,020 real pages against `WarpDoc/digital/` OCR ground truth and feeds both a native PySide6 desktop GUI and an executed walkthrough notebook.

**Tech Stack:** Python 3.12 (`uv`), `opencv-python-headless`, `numpy`, `scipy`, `Pillow`, `pytesseract` (Tesseract 5.5.4 `eng`), `rapidfuzz`, `matplotlib`, `PySide6`, `jupyter`/`nbconvert`, `pytest`.

**Spec:** Requirements from `Computer Vision Final Project.pdf` plus design decisions settled in the `/grill-me` session (all captured in `Global Constraints` and task interfaces below; no separate brainstorming spec file requested).

## Global Constraints

- **Python & Packaging:** Use `uv` with a managed Python 3.12 virtual environment (`.venv`), pinned `pyproject.toml`, and exported `requirements.txt` for cross-platform macOS/Windows reproducibility.
- **No Qt/OpenCV Conflict:** Install `opencv-python-headless` (never `opencv-python`) so OpenCV does not ship conflicting Qt plugins alongside `PySide6`.
- **Pure Classical Phase 2:** Every preprocessing stage in `src/cv_doc_ocr/pipeline/` MUST use only classical `OpenCV`, `NumPy`, and `SciPy` — no deep learning or Tesseract calls inside Phase 2 preprocessing.
- **Dataset Separation:** Process all **1,020** real camera-captured pages in `WarpDoc/image/` across all 6 categories (`curved`, `fold`, `incomplete`, `perspective`, `random`, `rotate`). Use `WarpDoc/digital/` **strictly** as evaluation reference ground truth (never as pipeline input). Leave `WarpDoc/digital_margin/` untouched and excluded from deliverables.
- **Degradation-Alignment Rubric Rule:** Every default filter must match genuine WarpDoc degradations. Do NOT apply Salt & Pepper median filtering or periodic band-reject filtering by default on WarpDoc (FFT band-reject is symptom-gated and logged as skipped on WarpDoc while activating on striped uploads).
- **Parallel OCR Hygiene:** Set `OMP_THREAD_LIMIT=1` in every Tesseract subprocess environment during multiprocessing so worker pools do not suffer OpenMP thread contention.
- **Compact Outputs:** Save enhanced outputs as compact lossless 8-bit grayscale or 1-bit PNGs under `outputs/enhanced/<category>/<stem>.png` to keep deliverable size manageable.
- **Deferred Scope:** Do NOT generate the Technical Report PDF in this plan; report structure and cover-page metadata will be finalized with the user after Tasks 1–9 are verified.

## Review Focus

1. **Hidden OS files & mixed image modes/EXIF:** `WarpDoc/image/` contains `.DS_Store`, `WarpDoc/image/random/0094.jpg` has EXIF orientation `6`, and 306 files in `WarpDoc/digital/` are `L` or `CMYK` instead of `RGB` — `index_warpdoc` must ignore non-image files and `load_image_bgr` must normalize EXIF orientation and color modes to `uint8` BGR without crashing or inverting channels. *(Pinned in Task 1)*
2. **Occluded, torn, dark-cover, or 45°-rotated pages:** Naive white-paper 4-corner detection fails on torn corners/hands/background signs (`incomplete/0000.jpg`), dark glossy covers (`rotate/0140.jpg`), or flips portrait pages 90° on 45° tilts (`rotate/0000.jpg`) — `localize_and_rectify_page` must validate quad coverage/angles, order corners without 90° flip, fall back safely to masked tight crop without clipping text, and strip background clutter. *(Pinned in Task 2)*
3. **Periodic noise false positives vs. genuine stripes:** Horizontal text lines create strong on-axis 2D FFT streaks that must NOT trigger band-reject filtering on clean WarpDoc pages, whereas off-axis sinusoidal stripes uploaded in the GUI MUST trigger smooth Gaussian notch filtering that removes periodic peaks without ringing. *(Pinned in Task 3)*
4. **Empty or figure-only OCR outputs:** Pages with mostly diagrams (`random/0000.jpg`) or blank uploads can yield empty reference or hypothesis OCR strings — `ocr/metrics.py` must avoid `ZeroDivisionError`/`NaN` and the GUI must render an informative empty-text state. *(Pinned in Tasks 5 and 8)*
5. **Corrupt uploads & rapid re-runs in the desktop GUI:** Opening an unreadable file or loading a new image while the background `QThread` is still running must never freeze or crash Qt — `PipelineWorker` and `DocumentOcrWindow` must surface clean errors and discard/cancel stale jobs safely. *(Pinned in Tasks 1 and 8)*

---

## File Structure

```text
Final-Project/
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── README.md
├── configs/
│   └── locked_pipeline.json              # Generated by Task 6 ablation
├── src/cv_doc_ocr/
│   ├── __init__.py
│   ├── config.py                         # PipelineConfig + per-stage config dataclasses & JSON I/O
│   ├── io_utils.py                       # EXIF/CMYK-safe loader, compact PNG writer, WarpDoc indexer
│   ├── diagnostics.py                    # PipelineDiagnostics + Phase 1 dataset audit computations
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── color_space.py                # Stage 1: YCrCb luminance + LAB/HSV paper cue
│   │   ├── geometry.py                   # Stage 2: Paper ROI, quad warp/fallback, coarse+fine deskew
│   │   ├── frequency.py                  # Stage 3: 2D FFT periodic peak detector, Gaussian notch & homomorphic
│   │   ├── illumination.py               # Stage 4: Background-division / homomorphic + adaptive contrast
│   │   ├── denoise_sharpen.py            # Stage 5: Immerkaer noise & Laplacian sharpness gated denoise/USM
│   │   ├── binarization.py               # Stage 6: Vectorized Sauvola + Gaussian adaptive + output selector
│   │   └── runner.py                     # Single linear symptom-gated backbone + intermediate capture
│   ├── ocr/
│   │   ├── __init__.py
│   │   ├── engine.py                     # Tesseract wrapper (OMP_THREAD_LIMIT=1, text + confidence)
│   │   └── metrics.py                    # Normalization, CER, WER, Word F1, paired Before/After deltas
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── benchmark.py                  # Stratified 60-image dev-slice ablation & config selection
│   │   ├── batch.py                      # Resume-safe multiprocessed 1,020-image batch runner
│   │   └── visuals.py                    # Before/After panels, FFT proof, charts, failure gallery
│   └── gui/
│       ├── __init__.py
│       ├── worker.py                     # QObject/QThread background job runner with generation guard
│       ├── widgets.py                    # Zoom/pan ImageCanvas, Before/After view, diagnostics panel
│       └── app.py                        # Main PySide6 desktop window + manual overrides + copyable OCR
├── scripts/
│   ├── audit_dataset.py                  # CLI: Phase 1 audit on all 1,020 WarpDoc images
│   ├── run_dev_benchmark.py              # CLI: Phase 2 60-image ablation -> configs/locked_pipeline.json
│   ├── run_full_evaluation.py            # CLI: Phase 2+3 1,020-image run + evaluation visuals
│   └── launch_gui.py                     # CLI: Launch PySide6 app (supports --screenshot for verification)
├── notebooks/
│   └── walkthrough.ipynb                 # Executable Phase 1–4 walkthrough notebook
└── tests/
    ├── conftest.py                       # Reusable synthetic degraded document fixtures
    ├── test_io_and_audit.py
    ├── test_color_and_geometry.py
    ├── test_frequency_and_illumination.py
    ├── test_denoise_sharpen_binarize_runner.py
    ├── test_ocr_and_metrics.py
    ├── test_benchmark_and_batch.py
    └── test_gui.py
```

---

### Task 1: Environment Setup, Config, Safe I/O & Phase 1 Dataset Audit

**Files:**
- Create: `pyproject.toml`, `requirements.txt`
- Modify: `.gitignore`
- Create: `src/cv_doc_ocr/__init__.py`, `src/cv_doc_ocr/config.py`, `src/cv_doc_ocr/io_utils.py`, `src/cv_doc_ocr/diagnostics.py`
- Create: `scripts/audit_dataset.py`
- Test: `tests/test_io_and_audit.py`

**Interfaces:**
- Consumes: `WarpDoc/image/<category>/*.jpg`, `WarpDoc/digital/<category>/*.jpg`
- Produces:
  - `DocumentRecord(category: str, stem: str, image_path: Path, digital_path: Path)` in `cv_doc_ocr.io_utils`
  - `WARPDOC_CATEGORIES: tuple[str, ...] = ("curved", "fold", "incomplete", "perspective", "random", "rotate")` in `cv_doc_ocr.io_utils`
  - `load_image_bgr(path: Path) -> np.ndarray` in `cv_doc_ocr.io_utils`
  - `save_compact_output(image: np.ndarray, path: Path, is_binary: bool = False) -> Path` in `cv_doc_ocr.io_utils`
  - `index_warpdoc(warpdoc_root: Path) -> list[DocumentRecord]` in `cv_doc_ocr.io_utils`
  - `GeometryConfig`, `FrequencyConfig`, `IlluminationConfig`, `DenoiseSharpenConfig`, `BinarizationConfig`, `PipelineConfig` (with `to_json(path: Path) -> None` and `PipelineConfig.from_json(path: Path) -> PipelineConfig`) in `cv_doc_ocr.config`
  - `PipelineDiagnostics` dataclass and `audit_dataset(records: list[DocumentRecord], output_dir: Path, max_workers: int = 8) -> dict` in `cv_doc_ocr.diagnostics`

- [ ] **Step 1: Initialize Python 3.12 `uv` project and update `.gitignore`**

Create `pyproject.toml` with `requires-python = ">=3.12,<3.13"`, `src`-layout package `cv_doc_ocr`, dependencies `opencv-python-headless>=4.10`, `numpy>=2.0`, `scipy>=1.14`, `pillow>=10.4`, `pytesseract>=0.3.13`, `rapidfuzz>=3.9`, `matplotlib>=3.9`, `PySide6>=6.7`, `jupyter>=1.1`, `nbconvert>=7.16`, `ipykernel>=6.29`, and dev dependency `pytest>=8.3`, plus `[tool.pytest.ini_options] testpaths = ["tests"]`. Update `.gitignore` to also ignore `.venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `outputs/`, `.ipynb_checkpoints/`. Run `uv sync --python 3.12` and export `uv export --no-hashes --no-dev -o requirements.txt`.

Verify: `uv run python -c "import cv2, numpy, scipy, PIL, pytesseract, rapidfuzz, matplotlib, PySide6; print(cv2.__version__, PySide6.__version__)"` prints versions with exit code 0 and no Qt plugin warnings.

- [ ] **Step 2: Write failing tests for safe I/O, WarpDoc indexing, config round-trip, and audit**

Create `tests/test_io_and_audit.py`:

```python
from pathlib import Path
import numpy as np
import pytest
from PIL import Image

from cv_doc_ocr.config import PipelineConfig
from cv_doc_ocr.diagnostics import audit_dataset
from cv_doc_ocr.io_utils import index_warpdoc, load_image_bgr, save_compact_output

WARPDOC_ROOT = Path("WarpDoc")


def test_index_warpdoc_skips_ds_store_and_digital_margin():
    records = index_warpdoc(WARPDOC_ROOT)
    assert len(records) == 1020
    categories = {r.category for r in records}
    assert categories == {"curved", "fold", "incomplete", "perspective", "random", "rotate"}
    assert all("digital_margin" not in str(r.digital_path) for r in records)
    assert all(r.image_path.suffix.lower() == ".jpg" and r.digital_path.exists() for r in records)


def test_load_image_bgr_handles_exif6_cmyk_grayscale_and_rgba(tmp_path: Path):
    # Real WarpDoc EXIF orientation=6 sample (stored 2048x1536, displays portrait 1536x2048)
    exif_img = load_image_bgr(WARPDOC_ROOT / "image" / "random" / "0094.jpg")
    assert exif_img.dtype == np.uint8 and exif_img.ndim == 3 and exif_img.shape[2] == 3
    assert exif_img.shape[0] > exif_img.shape[1]

    # Synthetic CMYK, L, RGBA files
    for mode, ext in [("CMYK", "jpg"), ("L", "png"), ("RGBA", "png")]:
        p = tmp_path / f"sample_{mode}.{ext}"
        Image.new(mode, (32, 24)).save(p)
        arr = load_image_bgr(p)
        assert arr.shape == (24, 32, 3) and arr.dtype == np.uint8


def test_load_image_bgr_raises_value_error_on_corrupt_file(tmp_path: Path):
    bad = tmp_path / "corrupt.jpg"
    bad.write_bytes(b"not-a-valid-image")
    with pytest.raises(ValueError, match="Failed to load image"):
        load_image_bgr(bad)
    with pytest.raises(FileNotFoundError):
        load_image_bgr(tmp_path / "missing.jpg")


def test_save_compact_output_and_config_roundtrip(tmp_path: Path):
    gray = np.full((64, 48), 240, dtype=np.uint8)
    gray[10:20, 10:30] = 0
    out_bin = save_compact_output(gray, tmp_path / "bin.png", is_binary=True)
    with Image.open(out_bin) as im:
        assert im.mode == "1"
    out_gray = save_compact_output(gray, tmp_path / "gray.png", is_binary=False)
    with Image.open(out_gray) as im:
        assert im.mode == "L"

    cfg = PipelineConfig()
    cfg_path = tmp_path / "cfg.json"
    cfg.to_json(cfg_path)
    assert PipelineConfig.from_json(cfg_path) == cfg


def test_audit_dataset_on_subset_exports_summary_and_csv(tmp_path: Path):
    records = index_warpdoc(WARPDOC_ROOT)[:6]
    summary = audit_dataset(records, output_dir=tmp_path, max_workers=2)
    assert summary["total_images"] == 6
    assert (tmp_path / "dataset_audit.csv").exists()
    assert (tmp_path / "dataset_summary.json").exists()
    assert (tmp_path / "category_overview.png").exists()
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv run pytest tests/test_io_and_audit.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'cv_doc_ocr'`.

- [ ] **Step 4: Implement `config.py`, `io_utils.py`, `diagnostics.py`, and `scripts/audit_dataset.py`**

- `src/cv_doc_ocr/config.py`: Dataclasses `GeometryConfig` (`enable_perspective_warp=True`, `enable_deskew=True`, `manual_rotation_deg=0`, `min_page_area_ratio=0.08`, `min_quad_area_ratio=0.10`, `min_quad_coverage=0.85`, `max_quad_overcoverage=1.25`, `angle_min_deg=55.0`, `angle_max_deg=125.0`, `skew_threshold_deg=0.5`, `skew_peak_ratio_min=1.35`, `max_output_dim=2400`), `FrequencyConfig` (`enable_periodic_check=True`, `force_notch_filter=False`, `peak_z_threshold=7.0`, `notch_sigma=5.0`, `homomorphic_gamma_low=0.45`, `homomorphic_gamma_high=1.6`, `homomorphic_cutoff_sigma=25.0`), `IlluminationConfig` (`method="background_division"`, `spread_threshold=18.0`, `enable_clahe=True`, `max_clahe_clip=2.2`), `DenoiseSharpenConfig` (`enable_denoise=True`, `noise_sigma_threshold=2.5`, `enable_median_override=False`, `enable_sharpen=True`, `sharpen_min_amount=0.25`, `sharpen_max_amount=1.1`), `BinarizationConfig` (`ocr_output_mode="grayscale"`, `sauvola_window=31`, `sauvola_k=0.2`, `gaussian_block_size=31`, `gaussian_c=10`, `min_speckle_area=4`), and root `PipelineConfig` with `to_json` / `from_json`.
- `src/cv_doc_ocr/io_utils.py`: `load_image_bgr` uses `PIL.Image.open` -> `ImageOps.exif_transpose` -> `.convert("RGB")` -> `cv2.cvtColor(..., cv2.COLOR_RGB2BGR)`, raising `FileNotFoundError` for missing paths and `ValueError("Failed to load image: ...")` on unreadable/corrupt inputs. `index_warpdoc` iterates only `WARPDOC_CATEGORIES`, skips dotfiles/non-image extensions (`.DS_Store`), verifies matching `digital/<category>/<stem>` files exist, and sorts deterministically by `(category, stem)`. `save_compact_output` saves `mode="1"` PNG when `is_binary=True` (thresholding at 128) or `mode="L"` PNG (`optimize=True`) otherwise.
- `src/cv_doc_ocr/diagnostics.py`: Define `PipelineDiagnostics` dataclass (fields listed in `Interfaces` of Task 4 below) and `audit_dataset(...)` which computes per-image width, height, EXIF orientation, mean brightness, background illumination spread, dynamic range, Immerkaer noise sigma, Laplacian blur variance, and quick off-axis FFT peak prominence across all records (multiprocessed), writes `dataset_audit.csv`, `dataset_summary.json`, and `category_overview.png` (resolution/brightness/spread summary plot).
- `scripts/audit_dataset.py`: CLI wrapper accepting `--warpdoc-root WarpDoc --output-dir outputs/audit --workers 8`.

- [ ] **Step 5: Run tests and execute Phase 1 dataset audit on all 1,020 images**

Run:
1. `uv run pytest tests/test_io_and_audit.py -v` -> Expected: all 5 tests PASS.
2. `uv run python scripts/audit_dataset.py` -> Expected: completes in <60 s, prints `Audited 1020 images across 6 categories`, writes `outputs/audit/dataset_summary.json` with `"total_images": 1020` and per-category counts of `170` each.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml requirements.txt .gitignore src/cv_doc_ocr/__init__.py src/cv_doc_ocr/config.py src/cv_doc_ocr/io_utils.py src/cv_doc_ocr/diagnostics.py scripts/audit_dataset.py tests/test_io_and_audit.py
git commit -m "feat: add Python 3.12 env, safe I/O, config, and Phase 1 WarpDoc audit"
```

---

### Task 2: Pipeline Stages 1 & 2 — Color Space Luminance & Safe Geometry

**Files:**
- Create: `src/cv_doc_ocr/pipeline/__init__.py`
- Create: `src/cv_doc_ocr/pipeline/color_space.py`
- Create: `src/cv_doc_ocr/pipeline/geometry.py`
- Create: `tests/conftest.py`
- Test: `tests/test_color_and_geometry.py`

**Interfaces:**
- Consumes: `GeometryConfig` from `cv_doc_ocr.config`, `load_image_bgr` from `cv_doc_ocr.io_utils`
- Produces:
  - `ColorSpaceResult(luminance_y: np.ndarray, lab: np.ndarray, hsv: np.ndarray, paper_cue: np.ndarray, color_cast_mean: float, mean_luminance: float)` in `cv_doc_ocr.pipeline.color_space`
  - `extract_luminance_and_paper_cue(bgr: np.ndarray) -> ColorSpaceResult` in `cv_doc_ocr.pipeline.color_space`
  - `GeometryResult(rectified_bgr: np.ndarray, rectified_y: np.ndarray, paper_mask: np.ndarray, quad_points: np.ndarray | None, geometry_mode: Literal["perspective_warp", "masked_bbox_crop", "full_frame"], quad_area_ratio: float, detected_skew_deg: float, applied_rotation_deg: float)` in `cv_doc_ocr.pipeline.geometry`
  - `order_quad_points(pts: np.ndarray) -> np.ndarray` in `cv_doc_ocr.pipeline.geometry`
  - `estimate_skew_angle(gray: np.ndarray, mask: np.ndarray | None = None, max_angle_deg: float = 80.0) -> tuple[float, float]` in `cv_doc_ocr.pipeline.geometry`
  - `localize_and_rectify_page(bgr: np.ndarray, color_res: ColorSpaceResult, config: GeometryConfig) -> GeometryResult` in `cv_doc_ocr.pipeline.geometry`

- [ ] **Step 1: Create shared synthetic document test fixtures in `tests/conftest.py` and write failing Stage 1–2 tests**

In `tests/conftest.py`, provide deterministic helpers generating synthetic printed-line book pages (800×1100 white canvas with crisp dark horizontal text blocks rendered via `cv2.putText` + `cv2.rectangle` rules) placed on textured colored backgrounds with optional: (a) perspective homography, (b) arbitrary rotation angle, (c) torn/occluded corner + colored background sign text, (d) smooth illumination shadow gradient, (e) Gaussian noise, and (f) sinusoidal periodic stripes.

Create `tests/test_color_and_geometry.py`:

```python
import cv2
import numpy as np
from cv_doc_ocr.config import GeometryConfig
from cv_doc_ocr.pipeline.color_space import extract_luminance_and_paper_cue
from cv_doc_ocr.pipeline.geometry import (
    estimate_skew_angle,
    localize_and_rectify_page,
    order_quad_points,
)


def test_extract_luminance_isolates_white_paper_from_colored_background(synthetic_perspective_scene):
    bgr, page_mask = synthetic_perspective_scene
    res = extract_luminance_and_paper_cue(bgr)
    assert res.luminance_y.shape == bgr.shape[:2] and res.luminance_y.dtype == np.uint8
    assert res.paper_cue.shape == bgr.shape[:2]
    assert float(res.paper_cue[page_mask > 0].mean()) > float(res.paper_cue[page_mask == 0].mean()) + 0.25


def test_perspective_scene_warps_clean_quad(synthetic_perspective_scene):
    bgr, _ = synthetic_perspective_scene
    color_res = extract_luminance_and_paper_cue(bgr)
    geo = localize_and_rectify_page(bgr, color_res, GeometryConfig())
    assert geo.geometry_mode == "perspective_warp"
    assert geo.quad_points is not None and geo.quad_points.shape == (4, 2)
    assert geo.rectified_y.shape[0] > geo.rectified_y.shape[1]


def test_45_deg_rotated_quad_preserves_portrait_orientation(synthetic_rotated_scene):
    bgr, expected_angle = synthetic_rotated_scene(angle_deg=-38.0)
    color_res = extract_luminance_and_paper_cue(bgr)
    geo = localize_and_rectify_page(bgr, color_res, GeometryConfig())
    # Rectified output must remain portrait and have near-zero residual text skew
    assert geo.rectified_y.shape[0] > geo.rectified_y.shape[1]
    residual_angle, _ = estimate_skew_angle(geo.rectified_y)
    assert abs(residual_angle) < 2.5


def test_incomplete_page_falls_back_without_clipping_and_masks_clutter(synthetic_incomplete_scene):
    bgr, text_bbox_mask, clutter_mask = synthetic_incomplete_scene
    color_res = extract_luminance_and_paper_cue(bgr)
    geo = localize_and_rectify_page(bgr, color_res, GeometryConfig())
    assert geo.geometry_mode == "masked_bbox_crop"
    # Background sign clutter should be excluded from paper mask; text region preserved
    assert (geo.paper_mask[text_bbox_mask > 0] > 0).mean() > 0.92
    assert (geo.paper_mask[clutter_mask > 0] > 0).mean() < 0.05


def test_estimate_skew_recovers_large_and_small_angles(synthetic_text_page):
    h, w = synthetic_text_page.shape
    for true_angle in (-32.0, 7.5, 0.0):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), true_angle, 1.0)
        rot = cv2.warpAffine(synthetic_text_page, M, (w, h), borderValue=255)
        est, ratio = estimate_skew_angle(rot)
        assert abs(est - (-true_angle)) < 1.5 or abs(est - true_angle) < 1.5
        if abs(true_angle) > 0:
            assert ratio >= 1.35


def test_order_quad_points_clockwise_tl_tr_br_bl():
    pts = np.array([[500, 120], [110, 100], [130, 820], [520, 800]], dtype=np.float32)
    ordered = order_quad_points(pts)
    assert np.allclose(ordered[0], [110, 100])
    assert np.allclose(ordered[1], [500, 120])
    assert np.allclose(ordered[2], [520, 800])
    assert np.allclose(ordered[3], [130, 820])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_color_and_geometry.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement Stage 1 (`color_space.py`) and Stage 2 (`geometry.py`)**

- `color_space.py`: Extract `Y` from `BGR2YCrCb`, `LAB`, and `HSV`. Compute `chroma = hypot(a - 128, b - 128)` normalized by `128.0`, `L_norm = L / 255.0`, and `paper_cue = clip(0.65 * L_norm + 0.35 * (1.0 - clip(chroma, 0, 1)), 0, 1)` as `float32`. Compute `color_cast_mean` over pixels above the 60th percentile of `paper_cue`.
- `geometry.py`:
  - **Paper segmentation:** Downscale working maps to max side 800 px. Candidate 1 thresholds `(paper_cue * 255).astype(uint8)` with Otsu, applies morphological close (kernel ~`3%` of min dim to bridge thin grass blades/creases across edges) + open (kernel ~`1%`), selects the largest connected component weighted by proximity to center with area `>= min_page_area_ratio`. Candidate 2 (fallback when Candidate 1 yields no valid quad, e.g. dark book covers like `rotate/0140.jpg`): multi-channel LAB Canny + morphological close + largest closed contour.
  - **Quad validation gate:** Convex hull -> `approxPolyDP` over `eps in [0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06] * perimeter`. Accept first 4-vertex convex quad passing all 5 checks: `min_quad_area_ratio <= area_ratio <= 0.99`, all 4 interior angles in `[angle_min_deg, angle_max_deg]`, `intersection(quad, mask) / mask_area >= min_quad_coverage`, `quad_area / mask_area <= max_quad_overcoverage`, and rectified aspect ratio in `[0.45, 2.2]`.
  - **`order_quad_points`:** Sort 4 vertices clockwise around centroid `(cx, cy)` by `atan2(y - cy, x - cx)`. Choose the cyclic shift whose top edge `(v0 -> v1)` has the largest `dx / edge_len` (closest to `+x`), with a portrait-aspect check when two adjacent edges are within 10° of ±45° so a portrait page is never flipped 90° into landscape.
  - **Rectification branches:** Valid quad -> `cv2.warpPerspective(..., INTER_CUBIC, borderValue=(255, 255, 255))` scaled to `<= max_output_dim` (`perspective_warp`). Invalid quad with valid paper mask (`0.08 <= mask_ratio <= 0.96`) -> dilate mask by `1.5%` of min dim, fill outside pixels with median paper BGR/luminance, tight bounding crop with 2% padding (`masked_bbox_crop`). Otherwise keep full image (`full_frame`).
  - **Coarse-to-fine skew estimation & rotation:** Build binary ink mask via morphological blackhat / inverted adaptive threshold inside ROI. Coarse sweep `[-max_angle_deg, +max_angle_deg]` step `4.0°` at 400 px working size maximizing row-projection first-difference energy `sum(diff(row_sum)^2)`, then fine sweep `[coarse - 4°, coarse + 4°]` step `0.25°` at 700 px. Return `(correction_angle_deg, peak_to_median_ratio)` using the sign convention that rotating the image by `correction_angle_deg` aligns text lines horizontally. Gate rotation on `config.enable_deskew and abs(angle) > config.skew_threshold_deg and ratio >= config.skew_peak_ratio_min`; expand canvas cleanly on `cv2.warpAffine` with `INTER_CUBIC` and white border, then apply `config.manual_rotation_deg` (`0/90/180/270`) if non-zero.

- [ ] **Step 4: Run tests and smoke-check on 6 real WarpDoc category samples**

Run:
1. `uv run pytest tests/test_color_and_geometry.py -v` -> Expected: all 6 tests PASS.
2. `uv run python -c "from pathlib import Path; from cv_doc_ocr.io_utils import load_image_bgr, WARPDOC_CATEGORIES; from cv_doc_ocr.config import GeometryConfig; from cv_doc_ocr.pipeline.color_space import extract_luminance_and_paper_cue; from cv_doc_ocr.pipeline.geometry import localize_and_rectify_page
for c in WARPDOC_CATEGORIES:
    img = load_image_bgr(Path('WarpDoc/image')/c/'0000.jpg')
    g = localize_and_rectify_page(img, extract_luminance_and_paper_cue(img), GeometryConfig())
    print(f'{c:12s} mode={g.geometry_mode:17s} skew={g.detected_skew_deg:+6.2f} applied={g.applied_rotation_deg:+6.2f} out={g.rectified_y.shape}')"`
Expected: exit code 0, all 6 categories produce sensible non-empty portrait outputs (`incomplete/0000.jpg` masks out clutter, `rotate/0000.jpg` corrects ~40–45° tilt).

- [ ] **Step 5: Commit**

```bash
git add src/cv_doc_ocr/pipeline/__init__.py src/cv_doc_ocr/pipeline/color_space.py src/cv_doc_ocr/pipeline/geometry.py tests/conftest.py tests/test_color_and_geometry.py
git commit -m "feat: implement Stage 1 color space and Stage 2 safe geometry correction"
```

---

### Task 3: Pipeline Stages 3 & 4 — Frequency-Domain Filtering & Illumination/Contrast

**Files:**
- Create: `src/cv_doc_ocr/pipeline/frequency.py`
- Create: `src/cv_doc_ocr/pipeline/illumination.py`
- Test: `tests/test_frequency_and_illumination.py`

**Interfaces:**
- Consumes: `FrequencyConfig`, `IlluminationConfig` from `cv_doc_ocr.config`
- Produces:
  - `FrequencyResult(image: np.ndarray, spectrum_preview: np.ndarray, periodic_noise_detected: bool, peak_prominence: float, peak_coords: list[tuple[int, int]], filter_applied: bool)` in `cv_doc_ocr.pipeline.frequency`
  - `detect_and_filter_periodic_noise(gray: np.ndarray, config: FrequencyConfig) -> FrequencyResult` in `cv_doc_ocr.pipeline.frequency`
  - `apply_homomorphic_filter(gray: np.ndarray, gamma_low: float = 0.45, gamma_high: float = 1.6, cutoff_sigma: float = 25.0) -> np.ndarray` in `cv_doc_ocr.pipeline.frequency`
  - `IlluminationResult(image: np.ndarray, background_surface: np.ndarray, illumination_spread: float, dynamic_range: float, method: Literal["background_division", "homomorphic"])` in `cv_doc_ocr.pipeline.illumination`
  - `normalize_illumination_and_contrast(gray: np.ndarray, config: IlluminationConfig) -> IlluminationResult` in `cv_doc_ocr.pipeline.illumination`

- [ ] **Step 1: Write failing tests for FFT periodic noise detection/filtering and illumination normalization**

Create `tests/test_frequency_and_illumination.py`:

```python
import numpy as np
from cv_doc_ocr.config import FrequencyConfig, IlluminationConfig
from cv_doc_ocr.pipeline.frequency import apply_homomorphic_filter, detect_and_filter_periodic_noise
from cv_doc_ocr.pipeline.illumination import normalize_illumination_and_contrast


def test_fft_skips_clean_lined_text_without_false_trigger(synthetic_text_page):
    res = detect_and_filter_periodic_noise(synthetic_text_page, FrequencyConfig())
    assert res.periodic_noise_detected is False
    assert res.filter_applied is False
    assert np.array_equal(res.image, synthetic_text_page)
    assert res.spectrum_preview.dtype == np.uint8 and res.spectrum_preview.ndim == 2


def test_fft_suppresses_sinusoidal_stripes_without_ringing(synthetic_text_page, add_sinusoidal_stripes):
    striped = add_sinusoidal_stripes(synthetic_text_page, freq_x=28, freq_y=18, amplitude=38.0)
    res = detect_and_filter_periodic_noise(striped, FrequencyConfig())
    assert res.periodic_noise_detected is True
    assert res.filter_applied is True
    assert len(res.peak_coords) >= 1
    # Filtered image must be substantially closer to clean page than striped input
    mse_before = float(np.mean((striped.astype(np.float32) - synthetic_text_page.astype(np.float32)) ** 2))
    mse_after = float(np.mean((res.image.astype(np.float32) - synthetic_text_page.astype(np.float32)) ** 2))
    assert mse_after < mse_before * 0.45


def test_background_division_flattens_shadow_gradient(synthetic_shadowed_page):
    shadowed, clean = synthetic_shadowed_page
    res = normalize_illumination_and_contrast(shadowed, IlluminationConfig(method="background_division"))
    assert res.method == "background_division"
    assert res.illumination_spread > 40.0
    # Left-vs-right background mean gap must drop sharply after normalization
    bg_mask = clean > 200
    left_gap_before = abs(float(shadowed[:, :300][bg_mask[:, :300]].mean()) - float(shadowed[:, -300:][bg_mask[:, -300:]].mean()))
    left_gap_after = abs(float(res.image[:, :300][bg_mask[:, :300]].mean()) - float(res.image[:, -300:][bg_mask[:, -300:]].mean()))
    assert left_gap_after < left_gap_before * 0.25


def test_homomorphic_filter_flattens_shadow_and_preserves_uint8(synthetic_shadowed_page):
    shadowed, _ = synthetic_shadowed_page
    out = apply_homomorphic_filter(shadowed)
    assert out.shape == shadowed.shape and out.dtype == np.uint8
    res = normalize_illumination_and_contrast(shadowed, IlluminationConfig(method="homomorphic"))
    assert res.method == "homomorphic" and res.image.dtype == np.uint8
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_frequency_and_illumination.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `frequency.py` and `illumination.py`**

- `frequency.py`:
  - Analyze a `512×512` center-or-resized patch multiplied by a 2D Hann window via `np.fft.fftshift(np.fft.fft2(...))` -> `mag = np.log1p(np.abs(F))`.
  - Compute local background spectrum `local_med = scipy.ndimage.median_filter(mag, size=15)` and robust MAD `sigma = 1.4826 * median(|residual|) + 1e-6` over the valid off-axis region (`r >= 14` px AND `|u| > 5` AND `|v| > 5`, excluding the horizontal/vertical text-line spectral axes).
  - Find local maxima (`scipy.ndimage.maximum_filter(z_score, size=9) == z_score`) exceeding `config.peak_z_threshold` whose conjugate partner `(-u, -v)` also exceeds `0.8 * config.peak_z_threshold` (top 6 conjugate pairs max).
  - If `periodic_noise_detected` (or `config.force_notch_filter`) is true, map normalized frequency coordinates `(u/512, v/512)` to full-image FFT dimensions, construct the multiplicative smooth Gaussian notch mask `H(u,v) = prod_k (1 - exp(-D_k^2 / (2*sigma^2))) * (1 - exp(-D_{-k}^2 / (2*sigma^2)))`, apply `ifft2` in `float32`, clip to `[0, 255]`. Otherwise return `gray` untouched with `filter_applied=False`.
  - `apply_homomorphic_filter`: Convert to `float32`, `log1p(gray)`, 2D FFT, apply smooth Gaussian high-emphasis filter `H(u,v) = (gamma_high - gamma_low) * (1 - exp(-D^2 / (2 * cutoff_sigma^2))) + gamma_low` (zero ringing), `ifft2`, `expm1`, rescale `[P1, P99]` to `[0, 255]` `uint8`.
- `illumination.py`:
  - Estimate smooth background surface `bg`: morphological closing with elliptical kernel `k = clamp_odd(int(0.035 * min(h, w)), 31, 101)` followed by Gaussian blur `sigma = k / 3.0`.
  - Measure `illumination_spread = P95(bg) - P5(bg)` and `dynamic_range = P98(gray) - P2(gray)`.
  - If `config.method == "homomorphic"`, call `apply_homomorphic_filter(...)`. Otherwise (`"background_division"`), compute `divided = clip((gray.astype(float32) / np.maximum(bg, 1.0)) * 255.0, 0, 255)` and blend `alpha = clip(illumination_spread / max(config.spread_threshold, 1.0), 0.35, 1.0)` with `gray` so already-uniform pages stay clean while shadowed pages get full normalization.
  - Apply gentle percentile min-max stretch (`P1..P99 -> [0, 255]`) and, when `config.enable_clahe` and `illumination_spread >= config.spread_threshold`, mild CLAHE (`clipLimit` linearly scaled in `[1.0, config.max_clahe_clip]` by shadow severity, `tileGridSize=(8, 8)`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_frequency_and_illumination.py -v`
Expected: all 4 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/cv_doc_ocr/pipeline/frequency.py src/cv_doc_ocr/pipeline/illumination.py tests/test_frequency_and_illumination.py
git commit -m "feat: implement Stage 3 FFT frequency filtering and Stage 4 illumination normalization"
```

---

### Task 4: Pipeline Stages 5 & 6 (Denoise/Sharpen, Binarization) & Linear Backbone Runner

**Files:**
- Create: `src/cv_doc_ocr/pipeline/denoise_sharpen.py`
- Create: `src/cv_doc_ocr/pipeline/binarization.py`
- Create: `src/cv_doc_ocr/pipeline/runner.py`
- Modify: `src/cv_doc_ocr/pipeline/__init__.py`
- Test: `tests/test_denoise_sharpen_binarize_runner.py`

**Interfaces:**
- Consumes: Stages 1–4 (`color_space`, `geometry`, `frequency`, `illumination`), `PipelineConfig`, `PipelineDiagnostics`
- Produces:
  - `DenoiseSharpenResult(image: np.ndarray, noise_sigma: float, laplacian_var: float, denoise_applied: bool, sharpen_amount: float)` in `cv_doc_ocr.pipeline.denoise_sharpen`
  - `estimate_noise_sigma(gray: np.ndarray) -> float` and `denoise_and_sharpen(gray: np.ndarray, config: DenoiseSharpenConfig) -> DenoiseSharpenResult` in `cv_doc_ocr.pipeline.denoise_sharpen`
  - `BinarizationResult(binary: np.ndarray, ocr_input: np.ndarray, mode: Literal["grayscale", "sauvola", "gaussian_adaptive"])` in `cv_doc_ocr.pipeline.binarization`
  - `sauvola_binarize(gray: np.ndarray, window_size: int = 31, k: float = 0.2, r: float = 128.0) -> np.ndarray` in `cv_doc_ocr.pipeline.binarization`
  - `gaussian_adaptive_binarize(gray: np.ndarray, block_size: int = 31, c: int = 10) -> np.ndarray` in `cv_doc_ocr.pipeline.binarization`
  - `binarize_and_select_output(gray: np.ndarray, config: BinarizationConfig) -> BinarizationResult` in `cv_doc_ocr.pipeline.binarization`
  - `PipelineResult(ocr_input: np.ndarray, enhanced_gray: np.ndarray, binarized: np.ndarray, stages: dict[str, np.ndarray], diagnostics: PipelineDiagnostics)` in `cv_doc_ocr.pipeline.runner`
  - `run_pipeline(bgr: np.ndarray, config: PipelineConfig | None = None, capture_stages: bool = True) -> PipelineResult` in `cv_doc_ocr.pipeline.runner` (re-exported from `cv_doc_ocr.pipeline`)

- [ ] **Step 1: Write failing tests for Stages 5–6 and the integrated `run_pipeline` backbone**

Create `tests/test_denoise_sharpen_binarize_runner.py`:

```python
import cv2
import numpy as np
from cv_doc_ocr.config import BinarizationConfig, DenoiseSharpenConfig, PipelineConfig
from cv_doc_ocr.pipeline import PipelineResult, run_pipeline
from cv_doc_ocr.pipeline.binarization import (
    binarize_and_select_output,
    gaussian_adaptive_binarize,
    sauvola_binarize,
)
from cv_doc_ocr.pipeline.denoise_sharpen import denoise_and_sharpen, estimate_noise_sigma


def test_denoise_gates_on_noise_sigma_and_sharpening_scales_with_blur(synthetic_text_page):
    clean_sigma = estimate_noise_sigma(synthetic_text_page)
    rng = np.random.default_rng(42)
    noisy = np.clip(synthetic_text_page.astype(np.float32) + rng.normal(0, 12.0, synthetic_text_page.shape), 0, 255).astype(np.uint8)
    noisy_sigma = estimate_noise_sigma(noisy)
    assert noisy_sigma > clean_sigma + 5.0

    clean_res = denoise_and_sharpen(synthetic_text_page, DenoiseSharpenConfig())
    noisy_res = denoise_and_sharpen(noisy, DenoiseSharpenConfig())
    assert clean_res.denoise_applied is False
    assert noisy_res.denoise_applied is True

    blurred = cv2.GaussianBlur(synthetic_text_page, (5, 5), 1.4)
    blur_res = denoise_and_sharpen(blurred, DenoiseSharpenConfig())
    assert blur_res.sharpen_amount > clean_res.sharpen_amount


def test_sauvola_and_gaussian_binarize_produce_clean_binary_outputs(synthetic_shadowed_page):
    shadowed, clean = synthetic_shadowed_page
    s_bin = sauvola_binarize(shadowed, window_size=31, k=0.2)
    g_bin = gaussian_adaptive_binarize(shadowed, block_size=31, c=10)
    assert set(np.unique(s_bin)).issubset({0, 255})
    assert set(np.unique(g_bin)).issubset({0, 255})
    # Background majority must be white (255), text strokes dark (0)
    assert float((s_bin == 255).mean()) > 0.75
    assert float((s_bin[clean < 80] == 0).mean()) > 0.65

    res_gray = binarize_and_select_output(clean, BinarizationConfig(ocr_output_mode="grayscale"))
    res_sauv = binarize_and_select_output(clean, BinarizationConfig(ocr_output_mode="sauvola"))
    assert np.array_equal(res_gray.ocr_input, clean)
    assert np.array_equal(res_sauv.ocr_input, res_sauv.binary)


def test_run_pipeline_returns_all_stages_and_diagnostics(synthetic_perspective_scene):
    bgr, _ = synthetic_perspective_scene
    result = run_pipeline(bgr, PipelineConfig(), capture_stages=True)
    assert isinstance(result, PipelineResult)
    expected_keys = {
        "raw",
        "luminance",
        "geometry",
        "fft_spectrum",
        "frequency",
        "illumination",
        "denoise_sharpen",
        "binarized",
        "ocr_input",
    }
    assert expected_keys.issubset(result.stages.keys())
    assert result.diagnostics.geometry_mode == "perspective_warp"
    assert result.diagnostics.fft_filter_applied is False
    assert "frequency_notch" in result.diagnostics.stages_skipped
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_denoise_sharpen_binarize_runner.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `denoise_sharpen.py`, `binarization.py`, and `runner.py`**

- `denoise_sharpen.py`:
  - `estimate_noise_sigma`: Immerkaer 3×3 Laplacian kernel `[[1,-2,1],[-2,4,-2],[1,-2,1]]`, `sigma = sqrt(pi/2) / (6 * (w-2) * (h-2)) * sum(|convolved|)`.
  - If `config.enable_median_override`: apply `cv2.medianBlur(gray, 3)` (manual GUI override only, default `False`). Else if `config.enable_denoise and noise_sigma > config.noise_sigma_threshold`: apply edge-preserving `cv2.bilateralFilter(gray, d=5, sigmaColor=min(35.0, 2.5 * noise_sigma), sigmaSpace=25.0)` (preserves thin serif strokes while smoothing camera grain).
  - Compute `laplacian_var = float(cv2.Laplacian(denoised, cv2.CV_64F).var())`. Scale unsharp masking `amount` inversely with `log1p(laplacian_var)` clamped to `[config.sharpen_min_amount, config.sharpen_max_amount]` (0.0 if `not config.enable_sharpen`), apply `clip((1 + amount) * img - amount * GaussianBlur(img, (0, 0), 1.0), 0, 255)`.
- `binarization.py`:
  - `sauvola_binarize`: Pure OpenCV O(N) vectorized Sauvola using `cv2.boxFilter` on `float64` `gray` and `gray**2` with `BORDER_REPLICATE`, `std = sqrt(max(mean_sq - mean**2, 0.0))`, `T = mean * (1.0 + k * (std / r - 1.0))`, output `255` where `gray > T` else `0`.
  - `gaussian_adaptive_binarize`: `cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, c)`.
  - Speckle cleanup: remove dark connected components with area `< config.min_speckle_area` (set to `255`).
  - `binarize_and_select_output`: always computes `binary` (using Sauvola when mode is `"grayscale"` or `"sauvola"`, Gaussian adaptive when mode is `"gaussian_adaptive"`), sets `ocr_input = gray` for `"grayscale"` else `binary`.
- `runner.py`: Orchestrates Stages 1–6 sequentially, populates every field of `PipelineDiagnostics` including `stages_applied` and `stages_skipped`, and populates `stages` dict when `capture_stages=True` (omits copies when `capture_stages=False` for fast batch throughput).

- [ ] **Step 4: Run full pipeline test suite**

Run: `uv run pytest tests/test_denoise_sharpen_binarize_runner.py -v`
Expected: all 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/cv_doc_ocr/pipeline/denoise_sharpen.py src/cv_doc_ocr/pipeline/binarization.py src/cv_doc_ocr/pipeline/runner.py src/cv_doc_ocr/pipeline/__init__.py tests/test_denoise_sharpen_binarize_runner.py
git commit -m "feat: implement Stages 5-6 and symptom-gated linear pipeline runner"
```

---

### Task 5: Phase 3 OCR Engine & Evaluation Metrics

**Files:**
- Create: `src/cv_doc_ocr/ocr/__init__.py`
- Create: `src/cv_doc_ocr/ocr/engine.py`
- Create: `src/cv_doc_ocr/ocr/metrics.py`
- Test: `tests/test_ocr_and_metrics.py`

**Interfaces:**
- Consumes: `pytesseract` (system `tesseract` binary), `rapidfuzz.distance.Levenshtein`
- Produces:
  - `OcrResult(text: str, word_count: int, alpha_word_count: int, mean_confidence: float, elapsed_ms: float)` in `cv_doc_ocr.ocr.engine`
  - `run_tesseract_ocr(image: np.ndarray, lang: str = "eng", psm: int = 3, oem: int = 3, timeout_s: int = 30) -> OcrResult` in `cv_doc_ocr.ocr.engine`
  - `PairMetrics(raw_cer: float, enhanced_cer: float, cer_improvement: float, raw_wer: float, enhanced_wer: float, wer_improvement: float, raw_word_f1: float, enhanced_word_f1: float, f1_improvement: float, empty_reference: bool)` in `cv_doc_ocr.ocr.metrics`
  - `normalize_ocr_text(text: str) -> str`, `compute_cer(reference: str, hypothesis: str) -> float`, `compute_wer(reference: str, hypothesis: str) -> float`, `compute_word_f1(reference: str, hypothesis: str) -> tuple[float, float, float]`, `evaluate_pair(ref_text: str, raw_text: str, enhanced_text: str) -> PairMetrics` in `cv_doc_ocr.ocr.metrics`

- [ ] **Step 1: Write failing tests for OCR engine and CER/WER/Word F1 metrics (including empty-string safety)**

Create `tests/test_ocr_and_metrics.py`:

```python
import cv2
import numpy as np
from cv_doc_ocr.ocr.engine import OcrResult, run_tesseract_ocr
from cv_doc_ocr.ocr.metrics import (
    compute_cer,
    compute_wer,
    compute_word_f1,
    evaluate_pair,
    normalize_ocr_text,
)


def test_metrics_exact_and_partial_matches():
    assert normalize_ocr_text("  Hello,\n  WORLD!  ") == "hello, world!"
    assert compute_cer("Computer Vision", "Computer Vision") == 0.0
    assert compute_wer("Computer Vision Final", "Computer Vision Final") == 0.0
    assert 0.0 < compute_cer("abcdef", "abxdef") < 0.25
    assert compute_wer("one two three four", "one two X four") == 0.25
    p, r, f1 = compute_word_f1("alpha beta gamma", "gamma alpha delta")
    assert abs(p - 2 / 3) < 1e-6 and abs(r - 2 / 3) < 1e-6 and abs(f1 - 2 / 3) < 1e-6


def test_metrics_handle_empty_reference_and_empty_hypothesis_safely():
    assert compute_cer("", "") == 0.0
    assert compute_cer("", "noise") == 1.0
    assert compute_wer("", "") == 0.0
    assert compute_wer("", "noise") == 1.0
    assert compute_word_f1("", "") == (1.0, 1.0, 1.0)
    assert compute_word_f1("", "noise") == (0.0, 0.0, 0.0)
    pair = evaluate_pair("", "garbage", "")
    assert pair.empty_reference is True
    assert pair.enhanced_cer == 0.0 and pair.raw_cer == 1.0


def test_run_tesseract_ocr_extracts_clean_text_and_handles_blank_image():
    canvas = np.full((240, 900), 255, dtype=np.uint8)
    cv2.putText(canvas, "Computer Vision OCR Test 2026", (30, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 3, cv2.LINE_AA)
    res = run_tesseract_ocr(canvas)
    assert isinstance(res, OcrResult)
    assert "vision" in res.text.lower() and "2026" in res.text
    assert res.alpha_word_count >= 3 and res.mean_confidence > 50.0

    blank = np.full((200, 200), 255, dtype=np.uint8)
    blank_res = run_tesseract_ocr(blank)
    assert blank_res.text == "" and blank_res.word_count == 0 and blank_res.mean_confidence == 0.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_ocr_and_metrics.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `ocr/engine.py` and `ocr/metrics.py`**

- `ocr/engine.py`: Before calling `pytesseract.image_to_data(..., config=f"--oem {oem} --psm {psm}", output_type=Output.DICT, timeout=timeout_s)`, ensure `os.environ["OMP_THREAD_LIMIT"] = "1"` and convert 3-channel BGR arrays to RGB (pass 2D grayscale/binary arrays directly). Reconstruct clean text preserving `(block_num, par_num, line_num)` line breaks from non-empty `text` tokens. Compute `word_count`, `alpha_word_count` (`re.search(r"[A-Za-z]{2,}", tok)`), `mean_confidence` across tokens with numeric `conf >= 0`, and `elapsed_ms`.
- `ocr/metrics.py`: `normalize_ocr_text` applies `unicodedata.normalize("NFKC", text).lower()` and collapses whitespace. `compute_cer` uses `rapidfuzz.distance.Levenshtein.distance(ref_n, hyp_n) / len(ref_n)` (returning `0.0` if both empty else `1.0` if ref empty). `compute_wer` tokenizes on whitespace and computes sequence-level `Levenshtein.distance(ref_toks, hyp_toks) / len(ref_toks)` with the same empty guard. `compute_word_f1` extracts alphanumeric word tokens (`re.findall(r"[a-z0-9]+", normalize_ocr_text(text))`) into `collections.Counter` multisets and returns `(precision, recall, f1)`. `evaluate_pair` returns `PairMetrics` with `cer_improvement = raw_cer - enhanced_cer`, `wer_improvement = raw_wer - enhanced_wer`, `f1_improvement = enhanced_word_f1 - raw_word_f1`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_ocr_and_metrics.py -v`
Expected: all 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/cv_doc_ocr/ocr/__init__.py src/cv_doc_ocr/ocr/engine.py src/cv_doc_ocr/ocr/metrics.py tests/test_ocr_and_metrics.py
git commit -m "feat: add Tesseract OCR engine wrapper and CER/WER/Word-F1 metrics"
```

---

### Task 6: Stratified 60-Image Dev-Slice Ablation & Config Locking

**Files:**
- Create: `src/cv_doc_ocr/evaluation/__init__.py`
- Create: `src/cv_doc_ocr/evaluation/benchmark.py`
- Create: `scripts/run_dev_benchmark.py`
- Test: `tests/test_benchmark_and_batch.py` *(dev-slice tests added here; batch/visuals tests appended in Task 7)*

**Interfaces:**
- Consumes: `index_warpdoc`, `load_image_bgr`, `PipelineConfig`, `run_pipeline`, `run_tesseract_ocr`, `evaluate_pair`
- Produces:
  - `select_stratified_dev_slice(records: list[DocumentRecord], per_category: int = 10) -> list[DocumentRecord]` in `cv_doc_ocr.evaluation.benchmark`
  - `candidate_ablation_configs() -> dict[str, PipelineConfig]` in `cv_doc_ocr.evaluation.benchmark`
  - `run_dev_ablation(records: list[DocumentRecord], output_dir: Path, locked_config_path: Path, max_workers: int = 8) -> dict` in `cv_doc_ocr.evaluation.benchmark`
  - Artifact: `configs/locked_pipeline.json`, `outputs/benchmark/ablation_summary.json`, `outputs/benchmark/ablation_per_image.csv`, `outputs/benchmark/ablation_chart.png`

- [ ] **Step 1: Write failing tests for stratified selection and ablation runner**

Create `tests/test_benchmark_and_batch.py`:

```python
from pathlib import Path
from cv_doc_ocr.config import PipelineConfig
from cv_doc_ocr.evaluation.benchmark import (
    candidate_ablation_configs,
    run_dev_ablation,
    select_stratified_dev_slice,
)
from cv_doc_ocr.io_utils import WARPDOC_CATEGORIES, index_warpdoc


def test_select_stratified_dev_slice_is_balanced_and_deterministic():
    records = index_warpdoc(Path("WarpDoc"))
    s1 = select_stratified_dev_slice(records, per_category=10)
    s2 = select_stratified_dev_slice(records, per_category=10)
    assert len(s1) == 60
    assert [r.image_path for r in s1] == [r.image_path for r in s2]
    for cat in WARPDOC_CATEGORIES:
        assert sum(1 for r in s1 if r.category == cat) == 10


def test_candidate_ablation_configs_cover_spatial_homomorphic_and_binarization():
    cfgs = candidate_ablation_configs()
    assert {"spatial_gray", "spatial_sauvola", "spatial_gaussian", "homomorphic_gray", "homomorphic_sauvola"}.issubset(cfgs.keys())
    assert cfgs["homomorphic_gray"].illumination.method == "homomorphic"
    assert cfgs["spatial_sauvola"].binarization.ocr_output_mode == "sauvola"


def test_run_dev_ablation_smoke_writes_artifacts_and_locked_config(tmp_path: Path):
    records = select_stratified_dev_slice(index_warpdoc(Path("WarpDoc")), per_category=1)
    locked = tmp_path / "locked_pipeline.json"
    summary = run_dev_ablation(records, output_dir=tmp_path / "bench", locked_config_path=locked, max_workers=2)
    assert locked.exists()
    assert PipelineConfig.from_json(locked) is not None
    assert summary["winner"] in candidate_ablation_configs()
    assert (tmp_path / "bench" / "ablation_summary.json").exists()
    assert (tmp_path / "bench" / "ablation_per_image.csv").exists()
    assert (tmp_path / "bench" / "ablation_chart.png").exists()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_benchmark_and_batch.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `evaluation/benchmark.py` and `scripts/run_dev_benchmark.py`**

- `select_stratified_dev_slice`: For each category in `WARPDOC_CATEGORIES`, sort records by `stem` and pick `per_category` evenly spaced indices (`np.linspace(0, len(cat_recs) - 1, per_category, dtype=int)`).
- `candidate_ablation_configs`: Returns 5 named configs comparing spatial `background_division` vs. frequency-domain `homomorphic` illumination AND `grayscale` vs. `sauvola` vs. `gaussian_adaptive` OCR output modes: `"spatial_gray"`, `"spatial_sauvola"`, `"spatial_gaussian"`, `"homomorphic_gray"`, `"homomorphic_sauvola"`.
- `run_dev_ablation`: Multiprocessed (`ProcessPoolExecutor(max_workers=max_workers)`): runs Tesseract once per record on `digital_path` (ground truth) and once on raw `image_path` (baseline), then evaluates each candidate config on the 60 images. Computes overall & per-category mean/median CER, WER, Word F1, mean confidence, and % FFT skipped. Selects the winning config minimizing mean CER (tie-breaking by highest mean Word F1), writes `ablation_summary.json`, `ablation_per_image.csv`, `ablation_chart.png`, and persists the winning `PipelineConfig` to `locked_config_path`.
- `scripts/run_dev_benchmark.py`: CLI running on 60 stratified WarpDoc images -> `outputs/benchmark/` and `configs/locked_pipeline.json`.

- [ ] **Step 4: Run tests, execute the 60-image ablation, and verify measurable gain over Raw**

Run:
1. `uv run pytest tests/test_benchmark_and_batch.py -v` -> Expected: all 3 tests PASS.
2. `uv run python scripts/run_dev_benchmark.py` -> Expected: completes in ~1–3 min; inspect `outputs/benchmark/ablation_summary.json`:
   - **Hard Gate:** Winning config MUST achieve strictly lower mean CER, lower mean WER, and higher mean Word F1 than `raw` overall, AND must not regress on `incomplete` or `fold`. If any category shows systematic geometry clipping or binarization degradation, tune thresholds in `config.py` / `geometry.py` / `illumination.py` / `binarization.py`, re-run unit tests, and re-run `scripts/run_dev_benchmark.py` until the gate passes before moving to Task 7.

- [ ] **Step 5: Commit**

```bash
git add src/cv_doc_ocr/evaluation/__init__.py src/cv_doc_ocr/evaluation/benchmark.py scripts/run_dev_benchmark.py configs/locked_pipeline.json tests/test_benchmark_and_batch.py
git commit -m "feat: add 60-image stratified ablation benchmark and lock winning pipeline config"
```

---

### Task 7: Full 1,020-Image Batch Evaluation, Compact Outputs & Report-Ready Visuals

**Files:**
- Create: `src/cv_doc_ocr/evaluation/batch.py`
- Create: `src/cv_doc_ocr/evaluation/visuals.py`
- Create: `scripts/run_full_evaluation.py`
- Modify: `tests/test_benchmark_and_batch.py`

**Interfaces:**
- Consumes: `DocumentRecord`, `load_image_bgr`, `save_compact_output`, `PipelineConfig`, `run_pipeline`, `run_tesseract_ocr`, `evaluate_pair`
- Produces:
  - `run_full_batch(records: list[DocumentRecord], config: PipelineConfig, enhanced_dir: Path, eval_dir: Path, max_workers: int = 8, resume: bool = True) -> dict` in `cv_doc_ocr.evaluation.batch`
  - `generate_evaluation_visuals(metrics_csv: Path, enhanced_dir: Path, warpdoc_root: Path, output_dir: Path, config: PipelineConfig) -> list[Path]` in `cv_doc_ocr.evaluation.visuals`
  - Artifacts:
    - `outputs/enhanced/<category>/<stem>.png` (all 1,020 compact enhanced outputs)
    - `outputs/eval/per_image_metrics.csv`, `outputs/eval/summary_metrics.json`, `outputs/eval/results.jsonl`, `outputs/eval/digital_gt_cache.jsonl`
    - `outputs/eval/figures/cer_wer_by_category.png`, `word_f1_by_category.png`, `stage_progression_samples.png`, `fft_spectral_proof.png`
    - `outputs/eval/representative_samples/<category>_best.png` + `.txt`, `outputs/eval/failure_cases/failure_01..06.png` + `.txt`

- [ ] **Step 1: Append failing tests for resume-safe batch execution and visual artifact generation**

Append to `tests/test_benchmark_and_batch.py`:

```python
from cv_doc_ocr.evaluation.batch import run_full_batch
from cv_doc_ocr.evaluation.visuals import generate_evaluation_visuals


def test_run_full_batch_is_resume_safe_and_generates_visuals(tmp_path: Path):
    records = select_stratified_dev_slice(index_warpdoc(Path("WarpDoc")), per_category=1)
    cfg = PipelineConfig()
    enh_dir = tmp_path / "enhanced"
    eval_dir = tmp_path / "eval"

    # First run processes first 3 records; second run resumes and finishes all 6
    summary_partial = run_full_batch(records[:3], cfg, enh_dir, eval_dir, max_workers=2, resume=True)
    assert summary_partial["total_images"] == 3
    summary_full = run_full_batch(records, cfg, enh_dir, eval_dir, max_workers=2, resume=True)
    assert summary_full["total_images"] == 6
    assert len(list(enh_dir.rglob("*.png"))) == 6
    assert (eval_dir / "per_image_metrics.csv").exists()
    assert (eval_dir / "summary_metrics.json").exists()

    figs = generate_evaluation_visuals(
        metrics_csv=eval_dir / "per_image_metrics.csv",
        enhanced_dir=enh_dir,
        warpdoc_root=Path("WarpDoc"),
        output_dir=eval_dir,
        config=cfg,
    )
    assert len(figs) >= 4
    assert (eval_dir / "figures" / "cer_wer_by_category.png").exists()
    assert (eval_dir / "figures" / "fft_spectral_proof.png").exists()
```

- [ ] **Step 2: Run tests to verify the new test fails**

Run: `uv run pytest tests/test_benchmark_and_batch.py::test_run_full_batch_is_resume_safe_and_generates_visuals -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `evaluation/batch.py`, `evaluation/visuals.py`, and `scripts/run_full_evaluation.py`**

- `evaluation/batch.py`:
  - Loads existing keys (`f"{category}/{stem}"`) from `eval_dir / "results.jsonl"` when `resume=True` and skips already-completed records whose enhanced PNG already exists.
  - Worker function processes one `DocumentRecord`: runs `run_pipeline(raw_bgr, config, capture_stages=False)`, saves `ocr_input` via `save_compact_output(..., is_binary=(config.binarization.ocr_output_mode != "grayscale"))`, runs `run_tesseract_ocr` on raw, enhanced, and `digital_path` (reusing cached digital text from `digital_gt_cache.jsonl` if present), computes `evaluate_pair`, and returns a structured dict with metrics, diagnostics, and raw/enhanced/ref text snippets.
  - Parent writes each completed record atomically to `results.jsonl`, then compiles `per_image_metrics.csv` and `summary_metrics.json` (overall & per-category mean/median CER, WER, Word F1, mean confidence, valid alpha word count, % improved pages, % FFT periodic filter skipped, total enhanced disk MB).
- `evaluation/visuals.py`:
  - `cer_wer_by_category.png` and `word_f1_by_category.png`: grouped Before vs. After bar charts across all 6 categories + overall.
  - `stage_progression_samples.png`: 6-stage visual progression grid on representative WarpDoc images.
  - `fft_spectral_proof.png`: 2×2 figure comparing a real WarpDoc page + flat off-axis FFT spectrum (`skipped`) against a synthetic sinusoidal-striped document + sharp conjugate FFT peaks -> Gaussian notch-filtered clean restoration.
  - `representative_samples/` (1 strong Before/After side-by-side image + extracted text diff per category) and `failure_cases/` (worst 6 cases by `cer_improvement`, with side-by-side image, diagnostics, and OCR excerpts).
- `scripts/run_full_evaluation.py`: CLI loading `configs/locked_pipeline.json`, running `run_full_batch` on all 1,020 images, then running `generate_evaluation_visuals`.

- [ ] **Step 4: Run unit tests and execute the full 1,020-image Phase 3 batch evaluation**

Run:
1. `uv run pytest tests/test_benchmark_and_batch.py -v` -> Expected: all 4 tests PASS.
2. `uv run python scripts/run_full_evaluation.py --workers 8` -> Expected: completes in ~6–12 min, writes `1,020` PNG files under `outputs/enhanced/`, writes `outputs/eval/summary_metrics.json` with `"total_images": 1020`, clear net overall improvement in CER, WER, Word F1, and confidence over Raw, and generates all figures, representative samples, and failure cases.

- [ ] **Step 5: Commit**

```bash
git add src/cv_doc_ocr/evaluation/batch.py src/cv_doc_ocr/evaluation/visuals.py scripts/run_full_evaluation.py tests/test_benchmark_and_batch.py
git commit -m "feat: add resume-safe 1,020-image batch evaluator and report-ready visual exports"
```

---

### Task 8: Phase 4 PySide6 Native Desktop Application

**Files:**
- Create: `src/cv_doc_ocr/gui/__init__.py`
- Create: `src/cv_doc_ocr/gui/worker.py`
- Create: `src/cv_doc_ocr/gui/widgets.py`
- Create: `src/cv_doc_ocr/gui/app.py`
- Create: `scripts/launch_gui.py`
- Test: `tests/test_gui.py`

**Interfaces:**
- Consumes: `load_image_bgr`, `save_compact_output`, `PipelineConfig`, `run_pipeline`, `PipelineResult`, `run_tesseract_ocr`, `OcrResult`
- Produces:
  - `JobOutput(job_id: int, image_path: Path, raw_bgr: np.ndarray, pipeline_result: PipelineResult, raw_ocr: OcrResult, enhanced_ocr: OcrResult)` in `cv_doc_ocr.gui.worker`
  - `PipelineWorker(QObject)` with signals `finished(JobOutput)`, `failed(int, str)`, `progress(int, str)` in `cv_doc_ocr.gui.worker`
  - `ImageCanvas(QGraphicsView)` (zoom in/out/fit + drag pan + `set_array(arr: np.ndarray)`), `DiagnosticsPanel(QWidget)` (`update_diagnostics(diag: PipelineDiagnostics)`), `ControlsPanel(QWidget)` (`build_config(base: PipelineConfig) -> PipelineConfig`) in `cv_doc_ocr.gui.widgets`
  - `DocumentOcrWindow(QMainWindow)` with `open_image_path(path: Path) -> None`, `run_current_image() -> None`, `copy_extracted_text() -> str`, `export_enhanced_image(dest: Path) -> Path`, `export_extracted_text(dest: Path) -> Path` in `cv_doc_ocr.gui.app`
  - CLI `scripts/launch_gui.py` supporting optional `--image <path> --screenshot <out.png>` for automated headless verification and screenshot capture

- [ ] **Step 1: Write failing headless Qt tests covering end-to-end GUI, copyable text, blank OCR, corrupt upload, and stale job guarding**

Create `tests/test_gui.py`:

```python
import os
from pathlib import Path
import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication
from cv_doc_ocr.gui.app import DocumentOcrWindow


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def _wait_until_idle(win: DocumentOcrWindow, app: QApplication, timeout_ms: int = 15000):
    import time
    deadline = time.monotonic() + timeout_ms / 1000.0
    while win.is_busy and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.02)
    app.processEvents()
    assert not win.is_busy, "GUI worker timed out"


def test_gui_end_to_end_pipeline_ocr_and_copy(qapp, tmp_path: Path):
    canvas = np.full((300, 900, 3), 255, dtype=np.uint8)
    cv2.putText(canvas, "Desktop GUI Verification 2026", (30, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (15, 15, 15), 3, cv2.LINE_AA)
    img_path = tmp_path / "doc.png"
    cv2.imwrite(str(img_path), canvas)

    win = DocumentOcrWindow()
    win.open_image_path(img_path)
    _wait_until_idle(win, qapp)

    extracted = win.enhanced_text_edit.toPlainText()
    assert "verification" in extracted.lower()
    copied = win.copy_extracted_text()
    assert copied == extracted
    assert QApplication.clipboard().text() == extracted
    assert win.stage_tabs.count() >= 6
    win.close()


def test_gui_handles_blank_image_empty_ocr_cleanly(qapp, tmp_path: Path):
    blank_path = tmp_path / "blank.png"
    cv2.imwrite(str(blank_path), np.full((240, 240, 3), 255, dtype=np.uint8))

    win = DocumentOcrWindow()
    win.open_image_path(blank_path)
    _wait_until_idle(win, qapp)

    assert win.error_banner.isHidden()
    assert "no text" in win.status_label.text().lower() or win.enhanced_text_edit.toPlainText() == ""
    win.close()


def test_gui_handles_corrupt_image_and_stale_worker_cancellation(qapp, tmp_path: Path):
    bad = tmp_path / "broken.jpg"
    bad.write_bytes(b"corrupt-bytes")
    good = tmp_path / "good.png"
    img = np.full((260, 700, 3), 255, dtype=np.uint8)
    cv2.putText(img, "Valid Page Text", (30, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.imwrite(str(good), img)

    win = DocumentOcrWindow()
    win.open_image_path(bad)
    _wait_until_idle(win, qapp)
    assert not win.error_banner.isHidden()

    # Rapidly trigger two loads; final visible result must match the latest job
    win.open_image_path(good)
    win.open_image_path(good)
    _wait_until_idle(win, qapp)
    assert win.error_banner.isHidden()
    assert "valid" in win.enhanced_text_edit.toPlainText().lower()
    win.close()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `QT_QPA_PLATFORM=offscreen uv run pytest tests/test_gui.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `gui/worker.py`, `gui/widgets.py`, `gui/app.py`, and `scripts/launch_gui.py`**

- `gui/worker.py`: `PipelineWorker` runs `load_image_bgr` -> `run_pipeline(..., capture_stages=True)` -> `run_tesseract_ocr` (raw & enhanced) in a dedicated `QThread` using a monotonically increasing `job_id` so the main window ignores stale results from superseded jobs. Catches `FileNotFoundError`, `ValueError`, `RuntimeError`, and `pytesseract.TesseractNotFoundError`, emitting `failed(job_id, user_message)`.
- `gui/widgets.py`:
  - `ImageCanvas(QGraphicsView)`: Safe `ndarray -> QImage` conversion (making contiguous copies so Qt never reads freed NumPy memory), scroll-wheel zoom, toolbar Fit / 100% / Zoom ±, hand-drag panning.
  - `DiagnosticsPanel`: Compact key-value readout of all `PipelineDiagnostics` fields (geometry mode, skew angle, illumination spread, noise sigma, sharpness variance, FFT periodic status, applied vs. skipped filters).
  - `ControlsPanel`: Auto (Symptom-Gated) defaults loaded from `configs/locked_pipeline.json` (falling back to `PipelineConfig()`), plus manual override controls (Rotation `0/90/180/270`, Perspective Warp toggle, Illumination Method combo, Force FFT Notch toggle, Median Override toggle, Output Mode combo) and a **Re-run Pipeline** button.
- `gui/app.py`: Clean native Qt 6 layout:
  - Top toolbar: **Open Image...**, **Re-run**, **Copy Enhanced Text**, **Save Enhanced Image...**, **Export Text (.txt)...**, status indicator, collapsible non-blocking `error_banner`.
  - Center splitter: Left/Top visual tabs (**Before vs. After** side-by-side `ImageCanvas` pair + **Stage Inspector** tabs for Luminance, Geometry, FFT Spectrum, Illumination, Denoise/Sharpen, Binarized, Final OCR Input); Right panel with **Detected Symptoms** (`DiagnosticsPanel`), **Manual Overrides** (`ControlsPanel`), and **Extracted Text** tabs (**Enhanced OCR** copyable read-only `QPlainTextEdit` + **Raw OCR** comparison tab with word count & confidence delta).
  - Supports drag-and-drop image files onto the window; cleanly handles empty OCR text with a helpful status message (`"Pipeline completed — no text detected"`).
- `scripts/launch_gui.py`: Entrypoint launching `DocumentOcrWindow`, plus `--image <path> --screenshot <out.png>` mode that waits for worker completion and saves `win.grab().save(...)` for documentation/notebook use.

- [ ] **Step 4: Run headless Qt tests and capture a real WarpDoc GUI screenshot**

Run:
1. `QT_QPA_PLATFORM=offscreen uv run pytest tests/test_gui.py -v` -> Expected: all 3 tests PASS with zero segfaults or Qt plugin warnings.
2. `QT_QPA_PLATFORM=offscreen uv run python scripts/launch_gui.py --image WarpDoc/image/rotate/0000.jpg --screenshot outputs/eval/figures/gui_screenshot.png` -> Expected: exits 0 and writes a valid non-empty PNG showing side-by-side Before/After, diagnostics, and extracted OCR text.

- [ ] **Step 5: Commit**

```bash
git add src/cv_doc_ocr/gui/__init__.py src/cv_doc_ocr/gui/worker.py src/cv_doc_ocr/gui/widgets.py src/cv_doc_ocr/gui/app.py scripts/launch_gui.py tests/test_gui.py
git commit -m "feat: build native PySide6 desktop GUI with stage inspector and copyable OCR"
```

---

### Task 9: Walkthrough Jupyter Notebook & Project Documentation

**Files:**
- Create: `notebooks/walkthrough.ipynb`
- Create: `README.md`

**Interfaces:**
- Consumes: `outputs/audit/dataset_summary.json`, `outputs/benchmark/ablation_summary.json`, `configs/locked_pipeline.json`, `outputs/eval/summary_metrics.json`, `outputs/eval/per_image_metrics.csv`, `outputs/eval/figures/*.png`, `cv_doc_ocr.pipeline`, `cv_doc_ocr.ocr`
- Produces: Executed `notebooks/walkthrough.ipynb` with inline plots/tables and zero cell errors, plus `README.md`.

- [ ] **Step 1: Author `notebooks/walkthrough.ipynb` covering Phases 1–4**

Structure the notebook into 5 concise, well-narrated sections (code cells import from `cv_doc_ocr` rather than duplicating pipeline logic):
1. **Phase 1 — WarpDoc Dataset Audit:** Load `outputs/audit/dataset_summary.json`, render per-category count/resolution/symptom summary table and a 2×3 grid of raw WarpDoc category samples.
2. **Phase 2 — Symptom-Gated Classical Pipeline Walkthrough:** Load `configs/locked_pipeline.json`, run `run_pipeline` live on representative samples (`perspective`, `rotate`, `fold`, `incomplete`), display intermediate stage strips alongside printed `PipelineDiagnostics`.
3. **Frequency-Domain Justification & Controlled Proof:** Display `outputs/eval/figures/fft_spectral_proof.png` and report the exact % of WarpDoc images where periodic notch filtering was cleanly skipped (`fft_filter_applied=False`), proving rubric degradation-alignment.
4. **Phase 3 — Ablation & Full 1,020-Image OCR Evaluation:** Display `ablation_summary.json` comparison table, full 1,020-image Before vs. After CER/WER/Word F1/Confidence table by category, inline charts (`cer_wer_by_category.png`, `word_f1_by_category.png`), representative side-by-side Before/After text diffs, and honest Failure Cases analysis.
5. **Phase 4 — Native PySide6 Desktop Application:** Display `outputs/eval/figures/gui_screenshot.png` and launch instructions.

- [ ] **Step 2: Execute the notebook end-to-end and verify zero errors**

Run: `uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 notebooks/walkthrough.ipynb`
Expected: exit code 0, zero tracebacks, all figures and metric tables embedded inline.

- [ ] **Step 3: Write `README.md` and run the full project test suite**

Write `README.md` documenting: prerequisites (Tesseract 5 `eng`, Python 3.12 / `uv`), setup (`uv sync` and `pip install -r requirements.txt` fallback), dataset placement (`WarpDoc/image/` + `WarpDoc/digital/`), exact commands for Phase 1 audit, Phase 2 ablation, Phase 3 full 1,020-image batch, Phase 4 desktop GUI launch, Jupyter notebook, and pytest verification.

Run full verification suite:
`QT_QPA_PLATFORM=offscreen uv run pytest -v`
Expected: 100% of unit and GUI tests PASS, and `outputs/enhanced/` contains exactly 1,020 PNG files.

- [ ] **Step 4: Commit**

```bash
git add notebooks/walkthrough.ipynb README.md
git commit -m "docs: add executed walkthrough notebook and project README"
```
