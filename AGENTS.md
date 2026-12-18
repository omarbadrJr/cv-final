# AGENTS.md

## Project Overview & Hard Rules

Pure classical Computer Vision (`OpenCV`, `NumPy`, `SciPy`) document preprocessing pipeline, Tesseract 5 OCR benchmark across WarpDoc (`1,020` pages, 6 categories), and native PySide6 desktop GUI.

- **No ML/DL preprocessing:** Keep all Phase 2 stages classical (`geometry.py`, `frequency.py`, `enhance.py`).
- **Degradation alignment:** Both the switching-median impulse filter (`median_denoise_impulse` in `enhance.py`) and 2D FFT band-reject notch must remain symptom-gated so they skip clean WarpDoc pages while handling noisy/striped pages (`WarpDoc/dataset_completion/` and GUI uploads).
- **Ground-truth boundary:** `WarpDoc/image/` is the sole pipeline input; `WarpDoc/digital/` is strictly evaluation-only reference ground truth; `WarpDoc/digital_margin/` is excluded and untouched.
- **Zero raw dataset in Git:** Never commit or push `WarpDoc/image/`, `WarpDoc/digital/`, `WarpDoc/digital_margin/` (only `WarpDoc/dataset_completion/` is allowed per `.gitignore`), heavy/photo-bearing `outputs/` (`outputs/enhanced/`, `outputs/enhanced_supplementary/`, `outputs/eval/supplementary_*`, photo-bearing figures, `representative_samples/`, `failure_cases/`, `*.jsonl`, per-image CSVs), archive files (`*.zip`, `*.tar.gz`), or executed `notebooks/walkthrough.ipynb` cell outputs containing embedded dataset images. Only the 8 lightweight numeric benchmark charts/summaries explicitly un-ignored in `.gitignore` (`outputs/benchmark/`, `outputs/eval/summary_metrics.json`, `outputs/eval/figures/{cer_wer,word_f1}_by_category.png`, `outputs/audit/{category_overview.png,dataset_summary.json}`) may be tracked.

## Environment & Commands

- **Toolchain:** Python `3.12` managed via `uv` (`uv sync --python 3.12`) + system Tesseract OCR `5+` (`eng` and `osd` traineddata).
- **Dependency constraint:** Keep `opencv-python-headless` (never `opencv-python`) to prevent Qt platform plugin collisions with `PySide6`.
- **Commands:**
  - Test suite: `QT_QPA_PLATFORM=offscreen uv run pytest -v`
  - Phase 1 audit: `uv run python -m cv_doc_ocr.io_utils --warpdoc-root WarpDoc --output-dir outputs/audit`
  - Phase 2 ablation: `uv run cv-eval benchmark --workers 8`
  - Phase 3 batch + visuals: `uv run cv-eval batch --config configs/locked_config.json --workers 8`
  - Phase 4 desktop GUI: `uv run cv-gui`

## Codebase Map

- `configs/locked_config.json`: Ablation-locked `PipelineConfig` (`spatial_gray` winner).
- `src/cv_doc_ocr/pipeline.py`: `PipelineConfig`, `PipelineResult`, and 6-stage `run_pipeline()` orchestrator.
- `src/cv_doc_ocr/io_utils.py`: EXIF/CMYK/L/RGBA-safe `load_image_bgr()`, `index_warpdoc()` (skips dotfiles), `save_compact_output()`, metadata audit CLI.
- `src/cv_doc_ocr/geometry.py`: `YCrCb`/`LAB` paper cue, validated 4-point `perspective_warp` with `masked_bbox_crop`/`full_frame` fallback, coarse-to-fine projection-profile deskew.
- `src/cv_doc_ocr/frequency.py`: 512×512 Hann 2D FFT MAD Z-score peak detector, smooth Gaussian band-reject notch, Gaussian homomorphic filter.
- `src/cv_doc_ocr/enhance.py`: Spatial `background_division`, spread-gated CLAHE, symptom-gated `median_denoise_impulse`, Immerkaer noise-gated bilateral denoise, blur-scaled USM, Sauvola & Gaussian adaptive binarization.
- `src/cv_doc_ocr/ocr.py`: Tesseract wrapper (`OMP_THREAD_LIMIT=1`) and CER/WER/Word-F1 metrics.
- `src/cv_doc_ocr/eval.py`: Stratified ablation, resume-safe config-hashed batch runner, charts & failure reports.
- `src/cv_doc_ocr/gui.py`: PySide6 desktop GUI (`QThread` worker + `_JobTracker`, `ImageCanvas`, stage tabs, diagnostics panel, copy/export).
- `tests/`: Unit, regression, eval, and offscreen GUI tests (`conftest.py`, `test_io.py`, `test_pipeline.py`, `test_median_impulse.py`, `test_ocr_and_eval.py`, `test_gui.py`).

## Known Pitfalls & Invariants

- **Image loading:** Always use `io_utils.load_image_bgr()` instead of raw `cv2.imread()` (handles `WarpDoc/image/random/0094.jpg` EXIF orientation `6` and `L`/`CMYK` digital pages).
- **Tesseract concurrency:** Always set `OMP_THREAD_LIMIT=1` inside worker processes (`ProcessPoolExecutor`).
- **FFT peak mapping:** Spatial cycles across the image are resize-invariant; map 512×512 FFT peak offsets `(du, dv)` directly to full-res `(cy ± du, cx ± dv)` without scaling by image dimensions.
- **Geometry safety:** Preserve `RETR_EXTERNAL` hole-filling (prevents erasing dark interior figures) and strict quad gates (`solidity >= 0.86`, `inter >= 0.94`, `quad/mask <= 1.10`) so curved/incomplete pages fall back to `masked_bbox_crop` rather than clipping text.
- **Matplotlib in notebooks:** Keep `if "ipykernel" not in sys.modules: matplotlib.use("Agg")` in `io_utils.py` and `eval.py` so inline notebook plots are not suppressed.
- **GUI thread cleanup:** Keep `_JobTracker` stale-job checks and unparented `QThread` + `deleteLater` lifecycle; always run headless GUI commands and tests with `QT_QPA_PLATFORM=offscreen`.
- **Output directories:** All file writers must create parent directories via `mkdir(parents=True, exist_ok=True)` — never assume `outputs/` pre-exists.

## Verification Checklist

- Run `QT_QPA_PLATFORM=offscreen uv run pytest -v` after source edits.
- Before committing or pushing, verify `git status --short` and `git ls-files` contain zero raw dataset (`WarpDoc/{image,digital,digital_margin}/`; `WarpDoc/dataset_completion/` is allowed per `.gitignore`) or unapproved `outputs/` files (only the 8 numeric benchmark files explicitly un-ignored in `.gitignore` are allowed).
