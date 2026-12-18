<div align="center">

<h1>Classical CV Document Preprocessing &amp; OCR Pipeline</h1>

<p>
Symptom-gated classical Computer Vision (<code>OpenCV</code>, <code>NumPy</code>, <code>SciPy</code> — zero ML preprocessing) pipeline, full <strong>1,020-page</strong> WarpDoc Tesseract 5 OCR benchmark, native <strong>PySide6</strong> desktop inspector, and walkthrough notebook.
</p>

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![Classical CV](https://img.shields.io/badge/Classical_CV-OpenCV_%C2%B7_NumPy_%C2%B7_SciPy-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![OCR](https://img.shields.io/badge/OCR-Tesseract_5_(eng)-2ea44f?style=flat-square)
![GUI](https://img.shields.io/badge/GUI-PySide6_(Qt_6)-41CD52?style=flat-square&logo=qt&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-WarpDoc_1%2C020_Pages-1f6feb?style=flat-square)
![Mean CER](https://img.shields.io/badge/Mean_CER-0.6683_%E2%86%92_0.4903-1f6feb?style=flat-square)
![Word F1](https://img.shields.io/badge/Word_F1-0.4000_%E2%86%92_0.5880-2ea44f?style=flat-square)

<p>
<a href="#how-to-run">How to Run</a> ·
<a href="#evaluation-results">Evaluation Results</a> ·
<a href="#pipeline-architecture">Pipeline Architecture</a> ·
<a href="#60-image-ablation-study">Ablation Study</a> ·
<a href="#dataset-download-and-audit">Dataset &amp; Download</a> ·
<a href="#interactive-pyside6-desktop-gui">Desktop GUI</a> ·
<a href="#repository-and-outputs-structure">Project Structure</a> ·
<a href="#limitations-and-failure-analysis">Failure Analysis</a>
</p>

</div>

> [!IMPORTANT]
> **Dataset excluded from Git:** `WarpDoc/` and heavy or photo-bearing `outputs/` (`enhanced/`, sample/failure panels, JSONL caches) are ignored in `.gitignore`. Only the 8 lightweight numeric benchmark charts and summaries (`outputs/benchmark/`, `outputs/eval/summary_metrics.json`, `outputs/eval/figures/{cer_wer,word_f1}_by_category.png`, and `outputs/audit/{category_overview.png,dataset_summary.json}`) are kept for GitHub display below. Download `WarpDoc/` from [Google Drive](https://drive.google.com/file/d/1UHzgERrRR6E08bpL1AyCzD01bFczlAVP/view?usp=share_link) and extract it into the repository root to re-run batch evaluation or dataset-backed tests; CLI commands auto-create any missing output subdirectories on demand.

---

## Evaluation Results

Evaluated with `configs/locked_config.json` across all **1,020** real camera-captured pages in `WarpDoc/image/` (`170` per category, `0` empty references) using Tesseract 5 (`--oem 3 --psm 3`, `eng`) against clean `WarpDoc/digital/` reference text.

### Headline KPI Scorecard (`N = 1,020` WarpDoc Pages)

| Metric | Raw Camera Photo | Enhanced Output | Net Impact |
| :--- | :---: | :---: | :--- |
| **Mean CER** (↓ better) | `0.6683` | **`0.4903`** | **`-0.1779`** (`-26.6%` relative) |
| **Median CER** (↓ better) | `0.6967` | **`0.4786`** | **`-0.2181`** (`-31.3%` relative) |
| **Mean WER** (↓ better) | `0.7836` | **`0.6454`** | **`-0.1382`** |
| **Mean Word F1** (↑ better) | `0.4000` | **`0.5880`** | **`+0.1880`** (`+47.0%` relative) |
| **Mean Tesseract Confidence** | `58.12%` | **`66.25%`** | **`+8.13 pp`** |
| **Mean Alpha Words / Page** | `261.4` | **`384.7`** | **`+123.3 words`** |
| **Pages with CER Improved** | — | **`70.29%`** | `717 / 1,020` pages |
| **2D FFT Periodic Notch Skipped** | — | **`100.0%`** | `0` false triggers on WarpDoc |
| **Geometry Modes Used** | — | **`158` / `847` / `15`** | `perspective_warp` / `masked_bbox_crop` / `full_frame` |
| **Disk Footprint** | `2,212.64 MB` (`JPG`) | `1,255.33 MB` (`PNG`) | Lossless 8-bit grayscale (`L`) |

### Per-Category OCR Benchmark (`170` Pages / Category)

| Category | Pages | Raw CER | Enh CER | CER Δ | Raw Med CER | Enh Med CER | Raw WER | Enh WER | Raw F1 | Enh F1 | F1 Δ | Improved | Modes (`warp`/`crop`/`full`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `curved` | 170 | 0.5633 | **0.4618** | -0.1014 | 0.5846 | **0.4465** | 0.7023 | **0.6152** | 0.5120 | **0.6237** | +0.1117 | 69.41% | `22 / 147 / 1` |
| `fold` | 170 | 0.6643 | **0.6179** | -0.0463 | 0.6672 | **0.5247** | 0.8160 | **0.8064** | 0.4636 | **0.5554** | +0.0918 | 68.24% | `34 / 134 / 2` |
| `incomplete` | 170 | 0.4751 | **0.3884** | -0.0866 | 0.4584 | **0.3299** | 0.5987 | **0.5280** | 0.5977 | **0.6741** | +0.0764 | 60.59% | `19 / 148 / 3` |
| `perspective` | 170 | 0.7325 | **0.4927** | -0.2398 | 0.7877 | **0.5481** | 0.8249 | **0.6219** | 0.3231 | **0.5671** | +0.2440 | 81.76% | `30 / 136 / 4` |
| `random` | 170 | 0.5929 | **0.5724** | -0.0205 | 0.6178 | **0.6037** | 0.7684 | **0.7490** | 0.4887 | **0.5082** | +0.0195 | 55.29% | `30 / 136 / 4` |
| `rotate` | 170 | 0.9816 | **0.4086** | -0.5730 | 1.0000 | **0.2974** | 0.9911 | **0.5520** | 0.0147 | **0.5993** | +0.5846 | 86.47% | `23 / 146 / 1` |
| **Overall** | **1,020** | **0.6683** | **0.4903** | **-0.1779** | **0.6967** | **0.4786** | **0.7836** | **0.6454** | **0.4000** | **0.5880** | **+0.1880** | **70.29%** | **`158 / 847 / 15`** |

![CER and WER by Category across 1,020 WarpDoc Pages](outputs/eval/figures/cer_wer_by_category.png)

![Word F1 by Category across 1,020 WarpDoc Pages](outputs/eval/figures/word_f1_by_category.png)

*Source metrics: [`outputs/eval/summary_metrics.json`](outputs/eval/summary_metrics.json)*

### Standout OCR Rescues (Zero-Word Raw → High-Accuracy Recovery)

| Sample | Geometry & Applied Rotation | Alpha Words (Raw → Enh) | CER (Raw → Enh) | Word F1 (Raw → Enh) |
| :--- | :--- | :---: | :---: | :---: |
| `perspective/0027` | `perspective_warp`, `0.00°` | `0 → 574` | `1.0000 → 0.0049` | `0.0000 → 0.9948` |
| `rotate/0028` | `masked_bbox_crop`, `+16.00°` | `0 → 818` | `1.0000 → 0.0087` | `0.0000 → 0.9833` |
| `incomplete/0091` | `masked_bbox_crop`, `0.00°` | `0 → 703` | `1.0000 → 0.0284` | `0.0000 → 0.9102` |
| `curved/0008` | `masked_bbox_crop`, `-23.75°` | `2 → 649` | `0.9975 → 0.1548` | `0.0000 → 0.9333` |
| `random/0165` | `masked_bbox_crop`, `0.00°` | `5 → 535` | `0.9917 → 0.1714` | `0.0175 → 0.7915` |

---

## Pipeline Architecture

Every image passes through a single deterministic classical backbone (`src/cv_doc_ocr/pipeline.py`) that measures image statistics at each stage before deciding whether and how strongly to apply a filter:

```mermaid
flowchart TD
    IN["Input: EXIF-normalized BGR via io_utils.load_image_bgr"] --> S1["Stage 1: YCrCb Luminance + LAB Paper Cue"]
    S1 --> S2Q{"Stage 2: Valid 4-Point Quad?"}
    S2Q -- "Yes (158 pages)" --> S2W["perspective_warp"]
    S2Q -- "No (847 / 15 pages)" --> S2F["masked_bbox_crop / full_frame"]
    S2W --> S2D["Projection-Profile Deskew if angle > 0.5 deg"]
    S2F --> S2D
    S2D --> S3Q{"Stage 3: 2D FFT Off-Axis Peak Z >= 7.0?"}
    S3Q -- "Yes" --> S3N["Smooth Gaussian Band-Reject Notch (sigma = 5.0)"]
    S3Q -- "No (100% of WarpDoc)" --> S4["Stage 4: Spatial Background Division + P1-P99 + CLAHE if spread >= 18"]
    S3N --> S4
    S4 --> S5["Stage 5: Bilateral Denoise if noise_sigma > 2.5 + Blur-Scaled USM"]
    S5 --> S6["Stage 6: Sauvola / Gaussian Adaptive Binarization + Speckle Cleanup"]
    S6 --> OUT1["Locked OCR Output: Normalized Grayscale (Tesseract 5 LSTM)"]
    S6 --> OUT2["Binary Preview: 8-Connected Clean Sauvola Binary (GUI / Optional Mode)"]
```

### Stage-by-Stage Symptom & Threshold Reference

| Stage | Module & Entrypoint | Measured Symptom | Gate / Parameters | Behavior |
| :--- | :--- | :--- | :--- | :--- |
| **1. Color & Cue** | `geometry.py:extract_paper_cue` | `LAB` lightness & chroma (`color_cast_mean`) | `0.65 * L + 0.35 * (1 - chroma)` | Extracts `YCrCb` `Y` channel and chroma-suppressed paper map to reject colored backgrounds (grass, soil, red signs). |
| **2. Rectification & Deskew** | `geometry.py:rectify_page`, `estimate_skew_angle` | Mask solidity (`>= 0.86`), quad overlap (`>= 0.94`), blackhat row-diff peak ratio | `skew_threshold_deg = 0.5°`, `max_output_dim = 2400` | Scores multi-evidence document-mask candidates (paper-cue Otsu, LAB tight/shadow similarity, edge-cut variants, GrabCut) on ink capture, paper purity, boundary gradient support, solidity, and center prior, with `RETR_EXTERNAL` hole-fill; validates quads on coverage, angles, foreshortening, ink retention, planarity, and per-side edge support before `perspective_warp`, otherwise safe `masked_bbox_crop` / `full_frame`. Deskew is coarse/fine projection-profile search (`±15°` warp / `±60°` fallback) cross-validated by Docstrum neighbor-angle consensus, and the fallback path can apply guarded quadratic-baseline curvature dewarping. |
| **3. Frequency Diagnostic** | `frequency.py:detect_and_filter_periodic_noise` | 512×512 Hann 2D FFT MAD Z-score (`peak_prominence`) | `peak_z_threshold = 7.0`, `notch_sigma = 5.0` | Excludes DC (`r < 14`) and on-axis text streaks (`\|dx\| <= 5` or `\|dy\| <= 5`); checks conjugate pairs and applies Gaussian notches only if periodic spikes appear (with homomorphic filter also implemented). |
| **4. Illumination & Contrast** | `enhance.py:normalize_illumination` | Estimated background spread (`P95 - P5`) | `illumination_method = "background_division"`, `spread_threshold = 18.0`, `max_clahe_clip = 2.2` | Blends morphological-closing `background_division` (`alpha ∈ [0.35, 1.0]`), stretches `P1–P99`, and applies `8×8` CLAHE only when `illumination_spread >= 18.0`. |
| **5. Denoise & Sharpen** | `enhance.py:denoise_and_sharpen`, `estimate_noise_sigma` | Immerkaer 3×3 Laplacian `noise_sigma` & `laplacian_var` | `impulse_threshold = 0.008`, `impulse_diff = 60`, `noise_threshold = 2.5`, `sharpen_min = 0.25`, `sharpen_max = 1.1` | First a symptom-gated switching median (`median_denoise_impulse`): a pixel counts as an impulse only if near-black/near-white AND far (>60) from its 3×3 median; the stage runs only when the impulse fraction exceeds `0.008` and replaces only detected pixels, so text strokes are untouched. Then edge-preserving bilateral denoise (`d=5`, `sigmaSpace=25`) only when `noise_sigma > 2.5`, then blur-scaled Unsharp Mask (`sigma=1.0`). Gate verified on real data: fires on 30/30 supplementary salt-and-pepper images, 0/30 base originals, 0/30 plain WarpDoc sample pages. |
| **6. Segmentation** | `enhance.py:binarize_for_ocr` | Component area for speckle cleanup | `ocr_output_mode = "grayscale"`, `sauvola_window = 31`, `k = 0.2`, `min_speckle_area = 4` | Computes Sauvola (or Gaussian adaptive, `block=31`, `C=10`) with speckle removal; outputs normalized grayscale to Tesseract 5 LSTM per ablation winner. |

<details>
<summary><strong><code>configs/locked_config.json</code> (exact locked configuration)</strong></summary>

```json
{
  "max_output_dim": 2400,
  "skew_threshold_deg": 0.5,
  "peak_z_threshold": 7.0,
  "notch_sigma": 5.0,
  "illumination_method": "background_division",
  "spread_threshold": 18.0,
  "max_clahe_clip": 2.2,
  "noise_threshold": 2.5,
  "sharpen_min": 0.25,
  "sharpen_max": 1.1,
  "ocr_output_mode": "grayscale",
  "sauvola_window": 31,
  "sauvola_k": 0.2,
  "gaussian_block_size": 31,
  "gaussian_c": 10,
  "min_speckle_area": 4
}
```

</details>

---

## 60-Image Ablation Study

Controlled comparison across a deterministic stratified subset (**10 pages per category**, `outputs/benchmark/ablation_summary.json`):

| Variant | Mean CER ↓ | Median CER ↓ | Mean WER ↓ | Mean Word F1 ↑ | Mean Conf ↑ | Mean Alpha Words ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` (baseline) | 0.6800 | 0.7048 | 0.8010 | 0.3718 | 59.64 | 247.7 |
| **`spatial_gray` (locked winner)** | **0.4951** | **0.4820** | **0.6413** | **0.5700** | **62.88** | **342.2** |
| `spatial_sauvola` | 0.5410 | 0.5667 | 0.7223 | 0.4868 | 55.12 | 324.3 |
| `spatial_gaussian` | 0.5710 | 0.5504 | 0.7647 | 0.4496 | 53.51 | 316.2 |
| `homomorphic_sauvola` | 0.6038 | 0.6354 | 0.7747 | 0.4428 | 52.95 | 306.0 |
| `homomorphic_gray` | 0.6513 | 0.6867 | 0.7774 | 0.4308 | 55.46 | 266.4 |

![60-Image Stratified Ablation Benchmark](outputs/benchmark/ablation_chart.png)

*Source data: [`outputs/benchmark/ablation_summary.json`](outputs/benchmark/ablation_summary.json) · [`outputs/benchmark/ablation_per_image.csv`](outputs/benchmark/ablation_per_image.csv)*

- Spatial `background_division` consistently beat frequency-domain homomorphic filtering under shadows and varying paper tones.
- Illumination-normalized grayscale outperformed Sauvola and Gaussian adaptive binarization because Tesseract 5 LSTM preserves thin serif strokes more accurately from anti-aliased grayscale than hard binary edges.

---

## Dataset Download and Audit

- **Download WarpDoc:** [Google Drive Archive](https://drive.google.com/file/d/1UHzgERrRR6E08bpL1AyCzD01bFczlAVP/view?usp=share_link)

Extract the archive directly into the repository root:

```text
WarpDoc/
├── image/<category>/*.jpg      # Input camera-captured photos (1,020 total, 2,212.64 MB)
├── digital/<category>/*.jpg    # Clean reference renders (evaluation OCR ground truth ONLY)
├── digital_margin/             # Excluded and untouched
└── dataset_completion/         # Supplementary self-applied degradations (150 images, see below)
```

> [!NOTE]
> `WarpDoc/digital/` is used **strictly** as clean OCR reference ground truth for computing CER/WER/Word-F1 — it never enters the preprocessing pipeline. `io_utils.load_image_bgr` normalizes EXIF orientation (`exif_transpose`) and converts `L`, `CMYK`, and `RGBA` inputs to contiguous 8-bit BGR, while `index_warpdoc` ignores hidden files such as `.DS_Store`.

### Phase 1 Dataset Metadata Audit (`outputs/audit/dataset_summary.json`)

| Category | Pages | Dominant Resolutions | Mean Luminance | Luminance Std | Dynamic Range (P98−P2) | Non-Default EXIF |
| :--- | ---: | :--- | ---: | ---: | ---: | :--- |
| `curved` | 170 | `3024×4032` (75), `1536×2048` (35) | 128.67 | 67.51 | 211.38 | 0 |
| `fold` | 170 | `3024×4032` (75), `1536×2048` (41) | 128.36 | 68.01 | 211.76 | 0 |
| `incomplete` | 170 | `1536×2048` (112) | 126.36 | 66.03 | 208.42 | 0 |
| `perspective` | 170 | `3024×4032` (74), `1536×2048` (43) | 127.23 | 67.07 | 208.00 | 0 |
| `random` | 170 | `3024×4032` (75), `1536×2048` (61) | 124.72 | 68.98 | 212.23 | 1 (`0094.jpg`, EXIF 6) |
| `rotate` | 170 | `1536×2048` (161) | 129.04 | 63.40 | 206.36 | 0 |
| **Total** | **1,020** | **Width: 977–3024, Height: 1047–4032** | — | — | — | **1** |

![WarpDoc Dataset Category Overview](outputs/audit/category_overview.png)

*Source data: [`outputs/audit/dataset_summary.json`](outputs/audit/dataset_summary.json)*

---

### Supplementary Dataset Completion Set (`WarpDoc/dataset_completion/`)

WarpDoc contains real geometric and illumination degradations but no explicit
impulse noise, strong Gaussian grain, or periodic stripes. So that every
pipeline stage is exercised on data that actually contains its symptom, a
supplementary set applies the missing degradations ourselves to 30 real
captured base pages (2 photographed school-book pages from different books in
`test-sampels/`, plus 28 WarpDoc pages sampled across all six categories),
each in 5 versions — 150 images total (120 degraded):

| Folder | Count | Degradation applied | Pipeline stage it exercises |
| :--- | ---: | :--- | :--- |
| `base_originals/` | 30 | None (resized copy, max dimension 1600) | Reference for before/after |
| `salt_pepper/` | 30 | Impulse noise: 2% black + 2% white pixels | Symptom-gated switching-median filtering (`median_impulse_denoise`) |
| `gaussian_noise/` | 30 | Additive Gaussian noise, sigma = 18 | Immerkaer gate + bilateral denoise |
| `sinusoidal_periodic/` | 30 | Sinusoidal stripes, amplitude 32, 28 × 18 cycles/image | 2D FFT peak gate + Gaussian notch |
| `low_contrast_shadow/` | 30 | Contrast compressed to 45% plus shadow gradient | Background division + CLAHE |

Generation is deterministic; exact source path, dimensions, parameters, and
seed for every file are in `WarpDoc/dataset_completion/manifest.csv`, and the
full expansion log with remaining steps is in
`WarpDoc/dataset_completion/DATASET_EXPANSION_12_TO_30_PAGES.md`.
Before/after OCR metrics on the 120 degraded images (full pipeline, locked
config; reference = OCR of the clean `WarpDoc/digital` page for WarpDoc base
pages, OCR of the base original for the 2 photographed book pages; full data
in `outputs/eval/supplementary_metrics.json`, enhanced images in
`outputs/enhanced_supplementary/`):

| Condition | n | Mean CER raw → enhanced | Mean WER raw → enhanced | Word F1 raw → enhanced | Mean conf raw → enhanced | CER improved / worse / same |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| `salt_pepper` | 30 | 0.8346 → **0.7584** | 0.9475 → **0.8950** | 0.1289 → **0.1828** | 21.38 → **35.66** | 18 / 8 / 4 |
| `gaussian_noise` | 30 | 0.8039 → **0.6558** | 0.8671 → **0.8193** | 0.2107 → **0.2823** | 35.79 → **39.90** | 19 / 8 / 3 |
| `sinusoidal_periodic` | 30 | 0.7931 → 0.7957 | 0.8756 → 0.8947 | 0.1958 → 0.1888 | 34.51 → 27.97 | 12 / 12 / 6 |
| `low_contrast_shadow` | 30 | 0.8148 → **0.5579** | 0.8697 → **0.7390** | 0.2097 → **0.4289** | 46.31 → **53.63** | 26 / 3 / 1 |
| **Overall** | **120** | **0.8116 → 0.6920** | **0.8900 → 0.8370** | **0.1863 → 0.2707** | **34.50 → 39.29** | **75 / 31 / 14** |

Honest limits: these synthetic degradations are harsher than plain WarpDoc
(raw mean CER 0.81 vs 0.67), empty OCR only drops from 43/120 to 28/120, and
`sinusoidal_periodic` does not improve overall — the FFT notch gate fired on
only 15/30 of those images. The median gate fired on 30/30 salt-and-pepper
images inside the full pipeline (and, after illumination normalization, also
on some Gaussian/shadow pages, where replacing extreme pixels is harmless).

---

## Interactive PySide6 Desktop GUI

Native **PySide6 (Qt 6)** desktop application (`src/cv_doc_ocr/gui.py`, launched via `uv run cv-gui`) running preprocessing and Tesseract OCR off the UI thread via `QThread` + `_JobTracker` so rapid reloads or window close abort stale jobs cleanly:

- **Input & Viewport:** File dialog or drag-and-drop image loading into a zoomable/pannable `ImageCanvas` (`Fit View` + scroll wheel zoom).
- **Stage Inspection Tabs:** Side-by-side `Before vs After` splitter plus `1. Luminance`, `2. Geometry`, `3. FFT Spectrum`, `4. Illumination`, `5. Denoise/Sharp`, `6. Sauvola Binary`, and `Final OCR Input`.
- **Detected Symptoms & Pipeline Decisions:** Live readout of `geometry_mode`, `applied_rotation_deg`, `illumination_spread`, `noise_sigma`, `laplacian_var`, `fft_filter_applied` (with `peak_prominence` Z-score), `stages_applied`, and `stages_skipped`.
- **OCR Comparison & Export:** Side-by-side `Enhanced OCR` vs `Raw OCR (Before)` tabs with word/alpha/confidence stats, one-click clipboard copy, `.png` image export, and `.txt` export.

| CLI Flag | Description | Default |
| :--- | :--- | :--- |
| `--image <path>` | Optional initial document image to load and process on launch | `None` |
| `--screenshot <path>` | Process initial image, save window capture PNG, and exit cleanly | `None` |
| `--config <path>` | Path to custom `PipelineConfig` JSON file | `configs/locked_config.json` |

---

## How to Run

### 1. Prerequisites

- **Tesseract OCR 5+** with `eng` and `osd` traineddata installed on your `PATH`:
  - **macOS:** `brew install tesseract`
  - **Ubuntu / Debian:** `sudo apt update && sudo apt install -y tesseract-ocr tesseract-ocr-eng tesseract-ocr-osd`
  - **Windows:** `winget install UB-Mannheim.TesseractOCR` (or use the UB Mannheim installer and add the Tesseract folder to `PATH`)
  - **Verify:** `tesseract --version && tesseract --list-langs` (confirm both `eng` and `osd` are listed)
- **Python 3.12:** Installed automatically when using [`uv`](https://docs.astral.sh/uv/getting-started/installation/), or install Python 3.12 manually for standard `venv` + `pip`.

### 2. Clone & Install

```bash
git clone https://github.com/omarbadrJr/cv-final.git && cd cv-final
```

**Option A — `uv` (Recommended):** Creates `.venv`, provisions Python 3.12, installs runtime + dev dependencies (`pytest`), and registers `cv-gui` and `cv-eval`:

```bash
uv sync --python 3.12
```

**Option B — Standard `venv` + `pip`:** (`requirements.txt` already includes `-e .`, which registers `cv-gui` and `cv-eval`; install `pytest` separately if running tests):

```bash
# macOS / Linux
python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt

# Windows (PowerShell)
py -3.12 -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt

# Optional (to run tests without uv)
pip install pytest
```

> [!TIP]
> With **`uv`**, prefix commands with `uv run ...` (no manual `.venv` activation needed). With an **activated `.venv`**, run `cv-gui`, `cv-eval`, or `pytest` directly. In VS Code / Cursor, select `./.venv/bin/python` as the Python interpreter so IDE imports resolve cleanly.

### 3. Launch the Desktop GUI (No Dataset Required)

You can inspect individual document/book photos right away without downloading WarpDoc:

```bash
# Launch the interactive GUI (open via file picker or drag-and-drop)
uv run cv-gui

# Launch directly with a specific image
uv run cv-gui --image path/to/your_page.jpg
```

Run the GUI-only tests without downloading `WarpDoc/`:

```bash
# macOS / Linux
QT_QPA_PLATFORM=offscreen uv run pytest tests/test_gui.py -v

# Windows (PowerShell)
$env:QT_QPA_PLATFORM="offscreen"; uv run pytest tests/test_gui.py -v
```

### 4. Reproduce the Full 1,020-Page WarpDoc Pipeline & Benchmarks (Dataset Required)

Download the WarpDoc archive from [Google Drive](https://drive.google.com/file/d/1UHzgERrRR6E08bpL1AyCzD01bFczlAVP/view?usp=share_link) and extract it into the repository root so `WarpDoc/image/` and `WarpDoc/digital/` sit at `./WarpDoc/`. All `outputs/` subdirectories are created automatically on demand.

1. **Phase 1 — Dataset Metadata Audit (1,020 images)** → writes `outputs/audit/{dataset_audit.csv,dataset_summary.json,category_overview.png}`:
   ```bash
   uv run python -m cv_doc_ocr.io_utils --warpdoc-root WarpDoc --output-dir outputs/audit
   ```
2. **Phase 2 — 60-Image Stratified Ablation & Config Lock** → writes `outputs/benchmark/{ablation_summary.json,ablation_per_image.csv,ablation_chart.png}`:
   ```bash
   uv run cv-eval benchmark --workers 8
   ```
3. **Phase 3 — Full 1,020-Image Batch Preprocessing, OCR & Visuals** → writes `outputs/enhanced/` and `outputs/eval/` *(resume-safe via config hash; pass `--no-resume` to recompute from scratch, or adjust `--workers` to match your CPU cores)*:
   ```bash
   uv run cv-eval batch --config configs/locked_config.json --workers 8
   ```
   To regenerate only charts and sample/failure panels from an existing `outputs/eval/per_image_metrics.csv`:
   ```bash
   uv run cv-eval visuals
   ```
4. **Optional — GUI Screenshot for Notebook Cell 12** → saves `outputs/eval/figures/gui_screenshot.png`:
   ```bash
   QT_QPA_PLATFORM=offscreen uv run cv-gui \
     --image WarpDoc/image/rotate/0000.jpg \
     --screenshot outputs/eval/figures/gui_screenshot.png
   ```
5. **Walkthrough Jupyter Notebook** *(reads generated artifacts from Steps 1–4 under `outputs/`)*:
   ```bash
   uv run jupyter notebook notebooks/walkthrough.ipynb
   ```
6. **Full Test Suite (31 tests, requires `WarpDoc/`)**:
   ```bash
   # macOS / Linux
   QT_QPA_PLATFORM=offscreen uv run pytest -v

   # Windows (PowerShell)
   $env:QT_QPA_PLATFORM="offscreen"; uv run pytest -v
   ```

### 5. Troubleshooting

| Issue | Fix |
| :--- | :--- |
| `ModuleNotFoundError` for `PySide6`, `pytesseract`, or `cv2` | Run commands via `uv run ...` or activate `.venv` first; in VS Code / Cursor set the interpreter to `./.venv/bin/python`. |
| `TesseractNotFoundError` or missing `eng` / `osd` language data | Install Tesseract 5+ and verify `tesseract --version && tesseract --list-langs` succeeds in the same shell. |
| `.venv/bin/pytest` (or another script) fails with `No such file or directory` after moving or renaming the project folder | Refresh `.venv` entry-point shebangs with `uv sync --python 3.12` (or invoke `uv run python -m pytest -v`). |

---

## Repository and Outputs Structure

### Tracked Repository Layout
```text
.
├── configs/
│   └── locked_config.json      # Ablation-locked PipelineConfig parameters
├── notebooks/
│   └── walkthrough.ipynb       # End-to-end Phases 1–4 visual walkthrough notebook
├── src/cv_doc_ocr/
│   ├── __init__.py
│   ├── io_utils.py             # Dataset indexer, EXIF/CMYK-safe loader, compact PNG writer, audit CLI
│   ├── geometry.py             # YCrCb/LAB paper cue, multi-evidence mask detection (LAB similarity, edge-cut, GrabCut), perspective warp / crop fallback, Docstrum-verified deskew, curvature dewarping
│   ├── frequency.py            # 2D FFT MAD peak detector, smooth Gaussian notch, homomorphic filter
│   ├── enhance.py              # Illumination division, CLAHE, bilateral denoise, USM, Sauvola/Gaussian binarization
│   ├── pipeline.py             # PipelineConfig JSON I/O, PipelineResult, run_pipeline() backbone
│   ├── ocr.py                  # Multiprocess-safe Tesseract wrapper (OMP_THREAD_LIMIT=1) & CER/WER/F1 metrics
│   ├── eval.py                 # Ablation benchmark, resume-safe batch runner, charts & sample generators
│   ├── gui.py                  # Native PySide6 desktop GUI (QThread worker, ImageCanvas, cv-gui CLI)
│   └── app_icon.svg            # Single-eye vector desktop app icon loaded by gui.py
├── tests/
│   ├── conftest.py
│   ├── test_gui.py
│   ├── test_io.py
│   ├── test_median_impulse.py
│   ├── test_ocr_and_eval.py
│   └── test_pipeline.py
├── pyproject.toml
├── requirements.txt
└── uv.lock
```

<details>
<summary><strong><code>outputs/</code> breakdown: 8 lightweight numeric benchmarks tracked vs. heavy outputs git-ignored</strong></summary>

```text
outputs/
├── audit/
│   ├── category_overview.png   # [tracked] Category counts, luminance, and dynamic range chart
│   ├── dataset_summary.json    # [tracked] Aggregate resolution & luminance summary
│   └── dataset_audit.csv       # [ignored] Per-image metadata table
├── benchmark/
│   ├── ablation_chart.png      # [tracked] 60-image variant comparison bar chart
│   ├── ablation_per_image.csv  # [tracked] 60-image x 6-variant benchmark CSV
│   └── ablation_summary.json   # [tracked] Stratified ablation winner summary
├── enhanced/<category>/
│   └── <stem>.png              # [ignored] 1,020 lossless compressed grayscale PNGs
└── eval/
    ├── summary_metrics.json    # [tracked] Overall & per-category 1,020-image OCR summary
    ├── figures/
    │   ├── cer_wer_by_category.png       # [tracked] 1,020-page CER & WER bar chart
    │   ├── word_f1_by_category.png       # [tracked] 1,020-page Word F1 bar chart
    │   ├── stage_progression_samples.png # [ignored] Photo-bearing 6-stage strip
    │   ├── fft_spectral_proof.png        # [ignored] Photo-bearing FFT proof figure
    │   └── gui_screenshot.png            # [ignored] GUI screenshot containing sample page
    ├── per_image_metrics.csv   # [ignored] 1,020-row per-image OCR metrics
    ├── results.jsonl           # [ignored] Full extracted text cache
    ├── digital_gt_cache.jsonl  # [ignored] Reference OCR text cache
    ├── representative_samples/ # [ignored] Photo-bearing best sample panels & diffs
    └── failure_cases/          # [ignored] Photo-bearing failure panels & diffs
```

</details>

---

## Limitations and Failure Analysis

Inspecting the 6 lowest `cer_improvement` cases in `outputs/eval/failure_cases/` separates **evaluation ground-truth artifacts** (where `WarpDoc/digital/` Tesseract OCR itself missed text that the enhanced camera photo successfully recovered) from **genuine classical-CV failures**:

| Case | Mode & Angle | Raw → Enh CER | Alpha Words (Raw → Enh) | Observed Cause in Failure Logs & Diffs |
| :--- | :--- | :---: | :---: | :--- |
| `fold/0166` | `masked_bbox_crop`, `-3.25°` | `2.1282 → 10.7436` | `18 → 78` | **Reference truncation:** Digital OCR reference captured only `39` chars (`"x. www.youtube.com/shell WwW) LET'S GO."`), whereas enhancement recovered `448` chars of full body copy, inflating Levenshtein insertion CER (`F1: 0.2941 → 0.0612`). |
| `fold/0140` | `perspective_warp`, `+3.75°` | `4.4286 → 8.0952` | `9 → 24` | **Reference truncation:** Digital OCR reference captured only `21` chars (`"SAN JUAN Jost Van Dy!"`) while enhancement read `186` chars of brochure copy, inflating insertion CER. |
| `curved/0144` | `perspective_warp`, `0.00°` | `0.1167 → 2.1250` | `19 → 61` | **Reference truncation:** Digital OCR reference captured `120` chars (`"Maya Angelou left behind..."`), whereas enhancement surfaced `363` chars of surrounding magazine text (`spread = 149.0`). |
| `random/0121` | `perspective_warp`, `-4.00°` | `0.0289 → 0.9681` | `164 → 3` | **False quad crop:** Extreme uneven lighting (`spread = 132.0`) caused `perspective_warp` to lock onto a small sub-region, dropping most of the `1,004`-char page (`enh_len = 33`). |
| `random/0138` | `masked_bbox_crop`, `+60.00°` | `0.1584 → 1.0000` | `34 → 0` | **Spurious deskew rotation:** Severe crumpling and non-text background structure triggered a `+60.00°` projection-profile rotation clamp (`enh_len = 0`). |
| `incomplete/0087` | `perspective_warp`, `-5.00°` | `0.1716 → 1.0000` | `887 → 0` | **False quad on partial page:** High illumination spread (`82.0`) and incomplete page boundaries caused an invalid perspective warp that lost the `6,528`-char text body (`enh_len = 0`). |

### Key Architectural Boundaries
1. **Guarded curvature handling:** 4-point homography (`perspective_warp`) and affine rotation cannot flatten 3D cylindrical curvature (`curved`) or sharp multi-plane creases (`fold`, `random`). A quadratic-baseline curvature dewarp runs only on the `masked_bbox_crop` / `full_frame` path when at least 5 consistent text-line baselines pass Jacobian and displacement safety gates; pages that fail those gates keep their curvature rather than risk distorting text.
2. **Luminance/chroma page segmentation sensitivity:** Without learned semantic page boundaries, severe shading (`random/0121`) or incomplete page edges (`incomplete/0087`) can occasionally produce an over-tight quad instead of triggering `masked_bbox_crop`.
3. **Global projection-profile deskew sensitivity:** Strong background lines or deep diagonal crumple shadows inside a fallback crop can dominate horizontal projection energy (`random/0138`).
