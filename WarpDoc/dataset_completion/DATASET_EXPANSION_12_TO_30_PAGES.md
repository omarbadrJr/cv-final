# Dataset Expansion: 12 to 30 Base Pages (60 to 150 Images)

## Why this folder exists

The main WarpDoc evaluation covers real geometric and illumination
degradations (curved, fold, incomplete, perspective, random, rotate), but it
does not contain explicit impulse noise, strong Gaussian grain, or periodic
stripes. Following the TA clarification that the data must contain every
degradation type and that applying noise ourselves is acceptable, this
supplementary set applies the missing degradations to real captured pages so
every pipeline stage is exercised on data that actually contains its symptom.

## Contents

30 base pages, each in 5 versions (150 images total, 120 of them degraded):

| Folder | Count | Degradation applied |
| --- | ---: | --- |
| `base_originals/` | 30 | None (resized copy, max dimension 1600) |
| `salt_pepper/` | 30 | Impulse noise: 2% black + 2% white pixels |
| `gaussian_noise/` | 30 | Additive Gaussian noise, sigma = 18 |
| `sinusoidal_periodic/` | 30 | Sinusoidal stripes, amplitude 32, 28 x 18 cycles/image |
| `low_contrast_shadow/` | 30 | Contrast compressed to 45% plus a shadow gradient |

Base pages: 2 photographed school-book pages from `test-sampels/` (different
books) plus 28 WarpDoc pages sampled across all six categories. Exact source
path, dimensions, parameters, and random seed for every file are recorded in
`manifest.csv` (150 rows). Generation is deterministic (seeds
20261218-20261247).

## How each category maps to the pipeline

- `salt_pepper/` -> symptom-gated switching-median filtering
  (`median_impulse_denoise`, implemented and measured 2026-12-18; see
  below).
- `gaussian_noise/` -> Immerkaer noise estimate rises above the 2.5 gate, so
  the bilateral denoise stage fires.
- `sinusoidal_periodic/` -> off-axis FFT peaks exceed the z = 7 gate, so the
  Gaussian notch stage fires (it correctly skips 100% of plain WarpDoc).
- `low_contrast_shadow/` -> illumination spread rises, so background division
  and CLAHE fire at full strength.

## Change log

### 2026-12-18 (evening) — expanded from 12 to 30 base pages

Reason: with 12 base pages, each degradation had only 12 images, so
per-condition metric averages were unstable and the set alone did not pass
the assignment's 100-page minimum. The TA also gives dedicated marks for the
form/shape of the data and wants tests on several images from different
books, so the supplementary set was enlarged. This file was renamed from
`PLAN.md` to `DATASET_EXPANSION_12_TO_30_PAGES.md` at the same time so its
name says what happened to the data.

What changed, exactly:

1. Added 18 new base pages, 3 from each WarpDoc category, none overlapping
   the existing pages: `curved`, `fold`, `incomplete`, `perspective`,
   `random`, `rotate` at indices `0010`, `0060`, `0110`
   (e.g. `WarpDoc/image/curved/0010.jpg` ->
   `base_originals/warpdoc_curved_0010.jpg`). The 2 photographed book pages
   and the original 10 WarpDoc pages were kept exactly as they were.
2. Applied the same 4 degradations with the same parameters as before to
   every new page (salt-and-pepper 2% black + 2% white, Gaussian sigma = 18,
   sinusoidal amplitude 32 at 28 x 18 cycles/image, low-contrast/shadow 45%
   contrast + 0.45-1.0 gradient), max dimension 1600, JPEG quality 92.
   New images: 18 x 5 = 90, taking the folder from 60 to 150 images
   (30 per folder, 120 degraded).
3. Deterministic seeds continued the existing scheme: the new pages use
   seeds 20261230-20261247 (one per base page, in category order curved,
   fold, incomplete, perspective, random, rotate; indices 0010, 0060, 0110
   within each category).
4. `manifest.csv`: appended 90 rows for the new files (150 rows total);
   existing rows untouched.
5. `preview_contact_sheet.jpg`: regenerated to cover all 150 images
   (10 columns x 15 rows of thumbnails, grouped by base page).
6. Verified after generation: 30 images in each of the 5 folders, every
   manifest row points to an existing file, and none of the pre-existing
   60 images changed (SHA-256 checked before/after; only the contact sheet
   was rewritten). A second accidental run of the generation script was
   stopped by its refuse-to-overwrite guard before writing anything.
7. No pipeline code was changed for this expansion. The generation script
   lives outside the project (`~/Desktop/expand_dataset.py`) and is not
   part of the submission.

### 2026-12-18 (afternoon) — supplementary set created

Created with 12 base pages (2 photographed school-book pages from different
books + 10 WarpDoc pages across the six categories) x 5 versions = 60
images, seeds 20261218-20261229, documented in `manifest.csv` and
`preview_contact_sheet.jpg`. No code changes; README only.

## Done after the expansion (2026-12-18 night)

1. Symptom-gated switching-median stage implemented
   (`median_denoise_impulse` in `enhance.py`, wired into
   `denoise_and_sharpen` before the bilateral filter;
   `impulse_threshold = 0.008`, `impulse_diff = 60` in `PipelineConfig` and
   `configs/locked_config.json`; diagnostics `impulse_fraction` /
   `median_applied`, stage name `median_impulse_denoise`). The threshold was
   raised from an initial 0.0015 to 0.008 after gate verification showed
   salt-and-pepper impulse fractions of 0.0154-0.0342 vs at most 0.0064 on
   every other folder. Verified: fires 30/30 on `salt_pepper/`, 0/30 on
   `base_originals/`, `gaussian_noise/`, `sinusoidal_periodic/`,
   `low_contrast_shadow/`, and a 30-page plain WarpDoc sample. New tests in
   `tests/test_median_impulse.py`; full suite 31 passed.
2. Before/after pipeline + OCR metrics measured on the 120 degraded images
   (reference: OCR of the clean `WarpDoc/digital` page for WarpDoc base
   pages, OCR of the base original for the 2 photographed book pages).
   Overall mean CER 0.8116 -> 0.6920, mean WER 0.8900 -> 0.8370, word F1
   0.1863 -> 0.2707, confidence 34.50 -> 39.29; CER improved on 75/120,
   worse on 31, unchanged on 14; empty OCR 43 -> 28. Per condition, mean
   CER: salt_pepper 0.8346 -> 0.7584, gaussian_noise 0.8039 -> 0.6558,
   sinusoidal_periodic 0.7931 -> 0.7957 (no overall improvement; FFT notch
   gate fired on only 15/30), low_contrast_shadow 0.8148 -> 0.5579.
   Results: `outputs/eval/supplementary_metrics.json` +
   `outputs/eval/supplementary_per_image_metrics.csv`; enhanced images in
   `outputs/enhanced_supplementary/<condition>/`. Inside the full pipeline
   the median gate also fired on some Gaussian (24/30), sinusoidal (6/30),
   and shadow (6/30) pages after illumination normalization.

## Remaining steps (not done yet)

1. Photograph a few more pages from different physical books and add them as
   base pages if time allows.
2. Include this folder, its manifest, and its results in the technical
   report and the submission archive.
