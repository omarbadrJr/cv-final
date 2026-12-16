"""Phase 2/3 ablation benchmark, full 1,020-image batch runner, and evaluation visuals."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import cv2
import matplotlib
import numpy as np

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cv_doc_ocr.frequency import detect_and_filter_periodic_noise
from cv_doc_ocr.io_utils import DocumentRecord, WARPDOC_CATEGORIES, index_warpdoc, load_image_bgr, save_compact_output
from cv_doc_ocr.ocr import compute_cer, compute_wer, compute_word_f1, evaluate_pair, normalize_ocr_text, run_tesseract_ocr
from cv_doc_ocr.pipeline import PipelineConfig, run_pipeline


def _init_ocr_worker() -> None:
    os.environ["OMP_THREAD_LIMIT"] = "1"


def select_stratified_dev_slice(records: list[DocumentRecord], per_category: int = 10) -> list[DocumentRecord]:
    """Select an evenly spaced, deterministic stratified subset across all 6 categories."""
    selected: list[DocumentRecord] = []
    for cat in WARPDOC_CATEGORIES:
        cat_recs = sorted((r for r in records if r.category == cat), key=lambda r: r.stem)
        if not cat_recs:
            continue
        k = min(per_category, len(cat_recs))
        indices = np.linspace(0, len(cat_recs) - 1, k, dtype=int)
        for idx in indices:
            selected.append(cat_recs[int(idx)])
    return selected


def candidate_ablation_configs() -> dict[str, PipelineConfig]:
    """Return candidate preprocessing configurations comparing illumination & output modes."""
    return {
        "spatial_gray": PipelineConfig(illumination_method="background_division", ocr_output_mode="grayscale"),
        "spatial_sauvola": PipelineConfig(illumination_method="background_division", ocr_output_mode="sauvola"),
        "spatial_gaussian": PipelineConfig(illumination_method="background_division", ocr_output_mode="gaussian_adaptive"),
        "homomorphic_gray": PipelineConfig(illumination_method="homomorphic", ocr_output_mode="grayscale"),
        "homomorphic_sauvola": PipelineConfig(illumination_method="homomorphic", ocr_output_mode="sauvola"),
    }


def _resize_for_ocr_limit(img: np.ndarray, max_dim: int = 2400) -> np.ndarray:
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return img
    scale = max_dim / float(longest)
    return cv2.resize(img, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)


def _ablation_worker(args: tuple[DocumentRecord, list[tuple[str, dict[str, Any]]]]) -> list[dict[str, Any]]:
    record, cfg_items = args
    os.environ["OMP_THREAD_LIMIT"] = "1"

    dig_bgr = _resize_for_ocr_limit(load_image_bgr(record.digital_path), max_dim=2400)
    raw_bgr = load_image_bgr(record.image_path)

    gt_ocr = run_tesseract_ocr(dig_bgr)
    raw_ocr = run_tesseract_ocr(raw_bgr)
    empty_ref = not bool(normalize_ocr_text(gt_ocr.text))

    rows: list[dict[str, Any]] = [
        {
            "category": record.category,
            "stem": record.stem,
            "variant": "raw",
            "cer": round(compute_cer(gt_ocr.text, raw_ocr.text), 5),
            "wer": round(compute_wer(gt_ocr.text, raw_ocr.text), 5),
            "word_f1": round(compute_word_f1(gt_ocr.text, raw_ocr.text)[2], 5),
            "confidence": raw_ocr.mean_confidence,
            "alpha_words": raw_ocr.alpha_word_count,
            "fft_filter_applied": False,
            "geometry_mode": "raw",
            "empty_reference": empty_ref,
        }
    ]

    for name, cfg_dict in cfg_items:
        cfg = PipelineConfig(**cfg_dict)
        res = run_pipeline(raw_bgr, cfg, capture_stages=False)
        ocr_res = run_tesseract_ocr(res.ocr_input)
        rows.append(
            {
                "category": record.category,
                "stem": record.stem,
                "variant": name,
                "cer": round(compute_cer(gt_ocr.text, ocr_res.text), 5),
                "wer": round(compute_wer(gt_ocr.text, ocr_res.text), 5),
                "word_f1": round(compute_word_f1(gt_ocr.text, ocr_res.text)[2], 5),
                "confidence": ocr_res.mean_confidence,
                "alpha_words": ocr_res.alpha_word_count,
                "fft_filter_applied": bool(res.diagnostics["fft_filter_applied"]),
                "geometry_mode": str(res.diagnostics["geometry_mode"]),
                "empty_reference": empty_ref,
            }
        )
    return rows


def _aggregate_variant_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    eval_rows = [r for r in rows if not r["empty_reference"]] or rows
    return {
        "count": len(rows),
        "evaluated_count": len(eval_rows),
        "mean_cer": round(float(np.mean([r["cer"] for r in eval_rows])), 4),
        "median_cer": round(float(np.median([r["cer"] for r in eval_rows])), 4),
        "mean_wer": round(float(np.mean([r["wer"] for r in eval_rows])), 4),
        "median_wer": round(float(np.median([r["wer"] for r in eval_rows])), 4),
        "mean_word_f1": round(float(np.mean([r["word_f1"] for r in eval_rows])), 4),
        "mean_confidence": round(float(np.mean([r["confidence"] for r in rows])), 2),
        "mean_alpha_words": round(float(np.mean([r["alpha_words"] for r in rows])), 1),
        "fft_skipped_pct": round(100.0 * sum(1 for r in rows if not r["fft_filter_applied"]) / max(1, len(rows)), 2),
    }


def _plot_ablation_chart(summary_variants: dict[str, Any], out_path: Path) -> None:
    names = list(summary_variants.keys())
    cers = [summary_variants[n]["overall"]["mean_cer"] for n in names]
    wers = [summary_variants[n]["overall"]["mean_wer"] for n in names]
    f1s = [summary_variants[n]["overall"]["mean_word_f1"] for n in names]

    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4))
    colors = ["#888888" if n == "raw" else "#2b5c8f" for n in names]

    axes[0].bar(x, cers, color=colors)
    axes[0].set_title("Mean CER (Lower Better)")
    axes[0].set_xticks(x, names, rotation=25, ha="right")

    axes[1].bar(x, wers, color=colors)
    axes[1].set_title("Mean WER (Lower Better)")
    axes[1].set_xticks(x, names, rotation=25, ha="right")

    axes[2].bar(x, f1s, color=colors)
    axes[2].set_title("Mean Word F1 (Higher Better)")
    axes[2].set_xticks(x, names, rotation=25, ha="right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_dev_ablation(
    records: list[DocumentRecord],
    output_dir: Path | str,
    locked_config_path: Path | str,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Benchmark candidate pipeline configurations on a stratified dev slice and lock the winner."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    locked_path = Path(locked_config_path)

    configs = candidate_ablation_configs()
    cfg_items = [(name, asdict(cfg)) for name, cfg in configs.items()]
    tasks = [(rec, cfg_items) for rec in records]

    all_rows: list[dict[str, Any]] = []
    if len(tasks) > 1 and max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_ocr_worker) as pool:
            for chunk in pool.map(_ablation_worker, tasks):
                all_rows.extend(chunk)
    else:
        for t in tasks:
            all_rows.extend(_ablation_worker(t))

    csv_path = out_dir / "ablation_per_image.csv"
    fieldnames = [
        "category",
        "stem",
        "variant",
        "cer",
        "wer",
        "word_f1",
        "confidence",
        "alpha_words",
        "fft_filter_applied",
        "geometry_mode",
        "empty_reference",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    variants_order = ["raw", *configs.keys()]
    variants_summary: dict[str, Any] = {}
    for v in variants_order:
        v_rows = [r for r in all_rows if r["variant"] == v]
        by_cat = {}
        for cat in WARPDOC_CATEGORIES:
            cat_rows = [r for r in v_rows if r["category"] == cat]
            if cat_rows:
                by_cat[cat] = _aggregate_variant_rows(cat_rows)
        variants_summary[v] = {
            "overall": _aggregate_variant_rows(v_rows),
            "by_category": by_cat,
        }

    winner = min(
        configs.keys(),
        key=lambda k: (
            variants_summary[k]["overall"]["mean_cer"],
            -variants_summary[k]["overall"]["mean_word_f1"],
        ),
    )
    configs[winner].to_json(locked_path)

    summary = {
        "total_images": len(records),
        "winner": winner,
        "locked_config_path": str(locked_path),
        "variants": variants_summary,
    }
    with (out_dir / "ablation_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    _plot_ablation_chart(variants_summary, out_dir / "ablation_chart.png")
    return summary


_BATCH_CSV_FIELDS = [
    "category",
    "stem",
    "image_path",
    "enhanced_path",
    "raw_cer",
    "enhanced_cer",
    "cer_improvement",
    "raw_wer",
    "enhanced_wer",
    "wer_improvement",
    "raw_word_f1",
    "enhanced_word_f1",
    "f1_improvement",
    "empty_reference",
    "raw_confidence",
    "enhanced_confidence",
    "raw_alpha_words",
    "enhanced_alpha_words",
    "geometry_mode",
    "applied_rotation_deg",
    "illumination_spread",
    "noise_sigma",
    "laplacian_var",
    "fft_filter_applied",
]


def _batch_worker(args: tuple[DocumentRecord, dict[str, Any], str, str, str | None]) -> tuple[dict[str, Any], bool]:
    record, cfg_dict, cfg_hash, enhanced_dir_str, cached_gt = args
    os.environ["OMP_THREAD_LIMIT"] = "1"
    cfg = PipelineConfig(**cfg_dict)
    raw_bgr = load_image_bgr(record.image_path)
    res = run_pipeline(raw_bgr, cfg, capture_stages=False)

    out_png = save_compact_output(
        res.ocr_input,
        Path(enhanced_dir_str) / record.category / f"{record.stem}.png",
        is_binary=(cfg.ocr_output_mode != "grayscale"),
    )

    raw_ocr = run_tesseract_ocr(raw_bgr)
    enh_ocr = run_tesseract_ocr(res.ocr_input)
    gt_new = cached_gt is None
    gt_text = cached_gt if cached_gt is not None else run_tesseract_ocr(_resize_for_ocr_limit(load_image_bgr(record.digital_path), 2400)).text
    pair = evaluate_pair(gt_text, raw_ocr.text, enh_ocr.text)
    d = res.diagnostics

    row: dict[str, Any] = {
        "key": f"{record.category}/{record.stem}",
        "config_hash": cfg_hash,
        "illumination_method": cfg.illumination_method,
        "category": record.category,
        "stem": record.stem,
        "image_path": str(record.image_path),
        "enhanced_path": str(out_png),
        **pair,
        "raw_confidence": raw_ocr.mean_confidence,
        "enhanced_confidence": enh_ocr.mean_confidence,
        "raw_alpha_words": raw_ocr.alpha_word_count,
        "enhanced_alpha_words": enh_ocr.alpha_word_count,
        "geometry_mode": d["geometry_mode"],
        "applied_rotation_deg": d["applied_rotation_deg"],
        "illumination_spread": d["illumination_spread"],
        "noise_sigma": d["noise_sigma"],
        "laplacian_var": d["laplacian_var"],
        "fft_filter_applied": bool(d["fft_filter_applied"]),
        "raw_text": raw_ocr.text,
        "enhanced_text": enh_ocr.text,
        "ref_text": gt_text,
    }
    return row, gt_new


def _aggregate_batch_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    eval_rows = [r for r in rows if not r["empty_reference"]] or rows
    geo_counts: dict[str, int] = {}
    for r in rows:
        m = str(r["geometry_mode"])
        geo_counts[m] = geo_counts.get(m, 0) + 1

    raw_cer = float(np.mean([r["raw_cer"] for r in eval_rows]))
    enh_cer = float(np.mean([r["enhanced_cer"] for r in eval_rows]))
    raw_wer = float(np.mean([r["raw_wer"] for r in eval_rows]))
    enh_wer = float(np.mean([r["enhanced_wer"] for r in eval_rows]))
    raw_f1 = float(np.mean([r["raw_word_f1"] for r in eval_rows]))
    enh_f1 = float(np.mean([r["enhanced_word_f1"] for r in eval_rows]))
    return {
        "count": len(rows),
        "evaluated_count": len(eval_rows),
        "raw_mean_cer": round(raw_cer, 4),
        "enhanced_mean_cer": round(enh_cer, 4),
        "cer_delta": round(raw_cer - enh_cer, 4),
        "raw_median_cer": round(float(np.median([r["raw_cer"] for r in eval_rows])), 4),
        "enhanced_median_cer": round(float(np.median([r["enhanced_cer"] for r in eval_rows])), 4),
        "raw_mean_wer": round(raw_wer, 4),
        "enhanced_mean_wer": round(enh_wer, 4),
        "wer_delta": round(raw_wer - enh_wer, 4),
        "raw_mean_word_f1": round(raw_f1, 4),
        "enhanced_mean_word_f1": round(enh_f1, 4),
        "f1_delta": round(enh_f1 - raw_f1, 4),
        "raw_mean_confidence": round(float(np.mean([r["raw_confidence"] for r in rows])), 2),
        "enhanced_mean_confidence": round(float(np.mean([r["enhanced_confidence"] for r in rows])), 2),
        "raw_mean_alpha_words": round(float(np.mean([r["raw_alpha_words"] for r in rows])), 1),
        "enhanced_mean_alpha_words": round(float(np.mean([r["enhanced_alpha_words"] for r in rows])), 1),
        "pct_cer_improved": round(100.0 * sum(1 for r in eval_rows if r["cer_improvement"] > 0) / max(1, len(eval_rows)), 2),
        "fft_skipped_pct": round(100.0 * sum(1 for r in rows if not r["fft_filter_applied"]) / max(1, len(rows)), 2),
        "geometry_modes": geo_counts,
    }


def run_full_batch(
    records: list[DocumentRecord],
    config: PipelineConfig,
    enhanced_dir: Path | str,
    eval_dir: Path | str,
    max_workers: int = 8,
    resume: bool = True,
) -> dict[str, Any]:
    """Run resume-safe preprocessing + Tesseract OCR across all WarpDoc records."""
    enh_dir = Path(enhanced_dir)
    ev_dir = Path(eval_dir)
    enh_dir.mkdir(parents=True, exist_ok=True)
    ev_dir.mkdir(parents=True, exist_ok=True)

    gt_cache_path = ev_dir / "digital_gt_cache.jsonl"
    results_path = ev_dir / "results.jsonl"

    gt_cache: dict[str, str] = {}
    if gt_cache_path.exists():
        with gt_cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    item = json.loads(line)
                    gt_cache[item["key"]] = item["text"]

    cfg_dict = asdict(config)
    cfg_hash = hashlib.sha256(json.dumps(cfg_dict, sort_keys=True).encode("utf-8")).hexdigest()[:12]

    completed: dict[str, dict[str, Any]] = {}
    if resume and results_path.exists():
        with results_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    item = json.loads(line)
                    if item.get("config_hash") == cfg_hash and Path(item["enhanced_path"]).is_file():
                        completed[item["key"]] = item

    pending = [
        (rec, cfg_dict, cfg_hash, str(enh_dir), gt_cache.get(f"{rec.category}/{rec.stem}"))
        for rec in records
        if f"{rec.category}/{rec.stem}" not in completed
    ]

    if pending:
        mode = "a" if (resume and results_path.exists() and completed) else "w"
        with results_path.open(mode, encoding="utf-8") as res_fh, gt_cache_path.open("a", encoding="utf-8") as gt_fh:
            done_count = 0
            total_pending = len(pending)
            if len(pending) > 1 and max_workers > 1:
                with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_ocr_worker) as pool:
                    futures = [pool.submit(_batch_worker, item) for item in pending]
                    for fut in as_completed(futures):
                        row, gt_new = fut.result()
                        completed[row["key"]] = row
                        res_fh.write(json.dumps(row) + "\n")
                        res_fh.flush()
                        if gt_new:
                            gt_cache[row["key"]] = row["ref_text"]
                            gt_fh.write(json.dumps({"key": row["key"], "role": "evaluation_reference_only", "text": row["ref_text"]}) + "\n")
                            gt_fh.flush()
                        done_count += 1
                        if done_count % 50 == 0 or done_count == total_pending:
                            print(f"Batch progress: {done_count}/{total_pending} pending completed", flush=True)
            else:
                for item in pending:
                    row, gt_new = _batch_worker(item)
                    completed[row["key"]] = row
                    res_fh.write(json.dumps(row) + "\n")
                    res_fh.flush()
                    if gt_new:
                        gt_cache[row["key"]] = row["ref_text"]
                        gt_fh.write(json.dumps({"key": row["key"], "role": "evaluation_reference_only", "text": row["ref_text"]}) + "\n")
                        gt_fh.flush()

    final_rows = [completed[f"{r.category}/{r.stem}"] for r in records]
    csv_path = ev_dir / "per_image_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_BATCH_CSV_FIELDS)
        writer.writeheader()
        for row in final_rows:
            writer.writerow({k: row[k] for k in _BATCH_CSV_FIELDS})

    total_bytes = sum(Path(r["enhanced_path"]).stat().st_size for r in final_rows if Path(r["enhanced_path"]).is_file())
    by_cat = {}
    for cat in WARPDOC_CATEGORIES:
        cat_rows = [r for r in final_rows if r["category"] == cat]
        if cat_rows:
            by_cat[cat] = _aggregate_batch_rows(cat_rows)

    summary = {
        "total_images": len(final_rows),
        "empty_reference_count": sum(1 for r in final_rows if r["empty_reference"]),
        "total_enhanced_mb": round(total_bytes / (1024.0 * 1024.0), 2),
        "config": cfg_dict,
        "overall": _aggregate_batch_rows(final_rows),
        "by_category": by_cat,
    }
    with (ev_dir / "summary_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def _render_before_after_panel(raw_path: Path, enh_path: Path, out_path: Path, title: str) -> None:
    raw_rgb = cv2.cvtColor(_resize_for_ocr_limit(load_image_bgr(raw_path), 1000), cv2.COLOR_BGR2RGB)
    enh_gray = cv2.imread(str(enh_path), cv2.IMREAD_GRAYSCALE)
    if enh_gray is None:
        return
    enh_vis = _resize_for_ocr_limit(enh_gray, 1000)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.0))
    axes[0].imshow(raw_rgb)
    axes[0].set_title("Before (Raw Camera Photo)")
    axes[0].axis("off")

    axes[1].imshow(enh_vis, cmap="gray")
    axes[1].set_title("After (Preprocessed Output)")
    axes[1].axis("off")

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_visuals(
    metrics_csv: Path | str,
    enhanced_dir: Path | str,
    warpdoc_root: Path | str,
    output_dir: Path | str,
    config: PipelineConfig,
) -> list[Path]:
    """Generate category charts, stage progression strip, FFT proof, and sample/failure diffs."""
    m_csv = Path(metrics_csv)
    out_dir = Path(output_dir)
    fig_dir = out_dir / "figures"
    rep_dir = out_dir / "representative_samples"
    fail_dir = out_dir / "failure_cases"
    for d in (fig_dir, rep_dir, fail_dir):
        d.mkdir(parents=True, exist_ok=True)

    with m_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for num_k in ("raw_cer", "enhanced_cer", "cer_improvement", "raw_wer", "enhanced_wer", "raw_word_f1", "enhanced_word_f1", "f1_improvement"):
            r[num_k] = float(r[num_k])
        r["empty_reference"] = str(r["empty_reference"]).lower() == "true"

    text_lookup: dict[str, dict[str, str]] = {}
    res_jsonl = out_dir / "results.jsonl"
    if res_jsonl.exists():
        with res_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    item = json.loads(line)
                    text_lookup[item["key"]] = {
                        "raw": item.get("raw_text", ""),
                        "enh": item.get("enhanced_text", ""),
                        "ref": item.get("ref_text", ""),
                    }

    eval_rows = [r for r in rows if not r["empty_reference"]] or rows
    present_cats = [c for c in WARPDOC_CATEGORIES if any(r["category"] == c for r in eval_rows)]
    labels = [*present_cats, "overall"]

    def _cat_vals(col: str) -> list[float]:
        vals = [float(np.mean([r[col] for r in eval_rows if r["category"] == c])) for c in present_cats]
        vals.append(float(np.mean([r[col] for r in eval_rows])))
        return vals

    x = np.arange(len(labels))
    w = 0.36
    created: list[Path] = []

    # 1. CER & WER by category
    cer_wer_path = fig_dir / "cer_wer_by_category.png"
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    for ax, metric, title in [(axes[0], "cer", "Character Error Rate (Lower Better)"), (axes[1], "wer", "Word Error Rate (Lower Better)")]:
        ax.bar(x - w / 2, _cat_vals(f"raw_{metric}"), width=w, label="Raw", color="#9aa0a6")
        ax.bar(x + w / 2, _cat_vals(f"enhanced_{metric}"), width=w, label="Enhanced", color="#1f6feb")
        ax.set_title(title)
        ax.set_xticks(x, labels, rotation=22, ha="right")
        ax.legend()
    fig.tight_layout()
    fig.savefig(cer_wer_path, dpi=160)
    plt.close(fig)
    created.append(cer_wer_path)

    # 2. Word F1 by category
    f1_path = fig_dir / "word_f1_by_category.png"
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.bar(x - w / 2, _cat_vals("raw_word_f1"), width=w, label="Raw", color="#9aa0a6")
    ax.bar(x + w / 2, _cat_vals("enhanced_word_f1"), width=w, label="Enhanced", color="#2ea043")
    ax.set_title("Word F1 by Category (Higher Better)")
    ax.set_ylim(0, 1.0)
    ax.set_xticks(x, labels, rotation=22, ha="right")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f1_path, dpi=160)
    plt.close(fig)
    created.append(f1_path)

    # 3. 6-stage visual progression strip on up to 3 samples
    stage_path = fig_dir / "stage_progression_samples.png"
    sample_cats = [c for c in ("perspective", "rotate", "fold") if any(r["category"] == c for r in rows)] or present_cats[:3]
    sample_rows = [next(r for r in rows if r["category"] == c) for c in sample_cats]
    stage_keys = [("raw", "Raw"), ("luminance", "1. Luminance"), ("geometry", "2. Geometry"), ("illumination", "4. Illumination"), ("denoise_sharpen", "5. Denoise/Sharp"), ("binarized", "6. Sauvola Binary")]
    fig, axes = plt.subplots(len(sample_rows), len(stage_keys), figsize=(15.0, 3.3 * len(sample_rows)))
    if len(sample_rows) == 1:
        axes = np.expand_dims(axes, axis=0)
    for row_idx, sr in enumerate(sample_rows):
        res = run_pipeline(load_image_bgr(Path(sr["image_path"])), config, capture_stages=True)
        for col_idx, (sk, title) in enumerate(stage_keys):
            ax = axes[row_idx, col_idx]
            img_s = res.stages[sk]
            if img_s.ndim == 3:
                ax.imshow(cv2.cvtColor(img_s, cv2.COLOR_BGR2RGB))
            else:
                ax.imshow(img_s, cmap="gray")
            if row_idx == 0:
                ax.set_title(title, fontsize=10)
            if col_idx == 0:
                ax.set_ylabel(f"{sr['category']}/{sr['stem']}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(stage_path, dpi=140)
    plt.close(fig)
    created.append(stage_path)

    # 4. FFT spectral proof: real WarpDoc (skipped) vs synthetic sinusoidal stripes (filtered)
    fft_path = fig_dir / "fft_spectral_proof.png"
    real_sample = next((r for r in rows if r["category"] == "rotate"), rows[0])
    real_res = run_pipeline(load_image_bgr(Path(real_sample["image_path"])), config, capture_stages=True)
    clean_base = real_res.stages["geometry"]
    sh, sw = clean_base.shape
    yy, xx = np.meshgrid(np.arange(sh, dtype=np.float32), np.arange(sw, dtype=np.float32), indexing="ij")
    striped = np.clip(clean_base.astype(np.float32) + 38.0 * np.sin(2.0 * np.pi * (28.0 * xx / sw + 18.0 * yy / sh)), 0, 255).astype(np.uint8)
    filt_img, striped_spec, filt_diag = detect_and_filter_periodic_noise(striped, config.peak_z_threshold, config.notch_sigma)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2))
    axes[0, 0].imshow(clean_base, cmap="gray")
    axes[0, 0].set_title(f"Real WarpDoc ({real_sample['category']}/{real_sample['stem']}): No Periodic Stripes")
    axes[0, 1].imshow(real_res.stages["fft_spectrum"], cmap="inferno")
    axes[0, 1].set_title(f"WarpDoc 2D FFT (Peak Z={real_res.diagnostics['peak_prominence']:.1f} -> Notch Skipped)")
    axes[1, 0].imshow(filt_img, cmap="gray")
    axes[1, 0].set_title("Controlled Sinusoidal Test After Gaussian Notch")
    axes[1, 1].imshow(striped_spec, cmap="inferno")
    axes[1, 1].set_title(f"Striped Test 2D FFT (Peak Z={filt_diag['peak_prominence']:.1f} -> Applied)")
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(fft_path, dpi=150)
    plt.close(fig)
    created.append(fft_path)

    # 5. Representative best sample per category + worst 6 failure cases
    for cat in present_cats:
        cat_rows = [r for r in eval_rows if r["category"] == cat]
        best = max(cat_rows, key=lambda r: (r["cer_improvement"], r["f1_improvement"]))
        key = f"{best['category']}/{best['stem']}"
        _render_before_after_panel(
            Path(best["image_path"]),
            Path(best["enhanced_path"]),
            rep_dir / f"{cat}_best.png",
            f"{key} | CER {best['raw_cer']:.3f} -> {best['enhanced_cer']:.3f} | F1 {best['raw_word_f1']:.3f} -> {best['enhanced_word_f1']:.3f}",
        )
        txts = text_lookup.get(key, {})
        (rep_dir / f"{cat}_best.txt").write_text(
            f"Sample: {key}\nRaw CER={best['raw_cer']:.4f}, Enh CER={best['enhanced_cer']:.4f}\n"
            f"Raw F1={best['raw_word_f1']:.4f}, Enh F1={best['enhanced_word_f1']:.4f}\n"
            f"Diagnostics: geo={best['geometry_mode']}, rot={best['applied_rotation_deg']}, spread={best['illumination_spread']}, fft={best['fft_filter_applied']}\n\n"
            f"--- RAW OCR (first 600 chars) ---\n{txts.get('raw', '')[:600]}\n\n"
            f"--- ENHANCED OCR (first 600 chars) ---\n{txts.get('enh', '')[:600]}\n\n"
            f"--- DIGITAL REF (first 600 chars) ---\n{txts.get('ref', '')[:600]}\n",
            encoding="utf-8",
        )

    worst = sorted(eval_rows, key=lambda r: r["cer_improvement"])[: min(6, len(eval_rows))]
    for idx, r in enumerate(worst, start=1):
        key = f"{r['category']}/{r['stem']}"
        _render_before_after_panel(
            Path(r["image_path"]),
            Path(r["enhanced_path"]),
            fail_dir / f"failure_{idx:02d}_{r['category']}_{r['stem']}.png",
            f"Failure #{idx}: {key} | CER {r['raw_cer']:.3f} -> {r['enhanced_cer']:.3f}",
        )
        txts = text_lookup.get(key, {})
        (fail_dir / f"failure_{idx:02d}_{r['category']}_{r['stem']}.txt").write_text(
            f"Sample: {key}\nRaw CER={r['raw_cer']:.4f}, Enh CER={r['enhanced_cer']:.4f}\n"
            f"Diagnostics: geo={r['geometry_mode']}, rot={r['applied_rotation_deg']}, spread={r['illumination_spread']}, fft={r['fft_filter_applied']}\n\n"
            f"--- RAW OCR (first 600 chars) ---\n{txts.get('raw', '')[:600]}\n\n"
            f"--- ENHANCED OCR (first 600 chars) ---\n{txts.get('enh', '')[:600]}\n\n"
            f"--- DIGITAL REF (first 600 chars) ---\n{txts.get('ref', '')[:600]}\n",
            encoding="utf-8",
        )

    return created


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate document preprocessing and OCR on WarpDoc.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    bench = subparsers.add_parser("benchmark", help="Run stratified dev-slice ablation.")
    bench.add_argument("--warpdoc-root", type=Path, default=Path("WarpDoc"))
    bench.add_argument("--output-dir", type=Path, default=Path("outputs/benchmark"))
    bench.add_argument("--locked-config", type=Path, default=Path("configs/locked_config.json"))
    bench.add_argument("--per-category", type=int, default=10)
    bench.add_argument("--workers", type=int, default=8)

    batch = subparsers.add_parser("batch", help="Run full WarpDoc batch preprocessing + OCR + visuals.")
    batch.add_argument("--warpdoc-root", type=Path, default=Path("WarpDoc"))
    batch.add_argument("--config", type=Path, default=Path("configs/locked_config.json"))
    batch.add_argument("--enhanced-dir", type=Path, default=Path("outputs/enhanced"))
    batch.add_argument("--eval-dir", type=Path, default=Path("outputs/eval"))
    batch.add_argument("--workers", type=int, default=8)
    batch.add_argument("--no-resume", action="store_true")

    vis = subparsers.add_parser("visuals", help="Regenerate evaluation charts and sample panels.")
    vis.add_argument("--metrics-csv", type=Path, default=Path("outputs/eval/per_image_metrics.csv"))
    vis.add_argument("--enhanced-dir", type=Path, default=Path("outputs/enhanced"))
    vis.add_argument("--warpdoc-root", type=Path, default=Path("WarpDoc"))
    vis.add_argument("--output-dir", type=Path, default=Path("outputs/eval"))
    vis.add_argument("--config", type=Path, default=Path("configs/locked_config.json"))

    args = parser.parse_args()
    if args.command == "benchmark":
        records = select_stratified_dev_slice(index_warpdoc(args.warpdoc_root), per_category=args.per_category)
        summary = run_dev_ablation(records, args.output_dir, args.locked_config, max_workers=args.workers)
        raw_ov = summary["variants"]["raw"]["overall"]
        win_ov = summary["variants"][summary["winner"]]["overall"]
        print(
            f"Ablation ({summary['total_images']} imgs) winner={summary['winner']} | "
            f"CER: {raw_ov['mean_cer']:.4f} -> {win_ov['mean_cer']:.4f} | "
            f"WER: {raw_ov['mean_wer']:.4f} -> {win_ov['mean_wer']:.4f} | "
            f"F1: {raw_ov['mean_word_f1']:.4f} -> {win_ov['mean_word_f1']:.4f}"
        )
    elif args.command == "batch":
        cfg = PipelineConfig.from_json(args.config) if args.config.exists() else PipelineConfig()
        records = index_warpdoc(args.warpdoc_root)
        summary = run_full_batch(records, cfg, args.enhanced_dir, args.eval_dir, max_workers=args.workers, resume=not args.no_resume)
        figs = generate_visuals(args.eval_dir / "per_image_metrics.csv", args.enhanced_dir, args.warpdoc_root, args.eval_dir, cfg)
        ov = summary["overall"]
        print(
            f"Batch ({summary['total_images']} imgs, {summary['total_enhanced_mb']} MB) | "
            f"CER: {ov['raw_mean_cer']:.4f} -> {ov['enhanced_mean_cer']:.4f} | "
            f"WER: {ov['raw_mean_wer']:.4f} -> {ov['enhanced_mean_wer']:.4f} | "
            f"F1: {ov['raw_mean_word_f1']:.4f} -> {ov['enhanced_mean_word_f1']:.4f} | "
            f"Visuals: {len(figs)}"
        )
    elif args.command == "visuals":
        cfg = PipelineConfig.from_json(args.config) if args.config.exists() else PipelineConfig()
        figs = generate_visuals(args.metrics_csv, args.enhanced_dir, args.warpdoc_root, args.output_dir, cfg)
        print(f"Generated {len(figs)} figures under {args.output_dir}")


if __name__ == "__main__":
    main()
