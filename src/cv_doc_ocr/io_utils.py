"""Safe image I/O, WarpDoc dataset indexing, and Phase 1 metadata audit."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageOps

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

WARPDOC_CATEGORIES: tuple[str, ...] = (
    "curved",
    "fold",
    "incomplete",
    "perspective",
    "random",
    "rotate",
)
IMAGE_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    """Paired camera-captured page photo and clean digital evaluation reference."""

    category: str
    stem: str
    image_path: Path
    digital_path: Path


def load_image_bgr(path: Path | str) -> np.ndarray:
    """Load an image normalized for EXIF orientation and color mode as uint8 BGR."""
    img_path = Path(path)
    if not img_path.is_file():
        raise FileNotFoundError(f"Image file not found: {img_path}")
    try:
        with Image.open(img_path) as im:
            transposed = ImageOps.exif_transpose(im)
            rgb = transposed.convert("RGB")
            rgb_arr = np.asarray(rgb, dtype=np.uint8)
    except Exception as exc:
        raise ValueError(f"Failed to load image: {img_path}") from exc
    return np.ascontiguousarray(cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR))


def save_compact_output(image: np.ndarray, path: Path | str, is_binary: bool = False) -> Path:
    """Save enhanced output as a compact lossless 1-bit ('1') or 8-bit ('L') PNG."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray_u8 = np.clip(gray, 0, 255).astype(np.uint8)
    if is_binary:
        bw = np.where(gray_u8 >= 128, 255, 0).astype(np.uint8)
        pil_img = Image.fromarray(bw, mode="L").convert("1", dither=Image.Dither.NONE)
    else:
        pil_img = Image.fromarray(gray_u8, mode="L")
    pil_img.save(out_path, format="PNG", optimize=True)
    return out_path


def index_warpdoc(warpdoc_root: Path | str) -> list[DocumentRecord]:
    """Index all valid WarpDoc image/digital pairs, skipping hidden files and digital_margin."""
    root = Path(warpdoc_root)
    image_root = root / "image"
    digital_root = root / "digital"
    records: list[DocumentRecord] = []

    for category in WARPDOC_CATEGORIES:
        cat_img_dir = image_root / category
        cat_dig_dir = digital_root / category
        if not cat_img_dir.is_dir():
            continue

        dig_by_stem: dict[str, Path] = {}
        if cat_dig_dir.is_dir():
            for p in cat_dig_dir.iterdir():
                if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTS:
                    dig_by_stem[p.stem] = p

        for img_path in sorted(cat_img_dir.iterdir(), key=lambda p: p.stem):
            if not img_path.is_file() or img_path.name.startswith(".") or img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            dig_path = dig_by_stem.get(img_path.stem)
            if dig_path is None:
                raise FileNotFoundError(f"Missing digital reference for {category}/{img_path.name}")
            records.append(DocumentRecord(category=category, stem=img_path.stem, image_path=img_path, digital_path=dig_path))

    records.sort(key=lambda r: (r.category, r.stem))
    return records


def _audit_single_record(record: DocumentRecord) -> dict[str, Any]:
    with Image.open(record.image_path) as im:
        exif_ori = int(im.getexif().get(274, 1))
        transposed = ImageOps.exif_transpose(im)
        width, height = transposed.size
        gray = np.asarray(transposed.convert("L"), dtype=np.uint8)
    p2, p98 = np.percentile(gray, (2, 98))
    return {
        "category": record.category,
        "stem": record.stem,
        "image_path": str(record.image_path),
        "width": int(width),
        "height": int(height),
        "exif_orientation": exif_ori,
        "file_size_kb": round(record.image_path.stat().st_size / 1024.0, 2),
        "mean_luminance": round(float(gray.mean()), 3),
        "luminance_std": round(float(gray.std()), 3),
        "dynamic_range": round(float(p98 - p2), 3),
    }


def _plot_category_overview(rows: list[dict[str, Any]], out_path: Path) -> None:
    cats = [c for c in WARPDOC_CATEGORIES if any(r["category"] == c for r in rows)]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))

    counts = [sum(1 for r in rows if r["category"] == c) for c in cats]
    axes[0].bar(cats, counts, color="#2b5c8f")
    axes[0].set_title("Images per Category")
    axes[0].set_ylabel("Count")
    axes[0].tick_params(axis="x", rotation=25)

    lum_data = [[r["mean_luminance"] for r in rows if r["category"] == c] for c in cats]
    axes[1].boxplot(lum_data, tick_labels=cats, patch_artist=True)
    axes[1].set_title("Mean Luminance by Category")
    axes[1].set_ylabel("Intensity (0-255)")
    axes[1].tick_params(axis="x", rotation=25)

    dr_data = [[r["dynamic_range"] for r in rows if r["category"] == c] for c in cats]
    axes[2].boxplot(dr_data, tick_labels=cats, patch_artist=True)
    axes[2].set_title("Dynamic Range (P98 - P2)")
    axes[2].set_ylabel("Range")
    axes[2].tick_params(axis="x", rotation=25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def audit_metadata(records: list[DocumentRecord], output_dir: Path | str, max_workers: int = 8) -> dict[str, Any]:
    """Compute dataset resolutions and luminance statistics across all indexed WarpDoc records."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if len(records) > 1 and max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            rows = list(pool.map(_audit_single_record, records, chunksize=max(1, len(records) // (max_workers * 2))))
    else:
        rows = [_audit_single_record(r) for r in records]

    csv_path = out_dir / "dataset_audit.csv"
    fieldnames = [
        "category",
        "stem",
        "image_path",
        "width",
        "height",
        "exif_orientation",
        "file_size_kb",
        "mean_luminance",
        "luminance_std",
        "dynamic_range",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    per_category: dict[str, Any] = {}
    for cat in WARPDOC_CATEGORIES:
        cat_rows = [r for r in rows if r["category"] == cat]
        if not cat_rows:
            continue
        res_counts: dict[str, int] = {}
        for r in cat_rows:
            key = f"{r['width']}x{r['height']}"
            res_counts[key] = res_counts.get(key, 0) + 1
        per_category[cat] = {
            "count": len(cat_rows),
            "top_resolutions": dict(sorted(res_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]),
            "mean_luminance": round(float(np.mean([r["mean_luminance"] for r in cat_rows])), 2),
            "mean_luminance_std": round(float(np.mean([r["luminance_std"] for r in cat_rows])), 2),
            "mean_dynamic_range": round(float(np.mean([r["dynamic_range"] for r in cat_rows])), 2),
            "non_default_exif_count": sum(1 for r in cat_rows if r["exif_orientation"] != 1),
        }

    summary: dict[str, Any] = {
        "total_images": len(rows),
        "categories": per_category,
        "width_range": [min((r["width"] for r in rows), default=0), max((r["width"] for r in rows), default=0)],
        "height_range": [min((r["height"] for r in rows), default=0), max((r["height"] for r in rows), default=0)],
        "total_size_mb": round(sum(r["file_size_kb"] for r in rows) / 1024.0, 2),
    }

    with (out_dir / "dataset_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    if rows:
        _plot_category_overview(rows, out_dir / "category_overview.png")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit WarpDoc image metadata.")
    parser.add_argument("--warpdoc-root", type=Path, default=Path("WarpDoc"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/audit"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    records = index_warpdoc(args.warpdoc_root)
    summary = audit_metadata(records, output_dir=args.output_dir, max_workers=args.workers)
    print(f"Audited {summary['total_images']} images across {len(summary['categories'])} categories -> {args.output_dir}")


if __name__ == "__main__":
    main()
