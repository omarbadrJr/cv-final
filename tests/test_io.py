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
