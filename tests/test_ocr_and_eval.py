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


def test_full_batch_invalidates_resume_cache_when_config_changes(tmp_path: Path):
    records = select_stratified_dev_slice(index_warpdoc(WARPDOC_ROOT), per_category=1)[:1]
    enh_dir, eval_dir = tmp_path / "enhanced", tmp_path / "eval"
    cfg_a = PipelineConfig(illumination_method="background_division")
    cfg_b = PipelineConfig(illumination_method="homomorphic")

    sum_a = run_full_batch(records, cfg_a, enh_dir, eval_dir, max_workers=1, resume=True)
    sum_b = run_full_batch(records, cfg_b, enh_dir, eval_dir, max_workers=1, resume=True)
    assert sum_a["config"]["illumination_method"] == "background_division"
    assert sum_b["config"]["illumination_method"] == "homomorphic"
    # Metrics must reflect actual recomputation with homomorphic config rather than stale cache
    import json

    line = (eval_dir / "results.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1]
    assert json.loads(line)["illumination_method"] == "homomorphic"
