import os, time
from pathlib import Path
import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSize
from PySide6.QtWidgets import QApplication
from cv_doc_ocr.gui import DocumentOcrWindow, build_app_icon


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


def test_gui_close_while_worker_busy_is_clean(qapp, tmp_path: Path):
    img = np.full((600, 800, 3), 255, dtype=np.uint8)
    cv2.putText(img, "Mid-flight close test", (40, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3, cv2.LINE_AA)
    p = tmp_path / "close_test.png"
    cv2.imwrite(str(p), img)

    win = DocumentOcrWindow()
    win.open_image_path(p)
    # Close immediately while worker may still be active; must not crash or hang
    win.close()
    qapp.processEvents()


def test_importing_modules_under_ipykernel_preserves_matplotlib_backend(monkeypatch):
    import importlib
    import sys
    import matplotlib
    import cv_doc_ocr.io_utils as io_mod
    import cv_doc_ocr.eval as eval_mod

    monkeypatch.setitem(sys.modules, "ipykernel", object())
    matplotlib.use("svg")
    importlib.reload(io_mod)
    importlib.reload(eval_mod)
    assert matplotlib.get_backend().lower() == "svg"


def test_gui_app_icon_is_valid_and_attached(qapp):
    icon = build_app_icon()
    assert not icon.isNull()
    pm = icon.pixmap(QSize(512, 512))
    assert (pm.width(), pm.height()) == (512, 512)
    img = pm.toImage()
    assert img.pixelColor(4, 4).alpha() == 0
    assert img.pixelColor(256, 256).alpha() == 255

    win = DocumentOcrWindow()
    assert not win.windowIcon().isNull()
    win.close()
    qapp.processEvents()


def test_gui_geometry_subtabs_and_diagnostics_populate(qapp, tmp_path: Path, synthetic_scanner_scene):
    scene, _, _ = synthetic_scanner_scene
    p = tmp_path / "scanner_doc.png"
    cv2.imwrite(str(p), scene)

    win = DocumentOcrWindow()
    win.open_image_path(p)
    _wait_idle(win, qapp, timeout_s=25.0)

    assert win.error_banner.isHidden()
    assert win.geometry_subtabs.count() == 6
    assert len(win._geo_canvases) == 6
    for canvas in win._geo_canvases.values():
        assert not canvas._pixmap_item.pixmap().isNull()

    assert win._diag_labels["detection_method"].text() not in {"", "-"}
    assert "detected" in win._diag_labels["boundary_status"].text()
    assert win._diag_labels["perspective_correction"].text() == "Accepted"
    assert win._diag_labels["curvature_correction"].text() not in {"", "-"}
    assert win._diag_labels["detected_corners"].text() not in {"", "-", "none"}

    log_txt = win.geometry_log_edit.toPlainText()
    for prefix in ("detection:", "perspective:", "deskew:", "curvature:"):
        assert prefix in log_txt
    win.close()
    qapp.processEvents()
