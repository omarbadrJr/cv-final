"""Phase 4: Native PySide6 desktop application for document enhancement and OCR."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
from pytesseract import TesseractNotFoundError
from PySide6.QtCore import QObject, QRectF, Qt, QThread, Signal, Slot
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QIcon, QImage, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFormLayout,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from cv_doc_ocr.io_utils import load_image_bgr, save_compact_output
from cv_doc_ocr.ocr import OcrResult, run_tesseract_ocr
from cv_doc_ocr.pipeline import PipelineConfig, PipelineResult, run_pipeline

_DEFAULT_CONFIG_PATH = Path("configs/locked_config.json")
_ICON_PATH = Path(__file__).resolve().with_name("app_icon.svg")


def build_app_icon() -> QIcon:
    """Render the bundled single-eye SVG icon across Dock and window resolutions."""
    icon = QIcon()
    if not _ICON_PATH.is_file():
        return icon
    renderer = QSvgRenderer(str(_ICON_PATH))
    if not renderer.isValid():
        return icon
    for size in (32, 64, 128, 256, 512):
        pm = QPixmap(size, size)
        pm.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pm)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        renderer.render(painter, QRectF(0, 0, size, size))
        painter.end()
        icon.addPixmap(pm)
    return icon


@dataclass
class JobOutput:
    """Completed pipeline and Tesseract OCR payload for one GUI run."""

    job_id: int
    image_path: Path
    raw_bgr: np.ndarray
    pipeline_result: PipelineResult
    raw_ocr: OcrResult
    enhanced_ocr: OcrResult


class _JobTracker:
    """Thread-safe active job generation guard so stale queued runs abort early."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest_id = 0

    def next_id(self) -> int:
        with self._lock:
            self._latest_id += 1
            return self._latest_id

    def is_current(self, job_id: int) -> bool:
        with self._lock:
            return job_id == self._latest_id

    def cancel_all(self) -> None:
        with self._lock:
            self._latest_id += 1


class PipelineWorker(QObject):
    """Background worker running classical CV preprocessing and Tesseract OCR."""

    finished = Signal(object)
    failed = Signal(int, str)

    def __init__(self, tracker: _JobTracker) -> None:
        super().__init__()
        self._tracker = tracker

    @Slot(int, str, object)
    def process(self, job_id: int, image_path_str: str, config: object) -> None:
        if not self._tracker.is_current(job_id):
            return
        try:
            path = Path(image_path_str)
            cfg = config if isinstance(config, PipelineConfig) else PipelineConfig()
            raw_bgr = load_image_bgr(path)
            if not self._tracker.is_current(job_id):
                return
            pipe_res = run_pipeline(raw_bgr, cfg, capture_stages=True)
            if not self._tracker.is_current(job_id):
                return
            raw_ocr = run_tesseract_ocr(raw_bgr)
            if not self._tracker.is_current(job_id):
                return
            enh_ocr = run_tesseract_ocr(pipe_res.ocr_input)
            if not self._tracker.is_current(job_id):
                return
            self.finished.emit(
                JobOutput(
                    job_id=job_id,
                    image_path=path,
                    raw_bgr=raw_bgr,
                    pipeline_result=pipe_res,
                    raw_ocr=raw_ocr,
                    enhanced_ocr=enh_ocr,
                )
            )
        except TesseractNotFoundError:
            self.failed.emit(job_id, "Tesseract executable not found. Please install tesseract with 'eng' language data.")
        except Exception as exc:
            self.failed.emit(job_id, str(exc))


class ImageCanvas(QGraphicsView):
    """Zoomable and pannable canvas that safely copies NumPy arrays into Qt QImage buffers."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self._pixmap_item = QGraphicsPixmapItem()
        self._scene.addItem(self._pixmap_item)
        self.setScene(self._scene)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setMinimumSize(220, 220)

    def set_array(self, arr: np.ndarray) -> None:
        if arr.ndim == 2:
            buf = np.ascontiguousarray(arr, dtype=np.uint8).copy()
            h, w = buf.shape
            qimg = QImage(buf.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
        else:
            rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
            buf = np.ascontiguousarray(rgb, dtype=np.uint8).copy()
            h, w, ch = buf.shape
            qimg = QImage(buf.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        self._pixmap_item.setPixmap(QPixmap.fromImage(qimg))
        self._scene.setSceneRect(self._pixmap_item.boundingRect())
        self.fit_view()

    def fit_view(self) -> None:
        if not self._pixmap_item.pixmap().isNull():
            self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, event) -> None:  # noqa: N802
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        self.scale(factor, factor)


class DocumentOcrWindow(QMainWindow):
    """Main desktop GUI integrating preprocessing stages, diagnostics, and copyable OCR."""

    _request_job = Signal(int, str, object)

    def __init__(self, config_path: Path | None = None) -> None:
        super().__init__()
        self.setWindowTitle("Classical CV Document Enhancer & OCR")
        icon = QApplication.windowIcon()
        self.setWindowIcon(build_app_icon() if icon.isNull() else icon)
        self.resize(1380, 860)
        self.setAcceptDrops(True)

        cfg_p = config_path or _DEFAULT_CONFIG_PATH
        self.config = PipelineConfig.from_json(cfg_p) if cfg_p.is_file() else PipelineConfig()
        self._tracker = _JobTracker()
        self._active_job_id = 0
        self.is_busy = False
        self._current_job: JobOutput | None = None

        self._thread = QThread()
        self._worker = PipelineWorker(self._tracker)
        self._worker.moveToThread(self._thread)
        self._request_job.connect(self._worker.process)
        self._worker.finished.connect(self._on_job_finished)
        self._worker.failed.connect(self._on_job_failed)
        self._thread.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()

        self._build_ui()

    def _build_ui(self) -> None:
        central = QWidget(self)
        root_layout = QVBoxLayout(central)

        # Toolbar row
        bar = QHBoxLayout()
        self.open_btn = QPushButton("Open Image...")
        self.fit_btn = QPushButton("Fit View")
        self.copy_btn = QPushButton("Copy Enhanced Text")
        self.save_img_btn = QPushButton("Save Enhanced Image...")
        self.save_txt_btn = QPushButton("Export Text (.txt)...")
        self.status_label = QLabel("Ready — open or drop a book page image.")

        self.open_btn.clicked.connect(self._choose_image_dialog)
        self.fit_btn.clicked.connect(self._fit_all_canvases)
        self.copy_btn.clicked.connect(self.copy_extracted_text)
        self.save_img_btn.clicked.connect(self._save_image_dialog)
        self.save_txt_btn.clicked.connect(self._save_text_dialog)

        for btn in (self.open_btn, self.fit_btn, self.copy_btn, self.save_img_btn, self.save_txt_btn):
            bar.addWidget(btn)
        bar.addStretch(1)
        bar.addWidget(self.status_label)
        root_layout.addLayout(bar)

        # Non-blocking error banner
        self.error_banner = QLabel("")
        self.error_banner.setWordWrap(True)
        self.error_banner.setStyleSheet(
            "background-color: #fdecea; color: #8a1c13; border: 1px solid #f5c2c0; padding: 6px 10px; border-radius: 4px;"
        )
        self.error_banner.hide()
        root_layout.addWidget(self.error_banner)

        # Main horizontal splitter: visuals on left, diagnostics + OCR text on right
        main_split = QSplitter(Qt.Orientation.Horizontal)

        self.stage_tabs = QTabWidget()
        before_after = QSplitter(Qt.Orientation.Horizontal)
        self.raw_canvas = ImageCanvas()
        self.enhanced_canvas = ImageCanvas()
        before_after.addWidget(self.raw_canvas)
        before_after.addWidget(self.enhanced_canvas)
        self.stage_tabs.addTab(before_after, "Before vs After")

        self._stage_canvases: dict[str, ImageCanvas] = {}
        self._geo_canvases: dict[str, ImageCanvas] = {}
        self.geometry_subtabs = QTabWidget()
        geo_defs = [
            ("geo_original", "1. Original"),
            ("geo_boundary_overlay", "2. Boundary Overlay"),
            ("geo_mask", "3. Document Mask"),
            ("geo_cropped", "4. Cropped"),
            ("geo_perspective", "5. Perspective"),
            ("geo_deskewed", "6. Deskewed"),
        ]
        for gkey, glabel in geo_defs:
            gcanvas = ImageCanvas()
            self._geo_canvases[gkey] = gcanvas
            self.geometry_subtabs.addTab(gcanvas, glabel)

        stage_defs = [
            ("luminance", "1. Luminance"),
            ("geometry", "2. Geometry"),
            ("fft_spectrum", "3. FFT Spectrum"),
            ("illumination", "4. Illumination"),
            ("denoise_sharpen", "5. Denoise/Sharp"),
            ("binarized", "6. Sauvola Binary"),
            ("ocr_input", "Final OCR Input"),
        ]
        for key, label in stage_defs:
            if key == "geometry":
                self._stage_canvases[key] = self._geo_canvases["geo_deskewed"]
                self.stage_tabs.addTab(self.geometry_subtabs, label)
            else:
                canvas = ImageCanvas()
                self._stage_canvases[key] = canvas
                self.stage_tabs.addTab(canvas, label)

        main_split.addWidget(self.stage_tabs)

        right_panel = QSplitter(Qt.Orientation.Vertical)

        diag_box = QGroupBox("Detected Symptoms and Pipeline Decisions")
        diag_form = QFormLayout(diag_box)
        self._diag_labels: dict[str, QLabel] = {}
        for field_key, title in [
            ("geometry_mode", "Geometry Mode"),
            ("detection_method", "Detection Method"),
            ("boundary_status", "Boundary Status"),
            ("detected_corners", "Detected Corners"),
            ("perspective_correction", "Perspective"),
            ("rotation_summary", "Rotation (Est -> Applied)"),
            ("curvature_correction", "Curvature Dewarp"),
            ("illumination_spread", "Illumination Spread"),
            ("noise_sigma", "Noise Sigma"),
            ("laplacian_var", "Sharpness (Lap. Var)"),
            ("fft_filter_applied", "FFT Periodic Notch"),
            ("stages_applied", "Stages Applied"),
            ("stages_skipped", "Stages Skipped"),
        ]:
            lbl = QLabel("-")
            lbl.setWordWrap(True)
            self._diag_labels[field_key] = lbl
            diag_form.addRow(f"{title}:", lbl)

        self.geometry_log_edit = QPlainTextEdit()
        self.geometry_log_edit.setReadOnly(True)
        self.geometry_log_edit.setMaximumHeight(92)
        self.geometry_log_edit.setPlaceholderText("Geometry decision log will appear here.")
        diag_form.addRow("Geometry Log:", self.geometry_log_edit)

        diag_scroll = QScrollArea()
        diag_scroll.setWidgetResizable(True)
        diag_scroll.setWidget(diag_box)
        right_panel.addWidget(diag_scroll)

        ocr_group = QGroupBox("Extracted OCR Text")
        ocr_layout = QVBoxLayout(ocr_group)
        self.ocr_stats_label = QLabel("Enhanced: - | Raw: -")
        ocr_layout.addWidget(self.ocr_stats_label)

        self.text_tabs = QTabWidget()
        self.enhanced_text_edit = QPlainTextEdit()
        self.enhanced_text_edit.setReadOnly(True)
        self.enhanced_text_edit.setPlaceholderText("Enhanced extracted text will appear here (copyable).")
        self.raw_text_edit = QPlainTextEdit()
        self.raw_text_edit.setReadOnly(True)
        self.raw_text_edit.setPlaceholderText("Raw image OCR baseline will appear here.")
        self.text_tabs.addTab(self.enhanced_text_edit, "Enhanced OCR")
        self.text_tabs.addTab(self.raw_text_edit, "Raw OCR (Before)")
        ocr_layout.addWidget(self.text_tabs)
        right_panel.addWidget(ocr_group)

        right_panel.setSizes([340, 440])
        main_split.addWidget(right_panel)
        main_split.setSizes([860, 500])

        root_layout.addWidget(main_split, stretch=1)
        self.setCentralWidget(central)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        urls = event.mimeData().urls()
        if urls:
            local = urls[0].toLocalFile()
            if local:
                self.open_image_path(Path(local))

    def _choose_image_dialog(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Book / Document Page Image",
            "",
            "Images (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp)",
        )
        if file_path:
            self.open_image_path(Path(file_path))

    def _fit_all_canvases(self) -> None:
        self.raw_canvas.fit_view()
        self.enhanced_canvas.fit_view()
        for c in self._stage_canvases.values():
            c.fit_view()
        for c in self._geo_canvases.values():
            c.fit_view()

    def open_image_path(self, path: Path | str) -> None:
        """Dispatch asynchronous preprocessing + OCR for an image path."""
        self.error_banner.hide()
        self._active_job_id = self._tracker.next_id()
        self.is_busy = True
        img_path = Path(path)
        self.status_label.setText(f"Processing {img_path.name}...")
        self._request_job.emit(self._active_job_id, str(img_path), self.config)

    @Slot(object)
    def _on_job_finished(self, payload: object) -> None:
        if not isinstance(payload, JobOutput) or payload.job_id != self._active_job_id:
            return
        self.is_busy = False
        self._current_job = payload
        self.error_banner.hide()

        self.raw_canvas.set_array(payload.raw_bgr)
        self.enhanced_canvas.set_array(payload.pipeline_result.ocr_input)
        for key, canvas in self._stage_canvases.items():
            stage_arr = payload.pipeline_result.stages.get(key)
            if stage_arr is not None:
                canvas.set_array(stage_arr)
        for gkey, gcanvas in self._geo_canvases.items():
            geo_arr = payload.pipeline_result.stages.get(gkey)
            if geo_arr is not None:
                gcanvas.set_array(geo_arr)

        diag = payload.pipeline_result.diagnostics
        self._diag_labels["geometry_mode"].setText(str(diag.get("geometry_mode", "-")))
        self._diag_labels["detection_method"].setText(str(diag.get("detection_method", "-")))
        self._diag_labels["boundary_status"].setText(
            f"{diag.get('boundary_status', '-')} (conf={float(diag.get('boundary_confidence', 0.0)):.3f})"
        )
        corners = diag.get("detected_corners") or []
        self._diag_labels["detected_corners"].setText(
            ", ".join(f"({pt[0]:.0f}, {pt[1]:.0f})" for pt in corners) if corners else "none"
        )
        persp_ok = bool(diag.get("perspective_accepted", False))
        self._diag_labels["perspective_correction"].setText(
            "Accepted" if persp_ok else f"Rejected ({diag.get('perspective_reason', 'n/a')})"
        )
        self._diag_labels["rotation_summary"].setText(
            f"est={diag.get('estimated_rotation_deg', 0.0)} deg -> "
            f"applied={diag.get('applied_rotation_deg', 0.0)} deg | "
            f"docstrum={diag.get('docstrum_angle_deg')} ({diag.get('deskew_reason', '-')})"
        )
        curv_state = (
            "Applied"
            if diag.get("curvature_applied")
            else ("Attempted (rejected)" if diag.get("curvature_attempted") else "Skipped")
        )
        self._diag_labels["curvature_correction"].setText(f"{curv_state} ({diag.get('curvature_reason', '-')})")
        self._diag_labels["illumination_spread"].setText(f"{diag.get('illumination_spread', 0.0)}")
        self._diag_labels["noise_sigma"].setText(f"{diag.get('noise_sigma', 0.0)}")
        self._diag_labels["laplacian_var"].setText(f"{diag.get('laplacian_var', 0.0)}")
        fft_used = bool(diag.get("fft_filter_applied", False))
        self._diag_labels["fft_filter_applied"].setText(
            f"Applied (peak Z={diag.get('peak_prominence', 0.0)})" if fft_used else f"Skipped (peak Z={diag.get('peak_prominence', 0.0)})"
        )
        self._diag_labels["stages_applied"].setText(", ".join(diag.get("stages_applied", [])))
        self._diag_labels["stages_skipped"].setText(", ".join(diag.get("stages_skipped", [])) or "none")
        self.geometry_log_edit.setPlainText("\n".join(str(line) for line in diag.get("geometry_log", [])))

        self.enhanced_text_edit.setPlainText(payload.enhanced_ocr.text)
        self.raw_text_edit.setPlainText(payload.raw_ocr.text)

        enh, raw = payload.enhanced_ocr, payload.raw_ocr
        self.ocr_stats_label.setText(
            f"Enhanced: {enh.word_count} words ({enh.alpha_word_count} alpha, {enh.mean_confidence:.1f}% conf) | "
            f"Raw: {raw.word_count} words ({raw.mean_confidence:.1f}% conf)"
        )
        if not enh.text:
            self.status_label.setText("Pipeline completed — no text detected.")
        else:
            self.status_label.setText(f"Done: {enh.word_count} words ({enh.mean_confidence:.1f}% conf)")

    @Slot(int, str)
    def _on_job_failed(self, job_id: int, message: str) -> None:
        if job_id != self._active_job_id:
            return
        self.is_busy = False
        self.error_banner.setText(f"Error: {message}")
        self.error_banner.show()
        self.status_label.setText("Failed")

    def copy_extracted_text(self) -> str:
        """Copy enhanced OCR text to the system clipboard and return it."""
        text = self.enhanced_text_edit.toPlainText()
        QApplication.clipboard().setText(text)
        if text:
            self.status_label.setText("Copied enhanced OCR text to clipboard.")
        return text

    def export_enhanced_image(self, dest: Path | str) -> Path:
        """Save the current enhanced OCR input image as a compact PNG."""
        if self._current_job is None:
            raise RuntimeError("No processed image to export.")
        is_binary = self.config.ocr_output_mode != "grayscale"
        return save_compact_output(self._current_job.pipeline_result.ocr_input, dest, is_binary=is_binary)

    def export_extracted_text(self, dest: Path | str) -> Path:
        """Write extracted enhanced OCR text to a UTF-8 file."""
        out = Path(dest)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.enhanced_text_edit.toPlainText(), encoding="utf-8")
        return out

    def _save_image_dialog(self) -> None:
        if self._current_job is None:
            return
        dest, _ = QFileDialog.getSaveFileName(self, "Save Enhanced Output", "enhanced.png", "PNG (*.png)")
        if dest:
            self.export_enhanced_image(Path(dest))
            self.status_label.setText(f"Saved enhanced image to {Path(dest).name}")

    def _save_text_dialog(self) -> None:
        dest, _ = QFileDialog.getSaveFileName(self, "Export Extracted Text", "extracted.txt", "Text (*.txt)")
        if dest:
            self.export_extracted_text(Path(dest))
            self.status_label.setText(f"Exported text to {Path(dest).name}")

    def closeEvent(self, event) -> None:  # noqa: N802
        self._tracker.cancel_all()
        self._thread.quit()
        self._thread.wait(5000)
        super().closeEvent(event)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Document Preprocessing & OCR Desktop App.")
    parser.add_argument("--image", type=Path, default=None, help="Optional initial image to process.")
    parser.add_argument("--screenshot", type=Path, default=None, help="Save window screenshot and exit cleanly.")
    parser.add_argument("--config", type=Path, default=_DEFAULT_CONFIG_PATH)
    args = parser.parse_args()

    app = QApplication.instance() or QApplication(sys.argv)
    app.setWindowIcon(build_app_icon())
    win = DocumentOcrWindow(config_path=args.config)
    win.show()

    if args.image is not None:
        win.open_image_path(args.image)

    if args.screenshot is not None:
        deadline = time.monotonic() + 30.0
        while win.is_busy and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()
        args.screenshot.parent.mkdir(parents=True, exist_ok=True)
        win.grab().save(str(args.screenshot))
        win.close()
        return

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
