#!/usr/bin/env python3
from __future__ import annotations

import sys
import json
from pathlib import Path

import cv2
from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from formula_service import FormulaConfig, FormulaResult, draw_detection_overlay, recognize_formula
from formula_service import read_image as service_read_image
from ui_widgets import ParamPanel, ResultPanel


def bgr_to_qpixmap(image_bgr) -> QPixmap:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w, c = rgb.shape
    qimg = QImage(rgb.data, w, h, c * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings_path = Path(__file__).resolve().parent / "settings.json"
        self.setWindowTitle("Formula OCR Desktop")
        self.resize(1280, 820)
        self.current_image_path: Path | None = None
        self._original_bgr = None
        self._binary_bgr = None
        self._overlay_bgr = None

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)

        left_col = QVBoxLayout()
        right_col = QVBoxLayout()
        root.addLayout(left_col, 2)
        root.addLayout(right_col, 1)

        btn_row = QHBoxLayout()
        self.open_button = QPushButton("选择图片")
        self.recognize_button = QPushButton("开始识别")
        btn_row.addWidget(self.open_button)
        btn_row.addWidget(self.recognize_button)
        left_col.addLayout(btn_row)

        self.image_label = QLabel("请选择图片")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("border: 1px solid #666;")
        self.image_label.setMinimumSize(760, 520)
        left_col.addWidget(self.image_label, 1)

        self.param_panel = ParamPanel()
        self.result_panel = ResultPanel()
        right_col.addWidget(self.param_panel)
        right_col.addWidget(self.result_panel)
        right_col.addStretch(1)

        self.open_button.clicked.connect(self.pick_image)
        self.recognize_button.clicked.connect(self.run_recognition)
        self.result_panel.copy_button.clicked.connect(self.copy_latex)
        self.result_panel.view_mode.currentIndexChanged.connect(self.refresh_image_view)
        self.worker: RecognizeWorker | None = None
        self.load_settings()

    def load_settings(self) -> None:
        if not self.settings_path.is_file():
            return
        try:
            data = json.loads(self.settings_path.read_text(encoding="utf-8"))
        except Exception:
            return
        self.param_panel.apply_settings(data)
        w = int(data.get("window_width", self.width()))
        h = int(data.get("window_height", self.height()))
        self.resize(max(900, w), max(650, h))
        last_image = str(data.get("last_image_path", "")).strip()
        if last_image:
            p = Path(last_image)
            if p.is_file():
                self.current_image_path = p
                image_bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if image_bgr is not None:
                    self._original_bgr = image_bgr
                    self.refresh_image_view()

    def save_settings(self) -> None:
        payload = self.param_panel.to_settings()
        payload["window_width"] = int(self.width())
        payload["window_height"] = int(self.height())
        payload["last_image_path"] = str(self.current_image_path) if self.current_image_path else ""
        try:
            self.settings_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception:
            pass

    def pick_image(self) -> None:
        fp, _ = QFileDialog.getOpenFileName(
            self,
            "选择公式图片",
            str(Path.cwd()),
            "Images (*.png *.jpg *.jpeg *.bmp *.webp)",
        )
        if not fp:
            return
        self.current_image_path = Path(fp)
        image_bgr = cv2.imread(fp, cv2.IMREAD_COLOR)
        if image_bgr is None:
            QMessageBox.warning(self, "读取失败", f"无法读取图片:\n{fp}")
            return
        self._original_bgr = image_bgr
        self._binary_bgr = None
        self._overlay_bgr = None
        self.result_panel.debug_text.clear()
        self.refresh_image_view()

    def copy_latex(self) -> None:
        text = self.result_panel.latex_edit.toPlainText().strip()
        if not text:
            return
        QApplication.clipboard().setText(text)
        self.statusBar().showMessage("LaTeX 已复制到剪贴板", 2000)

    def run_recognition(self) -> None:
        if self.current_image_path is None:
            QMessageBox.information(self, "提示", "请先选择图片")
            return
        cfg = self.param_panel.to_config()
        self.recognize_button.setEnabled(False)
        self.statusBar().showMessage("正在识别...", 0)
        self.worker = RecognizeWorker(self.current_image_path, cfg)
        self.worker.done.connect(self.on_recognize_done)
        self.worker.failed.connect(self.on_recognize_failed)
        self.worker.finished.connect(self.on_worker_finished)
        self.worker.start()

    def on_recognize_done(self, res: FormulaResult) -> None:
        if res.warning:
            self.result_panel.set_error(f"warning: {res.warning}")
            self.statusBar().showMessage("识别完成（有警告）", 3000)
            return
        self.result_panel.set_result(
            latex=res.latex,
            components=res.components,
            timing_ms=res.timing_ms,
            device=res.device,
        )
        debug_lines = []
        for i, det in enumerate(res.detections):
            b = det["bbox"]
            topk_items = det.get("topk", [])
            top_desc = "; ".join(
                f"{it.get('latex') or '[no-latex]'}(p={it.get('prob', 0.0):.3f})"
                for it in topk_items
            )
            debug_lines.append(
                f"#{i:02d} bbox=({b['x']},{b['y']},{b['w']},{b['h']}) topk=[{top_desc}]"
            )
        self.result_panel.set_debug_lines(debug_lines)
        if self._original_bgr is None and self.current_image_path is not None:
            self._original_bgr = service_read_image(self.current_image_path)
        if res.binary_image is not None:
            self._binary_bgr = cv2.cvtColor(res.binary_image, cv2.COLOR_GRAY2BGR)
        if self._original_bgr is not None:
            self._overlay_bgr = draw_detection_overlay(self._original_bgr, res.detections)
        self.refresh_image_view()
        self.statusBar().showMessage("识别成功", 2500)

    def on_recognize_failed(self, message: str) -> None:
        self.result_panel.set_error(f"ERROR: {message}")
        QMessageBox.critical(self, "识别失败", message)
        self.statusBar().showMessage("识别失败", 3000)

    def on_worker_finished(self) -> None:
        self.recognize_button.setEnabled(True)
        self.worker = None
        self.save_settings()

    def refresh_image_view(self) -> None:
        mode = self.result_panel.view_mode.currentText()
        if mode == "二值图" and self._binary_bgr is not None:
            src = self._binary_bgr
        elif mode == "叠框图" and self._overlay_bgr is not None:
            src = self._overlay_bgr
        else:
            src = self._original_bgr
        if src is None:
            self.image_label.setText("请选择图片")
            return
        pix = bgr_to_qpixmap(src)
        self.image_label.setPixmap(
            pix.scaled(
                self.image_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self.save_settings()
        super().closeEvent(event)


class RecognizeWorker(QThread):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, image_path: Path, cfg: FormulaConfig):
        super().__init__()
        self.image_path = image_path
        self.cfg = cfg

    def run(self) -> None:
        try:
            res = recognize_formula(self.image_path, self.cfg)
            self.done.emit(res)
        except Exception as e:
            self.failed.emit(str(e))


def main() -> None:
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

