#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QToolButton,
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


class FpgaPanel(QGroupBox):
    """FPGA-style UI panel; runtime is still software path."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__("FPGA 控制面板", parent)
        form = QFormLayout(self)
        self.backend_combo = QComboBox()
        self.backend_combo.addItems(["FPGA (Mock UI)", "CPU (Software)"])
        self.device_combo = QComboBox()
        self.device_combo.addItems(["Basys3@COM3", "Basys3@COM4", "Custom Port"])
        self.bitstream_label = QLabel("bitstream: basys3_top_v1.bit")
        self.qparam_label = QLabel("quant_pkg: route_b_int8_v1")
        self.link_status = QLabel("未连接")
        self.connect_btn = QPushButton("连接设备")
        self.reset_btn = QPushButton("复位设备")
        self.connect_btn.clicked.connect(self._toggle_link)
        self.reset_btn.clicked.connect(self._reset_link)

        btn_row = QHBoxLayout()
        btn_row.addWidget(self.connect_btn)
        btn_row.addWidget(self.reset_btn)

        form.addRow("推理后端", self.backend_combo)
        form.addRow("目标设备", self.device_combo)
        form.addRow("设备状态", self.link_status)
        form.addRow(self.bitstream_label)
        form.addRow(self.qparam_label)
        form.addRow(btn_row)

    def _toggle_link(self) -> None:
        if self.link_status.text() == "已连接":
            self.link_status.setText("未连接")
            self.connect_btn.setText("连接设备")
        else:
            self.link_status.setText("已连接")
            self.connect_btn.setText("断开设备")

    def _reset_link(self) -> None:
        if self.link_status.text() == "已连接":
            self.link_status.setText("已连接（已复位）")


class PerfPanel(QGroupBox):
    def __init__(self, parent: QWidget | None = None):
        super().__init__("性能面板", parent)
        form = QFormLayout(self)
        self.pre_ms = QLabel("-")
        self.transfer_ms = QLabel("-")
        self.fpga_ms = QLabel("-")
        self.total_ms = QLabel("-")
        form.addRow("预处理", self.pre_ms)
        form.addRow("传输", self.transfer_ms)
        form.addRow("FPGA推理", self.fpga_ms)
        form.addRow("总耗时", self.total_ms)

    def set_from_total(self, total_ms: float) -> None:
        # UI simulation only: split total into visible stages.
        pre = total_ms * 0.32
        transfer = total_ms * 0.08
        infer = total_ms * 0.60
        self.pre_ms.setText(f"{pre:.1f} ms")
        self.transfer_ms.setText(f"{transfer:.1f} ms")
        self.fpga_ms.setText(f"{infer:.1f} ms")
        self.total_ms.setText(f"{total_ms:.1f} ms")


class CollapsibleSection(QWidget):
    def __init__(self, title: str, content: QWidget, expanded: bool = False, parent: QWidget | None = None):
        super().__init__(parent)
        self.content = content
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)

        self.toggle_btn = QToolButton()
        self.toggle_btn.setText(title)
        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setChecked(expanded)
        self.toggle_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle_btn.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.toggle_btn.clicked.connect(self._on_toggle)

        root.addWidget(self.toggle_btn)
        root.addWidget(self.content)
        self.content.setVisible(expanded)

    def _on_toggle(self) -> None:
        expanded = self.toggle_btn.isChecked()
        self.toggle_btn.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.content.setVisible(expanded)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings_path = Path(__file__).resolve().parent / "settings_fpga_ui.json"
        self.setWindowTitle("Formula OCR Desktop (FPGA UI Edition)")
        self.resize(1360, 860)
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
        self.recognize_button = QPushButton("开始识别（FPGA UI）")
        btn_row.addWidget(self.open_button)
        btn_row.addWidget(self.recognize_button)
        left_col.addLayout(btn_row)

        self.image_label = QLabel("请选择图片")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("border: 1px solid #666;")
        self.image_label.setMinimumSize(780, 540)
        left_col.addWidget(self.image_label, 1)

        self.fpga_panel = FpgaPanel()
        self.param_panel = ParamPanel()
        self.perf_panel = PerfPanel()
        self.result_panel = ResultPanel()
        self.fpga_section = CollapsibleSection("控制面板", self.fpga_panel, expanded=False)
        self.param_section = CollapsibleSection("识别参数", self.param_panel, expanded=False)
        self.perf_section = CollapsibleSection("性能面板", self.perf_panel, expanded=False)
        self.result_section = CollapsibleSection("识别结果", self.result_panel, expanded=True)
        right_col.addWidget(self.fpga_section)
        right_col.addWidget(self.param_section)
        right_col.addWidget(self.perf_section)
        right_col.addWidget(self.result_section)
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
        self.statusBar().showMessage("正在识别（当前仍使用软件推理路径）...", 0)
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
            device="",
        )
        self.result_panel.info_label.setText(
            f"组件: {res.components} | 耗时: {res.timing_ms:.1f} ms"
        )
        self.perf_panel.set_from_total(res.timing_ms)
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
        self.statusBar().showMessage("识别成功（FPGA UI模式，软件后端）", 2500)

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

