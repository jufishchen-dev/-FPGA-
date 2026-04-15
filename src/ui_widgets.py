#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from formula_service import FormulaConfig


class ParamPanel(QGroupBox):
    def __init__(self, parent: QWidget | None = None):
        super().__init__("识别参数", parent)
        form = QFormLayout(self)

        self.model_edit = QLineEdit(str(Path("hasyv2_cnn_model_strong.pth")))
        self.data_dir_edit = QLineEdit(str(Path("data") / "hasyv2"))
        self.topk_spin = QSpinBox()
        self.topk_spin.setRange(1, 10)
        self.topk_spin.setValue(3)
        self.min_area_spin = QSpinBox()
        self.min_area_spin.setRange(1, 2000)
        self.min_area_spin.setValue(20)
        self.block_size_spin = QSpinBox()
        self.block_size_spin.setRange(3, 101)
        self.block_size_spin.setSingleStep(2)
        self.block_size_spin.setValue(31)
        self.c_bias_spin = QSpinBox()
        self.c_bias_spin.setRange(-20, 50)
        self.c_bias_spin.setValue(12)
        self.close_kernel_spin = QSpinBox()
        self.close_kernel_spin.setRange(1, 21)
        self.close_kernel_spin.setValue(3)
        self.dot_ratio_spin = QDoubleSpinBox()
        self.dot_ratio_spin.setRange(0.05, 1.0)
        self.dot_ratio_spin.setSingleStep(0.05)
        self.dot_ratio_spin.setValue(0.35)
        self.max_gap_spin = QDoubleSpinBox()
        self.max_gap_spin.setRange(0.2, 5.0)
        self.max_gap_spin.setSingleStep(0.1)
        self.max_gap_spin.setValue(1.8)

        form.addRow("模型路径", self.model_edit)
        form.addRow("数据目录", self.data_dir_edit)
        form.addRow("Top-k", self.topk_spin)
        form.addRow("最小面积", self.min_area_spin)
        form.addRow("二值 block_size", self.block_size_spin)
        form.addRow("二值 c_bias", self.c_bias_spin)
        form.addRow("闭运算核", self.close_kernel_spin)
        form.addRow("dot_area_ratio", self.dot_ratio_spin)
        form.addRow("max_vertical_gap", self.max_gap_spin)

    def to_config(self) -> FormulaConfig:
        return FormulaConfig(
            model_path=Path(self.model_edit.text().strip()),
            data_dir=Path(self.data_dir_edit.text().strip()),
            topk=int(self.topk_spin.value()),
            min_area=int(self.min_area_spin.value()),
            block_size=int(self.block_size_spin.value()),
            c_bias=int(self.c_bias_spin.value()),
            close_kernel=int(self.close_kernel_spin.value()),
            dot_area_ratio=float(self.dot_ratio_spin.value()),
            max_vertical_gap_ratio=float(self.max_gap_spin.value()),
        )

    def apply_settings(self, s: Dict[str, Any]) -> None:
        if "model_path" in s:
            self.model_edit.setText(str(s["model_path"]))
        if "data_dir" in s:
            self.data_dir_edit.setText(str(s["data_dir"]))
        if "topk" in s:
            self.topk_spin.setValue(int(s["topk"]))
        if "min_area" in s:
            self.min_area_spin.setValue(int(s["min_area"]))
        if "block_size" in s:
            self.block_size_spin.setValue(int(s["block_size"]))
        if "c_bias" in s:
            self.c_bias_spin.setValue(int(s["c_bias"]))
        if "close_kernel" in s:
            self.close_kernel_spin.setValue(int(s["close_kernel"]))
        if "dot_area_ratio" in s:
            self.dot_ratio_spin.setValue(float(s["dot_area_ratio"]))
        if "max_vertical_gap_ratio" in s:
            self.max_gap_spin.setValue(float(s["max_vertical_gap_ratio"]))

    def to_settings(self) -> Dict[str, Any]:
        return {
            "model_path": self.model_edit.text().strip(),
            "data_dir": self.data_dir_edit.text().strip(),
            "topk": int(self.topk_spin.value()),
            "min_area": int(self.min_area_spin.value()),
            "block_size": int(self.block_size_spin.value()),
            "c_bias": int(self.c_bias_spin.value()),
            "close_kernel": int(self.close_kernel_spin.value()),
            "dot_area_ratio": float(self.dot_ratio_spin.value()),
            "max_vertical_gap_ratio": float(self.max_gap_spin.value()),
        }


class ResultPanel(QGroupBox):
    def __init__(self, parent: QWidget | None = None):
        super().__init__("识别结果", parent)
        root = QVBoxLayout(self)

        info_row = QHBoxLayout()
        self.info_label = QLabel("等待识别")
        self.copy_button = QPushButton("复制 LaTeX")
        self.encode_button = QPushButton("编译")
        self.preview_button = QPushButton("渲染预览")
        info_row.addWidget(self.info_label, 1)
        info_row.addWidget(self.copy_button, 0)
        info_row.addWidget(self.encode_button, 0)
        info_row.addWidget(self.preview_button, 0)

        self.latex_edit = QTextEdit()
        self.latex_edit.setPlaceholderText("识别完成后，这里显示 LaTeX")
        self.latex_edit.setMinimumHeight(90)
        self.view_mode = QComboBox()
        self.view_mode.addItems(["原图", "二值图", "叠框图"])
        self.debug_text = QTextEdit()
        self.debug_text.setReadOnly(True)
        self.debug_text.setPlaceholderText("调试信息（每个组件 top-k）")
        self.debug_text.setMinimumHeight(220)
        self.encoded_edit = QTextEdit()
        self.encoded_edit.setReadOnly(True)
        self.encoded_edit.setPlaceholderText("点击“编译”后显示可直接编译的 LaTeX 片段")
        self.encoded_edit.setMinimumHeight(80)
        self.preview_label = QLabel("点击“渲染预览”后显示公式图片")
        self.preview_label.setMinimumHeight(120)
        self.preview_label.setStyleSheet("border: 1px solid #999;")
        self.preview_label.setAlignment(Qt.AlignCenter)

        root.addLayout(info_row)
        root.addWidget(QLabel("图像视图"))
        root.addWidget(self.view_mode)
        root.addWidget(self.latex_edit)
        root.addWidget(QLabel("LaTeX 编译片段"))
        root.addWidget(self.encoded_edit)
        root.addWidget(QLabel("公式渲染预览"))
        root.addWidget(self.preview_label)
        root.addWidget(QLabel("Top-k 调试"))
        root.addWidget(self.debug_text)

        self.encode_button.clicked.connect(self.compile_current_latex)
        self.preview_button.clicked.connect(self.render_current_latex)

    def set_result(self, latex: str, components: int, timing_ms: float, device: str) -> None:
        self.info_label.setText(
            f"组件: {components} | 耗时: {timing_ms:.1f} ms | 设备: {device}"
        )
        self.latex_edit.setPlainText(latex)

    def set_error(self, message: str) -> None:
        self.info_label.setText("识别失败")
        self.latex_edit.setPlainText(message)
        self.encoded_edit.clear()
        self.preview_label.setText("渲染失败")
        self.preview_label.setPixmap(QPixmap())
        self.debug_text.clear()

    def set_debug_lines(self, lines: list[str]) -> None:
        self.debug_text.setPlainText("\n".join(lines))

    def compile_current_latex(self) -> None:
        latex = self.latex_edit.toPlainText().strip()
        if not latex:
            self.encoded_edit.clear()
            return
        # Generate compile-ready LaTeX snippets instead of URL encoding.
        display = (
            f"% Inline:\n${latex}$\n\n"
            f"% Display:\n\\[\n{latex}\n\\]\n\n"
            "% Minimal document:\n"
            "\\documentclass{article}\n"
            "\\usepackage{amsmath,amssymb,mathrsfs}\n"
            "\\begin{document}\n"
            f"\\[\n{latex}\n\\]\n"
            "\\end{document}\n"
        )
        self.encoded_edit.setPlainText(display)

    def render_current_latex(self) -> None:
        latex = self.latex_edit.toPlainText().strip()
        if not latex:
            self.preview_label.setText("无 LaTeX 可渲染")
            self.preview_label.setPixmap(QPixmap())
            return
        expr = f"${latex}$"
        try:
            fig = Figure(figsize=(8, 1.8), dpi=140)
            fig.patch.set_facecolor("white")
            canvas = FigureCanvasAgg(fig)
            ax = fig.add_axes([0, 0, 1, 1])
            ax.axis("off")
            ax.text(
                0.02,
                0.5,
                expr,
                fontsize=30,
                va="center",
                ha="left",
                color="black",
            )
            canvas.draw()
            rgba = np.asarray(canvas.buffer_rgba())
            h, w, _ = rgba.shape
            qimg = QImage(rgba.data, w, h, 4 * w, QImage.Format_RGBA8888)
            pix = QPixmap.fromImage(qimg.copy())
            self.preview_label.setPixmap(
                pix.scaled(
                    self.preview_label.size(),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
            )
            self.preview_label.setText("")
        except Exception as e:
            self.preview_label.setText(f"渲染失败: {e}")
            self.preview_label.setPixmap(QPixmap())

