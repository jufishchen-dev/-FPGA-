#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from formula_latex import parse_single_line_latex
from formula_segment import (
    crop_rois,
    extract_connected_bboxes,
    merge_fragment_bboxes,
    preprocess_formula_image,
    sort_boxes_left_to_right,
)
from predict_hasyv2_c8 import (
    apply_polarity_u8,
    class_to_symbol_id_list,
    load_meta,
    load_model,
    predict_rois,
)


@dataclass
class FormulaConfig:
    model_path: Path
    data_dir: Path
    topk: int = 3
    min_area: int = 20
    min_side: int = 2
    max_aspect_ratio: float = 15.0
    block_size: int = 31
    c_bias: int = 12
    close_kernel: int = 3
    dot_area_ratio: float = 0.35
    max_vertical_gap_ratio: float = 1.8
    polarity: str = "auto"
    device: Optional[str] = None


@dataclass
class FormulaResult:
    latex: str
    components: int
    detections: List[Dict]
    timing_ms: float
    image_path: str
    device: str
    warning: str = ""
    binary_image: Optional[np.ndarray] = None


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        raise FileNotFoundError(f"Image not found or unreadable: {path}")
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to decode image: {path}")
    return img


def _pick_device(device_override: Optional[str] = None) -> torch.device:
    if device_override:
        return torch.device(device_override)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def recognize_formula(image_path: Path, cfg: FormulaConfig) -> FormulaResult:
    t0 = perf_counter()
    device = _pick_device(cfg.device)

    image_bgr = read_image(image_path)
    bin_fg = preprocess_formula_image(
        image_bgr=image_bgr,
        block_size=cfg.block_size,
        c_bias=cfg.c_bias,
        close_kernel=cfg.close_kernel,
    )
    boxes = extract_connected_bboxes(
        bin_fg,
        min_area=cfg.min_area,
        min_side=cfg.min_side,
        max_aspect_ratio=cfg.max_aspect_ratio,
    )
    boxes = merge_fragment_bboxes(
        boxes,
        dot_area_ratio=cfg.dot_area_ratio,
        max_vertical_gap_ratio=cfg.max_vertical_gap_ratio,
    )
    boxes = sort_boxes_left_to_right(boxes)

    if not boxes:
        return FormulaResult(
            latex="",
            components=0,
            detections=[],
            timing_ms=(perf_counter() - t0) * 1000.0,
            image_path=str(image_path),
            device=str(device),
            warning="no valid connected components detected",
            binary_image=bin_fg,
        )

    rois = crop_rois(bin_fg, boxes)
    rois_polarized: List[np.ndarray] = []
    for roi in rois:
        roi_u8, _ = apply_polarity_u8(roi, cfg.polarity)
        rois_polarized.append(roi_u8)

    meta, symbols_map = load_meta(cfg.data_dir)
    class_to_symbol_id = class_to_symbol_id_list(meta)
    num_classes = int(meta["num_classes"])
    if len(class_to_symbol_id) != num_classes:
        raise ValueError(
            f"class_to_symbol_id length {len(class_to_symbol_id)} != num_classes {num_classes}"
        )

    model = load_model(cfg.model_path, num_classes=num_classes, device=device)
    boxes_xywh: List[Tuple[int, int, int, int]] = [(b.x, b.y, b.w, b.h) for b in boxes]
    detections = predict_rois(
        model=model,
        rois_u8=rois_polarized,
        boxes=boxes_xywh,
        class_to_symbol_id=class_to_symbol_id,
        symbols_map=symbols_map,
        device=device,
        topk=cfg.topk,
    )
    latex = parse_single_line_latex(detections)
    return FormulaResult(
        latex=latex,
        components=len(detections),
        detections=detections,
        timing_ms=(perf_counter() - t0) * 1000.0,
        image_path=str(image_path),
        device=str(device),
        binary_image=bin_fg,
    )


def draw_detection_overlay(image_bgr: np.ndarray, detections: List[Dict]) -> np.ndarray:
    vis = image_bgr.copy()
    for i, det in enumerate(detections):
        b = det["bbox"]
        x, y, w, h = int(b["x"]), int(b["y"]), int(b["w"]), int(b["h"])
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 200, 0), 2)
        top1 = det.get("top1", {})
        label = str(top1.get("latex") or top1.get("symbol_id") or "?")
        if len(label) > 18:
            label = label[:18] + "..."
        cv2.putText(
            vis,
            f"{i}:{label}",
            (x, max(20, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (50, 50, 255),
            1,
            cv2.LINE_AA,
        )
    return vis

