#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class BBox:
    x: int
    y: int
    w: int
    h: int
    area: int

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0


def preprocess_formula_image(
    image_bgr: np.ndarray,
    block_size: int = 31,
    c_bias: int = 12,
    close_kernel: int = 3,
) -> np.ndarray:
    """BGR/Gray -> binary image with white foreground."""
    if image_bgr.ndim == 3:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_bgr.copy()

    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    if block_size % 2 == 0:
        block_size += 1
    block_size = max(3, block_size)
    bin_inv = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        c_bias,
    )
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (max(1, close_kernel), max(1, close_kernel))
    )
    closed = cv2.morphologyEx(bin_inv, cv2.MORPH_CLOSE, kernel, iterations=1)
    return closed


def _valid_bbox(
    w: int,
    h: int,
    area: int,
    min_area: int,
    min_side: int,
    max_aspect_ratio: float,
) -> bool:
    if area < min_area:
        return False
    if w < min_side or h < min_side:
        return False
    ratio = max(float(w) / max(1.0, float(h)), float(h) / max(1.0, float(w)))
    if ratio > max_aspect_ratio:
        return False
    return True


def extract_connected_bboxes(
    bin_fg: np.ndarray,
    min_area: int = 20,
    min_side: int = 2,
    max_aspect_ratio: float = 15.0,
) -> List[BBox]:
    """Extract connected components as filtered bounding boxes."""
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(bin_fg, connectivity=8)
    out: List[BBox] = []
    for label in range(1, num_labels):
        x, y, w, h, area = (int(v) for v in stats[label])
        if _valid_bbox(w, h, area, min_area, min_side, max_aspect_ratio):
            out.append(BBox(x=x, y=y, w=w, h=h, area=area))
    return out


def _merge_pair(a: BBox, b: BBox) -> BBox:
    x1 = min(a.x, b.x)
    y1 = min(a.y, b.y)
    x2 = max(a.x2, b.x2)
    y2 = max(a.y2, b.y2)
    return BBox(x=x1, y=y1, w=x2 - x1, h=y2 - y1, area=(x2 - x1) * (y2 - y1))


def _x_overlap_ratio(a: BBox, b: BBox) -> float:
    inter = max(0, min(a.x2, b.x2) - max(a.x, b.x))
    denom = max(1, min(a.w, b.w))
    return float(inter) / float(denom)


def _should_merge_i_or_j_dot(a: BBox, b: BBox, dot_area_ratio: float, max_gap: float) -> bool:
    top, bottom = (a, b) if a.cy < b.cy else (b, a)
    if top.area > int(bottom.area * dot_area_ratio):
        return False
    if _x_overlap_ratio(top, bottom) < 0.25:
        return False
    vertical_gap = max(0, bottom.y - top.y2)
    if vertical_gap > max_gap * max(1, bottom.h):
        return False
    return True


def _should_merge_equal_bar(a: BBox, b: BBox, max_gap: float) -> bool:
    top, bottom = (a, b) if a.cy < b.cy else (b, a)
    width_ratio = min(top.w, bottom.w) / max(1.0, max(top.w, bottom.w))
    if width_ratio < 0.45:
        return False
    if top.h > top.w * 0.65 or bottom.h > bottom.w * 0.65:
        return False
    center_dx = abs(top.cx - bottom.cx)
    if center_dx > 0.4 * max(top.w, bottom.w):
        return False
    vertical_gap = max(0, bottom.y - top.y2)
    if vertical_gap > max_gap * max(1, min(top.h, bottom.h)):
        return False
    return True


def merge_fragment_bboxes(
    boxes: Sequence[BBox],
    dot_area_ratio: float = 0.35,
    max_vertical_gap_ratio: float = 1.8,
    max_iter: int = 6,
) -> List[BBox]:
    """Merge multi-component symbols such as i/j and '='."""
    merged = list(boxes)
    for _ in range(max_iter):
        changed = False
        used = [False] * len(merged)
        next_boxes: List[BBox] = []
        for i in range(len(merged)):
            if used[i]:
                continue
            cur = merged[i]
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                other = merged[j]
                if _should_merge_i_or_j_dot(cur, other, dot_area_ratio, max_vertical_gap_ratio) or _should_merge_equal_bar(
                    cur, other, max_vertical_gap_ratio
                ):
                    cur = _merge_pair(cur, other)
                    used[j] = True
                    changed = True
            used[i] = True
            next_boxes.append(cur)
        merged = next_boxes
        if not changed:
            break
    return merged


def sort_boxes_left_to_right(boxes: Sequence[BBox]) -> List[BBox]:
    return sorted(boxes, key=lambda b: (b.x, b.y))


def crop_rois(bin_fg: np.ndarray, boxes: Sequence[BBox]) -> List[np.ndarray]:
    rois: List[np.ndarray] = []
    for b in boxes:
        rois.append(bin_fg[b.y : b.y2, b.x : b.x2])
    return rois

