#!/usr/bin/env python3
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple


def _bbox_center(b: Dict) -> Tuple[float, float]:
    x = float(b["x"])
    y = float(b["y"])
    w = float(b["w"])
    h = float(b["h"])
    return x + w / 2.0, y + h / 2.0


def _x_overlap_frac(a: Dict, b: Dict) -> float:
    ax1, aw = float(a["x"]), float(a["w"])
    bx1, bw = float(b["x"]), float(b["w"])
    ax2, bx2 = ax1 + aw, bx1 + bw
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    denom = max(1.0, min(aw, bw))
    return inter / denom


def _median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    arr = sorted(float(v) for v in values)
    n = len(arr)
    mid = n // 2
    if n % 2 == 1:
        return arr[mid]
    return 0.5 * (arr[mid - 1] + arr[mid])


def _is_vector_arrow(token: str) -> bool:
    return token in {"\\rightarrow", "\\Rightarrow", "\\to", "\\mapsto"}


def _can_wrap_vec(token: str) -> bool:
    # Accept plain letters and common styled single-letter forms.
    if len(token) == 1 and token.isalpha() and token.lower() != "d":
        return True
    if token.startswith("\\mathcal{") and token.endswith("}"):
        inner = token[len("\\mathcal{") : -1]
        return len(inner) == 1 and inner.isalpha()
    return False


def _is_equal_like(token: str) -> bool:
    return token in {"=", "\\equiv", "\\Longleftrightarrow", "\\Leftrightarrow"}


def _context_fix(tokens: List[str]) -> List[str]:
    fixed: List[str] = []
    n = len(tokens)
    for i, tok in enumerate(tokens):
        prev_tok = fixed[i - 1] if i > 0 else ""
        next_tok = tokens[i + 1] if i + 1 < n else ""
        if tok == "\\bullet":
            fixed.append("0" if i == n - 1 else "\\cdot")
            continue
        if tok in {"\\zeta", "\\xi"} and (prev_tok == "d" or prev_tok.startswith("\\vec{")):
            fixed.append("S")
            continue
        if tok in {"\\equiv", "\\Longleftrightarrow", "\\Leftrightarrow"}:
            fixed.append("=")
            continue
        if tok == "\\cdot" and next_tok == "0":
            fixed.append("\\cdot")
            continue
        fixed.append(tok)
    # Merge differential + vector variable: d \vec{S} -> d\vec{S}
    merged: List[str] = []
    i = 0
    while i < len(fixed):
        if i + 1 < len(fixed) and fixed[i] == "d" and fixed[i + 1].startswith("\\vec{"):
            merged.append(f"d{fixed[i + 1]}")
            i += 2
            continue
        merged.append(fixed[i])
        i += 1
    return merged


def parse_single_line_latex(
    detections: List[Dict],
    superscript_y_ratio: float = 0.32,
    subscript_y_ratio: float = 0.25,
    small_box_ratio: float = 0.86,
) -> str:
    """
    Build a LaTeX string from left-to-right symbol detections.
    Expected detection item:
      {"bbox":{"x":..,"y":..,"w":..,"h":..}, "top1":{"latex":"x", ...}}
    """
    if not detections:
        return ""

    items = sorted(detections, key=lambda d: (d["bbox"]["x"], d["bbox"]["y"]))
    heights = [float(it["bbox"]["h"]) for it in items]
    median_h = max(1.0, _median(heights))
    centers_y = [_bbox_center(it["bbox"])[1] for it in items]
    baseline_y = _median(centers_y)

    out: List[str] = []
    base_idx = -1
    last_eq_idx = -1
    last_eq_y = 0.0
    last_eq_w = 0.0
    pending_vec = False
    integral_subscript_done = False

    for i, it in enumerate(items):
        bbox = it["bbox"]
        token = str(it["top1"].get("latex", "")).strip()
        if not token:
            token = f"\\mathrm{{sid{it['top1'].get('symbol_id', '?')}}}"
        # Early context correction so later vec-binding can use normalized symbols.
        if token in {"\\zeta", "\\xi"} and out and out[-1] == "d":
            token = "S"
        cx, cy = _bbox_center(bbox)
        h = float(bbox["h"])
        is_small = h <= median_h * small_box_ratio

        # First symbol is always treated as base symbol.
        if base_idx < 0:
            out.append(token)
            base_idx = len(out) - 1
            continue

        is_super = is_small and cy < baseline_y - superscript_y_ratio * median_h
        is_sub = is_small and cy > baseline_y + subscript_y_ratio * median_h

        # Arrow mark above a symbol should become \vec{base} instead of standalone token.
        if _is_vector_arrow(token) and is_small and cy < baseline_y - 0.10 * median_h:
            prev_overlap = _x_overlap_frac(bbox, items[i - 1]["bbox"]) if i - 1 >= 0 else 0.0
            next_overlap = _x_overlap_frac(bbox, items[i + 1]["bbox"]) if i + 1 < len(items) else 0.0
            next_token = (
                str(items[i + 1]["top1"].get("latex", "")).strip()
                if i + 1 < len(items)
                else ""
            )
            # Arrow before a symbol (common in this handwriting) should bind to next symbol.
            if i + 1 < len(items) and _can_wrap_vec(next_token) and next_overlap >= max(0.05, prev_overlap):
                pending_vec = True
                continue
            if base_idx >= 0 and _can_wrap_vec(out[base_idx]):
                out[base_idx] = f"\\vec{{{out[base_idx]}}}"
            else:
                pending_vec = True
            continue

        # Two close horizontal bars should be treated as '='.
        if _is_equal_like(token):
            if (
                last_eq_idx >= 0
                and abs(cy - last_eq_y) < 0.70 * median_h
                and abs(float(bbox["w"]) - last_eq_w) < 0.55 * max(float(bbox["w"]), last_eq_w)
            ):
                out[last_eq_idx] = "="
                continue
            out.append("=")
            base_idx = len(out) - 1
            last_eq_idx = base_idx
            last_eq_y = cy
            last_eq_w = float(bbox["w"])
            pending_vec = False
            continue

        if pending_vec and _can_wrap_vec(token):
            out.append(f"\\vec{{{token}}}")
            base_idx = len(out) - 1
            pending_vec = False
            continue

        if (
            base_idx >= 0
            and out[base_idx].startswith("\\oint")
            and (not integral_subscript_done)
            and cy > baseline_y + 0.15 * median_h
        ):
            if token == "\\S":
                token = "S"
            out[base_idx] = f"{out[base_idx]}_{{{token}}}"
            integral_subscript_done = True
        elif is_super and base_idx >= 0:
            out[base_idx] = f"{out[base_idx]}^{{{token}}}"
        elif is_sub and base_idx >= 0:
            out[base_idx] = f"{out[base_idx]}_{{{token}}}"
        else:
            out.append(token)
            base_idx = len(out) - 1
            pending_vec = False

    out = _context_fix(out)
    dedup: List[str] = []
    for tok in out:
        if tok == "=" and dedup and dedup[-1] == "=":
            continue
        dedup.append(tok)
    latex = "".join(dedup)
    latex = latex.replace("\\cdotd", "\\cdot d")
    return latex

