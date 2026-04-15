#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from datasets.hasyv2 import hw_normalize_tensor, load_hasy_png_u8
from models_hasy import StrongCNN


REPO_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="HASYv2 C8 single-image software predictor (jpg/png -> class)."
    )
    ap.add_argument("--image", type=Path, required=True, help="Input image path (.jpg/.png)")
    ap.add_argument(
        "--model",
        type=Path,
        default=REPO_ROOT / "hasyv2_cnn_model_strong.pth",
        help="Model checkpoint path (.pth)",
    )
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data" / "hasyv2",
        help="HASYv2 prepared directory containing label_map.json",
    )
    ap.add_argument("--topk", type=int, default=5, help="Top-k predictions to print")
    ap.add_argument(
        "--polarity",
        type=str,
        choices=("auto", "none", "force"),
        default="auto",
        help=(
            "与训练分布对齐：浅底深字。"
            "auto=四角偏暗时反色；none=原样；force=始终 255-像素"
        ),
    )
    return ap.parse_args()


def load_meta(data_dir: Path) -> Tuple[Dict, Dict[str, str]]:
    label_map_path = data_dir / "label_map.json"
    if not label_map_path.is_file():
        raise FileNotFoundError(f"Missing label map: {label_map_path}")
    with open(label_map_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    symbols_map: Dict[str, str] = {}
    csv_filename = str(meta.get("symbols_csv", ""))
    if csv_filename:
        symbols_csv = Path(csv_filename)
        if not symbols_csv.is_absolute():
            symbols_csv = data_dir / symbols_csv
        if symbols_csv.is_file():
            with open(symbols_csv, "r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    symbols_map[str(row["symbol_id"])] = row.get("latex", "")
    return meta, symbols_map


def class_to_symbol_id_list(meta: Dict) -> List[str]:
    raw = meta["class_to_symbol_id"]
    if isinstance(raw, dict):
        keys = sorted(raw.keys(), key=lambda k: int(str(k)))
        return [str(raw[k]) for k in keys]
    return [str(v) for v in raw]


def apply_polarity_u8(u8: np.ndarray, polarity: str) -> Tuple[np.ndarray, bool]:
    """Return (uint8 HxW, whether inversion was applied)."""
    if polarity == "none":
        return u8, False
    if polarity == "force":
        return 255 - u8, True
    if polarity == "auto":
        h, w = u8.shape[:2]
        corners = (u8[0, 0], u8[0, w - 1], u8[h - 1, 0], u8[h - 1, w - 1])
        corners_mean = float(np.mean(corners))
        if corners_mean < 127.0:
            return 255 - u8, True
        return u8, False
    raise ValueError(f"unknown polarity: {polarity!r}")


def load_model(model_path: Path, num_classes: int, device: torch.device) -> StrongCNN:
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")
    sd = torch.load(model_path, map_location=device, weights_only=True)
    required = [
        "features.0.weight",
        "features.1.weight",
        "classifier.1.weight",
        "classifier.4.weight",
    ]
    for k in required:
        if k not in sd:
            raise KeyError(f"Checkpoint missing key: {k}")

    ckpt_classes = int(sd["classifier.4.weight"].shape[0])
    if ckpt_classes != num_classes:
        raise ValueError(
            f"Class count mismatch: checkpoint={ckpt_classes}, label_map={num_classes}"
        )

    model = StrongCNN(num_classes=num_classes, dropout_p=0.0).to(device)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def preprocess_roi_u8(roi_u8: np.ndarray, out_size: int = 32, pad_value: int = 255) -> torch.Tensor:
    """Resize + pad ROI to model input size, keep aspect ratio."""
    if roi_u8.ndim != 2:
        raise ValueError("ROI must be grayscale HxW uint8 array")
    h, w = roi_u8.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("ROI has invalid size")
    scale = float(out_size) / float(max(h, w))
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    resized_np = cv2.resize(roi_u8, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((out_size, out_size), int(pad_value), dtype=np.uint8)
    oy = (out_size - new_h) // 2
    ox = (out_size - new_w) // 2
    canvas[oy : oy + new_h, ox : ox + new_w] = resized_np
    x = torch.from_numpy(canvas.copy()).float().unsqueeze(0).unsqueeze(0) / 255.0
    return hw_normalize_tensor(x)


def preprocess_image(
    img_path: Path, device: torch.device, polarity: str
) -> Tuple[torch.Tensor, bool]:
    if not img_path.is_file():
        raise FileNotFoundError(f"Image not found: {img_path}")
    u8 = load_hasy_png_u8(img_path)
    u8, inverted = apply_polarity_u8(u8, polarity)
    x = preprocess_roi_u8(u8)
    return x.to(device), inverted


def predict_rois(
    model: StrongCNN,
    rois_u8: Sequence[np.ndarray],
    boxes: Sequence[Tuple[int, int, int, int]],
    class_to_symbol_id: Sequence[str],
    symbols_map: Dict[str, str],
    device: torch.device,
    topk: int = 1,
) -> List[Dict]:
    if len(rois_u8) != len(boxes):
        raise ValueError("rois_u8 and boxes length mismatch")
    if not rois_u8:
        return []

    batch_tensors = [preprocess_roi_u8(roi) for roi in rois_u8]
    x = torch.cat(batch_tensors, dim=0).to(device)
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1)

    results: List[Dict] = []
    for i in range(probs.shape[0]):
        row = probs[i]
        k = min(max(1, int(topk)), row.numel())
        pvals, pidx = torch.topk(row, k=k)
        top_items = []
        for idx_t, p_t in zip(pidx.tolist(), pvals.tolist()):
            sid = class_to_symbol_id[int(idx_t)] if 0 <= int(idx_t) < len(class_to_symbol_id) else str(idx_t)
            top_items.append(
                {
                    "class": int(idx_t),
                    "symbol_id": sid,
                    "latex": symbols_map.get(sid, ""),
                    "prob": float(p_t),
                }
            )
        x0, y0, w0, h0 = boxes[i]
        results.append(
            {
                "bbox": {"x": int(x0), "y": int(y0), "w": int(w0), "h": int(h0)},
                "top1": top_items[0],
                "topk": top_items,
            }
        )
    return results


def render_label(idx: int, class_to_symbol_id: List[str], symbols_map: Dict[str, str]) -> str:
    if idx < 0 or idx >= len(class_to_symbol_id):
        return f"class={idx}"
    sid = str(class_to_symbol_id[idx])
    latex = symbols_map.get(sid, "")
    if latex:
        return f"class={idx} symbol_id={sid} latex={latex}"
    return f"class={idx} symbol_id={sid}"


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    topk = max(1, int(args.topk))

    meta, symbols_map = load_meta(args.data_dir)
    num_classes = int(meta["num_classes"])
    class_to_symbol_id = class_to_symbol_id_list(meta)
    if len(class_to_symbol_id) != num_classes:
        raise ValueError(
            f"class_to_symbol_id length {len(class_to_symbol_id)} != num_classes {num_classes}"
        )

    model = load_model(args.model, num_classes, device)
    x, inverted = preprocess_image(args.image, device, args.polarity)
    
    if inverted:
        if args.polarity == "auto":
            print("polarity: auto-inverted (dark background -> light background)")
        else:
            print("polarity: forced invert")

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
        topk = min(topk, probs.numel())
        pvals, pidx = torch.topk(probs, k=topk)

    print(f"image={args.image}")
    print(f"model={args.model}")
    print(f"device={device}")
    print(f"polarity_mode={args.polarity} inverted={inverted}")
    print("Top predictions:")
    for rank, (idx_t, p_t) in enumerate(zip(pidx.tolist(), pvals.tolist()), start=1):
        desc = render_label(int(idx_t), class_to_symbol_id, symbols_map)
        print(f"#{rank}: {desc} prob={p_t:.6f}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}")
        raise SystemExit(1)