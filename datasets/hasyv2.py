"""
HASYv2: 源 PNG（多尺寸）→ 固定边长 uint8 灰度图（LANCZOS），默认 32×32；labels 0..368。

FPGA / SimpleCNN 校准等仍可使用 load_hasy_png_u8(..., size=28)。
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

# 软件训练 / StrongCNN 默认空间尺寸
HASY_IMAGE_SIZE = 32

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def resize_gray_u8(arr: np.ndarray, size: int | None = None) -> np.ndarray:
    """numpy HxW uint8 -> resized uint8 grayscale."""
    if size is None:
        size = HASY_IMAGE_SIZE
    if arr.ndim == 2:
        img = Image.fromarray(arr, mode="L")
    else:
        img = Image.fromarray(arr).convert("L")
    img = img.resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def load_hasy_png_u8(path: Path | str, *, size: int | None = None) -> np.ndarray:
    path = Path(path)
    with Image.open(path) as im:
        g = im.convert("L")
        arr = np.asarray(g, dtype=np.uint8)
    target = HASY_IMAGE_SIZE if size is None else size
    return resize_gray_u8(arr, target)


def load_label_map(map_path: Path | str) -> Tuple[Dict[str, int], Path]:
    map_path = Path(map_path)
    with open(map_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    root = Path(meta["dataset_root"])
    sid_map = meta["symbol_id_to_class"]
    # JSON keys are strings; normalize lookups
    sid_as_int = {str(k): int(v) for k, v in sid_map.items()}
    return sid_as_int, root


def hw_normalize_tensor(x01: torch.Tensor) -> torch.Tensor:
    """Match hardware: (pixel_u8 - 128) / 128; x01 is ToTensor [0,1]."""
    return (x01 * 255.0 - 128.0) / 128.0


class HASYv2CSVDataset(Dataset):
    """Rows: rel_path,label (0..368) relative to dataset_root in label_map.json."""

    def __init__(
        self,
        csv_path: Path | str,
        label_map_json: Path | str,
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ):
        super().__init__()
        self.csv_path = Path(csv_path)
        with open(Path(label_map_json), "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.dataset_root = Path(meta["dataset_root"])
        self.transform = transform
        self.rows: List[Tuple[str, int]] = []
        with open(self.csv_path, "r", encoding="utf-8", newline="") as f:
            r = csv.DictReader(f)
            for row in r:
                self.rows.append((row["path"], int(row["label"])))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        rel, label = self.rows[idx]
        path = self.dataset_root / rel
        u8 = load_hasy_png_u8(path)
        # float tensor CHW, 0..1 like ToTensor
        x = torch.from_numpy(u8).float().unsqueeze(0) / 255.0
        if self.transform is not None:
            x = self.transform(x)
        return x, label


def pil_load_u8_hasy(rel_path: str, dataset_root: Path) -> np.ndarray:
    """Load one HASY sample at default spatial size (see HASY_IMAGE_SIZE)."""
    return load_hasy_png_u8(dataset_root / rel_path)


def pil_load_u8_28(rel_path: str, dataset_root: Path) -> np.ndarray:
    """Legacy 28×28 for FPGA / SimpleCNN calibration paths."""
    return load_hasy_png_u8(dataset_root / rel_path, size=28)
