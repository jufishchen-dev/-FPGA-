#!/usr/bin/env python3
"""
Route B: per-tensor symmetric quantization for int8 weights / int16 bias,
plus offline (M, R) requantization for RTL conv + fc wide-MAC paths.

Writes:
  - verilog_weights/*_weights.txt, *_bias.txt
  - verilog_weights/requant_params.txt (6 x 32-bit hex: M_conv,R_conv,M_fc1,R_fc1,M_fc2,R_fc2)
  - verilog_weights/calib_meta.json

Target int activations: round(float * act_scale), default act_scale=2048.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

ACT_SCALE_DEFAULT = 2048.0
W_QMAX = 127
B_QMAX = 32767


def symmetric_scale(t: torch.Tensor, qmax: float) -> float:
    m = t.detach().float().abs().max().item()
    if m <= 0:
        return 1.0
    return m / qmax


def quantize_sym_int8(t: torch.Tensor) -> Tuple[torch.Tensor, float]:
    s = symmetric_scale(t, W_QMAX)
    q = torch.round(t / s).clamp(-W_QMAX, W_QMAX).to(torch.int8)
    return q, s


def quantize_sym_int16(t: torch.Tensor) -> Tuple[torch.Tensor, float]:
    s = symmetric_scale(t, B_QMAX)
    q = torch.round(t / s).clamp(-B_QMAX, B_QMAX).to(torch.int16)
    return q, s


class SimpleCNN(nn.Module):
    def __init__(
        self,
        num_classes: int,
        conv_channels: int = 6,
        fc_hidden: int = 84,
        dropout_p: float = 0.4,
    ):
        super().__init__()
        self.conv_channels = conv_channels
        self.fc_hidden = fc_hidden
        self.conv1 = nn.Conv2d(1, conv_channels, 5)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(p=dropout_p)
        self.fc1 = nn.Linear(conv_channels * 12 * 12, fc_hidden)
        self.fc2 = nn.Linear(fc_hidden, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.view(-1, self.conv_channels * 12 * 12)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


def save_hex_tensor_flat(q: torch.Tensor, path: str, bits: int) -> None:
    flat = q.detach().cpu().numpy().reshape(-1)
    if bits == 8:
        u = flat.astype(np.int8).view(np.uint8)
        fmt = "%02x"
    else:
        u = flat.astype(np.int16).view(np.uint16)
        fmt = "%04x"
    with open(path, "w", encoding="utf-8") as f:
        for v in u:
            f.write(fmt % int(v) + "\n")


def pixel_hw_int(pixel_u8: np.ndarray) -> np.ndarray:
    return (pixel_u8.astype(np.int32) - 128).astype(np.int16)


def hw_float_tensor_from_u8(p28: np.ndarray, device: torch.device) -> torch.Tensor:
    """Same scaling as normalize.v / train_hasyv2: (u8 - 128) / 128."""
    t = torch.from_numpy(p28).float().unsqueeze(0).unsqueeze(0) / 255.0
    t = (t * 255.0 - 128.0) / 128.0
    return t.to(device)


def load_hasyv2_calib_paths(
    data_dir: Path, n: int, split: str = "val"
) -> List[Path]:
    """Paths to PNGs (absolute), using val.csv for calibration."""
    map_path = data_dir / "label_map.json"
    val_csv = data_dir / f"{split}.csv"
    if not map_path.is_file() or not val_csv.is_file():
        return []
    meta = json.loads(map_path.read_text(encoding="utf-8"))
    root = Path(meta["dataset_root"])
    rels: List[str] = []
    with open(val_csv, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rels.append(row["path"])
    rels = rels[: min(n, len(rels))]
    return [root / r for r in rels]


def calib_pixels_hasyv2(
    data_dir: Path, n_cal: int, split: str = "val"
) -> List[np.ndarray]:
    from datasets.hasyv2 import load_hasy_png_u8

    paths = load_hasyv2_calib_paths(data_dir, n_cal, split=split)
    out: List[np.ndarray] = []
    for p in paths:
        if p.is_file():
            # SimpleCNN / RTL conv 假设 28×28；HASY 默认已改为 32×32，校准时固定 28
            out.append(load_hasy_png_u8(p, size=28))
    return out


def conv_acc_raw_6c(
    xq_hw: np.ndarray, qw: np.ndarray, c: int, rr: int, cc: int
) -> int:
    acc = 0
    for i in range(5):
        for j in range(5):
            qx = int(xq_hw[rr + i, cc + j])
            qwv = int(qw[c, 0, i, j])
            acc += qx * qwv
    return acc


def search_mr(
    acc_list: List[int], ref_list: List[int], m_max: int = 8191, r_max: int = 28
) -> Tuple[int, int]:
    best_m, best_r, best_err = 1, 7, None
    acc_arr = np.array(acc_list, dtype=np.int64)
    ref_arr = np.array(ref_list, dtype=np.int64)
    for r in range(0, r_max + 1):
        for m in range(1, m_max + 1):
            pred = (acc_arr * m) >> r
            pred = np.clip(pred, -32768, 32767)
            err = np.mean((pred.astype(np.float64) - ref_arr.astype(np.float64)) ** 2)
            if best_err is None or err < best_err:
                best_err = err
                best_m, best_r = m, r
    return best_m, best_r


def featurize_int_conv_pool(
    xq: np.ndarray,
    qw1_np: np.ndarray,
    qb1_np: np.ndarray,
    m_c: int,
    r_c: int,
) -> np.ndarray:
    """Cx24x24 conv+relu then maxpool -> (C*12*12,) int32."""
    conv_channels = int(qw1_np.shape[0])
    conv_i = np.zeros((conv_channels, 24, 24), dtype=np.int32)
    for c in range(conv_channels):
        for rr in range(24):
            for cc in range(24):
                raw = conv_acc_raw_6c(xq, qw1_np, c, rr, cc)
                sc = int(np.clip((raw * m_c) >> r_c, -32768, 32767))
                conv_i[c, rr, cc] = max(0, sc + int(qb1_np[c]))
    p12 = 12
    pool_i = np.zeros((conv_channels, p12, p12), dtype=np.int32)
    for c in range(conv_channels):
        for rr in range(p12):
            for cc in range(p12):
                pool_i[c, rr, cc] = max(
                    conv_i[c, 2 * rr, 2 * cc],
                    conv_i[c, 2 * rr, 2 * cc + 1],
                    conv_i[c, 2 * rr + 1, 2 * cc],
                    conv_i[c, 2 * rr + 1, 2 * cc + 1],
                )
    return pool_i.reshape(-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="emnist_cnn_model_phase1.pth")
    ap.add_argument("--out-dir", default="verilog_weights")
    ap.add_argument("--calib-samples", type=int, default=32)
    ap.add_argument("--act-scale", type=float, default=ACT_SCALE_DEFAULT)
    ap.add_argument(
        "--calib-source",
        choices=("hasyv2", "emnist"),
        default="hasyv2",
        help="hasyv2: data/hasyv2 val split; emnist: legacy EMNIST train",
    )
    ap.add_argument(
        "--hasyv2-data-dir",
        type=Path,
        default=Path("data") / "hasyv2",
        help="Directory with label_map.json and val.csv",
    )
    ap.add_argument(
        "--hasyv2-calib-split",
        default="val",
        help="Which split CSV to draw calibration images from (default val)",
    )
    ap.add_argument("--conv-channels", type=int, default=6)
    ap.add_argument("--fc-hidden", type=int, default=84)
    ap.add_argument("--dropout-p", type=float, default=0.4)
    args = ap.parse_args()

    device = torch.device("cpu")
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    act_scale = args.act_scale

    if not os.path.isfile(args.model):
        print(
            f"WARN: checkpoint not found: {args.model} — random weights, num_classes=369.",
            file=sys.stderr,
        )
        num_classes = 369
        conv_channels = int(args.conv_channels)
        fc_hidden = int(args.fc_hidden)
        model = SimpleCNN(
            num_classes,
            conv_channels=conv_channels,
            fc_hidden=fc_hidden,
            dropout_p=args.dropout_p,
        ).to(device)
    else:
        sd = torch.load(args.model, map_location=device)
        num_classes = int(sd["fc2.weight"].shape[0])
        conv_channels = int(sd["conv1.weight"].shape[0])
        fc_hidden = int(sd["fc1.weight"].shape[0])
        model = SimpleCNN(
            num_classes,
            conv_channels=conv_channels,
            fc_hidden=fc_hidden,
            dropout_p=args.dropout_p,
        ).to(device)
        model.load_state_dict(sd, strict=True)
    model.eval()

    qw1, sw1 = quantize_sym_int8(model.conv1.weight)
    qb1, sb1 = quantize_sym_int16(model.conv1.bias)
    qw_fc1, sw_fc1 = quantize_sym_int8(model.fc1.weight)
    qb_fc1, sb_fc1 = quantize_sym_int16(model.fc1.bias)
    qw_fc2, sw_fc2 = quantize_sym_int8(model.fc2.weight)
    qb_fc2, sb_fc2 = quantize_sym_int16(model.fc2.bias)

    qw1_np = qw1.cpu().numpy()
    qb1_np = qb1.cpu().numpy()
    qw_fc1_np = qw_fc1.cpu().numpy()
    qb_fc1_np = qb_fc1.cpu().numpy()
    qw_fc2_np = qw_fc2.cpu().numpy()
    qb_fc2_np = qb_fc2.cpu().numpy()

    save_hex_tensor_flat(qw1, os.path.join(out_dir, "conv1_weights.txt"), 8)
    save_hex_tensor_flat(qb1, os.path.join(out_dir, "conv1_bias.txt"), 16)
    save_hex_tensor_flat(qw_fc1, os.path.join(out_dir, "fc1_weights.txt"), 8)
    save_hex_tensor_flat(qb_fc1, os.path.join(out_dir, "fc1_bias.txt"), 16)
    save_hex_tensor_flat(qw_fc2, os.path.join(out_dir, "fc2_weights.txt"), 8)
    save_hex_tensor_flat(qb_fc2, os.path.join(out_dir, "fc2_bias.txt"), 16)

    m_c, r_c = 256, 14
    m_f1, r_f1 = 128, 16
    m_f2, r_f2 = 100, 18

    calib_pixels: List[np.ndarray] = []
    if args.calib_source == "hasyv2":
        calib_pixels = calib_pixels_hasyv2(
            args.hasyv2_data_dir, args.calib_samples, split=args.hasyv2_calib_split
        )
        if not calib_pixels:
            print(
                "WARN: HASYv2 calib empty (missing data dir or CSVs); falling back to EMNIST.",
                file=sys.stderr,
            )
    if not calib_pixels:
        try:
            import torchvision
            from torchvision.transforms import functional as TF

            ds = torchvision.datasets.EMNIST(
                root="./data", split="balanced", train=True, download=True, transform=None
            )
            n_cal = min(args.calib_samples, len(ds))
            for idx in range(n_cal):
                img, _ = ds[idx]
                p = np.asarray(TF.hflip(TF.rotate(img, -90)), dtype=np.uint8)
                calib_pixels.append(p)
        except Exception as e:
            print("WARN: EMNIST calib unavailable:", e, file=sys.stderr)

    if calib_pixels:
        n_cal = len(calib_pixels)
        acc_conv: List[int] = []
        ref_conv: List[int] = []
        with torch.no_grad():
            for p in calib_pixels:
                x = hw_float_tensor_from_u8(p, device)
                h = torch.relu(model.conv1(x))
                yref = h.cpu().numpy()
                xq = pixel_hw_int(p)
                for c in range(conv_channels):
                    for rr in range(24):
                        for cc in range(24):
                            acc_conv.append(conv_acc_raw_6c(xq, qw1_np, c, rr, cc))
                            ref_i = int(
                                np.round(float(yref[0, c, rr, cc]) * act_scale)
                            )
                            ref_i = max(-32768, min(32767, ref_i))
                            ref_conv.append(max(0, ref_i))

        if len(acc_conv) > 500:
            m_c, r_c = search_mr(acc_conv, ref_conv)

        acc_fc1: List[int] = []
        ref_fc1: List[int] = []
        with torch.no_grad():
            for p in calib_pixels:
                x = hw_float_tensor_from_u8(p, device)
                hpool = model.pool(torch.relu(model.conv1(x)))
                pre1 = model.fc1(hpool.view(1, -1)).cpu().numpy().reshape(-1)
                ref_fc1_np = np.maximum(
                    0, np.round(pre1 * act_scale)
                ).astype(np.int32)

                xq = pixel_hw_int(p)
                feat_conv = featurize_int_conv_pool(xq, qw1_np, qb1_np, m_c, r_c)
                for out_n in range(fc_hidden):
                    raw_fc1 = sum(
                        int(feat_conv[inn]) * int(qw_fc1_np[out_n, inn])
                        for inn in range(feat_conv.shape[0])
                    )
                    acc_fc1.append(raw_fc1)
                    ref_fc1.append(int(ref_fc1_np[out_n]))

        if len(acc_fc1) > 64:
            m_f1, r_f1 = search_mr(acc_fc1, ref_fc1)

        acc_fc2: List[int] = []
        ref_fc2: List[int] = []
        with torch.no_grad():
            for p in calib_pixels:
                x = hw_float_tensor_from_u8(p, device)
                logits = model(x).cpu().numpy().reshape(-1)
                ref_fc2_np = np.round(logits * act_scale).astype(np.int32)

                xq = pixel_hw_int(p)
                feat_conv = featurize_int_conv_pool(xq, qw1_np, qb1_np, m_c, r_c)
                fc1_out_i = []
                for out_n in range(fc_hidden):
                    raw_fc1 = sum(
                        int(feat_conv[inn]) * int(qw_fc1_np[out_n, inn])
                        for inn in range(feat_conv.shape[0])
                    )
                    sc = int(np.clip((raw_fc1 * m_f1) >> r_f1, -32768, 32767))
                    v = int(np.clip(sc + int(qb_fc1_np[out_n]), -32768, 32767))
                    fc1_out_i.append(max(0, v))
                fc1_np = np.array(fc1_out_i, dtype=np.int32)
                for out_n in range(num_classes):
                    raw_fc2 = sum(
                        int(fc1_np[inn]) * int(qw_fc2_np[out_n, inn])
                        for inn in range(fc_hidden)
                    )
                    acc_fc2.append(raw_fc2)
                    ref_fc2.append(int(ref_fc2_np[out_n]))

        if len(acc_fc2) > 64:
            m_f2, r_f2 = search_mr(acc_fc2, ref_fc2)

    meta: Dict = {
        "num_classes": num_classes,
        "architecture": {
            "conv_channels": conv_channels,
            "fc_hidden": fc_hidden,
            "feature_size": conv_channels * 12 * 12,
        },
        "calib_source": args.calib_source,
        "calib_samples_effective": len(calib_pixels),
        "scales": {
            "conv1_weight": sw1,
            "conv1_bias": sb1,
            "fc1_weight": sw_fc1,
            "fc1_bias": sb_fc1,
            "fc2_weight": sw_fc2,
            "fc2_bias": sb_fc2,
        },
        "act_scale": act_scale,
        "requant": {
            "M_conv": m_c,
            "R_conv": r_c,
            "M_fc1": m_f1,
            "R_fc1": r_f1,
            "M_fc2": m_f2,
            "R_fc2": r_f2,
        },
    }

    rp = os.path.join(out_dir, "requant_params.txt")
    with open(rp, "w", encoding="utf-8") as f:
        f.write("%08x\n" % (m_c & 0xFFFFFFFF))
        f.write("%08x\n" % (r_c & 0xFF))
        f.write("%08x\n" % (m_f1 & 0xFFFFFFFF))
        f.write("%08x\n" % (r_f1 & 0xFF))
        f.write("%08x\n" % (m_f2 & 0xFFFFFFFF))
        f.write("%08x\n" % (r_f2 & 0xFF))

    with open(os.path.join(out_dir, "calib_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Route B export:", out_dir)
    print(json.dumps(meta["requant"], indent=2))


if __name__ == "__main__":
    main()
