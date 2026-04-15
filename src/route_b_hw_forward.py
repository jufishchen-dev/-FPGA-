#!/usr/bin/env python3
"""
软件 golden：与 RTL Route B 对齐的整型前向（conv/fc 为 int32 MAC，(M,R) 来自 requant_params.txt）。
用于与仿真波形 / $display 对比，不改变原 fixedpoint_forward_hw_like.py 的 legacy 路径。
"""
from __future__ import annotations

import os
import struct
import numpy as np
import torch

import quant_export_route_b as qrb  # SimpleCNN, pixel_hw_int, featurize_int_conv_pool


def load_requant(path: str | None = None) -> dict:
    path = path or os.path.join("verilog_weights", "requant_params.txt")
    vals = []
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            vals.append(int(ln, 16))
    return {
        "M_conv": vals[0],
        "R_conv": vals[1] & 0xFF,
        "M_fc1": vals[2],
        "R_fc1": vals[3] & 0xFF,
        "M_fc2": vals[4],
        "R_fc2": vals[5] & 0xFF,
    }


def sat16(x: np.int64 | int) -> int:
    x = int(x)
    return max(-32768, min(32767, x))


def relu_i(x: int) -> int:
    return max(0, x)


def fc_mac_int(
    feat: np.ndarray,
    w: np.ndarray,
    b: np.ndarray,
    m: int,
    r: int,
) -> np.ndarray:
    """feat: (Nin,) int32; w: (Nout, Nin) int8; b: (Nout,) int16 -> logits int16"""
    n_out, n_in = w.shape
    out = np.zeros(n_out, dtype=np.int32)
    for o in range(n_out):
        acc = 0
        for i in range(n_in):
            acc += int(feat[i]) * int(w[o, i])
        sc = sat16((acc * m) >> r)
        out[o] = relu_i(sat16(sc + int(b[o])))
    return out


def forward_bytes_route_b(
    pixels_u8: np.ndarray,
    qw1: np.ndarray,
    qb1: np.ndarray,
    qwfc1: np.ndarray,
    qbfc1: np.ndarray,
    qwfc2: np.ndarray,
    qbfc2: np.ndarray,
    rq: dict,
) -> tuple[np.ndarray, int]:
    xq = pixel_hw_int(pixels_u8)
    feat864 = qrb.featurize_int_conv_pool(xq, qw1, qb1, rq["M_conv"], rq["R_conv"])
    h1 = fc_mac_int(feat864, qwfc1, qbfc1, rq["M_fc1"], rq["R_fc1"])
    logits = fc_mac_int(h1, qwfc2, qbfc2, rq["M_fc2"], rq["R_fc2"])
    return logits, int(np.argmax(logits))


if __name__ == "__main__":
    from pathlib import Path

    rq = load_requant()
    print("requant:", rq)
    # smoke: random weights shape only
    root = Path(__file__).resolve().parent
    wdir = root / "verilog_weights"
    if not (wdir / "conv1_weights.txt").exists():
        print("No verilog_weights; skip load test")
    else:
        print("Load hex tensors via torch / numpy manual if needed for full image test.")
