#!/usr/bin/env python3
"""
Split FC1 weights file into 3 partitions for BRAM storage.
Partition 0: weights 0-24191
Partition 1: weights 24192-48383
Partition 2: weights 48384-72575
"""

import os
import json
import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent


def split_fc1_weights(weights_dir: Path, num_partitions: int):
    output_dir = weights_dir
    input_file = output_dir / "fc1_weights.txt"
    os.makedirs(output_dir, exist_ok=True)

    if not input_file.is_file():
        print(f"❌ 错误：找不到文件 {input_file}")
        print("请确认 quant_export_route_b.py 已经成功生成了该文件！")
        return
    
    # Read all weights
    print(f"正在读取文件: {input_file} ...")
    with open(input_file, "r", encoding="utf-8", errors="ignore") as f:
        lines = [line.strip() for line in f if line.strip()]
    
    total_weights = len(lines)
    expected = None
    meta_path = output_dir / "calib_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        arch = meta.get("architecture", {})
        expected = int(arch.get("feature_size", 6 * 12 * 12)) * int(
            arch.get("fc_hidden", 84)
        )
    print(f"读取到总权重数: {total_weights}")
    if expected is not None:
        print(f"期望权重数: {expected}")
        if total_weights != expected:
            print(f"警告: 期望 {expected} 个权重，但实际有 {total_weights} 个。")
    else:
        print("未找到 calib_meta.json，按实际行数分割。")

    partition_size = (total_weights + num_partitions - 1) // num_partitions
    
    # Write partitions
    print("开始分割并写入...")
    for part in range(num_partitions):
        start_idx = part * partition_size
        end_idx = min(start_idx + partition_size, total_weights)
        
        output_file = output_dir / f"fc1_weights_part{part}.txt"
        with open(output_file, "w", encoding="utf-8") as f:
            for i in range(start_idx, end_idx):
                f.write(lines[i] + '\n')
        
        print(f"Partition {part}: 成功写入 {end_idx - start_idx} 个权重到 {output_file}")

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", type=Path, default=REPO_ROOT / "verilog_weights")
    ap.add_argument("--parts", type=int, default=3)
    args = ap.parse_args()
    split_fc1_weights(args.weights_dir, args.parts)