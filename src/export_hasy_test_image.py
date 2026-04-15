#!/usr/bin/env python3
"""Write verilog_weights/test_image.txt (784 hex lines) from HASYv2 split row."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from datasets.hasyv2 import load_hasy_png_u8

REPO_ROOT = Path(__file__).resolve().parent


def pixels_to_readmemh(pu8, out_path: Path) -> None:
    flat = pu8.reshape(-1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for v in flat:
            f.write("%02x\n" % int(v))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "hasyv2")
    ap.add_argument(
        "--split",
        default="test",
        help="Which CSV (test/train/val); uses first row by default",
    )
    ap.add_argument("--row", type=int, default=0, help="0-based row index in split CSV")
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "phase2_fpga" / "verilog_weights" / "test_image.txt",
    )
    args = ap.parse_args()

    mpath = args.data_dir / "label_map.json"
    csv_path = args.data_dir / f"{args.split}.csv"
    if not mpath.is_file():
        raise SystemExit(f"Missing {mpath}")
    if not csv_path.is_file():
        raise SystemExit(f"Missing {csv_path}")

    meta = json.loads(mpath.read_text(encoding="utf-8"))
    root = Path(meta["dataset_root"])
    with open(csv_path, "r", encoding="utf-8", newline="") as cf:
        rows = list(csv.DictReader(cf))
    if not rows:
        raise SystemExit("empty CSV")
    row = rows[min(args.row, len(rows) - 1)]
    rel = row["path"]
    u8 = load_hasy_png_u8(root / rel)
    pixels_to_readmemh(u8, args.out)
    print("wrote", args.out, "from", rel, "label=", row.get("label"))


if __name__ == "__main__":
    main()
