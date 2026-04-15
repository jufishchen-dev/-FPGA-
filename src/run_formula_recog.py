#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from formula_service import FormulaConfig, recognize_formula


REPO_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Single-line formula recognition pipeline.")
    ap.add_argument("--formula-image", type=Path, required=True, help="Path to formula image")
    ap.add_argument(
        "--model",
        type=Path,
        default=REPO_ROOT / "hasyv2_cnn_model_strong.pth",
        help="StrongCNN checkpoint path",
    )
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data" / "hasyv2",
        help="Directory containing label_map.json",
    )
    ap.add_argument("--topk", type=int, default=3, help="Top-k for per-symbol prediction")
    ap.add_argument("--debug", action="store_true", help="Print per-component bbox and top-k")
    ap.add_argument("--min-area", type=int, default=20, help="CCL min area")
    ap.add_argument("--min-side", type=int, default=2, help="CCL min side length")
    ap.add_argument("--max-aspect-ratio", type=float, default=15.0, help="CCL aspect ratio filter")
    ap.add_argument("--block-size", type=int, default=31, help="Adaptive threshold block size")
    ap.add_argument("--c-bias", type=int, default=12, help="Adaptive threshold C bias")
    ap.add_argument("--close-kernel", type=int, default=3, help="Morphology close kernel size")
    ap.add_argument("--dot-area-ratio", type=float, default=0.35, help="Merge threshold for dot-like fragments")
    ap.add_argument("--max-vertical-gap-ratio", type=float, default=1.8, help="Merge max vertical gap ratio")
    ap.add_argument(
        "--polarity",
        choices=("auto", "none", "force"),
        default="auto",
        help="ROI polarity policy before model inference",
    )
    return ap.parse_args()

def main() -> None:
    args = parse_args()
    cfg = FormulaConfig(
        model_path=args.model,
        data_dir=args.data_dir,
        topk=args.topk,
        min_area=args.min_area,
        min_side=args.min_side,
        max_aspect_ratio=args.max_aspect_ratio,
        block_size=args.block_size,
        c_bias=args.c_bias,
        close_kernel=args.close_kernel,
        dot_area_ratio=args.dot_area_ratio,
        max_vertical_gap_ratio=args.max_vertical_gap_ratio,
        polarity=args.polarity,
    )
    result = recognize_formula(args.formula_image, cfg)

    print(f"image={args.formula_image}")
    print(f"device={result.device}")
    print(f"components={result.components}")
    if result.warning:
        print(f"warning: {result.warning}")
    if args.debug:
        print("debug_components:")
        for i, det in enumerate(result.detections):
            b = det["bbox"]
            topk_items = det.get("topk", [])
            topk_desc = "; ".join(
                f"{it.get('latex') or '[no-latex]'}(sid={it.get('symbol_id')},p={it.get('prob', 0.0):.3f})"
                for it in topk_items
            )
            print(
                f"  #{i:02d} bbox=({b['x']},{b['y']},{b['w']},{b['h']}) topk=[{topk_desc}]"
            )
    print(f"latex={result.latex}")


if __name__ == "__main__":
    main()

