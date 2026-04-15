#!/usr/bin/env python3
"""
Download HASYv2 from Zenodo, build 369-way label map (symbols.csv row order),
resize pipeline metadata, and stratified train/val/test CSVs under data/hasyv2/.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

try:
    from sklearn.model_selection import train_test_split
except ImportError:
    train_test_split = None  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_STAGING = REPO_ROOT / "data" / "hasyv2"
ZENODO_TARBALL_URL = (
    "https://zenodo.org/api/records/259444/files/HASYv2.tar.bz2/content"
)


def _find_labels_csv(root: Path) -> Path:
    for p in root.rglob("hasy-data-labels.csv"):
        return p
    raise FileNotFoundError(f"hasy-data-labels.csv not under {root}")


def _find_symbols_csv(root: Path) -> Path:
    for p in root.rglob("symbols.csv"):
        if "classification-task" not in str(p):
            return p
    raise FileNotFoundError(f"symbols.csv not under {root}")


def _strip_row(d: Dict[str, str]) -> Dict[str, str]:
    return {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in d.items()}


def build_symbol_id_to_class(symbols_csv: Path) -> Dict[str, int]:
    rows: List[Dict[str, Any]] = []
    with open(symbols_csv, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise RuntimeError("empty symbols.csv")
        for raw in reader:
            row = _strip_row({k: v for k, v in raw.items() if k})
            if not row:
                continue
            sid = str(row["symbol_id"])
            rows.append(row)
    if len(rows) != 369:
        print(
            f"WARN: expected 369 symbols, got {len(rows)} in {symbols_csv}",
            file=sys.stderr,
        )
    return {str(row["symbol_id"]): i for i, row in enumerate(rows)}


def stratified_split(
    items: List[Tuple[str, str, int]], seed: int
) -> Tuple[List[Tuple[str, str, int]], List[Tuple[str, str, int]], List[Tuple[str, str, int]]]:
    paths = [t[0] for t in items]
    sids = [t[1] for t in items]
    ys = [t[2] for t in items]
    if train_test_split is None:
        print(
            "WARN: scikit-learn not installed; using non-stratified random 80/10/10 split",
            file=sys.stderr,
        )
        idx = list(range(len(items)))
        rng = __import__("random").Random(seed)
        rng.shuffle(idx)
        n = len(idx)
        n_tr = int(0.8 * n)
        n_va = int(0.1 * n)
        tr_i = idx[:n_tr]
        va_i = idx[n_tr : n_tr + n_va]
        te_i = idx[n_tr + n_va :]
        pack = lambda ii: [(paths[i], sids[i], ys[i]) for i in ii]
        return pack(tr_i), pack(va_i), pack(te_i)

    X = list(zip(paths, sids))
    try:
        X_tr, X_temp, y_tr, y_temp = train_test_split(
            X, ys, test_size=0.2, stratify=ys, random_state=seed
        )
    except ValueError:
        X_tr, X_temp, y_tr, y_temp = train_test_split(
            X, ys, test_size=0.2, random_state=seed
        )
    paths_temp = [a[0] for a in X_temp]
    sids_temp = [a[1] for a in X_temp]
    X2 = list(zip(paths_temp, sids_temp))
    try:
        X_va, X_te, y_va, y_te = train_test_split(
            X2, y_temp, test_size=0.5, stratify=y_temp, random_state=seed + 1
        )
    except ValueError:
        X_va, X_te, y_va, y_te = train_test_split(
            X2, y_temp, test_size=0.5, random_state=seed + 1
        )
    train = [(a[0], a[1], y) for a, y in zip(X_tr, y_tr)]
    val = [(a[0], a[1], y) for a, y in zip(X_va, y_va)]
    test = [(a[0], a[1], y) for a, y in zip(X_te, y_te)]
    return train, val, test


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)


def extract_tar_bz2(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {archive} -> {dest}")
    with tarfile.open(archive, "r:bz2") as tf:
        tf.extractall(dest)


def write_split_csv(path: Path, rows: List[Tuple[str, str, int]], root: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "symbol_id", "label"])
        for p, _sid, y in rows:
            try:
                rel = Path(p).relative_to(root)
            except ValueError:
                rel = Path(p)
            w.writerow([str(rel).replace("\\", "/"), _sid, y])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging", type=Path, default=DEFAULT_STAGING)
    ap.add_argument("--download", action="store_true", help="Fetch HASYv2.tar.bz2 from Zenodo")
    ap.add_argument(
        "--archive",
        type=Path,
        default=None,
        help="Local HASYv2.tar.bz2 (skips download if set and exists)",
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    staging: Path = args.staging
    staging.mkdir(parents=True, exist_ok=True)
    archive = args.archive or (staging / "HASYv2.tar.bz2")
    extracted = staging / "extracted"

    def _resolve_inner() -> Path:
        inner = extracted
        if not inner.is_dir():
            raise FileNotFoundError("extracted missing")
        sub = [p for p in inner.iterdir() if p.name not in (".", "..")]
        if len(sub) == 1 and sub[0].is_dir():
            inner = sub[0]
        return inner

    labels_p = None
    try:
        labels_p = _find_labels_csv(_resolve_inner())
    except (FileNotFoundError, StopIteration):
        pass

    if labels_p is None:
        if not archive.is_file():
            if args.download:
                download_file(ZENODO_TARBALL_URL, archive)
            else:
                print(
                    "No extracted dataset and no archive. Use --download or --archive PATH.",
                    file=sys.stderr,
                )
                sys.exit(1)
        extract_tar_bz2(archive, extracted)
        labels_p = _find_labels_csv(_resolve_inner())

    dataset_root = labels_p.parent
    symbols_p = _find_symbols_csv(_resolve_inner())

    sid_to_cls = build_symbol_id_to_class(symbols_p)
    class_to_symbol = [None] * len(sid_to_cls)
    for sid, ci in sid_to_cls.items():
        class_to_symbol[ci] = sid

    items: List[Tuple[str, str, int]] = []
    with open(labels_p, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            row = _strip_row({k: v for k, v in raw.items() if k is not None})
            rel = row.get("path") or row.get("Path")
            sid = row.get("symbol_id") or row.get("symbol id")
            if rel is None or sid is None:
                continue
            sid_s = str(sid)
            if sid_s not in sid_to_cls:
                continue
            y = sid_to_cls[sid_s]
            abs_path = dataset_root / rel
            if not abs_path.is_file():
                continue
            items.append((str(abs_path), sid_s, y))

    print(f"labeled images found: {len(items)}")
    train, val, test = stratified_split(items, args.seed)

    label_map = {
        "symbol_id_to_class": sid_to_cls,
        "class_to_symbol_id": class_to_symbol,
        "num_classes": len(sid_to_cls),
        "dataset_root": str(dataset_root.resolve()),
        "symbols_csv": str(symbols_p.resolve()),
        "labels_csv": str(labels_p.resolve()),
    }
    with open(staging / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2)

    write_split_csv(staging / "train.csv", train, dataset_root)
    write_split_csv(staging / "val.csv", val, dataset_root)
    write_split_csv(staging / "test.csv", test, dataset_root)

    print("Wrote:", staging / "label_map.json")
    print(" splits:", len(train), len(val), len(test))


if __name__ == "__main__":
    main()
