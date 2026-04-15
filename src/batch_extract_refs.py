#!/usr/bin/env python3
"""
Batch extract text from DOCX and PDF files into UTF-8 TXT.

Default source directories:
1) D:\My_AI_Project\参考文献
2) D:\My_AI_Project\大纲，书写规范与参考模板

Output directory (default):
    D:\My_AI_Project\refs_txt

Features:
- Recursively scans source directories.
- Extracts DOCX text with python-docx.
- Extracts PDF text with PyMuPDF.
- Optional OCR fallback for image/scanned PDF pages via pytesseract.
- Writes UTF-8 .txt files mirroring source folder structure.
"""

from __future__ import annotations

import argparse
import importlib
import io
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

from PIL import Image


DEFAULT_INPUT_DIRS = [
    r"D:\My_AI_Project\参考文献",
    r"D:\My_AI_Project\大纲，书写规范与参考模板",
]
DEFAULT_OUTPUT_DIR = r"D:\My_AI_Project\refs_txt"


@dataclass
class ExtractResult:
    source: Path
    output: Path
    ok: bool
    method: str
    message: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch convert PDF/DOCX files to UTF-8 TXT."
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=DEFAULT_INPUT_DIRS,
        help="Input directories to scan recursively.",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_DIR,
        help="Output root directory for TXT files.",
    )
    parser.add_argument(
        "--ocr",
        action="store_true",
        help="Enable OCR fallback for PDF pages with little/no text.",
    )
    parser.add_argument(
        "--ocr-lang",
        default="chi_sim+eng",
        help="Tesseract OCR language(s), e.g. chi_sim+eng.",
    )
    parser.add_argument(
        "--min-pdf-text-chars",
        type=int,
        default=50,
        help="If extracted PDF text chars/page below this, try OCR when --ocr is set.",
    )
    return parser.parse_args()


def collect_files(input_dirs: Iterable[Path]) -> List[Path]:
    files: List[Path] = []
    for root in input_dirs:
        if not root.exists():
            print(f"[WARN] Input directory not found: {root}")
            continue
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".pdf", ".docx"}:
                files.append(p)
    return files


def safe_relative_path(path: Path, roots: List[Path]) -> Path:
    for root in roots:
        try:
            rel = path.relative_to(root)
            return root.name / rel
        except ValueError:
            continue
    return Path(path.name)


def extract_docx_text(path: Path) -> str:
    docx_module = importlib.import_module("docx")
    document_cls = docx_module.Document
    doc = document_cls(str(path))
    parts: List[str] = []
    for para in doc.paragraphs:
        txt = para.text.strip()
        if txt:
            parts.append(txt)
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts).strip()


def try_import_tesseract():
    try:
        import pytesseract  # type: ignore

        return pytesseract
    except Exception:
        return None


def extract_pdf_text(path: Path, enable_ocr: bool, ocr_lang: str, min_chars: int) -> tuple[str, str]:
    text_chunks: List[str] = []
    method = "pdf-text"
    fitz_module = importlib.import_module("fitz")

    with fitz_module.open(str(path)) as pdf:
        pytesseract = try_import_tesseract() if enable_ocr else None
        for page_idx in range(pdf.page_count):
            page = pdf.load_page(page_idx)
            plain_text = page.get_text("text").strip()

            if plain_text and len(plain_text) >= min_chars:
                text_chunks.append(f"\n--- Page {page_idx + 1} ---\n{plain_text}")
                continue

            # Use extracted text if it exists but is short and OCR is disabled/unavailable.
            if plain_text and (not enable_ocr or pytesseract is None):
                text_chunks.append(f"\n--- Page {page_idx + 1} ---\n{plain_text}")
                continue

            if enable_ocr and pytesseract is not None:
                pix = page.get_pixmap(dpi=200)
                image = Image.open(io.BytesIO(pix.tobytes("png")))
                ocr_text = pytesseract.image_to_string(image, lang=ocr_lang).strip()
                if ocr_text:
                    method = "pdf-ocr"
                    text_chunks.append(f"\n--- Page {page_idx + 1} (OCR) ---\n{ocr_text}")
                else:
                    text_chunks.append(f"\n--- Page {page_idx + 1} ---\n")
            else:
                text_chunks.append(f"\n--- Page {page_idx + 1} ---\n")

    return "\n".join(text_chunks).strip(), method


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", errors="ignore")


def convert_one(
    source: Path,
    input_roots: List[Path],
    output_root: Path,
    enable_ocr: bool,
    ocr_lang: str,
    min_chars: int,
) -> ExtractResult:
    rel = safe_relative_path(source, input_roots)
    out_path = output_root / rel.with_suffix(".txt")

    try:
        if source.suffix.lower() == ".docx":
            text = extract_docx_text(source)
            method = "docx-text"
        else:
            text, method = extract_pdf_text(source, enable_ocr, ocr_lang, min_chars)

        if not text.strip():
            text = "[EMPTY] No readable text extracted."
            write_text(out_path, text)
            return ExtractResult(source, out_path, False, method, "No readable text extracted.")

        write_text(out_path, text)
        return ExtractResult(source, out_path, True, method)

    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        write_text(out_path, f"[ERROR] {msg}")
        return ExtractResult(source, out_path, False, "error", msg)


def print_summary(results: List[ExtractResult]) -> None:
    total = len(results)
    ok = sum(1 for r in results if r.ok)
    failed = total - ok
    print("\n===== SUMMARY =====")
    print(f"Total files: {total}")
    print(f"Success:     {ok}")
    print(f"Failed/Empty:{failed}")

    if failed:
        print("\nDetails (failed or empty):")
        for r in results:
            if not r.ok:
                print(f"- {r.source} -> {r.output} | {r.method} | {r.message}")


def main() -> int:
    args = parse_args()
    input_roots = [Path(p).resolve() for p in args.inputs]
    output_root = Path(args.output).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    files = collect_files(input_roots)
    if not files:
        print("[INFO] No .pdf/.docx files found in input directories.")
        return 0

    print(f"[INFO] Found {len(files)} files.")
    print(f"[INFO] Output directory: {output_root}")
    if args.ocr:
        print(f"[INFO] OCR enabled, language: {args.ocr_lang}")
    else:
        print("[INFO] OCR disabled (use --ocr to enable).")

    results: List[ExtractResult] = []
    for idx, source in enumerate(files, start=1):
        print(f"[{idx}/{len(files)}] Processing: {source}")
        res = convert_one(
            source=source,
            input_roots=input_roots,
            output_root=output_root,
            enable_ocr=args.ocr,
            ocr_lang=args.ocr_lang,
            min_chars=args.min_pdf_text_chars,
        )
        results.append(res)
        status = "OK" if res.ok else "WARN"
        print(f"  -> [{status}] {res.output} ({res.method})")

    print_summary(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
