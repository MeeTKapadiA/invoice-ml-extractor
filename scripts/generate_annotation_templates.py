"""
Generate annotation JSON from PDFs (OCR -> tokens with label "O").
Run this when you have PDFs in data/annotations but no JSON yet.
Edit the generated JSONs to set correct labels (INVOICE_ID, SELLER_NAME, etc.) then run train.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import DATA_DIR, ANNOTATIONS_DIR, POPPLER_PATH
from src.ocr.extractor import run_ocr


def main():
    ann_dir = ANNOTATIONS_DIR
    img_dir = DATA_DIR / "images"
    if not ann_dir.exists():
        ann_dir.mkdir(parents=True, exist_ok=True)
    # Find PDFs in annotations or images
    pdfs = list(ann_dir.glob("*.pdf")) + (list(img_dir.glob("*.pdf")) if img_dir.exists() else [])
    created = 0
    for pdf_path in pdfs:
        base = pdf_path.stem
        json_path = ann_dir / f"{base}.json"
        if json_path.exists():
            continue
        print(f"OCR + template: {pdf_path.name} -> {json_path.name}")
        try:
            image, tokens = run_ocr(str(pdf_path))
            tokens_data = [
                {"text": t.text, "bbox": t.bbox, "page": t.page, "label": "O"}
                for t in tokens
            ]
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump({"source_file": pdf_path.name, "tokens": tokens_data}, f, indent=2, ensure_ascii=False)
            created += 1
        except Exception as e:
            print(f"  Error: {e}")
    print(f"Created {created} annotation template(s). Edit labels in JSON then run: python scripts/train.py")
    return created


if __name__ == "__main__":
    main()
