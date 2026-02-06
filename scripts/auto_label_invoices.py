"""
Auto-label all invoices in data/annotations using keyword/pattern rules.
Reads existing JSON (tokens from OCR) or runs OCR on PDF, then assigns labels and saves.
Run this when you have no manual labels; then run train.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import ANNOTATIONS_DIR
from src.auto_label.keyword_labeler import auto_label_tokens
from src.ocr.extractor import run_ocr


def main():
    ann_dir = ANNOTATIONS_DIR
    if not ann_dir.exists():
        print("No data/annotations folder.")
        return 0

    # PDFs in annotations
    pdfs = list(ann_dir.glob("*.pdf"))
    updated = 0
    for pdf_path in sorted(pdfs):
        base = pdf_path.stem
        json_path = ann_dir / f"{base}.json"
        tokens = None
        source_name = pdf_path.name
        page_height, page_width = 1000, 1000

        if json_path.exists():
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            tokens = data.get("tokens", [])
            source_name = data.get("source_file", source_name)
            if tokens:
                all_b = [t.get("bbox") or [0, 0, 0, 0] for t in tokens]
                if all_b and max(max(b) for b in all_b) > 1000:
                    page_width = max(b[2] for b in all_b) or 1000
                    page_height = max(b[3] for b in all_b) or 1000
        else:
            # Run OCR to get tokens
            try:
                image, ocr_tokens = run_ocr(str(pdf_path))
                page_width, page_height = image.size if hasattr(image, "size") else (1000, 1000)
                tokens = [
                    {"text": t.text, "bbox": t.bbox, "page": t.page}
                    for t in ocr_tokens
                ]
            except Exception as e:
                print(f"  Skip {pdf_path.name}: {e}")
                continue

        if not tokens:
            continue

        # Normalize bbox to 0-1000 for layout heuristics if in pixels
        if tokens:
            all_b = [t.get("bbox") or [0, 0, 0, 0] for t in tokens]
            if all_b and max(max(b) for b in all_b) > 1000:
                w, h = page_width, page_height
                for t in tokens:
                    b = t.get("bbox", [0, 0, 0, 0])
                    t["bbox"] = [
                        int(b[0] * 1000 / max(w, 1)),
                        int(b[1] * 1000 / max(h, 1)),
                        int(b[2] * 1000 / max(w, 1)),
                        int(b[3] * 1000 / max(h, 1)),
                    ]
                page_height, page_width = 1000, 1000

        labeled = auto_label_tokens(tokens, page_height=page_height, page_width=page_width)
        out = {"source_file": source_name, "tokens": labeled}
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        non_o = sum(1 for t in labeled if t.get("label") != "O")
        print(f"  {json_path.name}: {non_o} tokens labeled (of {len(labeled)})")
        updated += 1

    print(f"Auto-labeled {updated} invoice(s). Run: python scripts/train.py --data-dir data")
    return updated


if __name__ == "__main__":
    main()
