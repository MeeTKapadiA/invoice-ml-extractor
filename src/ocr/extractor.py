"""
OCR + Bounding Boxes: extracts words and normalized bounding boxes from PDF/image.
PDFs are converted to images (first page by default); supports multi-page.
Output feeds the Token Graph Builder.
"""

from __future__ import annotations

import io
import tempfile
from pathlib import Path
from typing import List, Tuple, Union

import pytesseract
from PIL import Image

from config.settings import LAYOUTLM_BBOX_NORM, TESSERACT_CMD, POPPLER_PATH

# Use configured Tesseract path (Windows: often not on PATH)
if TESSERACT_CMD and Path(TESSERACT_CMD).exists():
    pytesseract.pytesseract.tesseract_cmd = str(TESSERACT_CMD)

# PDF magic bytes
PDF_MAGIC = b"%PDF"


class TokenWithBox:
    """Single token with text and normalized bbox [x1,y1,x2,y2], page index."""

    __slots__ = ("text", "bbox", "page")

    def __init__(self, text: str, bbox: List[int], page: int = 0):
        self.text = text
        self.bbox = bbox
        self.page = page

    def to_tuple(self) -> Tuple[str, List[int], int]:
        return (self.text, self.bbox, self.page)


def _normalize_bbox(bbox: List[int], width: int, height: int) -> List[int]:
    """Normalize bbox to 0-1000 scale for LayoutLM."""
    x1, y1, x2, y2 = bbox
    scale_x = LAYOUTLM_BBOX_NORM / max(width, 1)
    scale_y = LAYOUTLM_BBOX_NORM / max(height, 1)
    return [
        int(x1 * scale_x),
        int(y1 * scale_y),
        int(x2 * scale_x),
        int(y2 * scale_y),
    ]


def _image_to_tokens_tesseract(image: Image.Image, page_index: int = 0) -> List[TokenWithBox]:
    """Run Tesseract and return list of TokenWithBox."""
    width, height = image.size
    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    tokens: List[TokenWithBox] = []
    n = len(data["text"])
    for i in range(n):
        text = (data["text"][i] or "").strip()
        if not text:
            continue
        x1 = data["left"][i]
        y1 = data["top"][i]
        w = data["width"][i]
        h = data["height"][i]
        bbox_px = [x1, y1, x1 + w, y1 + h]
        bbox_norm = _normalize_bbox(bbox_px, width, height)
        tokens.append(TokenWithBox(text, bbox_norm, page_index))
    return tokens


def _pdf_to_image_pymupdf(source: Union[str, Path, bytes], page_index: int) -> Image.Image:
    """Fallback: convert PDF to image using PyMuPDF (no Poppler needed)."""
    import fitz
    if isinstance(source, bytes):
        doc = fitz.open(stream=source, filetype="pdf")
    else:
        doc = fitz.open(str(source))
    try:
        page = doc.load_page(min(page_index, doc.page_count - 1))
        mat = fitz.Matrix(200 / 72, 200 / 72)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        return img
    finally:
        doc.close()


def _pdf_to_image(source: Union[str, Path, bytes], page_index: int = 0) -> Image.Image:
    """Convert PDF (path or bytes) to PIL Image. Uses first page by default."""
    # 1) Try pdf2image (Poppler)
    path_or_name = None
    if isinstance(source, bytes):
        if not source.startswith(PDF_MAGIC):
            raise ValueError("Invalid PDF: not a PDF file")
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(source)
            path_or_name = f.name
    else:
        path = Path(source)
        if path.suffix.lower() != ".pdf":
            raise ValueError("Expected PDF path")
        path_or_name = str(path)
    try:
        from pdf2image import convert_from_path
        for use_poppler in (True, False):
            try:
                kw = {"dpi": 200}
                if use_poppler and POPPLER_PATH and str(POPPLER_PATH).strip():
                    kw["poppler_path"] = str(POPPLER_PATH).strip()
                pages = convert_from_path(path_or_name, **kw)
                if pages:
                    return pages[min(page_index, len(pages) - 1)].convert("RGB")
            except Exception:
                if not use_poppler:
                    raise
                continue
    except Exception:
        pass
    finally:
        if path_or_name and isinstance(source, bytes) and Path(path_or_name).exists():
            Path(path_or_name).unlink(missing_ok=True)
    # 2) Fallback: PyMuPDF (no Poppler)
    return _pdf_to_image_pymupdf(source, page_index)


def _load_image(source: Union[str, Path, bytes]) -> Image.Image:
    """Load image or PDF (first page) as PIL Image RGB."""
    if isinstance(source, bytes):
        if source.startswith(PDF_MAGIC):
            return _pdf_to_image(source, page_index=0)
        return Image.open(io.BytesIO(source)).convert("RGB")
    path = Path(source)
    if path.suffix.lower() == ".pdf":
        return _pdf_to_image(path, page_index=0)
    return Image.open(path).convert("RGB")


def run_ocr(
    source: Union[str, Path, bytes],
    engine: str = "tesseract",
) -> Tuple[Image.Image, List[TokenWithBox]]:
    """
    Run OCR on PDF or image. Returns (PIL image, list of (word, bbox_0_1000, page)).
    """
    image = _load_image(source)
    if engine == "tesseract":
        tokens = _image_to_tokens_tesseract(image, page_index=0)
    else:
        tokens = _image_to_tokens_tesseract(image, page_index=0)
    return image, tokens
