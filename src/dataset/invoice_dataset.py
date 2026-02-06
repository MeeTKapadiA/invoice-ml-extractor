"""
Invoice dataset for LayoutLMv3 token classification.
Loads annotations (tokens + bboxes + labels) and feeds processor-friendly format.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from PIL import Image
from torch.utils.data import Dataset

from config.field_ontology import label2id
from config.settings import LAYOUTLM_BBOX_NORM, POPPLER_PATH


def _load_image_or_pdf(path: Path) -> Image.Image:
    """Load image or PDF (first page) as PIL Image RGB. Uses Poppler or PyMuPDF."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        try:
            from pdf2image import convert_from_path
            kw = {"dpi": 200}
            if POPPLER_PATH and str(POPPLER_PATH).strip():
                kw["poppler_path"] = str(POPPLER_PATH).strip()
            pages = convert_from_path(str(path), **kw)
            if pages:
                return pages[0].convert("RGB")
        except Exception:
            pass
        try:
            import fitz
            doc = fitz.open(str(path))
            page = doc.load_page(0)
            mat = fitz.Matrix(200 / 72, 200 / 72)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            doc.close()
            return img
        except Exception as e:
            raise ValueError(f"Could not load PDF: {path}") from e
    return Image.open(path).convert("RGB")


def _normalize_bbox(bbox: List[float], width: int = 1000, height: int = 1000) -> List[int]:
    """Ensure bbox is 0-1000 scale. If bbox looks like pixels (e.g. > 1000), normalize."""
    x1, y1, x2, y2 = bbox
    if max(bbox) > 1000:
        scale_x = LAYOUTLM_BBOX_NORM / max(width, 1)
        scale_y = LAYOUTLM_BBOX_NORM / max(height, 1)
        return [
            int(x1 * scale_x),
            int(y1 * scale_y),
            int(x2 * scale_x),
            int(y2 * scale_y),
        ]
    return [int(x1), int(y1), int(x2), int(y2)]


def load_annotation(path: Union[str, Path]) -> Tuple[List[str], List[List[int]], List[int]]:
    """
    Load annotation JSON. Returns (words, boxes, label_ids).
    Boxes must be 0-1000 scale for LayoutLMv3.
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    tokens = data.get("tokens", [])
    words: List[str] = []
    boxes: List[List[int]] = []
    label_ids: List[int] = []
    lid = label2id()
    for t in tokens:
        words.append(t["text"])
        bbox = t.get("bbox", [0, 0, 0, 0])
        boxes.append(_normalize_bbox(bbox))
        label = t.get("label", "O")
        label_ids.append(lid.get(label, lid["O"]))
    return words, boxes, label_ids


class InvoiceTokenDataset(Dataset):
    """
    Dataset of annotated invoices for token classification.
    Each item: image path + words + boxes + labels (for training).
    """

    def __init__(
        self,
        image_paths: List[Path],
        annotation_paths: List[Path],
        processor,
        max_length: int = 512,
    ):
        assert len(image_paths) == len(annotation_paths)
        self.image_paths = image_paths
        self.annotation_paths = annotation_paths
        self.processor = processor
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict:
        image_path = self.image_paths[idx]
        ann_path = self.annotation_paths[idx]
        image = _load_image_or_pdf(image_path)
        words, boxes, word_labels = load_annotation(ann_path)
        encoding = self.processor(
            image,
            words,
            boxes=boxes,
            word_labels=word_labels,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_special_tokens_mask=True,
        )
        # Remove batch dim (processor returns batch of 1)
        out = {}
        for k, v in encoding.items():
            if k == "word_labels":
                out["labels"] = v.squeeze(0)
            else:
                out[k] = v.squeeze(0)
        return out
