"""
Token Graph Builder: builds (text + coordinates) representation from OCR output.
Supports annotated tokens (for training) and raw OCR tokens (for inference).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from config.field_ontology import ALL_LABELS, OTHER_LABEL, label2id
from src.ocr.extractor import TokenWithBox


@dataclass
class AnnotatedToken:
    """Token with optional label (for training)."""

    text: str
    bbox: List[int]
    page: int = 0
    label: Optional[str] = None

    @property
    def label_id(self) -> int:
        if self.label is None:
            return label2id()[OTHER_LABEL]
        return label2id().get(self.label, label2id()[OTHER_LABEL])


def build_token_graph(
    tokens: List[TokenWithBox],
    labels: Optional[List[str]] = None,
) -> List[AnnotatedToken]:
    """
    Build token graph from OCR tokens. If labels provided (same length as tokens),
    attach them for training.
    """
    lid = label2id()
    out: List[AnnotatedToken] = []
    for i, t in enumerate(tokens):
        label = labels[i] if labels and i < len(labels) else None
        if label and label not in lid:
            label = OTHER_LABEL
        out.append(
            AnnotatedToken(
                text=t.text,
                bbox=t.bbox,
                page=t.page,
                label=label if label else OTHER_LABEL,
            )
        )
    return out
