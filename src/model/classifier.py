"""
Layout-Aware Transformer (LayoutLMv3) for invoice token classification.
Uses text + bbox + page position + visual embeddings.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
from transformers import (
    LayoutLMv3ForTokenClassification,
    LayoutLMv3Processor,
)

from config.field_ontology import id2label, num_labels


class InvoiceFieldClassifier:
    """
    Wrapper around LayoutLMv3ForTokenClassification.
    Load/save checkpoints, run inference with confidence.
    """

    def __init__(
        self,
        model_name: str = "microsoft/layoutlmv3-base",
        num_labels_override: Optional[int] = None,
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        self.num_labels = num_labels_override or num_labels()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = LayoutLMv3Processor.from_pretrained(
            model_name,
            apply_ocr=False,
        )
        self.model = LayoutLMv3ForTokenClassification.from_pretrained(
            model_name,
            num_labels=self.num_labels,
        )
        self.model.to(self.device)
        self.model.eval()
        self._id2label = id2label()

    def predict(
        self,
        image,
        words: List[str],
        boxes: List[List[int]],
        return_confidence: bool = True,
    ) -> List[Dict]:
        """
        Token-level prediction. Returns list of {token, predicted_label, confidence}.
        Only first subword per word is labeled (LayoutLM convention).
        """
        encoding = self.processor(
            image,
            words,
            boxes=boxes,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=512,
        )
        encoding = {k: v.to(self.device) for k, v in encoding.items()}
        with torch.no_grad():
            out = self.model(**encoding)
        logits = out.logits.squeeze(0)  # (seq_len, num_labels)
        pred_ids = logits.argmax(dim=-1).cpu().tolist()
        probs = torch.softmax(logits, dim=-1).cpu()

        # Map token positions to words (LayoutLMv3: first subword per word gets label)
        word_ids_raw = encoding.get("word_ids")
        if word_ids_raw is not None:
            word_ids = word_ids_raw[0].cpu().tolist() if torch.is_tensor(word_ids_raw[0]) else word_ids_raw[0]
        else:
            # Fallback: assume first N positions map to N words (N = min(seq_len, len(words)))
            word_ids = [i if i < len(words) else None for i in range(logits.size(0))]

        result: List[Dict] = []
        seen_word_idx = set()
        for pos, wid in enumerate(word_ids):
            if wid is None or wid in seen_word_idx:
                continue
            seen_word_idx.add(wid)
            if wid >= len(words):
                break
            label_id = pred_ids[pos]
            label = self._id2label.get(label_id, "O")
            conf = probs[pos][label_id].item() if return_confidence else 1.0
            result.append({
                "token": words[wid],
                "predicted_label": label,
                "confidence": round(conf, 4),
                "bbox": boxes[wid] if wid < len(boxes) else [0, 0, 0, 0],
            })
        return result

    def save_pretrained(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.processor.save_pretrained(path)

    def from_pretrained(self, path: Union[str, Path]) -> "InvoiceFieldClassifier":
        path = Path(path)
        self.model = LayoutLMv3ForTokenClassification.from_pretrained(
            path,
            num_labels=self.num_labels,
        )
        self.processor = LayoutLMv3Processor.from_pretrained(path)
        self.model.to(self.device)
        self.model.eval()
        return self
