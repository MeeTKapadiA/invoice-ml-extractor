"""
Full inference pipeline: OCR -> Token Graph -> ML Classifier -> Aggregator -> Validation -> JSON.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from PIL import Image

from config.field_ontology import LABEL_TO_OUTPUT_KEY
from src.ocr.extractor import run_ocr, TokenWithBox
from src.aggregation.aggregator import aggregate_tokens_to_fields
from src.validation.validator import validate_totals


def run_inference_pipeline(
    source: Union[str, Path, bytes],
    classifier,
    ocr_engine: str = "tesseract",
) -> Dict[str, Any]:
    """
    Run full pipeline and return structured output with confidence + validation.
    """
    image, tokens = run_ocr(source, engine=ocr_engine)
    if not tokens:
        return {
            "fields": {},
            "token_predictions": [],
            "validation": [],
            "warnings": ["No text detected by OCR."],
        }
    words = [t.text for t in tokens]
    boxes = [t.bbox for t in tokens]
    token_predictions = classifier.predict(image, words, boxes, return_confidence=True)
    fields = aggregate_tokens_to_fields(token_predictions)
    validation = validate_totals(fields)

    # Output format: { InvoiceId: { value, confidence }, ... }
    output: Dict[str, Any] = {}
    for key, data in fields.items():
        output[key] = {
            "value": data["value"],
            "confidence": data["confidence"],
        }

    warnings: List[str] = []
    for v in validation:
        if v.status == "MISMATCH":
            warnings.append(
                f"{v.field}: model={v.model_value} vs calculated={v.calculated_value} (MISMATCH)"
            )

    # Optional: base64 image for frontend preview (e.g. when user uploads PDF)
    image_b64: Optional[str] = None
    if hasattr(image, "size"):
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        image_b64 = base64.encodebytes(buf.getvalue()).decode("ascii").strip()

    return {
        "fields": output,
        "token_predictions": token_predictions,
        "validation": [
            {"field": v.field, "model": v.model_value, "calculated": v.calculated_value, "status": v.status}
            for v in validation
        ],
        "warnings": warnings,
        "image_size": list(image.size) if hasattr(image, "size") else None,
        "image_preview_base64": image_b64,
    }
