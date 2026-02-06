"""
Field Aggregator: groups token-level predictions into semantic fields.
Output: { field_name: { value, confidence, tokens } }.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List

from config.field_ontology import LABEL_TO_OUTPUT_KEY


def aggregate_tokens_to_fields(
    token_predictions: List[Dict],
    min_confidence: float = 0.0,
) -> Dict[str, Dict[str, Any]]:
    """
    Group consecutive tokens with same predicted_label into field value.
    Returns dict keyed by output key (e.g. InvoiceId) with value, confidence, tokens.
    """
    # Group by label (ignore O)
    by_label: Dict[str, List[Dict]] = defaultdict(list)
    for t in token_predictions:
        label = t.get("predicted_label", "O")
        if label == "O":
            continue
        if t.get("confidence", 0) < min_confidence:
            continue
        by_label[label].append(t)

    result: Dict[str, Dict[str, Any]] = {}
    for label, tokens in by_label.items():
        if not tokens:
            continue
        output_key = LABEL_TO_OUTPUT_KEY.get(label)
        if output_key is None:
            continue
        # Concatenate token texts (space-separated for text, keep numbers as-is per field)
        value = _merge_value(label, tokens)
        # Aggregate confidence (e.g. mean)
        conf = sum(t.get("confidence", 0) for t in tokens) / len(tokens)
        result[output_key] = {
            "value": value,
            "confidence": round(conf, 4),
            "tokens": tokens,
        }
    return result


def _merge_value(label: str, tokens: List[Dict]) -> Any:
    """Merge token texts into single value. Numerics parsed when appropriate."""
    raw = " ".join(t.get("token", "") for t in tokens)
    raw = raw.strip()
    # Numeric fields: try float/int
    if label in (
        "SUBTOTAL", "CGST_AMOUNT", "SGST_AMOUNT", "IGST_AMOUNT", "NET_TOTAL",
        "ITEM_QTY", "ITEM_RATE", "ITEM_AMOUNT",
    ):
        cleaned = raw.replace(",", "").replace(" ", "")
        try:
            if "." in cleaned:
                return round(float(cleaned), 2)
            return int(float(cleaned))
        except ValueError:
            pass
    return raw
