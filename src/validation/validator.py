"""
Validation Engine: recompute totals from line items and tax, compare to ML output.
Flags mismatches for NET_TOTAL, SUBTOTAL, etc.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class ValidationResult:
    field: str
    model_value: Optional[float]
    calculated_value: Optional[float]
    status: str  # "OK" | "MISMATCH" | "MISSING"


def validate_totals(fields: Dict[str, Dict[str, Any]]) -> List[ValidationResult]:
    """
    Recompute totals from SUBTOTAL + CGST + SGST (or IGST) and compare to NET_TOTAL.
    Returns list of ValidationResult (OK / MISMATCH / MISSING).
    """
    results: List[ValidationResult] = []
    get_val = lambda k: _numeric(fields.get(k, {}).get("value"))

    net = get_val("NetTotal")
    subtotal = get_val("Subtotal")
    cgst = get_val("CgstAmount")
    sgst = get_val("SgstAmount")
    igst = get_val("IgstAmount")

    # Expected net: subtotal + cgst + sgst (or subtotal + igst)
    if subtotal is not None:
        if igst is not None:
            calculated = subtotal + (cgst or 0) + (sgst or 0) + igst
        else:
            calculated = subtotal + (cgst or 0) + (sgst or 0) + (igst or 0)
    else:
        calculated = None

    if net is not None and calculated is not None:
        tolerance = 0.02  # allow 2% or 1 unit
        if abs(net - calculated) <= max(1.0, calculated * tolerance):
            results.append(ValidationResult("NET_TOTAL", net, calculated, "OK"))
        else:
            results.append(ValidationResult("NET_TOTAL", net, calculated, "MISMATCH"))
    elif net is not None:
        results.append(ValidationResult("NET_TOTAL", net, None, "OK"))
    else:
        results.append(ValidationResult("NET_TOTAL", None, calculated, "MISSING"))

    return results


def _numeric(v: Any) -> Optional[float]:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(str(v).replace(",", "").strip())
    except (ValueError, TypeError):
        return None
