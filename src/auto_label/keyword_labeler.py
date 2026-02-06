"""
Keyword-based auto-labeling of invoice tokens when no manual labels exist.
Uses text patterns, keywords, and simple layout to assign field labels.
"""

from __future__ import annotations

import re
from typing import List, Dict, Any, Optional

from config.field_ontology import OTHER_LABEL

# ----- Patterns -----
# Date: DD/MM/YYYY, DD-MM-YYYY, DD.MM.YYYY, or similar
DATE_PATTERN = re.compile(
    r"^\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}$|^\d{4}[/\-\.]\d{1,2}[/\-\.]\d{1,2}$"
)
# GSTIN: 2 digit state + 10 char PAN + 2 entity + 1 Z + 2 digit (15 chars)
GSTIN_PATTERN = re.compile(r"^\d{2}[A-Z]{5}\d{4}[A-Z]\d[A-Z]\d$", re.IGNORECASE)
# Alphanumeric block that could be GSTIN (with possible prefix like "GSTIN:")
GSTIN_LIKE = re.compile(r"[0-9]{2}[A-Z0-9]{10,13}", re.IGNORECASE)
# Amount: number with optional commas and 2 decimal places
AMOUNT_PATTERN = re.compile(r"^[\d,]+(\.\d{1,2})?$")
# Invoice number: INV-1234, Invoice No. 1234, Bill No, etc.
INVOICE_ID_KEYWORDS = ("inv", "invoice", "bill", "bill no", "bill no.", "invoice no", "invoice no.")
# Number words for amount in words
NUMBER_WORDS = {
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
    "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    "hundred", "thousand", "lakh", "lac", "crore", "rupees", "rupee", "only", "and"
}


def _norm(t: str) -> str:
    return (t or "").strip().upper()


def _is_amount_like(text: str) -> bool:
    s = text.replace(",", "").replace(" ", "")
    return bool(AMOUNT_PATTERN.match(s)) and len(s) > 0


def _is_date(text: str) -> bool:
    return bool(DATE_PATTERN.match((text or "").strip()))


def _is_gstin_token(text: str) -> bool:
    t = (text or "").strip().upper()
    if "GSTIN" in t and GSTIN_LIKE.search(t):
        return True
    if len(t) == 15 and GSTIN_PATTERN.match(t):
        return True
    return False


def _is_number_word(text: str) -> bool:
    return (text or "").strip().lower() in NUMBER_WORDS


def _bbox_center_y(bbox: List[int]) -> float:
    if len(bbox) >= 4:
        return (bbox[1] + bbox[3]) / 2
    return 0


def _in_top_band(bbox: List[int], page_height: int = 1000) -> bool:
    """Roughly top 25% of page (header: seller, invoice id, date)."""
    y = _bbox_center_y(bbox)
    return y < page_height * 0.25


def _in_bottom_band(bbox: List[int], page_height: int = 1000) -> bool:
    """Roughly bottom 30% (totals, amount in words, bank)."""
    y = _bbox_center_y(bbox)
    return y > page_height * 0.70


def auto_label_tokens(
    tokens: List[Dict[str, Any]],
    page_height: int = 1000,
    page_width: int = 1000,
) -> List[Dict[str, Any]]:
    """
    Assign labels to tokens using keywords and patterns.
    tokens: list of { "text", "bbox", "page" }
    Returns same list with "label" set (overwrites if present).
    """
    n = len(tokens)
    result = []
    for i in range(n):
        t = dict(tokens[i])
        text = (t.get("text") or "").strip()
        bbox = t.get("bbox") or [0, 0, 0, 0]
        label = _infer_label(i, text, bbox, tokens, page_height, page_width)
        t["label"] = label
        result.append(t)
    return result


def _infer_label(
    index: int,
    text: str,
    bbox: List[int],
    all_tokens: List[Dict],
    page_height: int,
    page_width: int,
) -> str:
    if not text:
        return OTHER_LABEL

    norm = _norm(text)
    prev_text = _norm(all_tokens[index - 1]["text"]) if index > 0 else ""
    next_text = _norm(all_tokens[index + 1]["text"]) if index + 1 < len(all_tokens) else ""

    # ----- INVOICE_DATE -----
    if _is_date(text):
        return "INVOICE_DATE"

    # ----- GSTIN -----
    if _is_gstin_token(text) or (norm.startswith("GSTIN") and len(text) > 10):
        # Left/top often seller, right side customer
        x_center = (bbox[0] + bbox[2]) / 2 if len(bbox) >= 4 else 0
        if x_center < page_width * 0.5:
            return "SELLER_GSTIN"
        return "CUSTOMER_GSTIN"
    if norm == "GSTIN" and index + 1 < len(all_tokens):
        # Next token might be the GSTIN value
        return "SELLER_GSTIN"  # we'll label next token in next iteration

    # ----- INVOICE_ID -----
    for kw in INVOICE_ID_KEYWORDS:
        if kw in norm and len(text) < 30:
            # This token is a label; value might be next token or in same token (e.g. INV-1234)
            if _norm(text).replace("-", "").replace(".", "").replace(" ", "").isdigit() or re.search(r"\d+", text):
                return "INVOICE_ID"
            return "INVOICE_ID"
    if re.match(r"^INV[-\.]?\d+", norm) or re.match(r"^#?\d{4,}", norm):
        return "INVOICE_ID"

    # ----- Amounts (need context) -----
    if _is_amount_like(text):
        # Use previous/next token to decide which amount type
        ctx = prev_text + " " + next_text
        if any(x in ctx for x in ("TOTAL", "NET", "GRAND", "BALANCE", "PAYABLE")):
            return "NET_TOTAL"
        if any(x in ctx for x in ("SUB", "SUBOTAL")):
            return "SUBTOTAL"
        if "CGST" in ctx or "CGST" in norm:
            return "CGST_AMOUNT"
        if "SGST" in ctx or "SGST" in norm:
            return "SGST_AMOUNT"
        if "IGST" in ctx or "IGST" in norm:
            return "IGST_AMOUNT"
        if _in_bottom_band(bbox, page_height):
            return "NET_TOTAL"
        if re.search(r"^\d+[,.]?\d*$", text.replace(",", "")):
            return "ITEM_AMOUNT"

    # ----- AMOUNT_IN_WORDS -----
    if _is_number_word(text) or text.lower() in ("rupees", "rupee", "only"):
        if _in_bottom_band(bbox, page_height):
            return "AMOUNT_IN_WORDS"
        # Check if we're in a block of number words
        for j in range(max(0, index - 2), min(len(all_tokens), index + 3)):
            if _is_number_word((all_tokens[j].get("text") or "")):
                return "AMOUNT_IN_WORDS"
        return "AMOUNT_IN_WORDS"

    # ----- BANK / ACCOUNT / IFSC -----
    if any(k in norm for k in ("BANK", "BANKER")):
        return "BANK_NAME"
    if "IFSC" in norm or (len(norm) == 11 and norm.isalnum() and norm[:4].isalpha() and norm[4] == "0"):
        return "IFSC_CODE"
    if "ACCOUNT" in norm or "A/C" in norm:
        return "ACCOUNT_NUMBER"
    if re.match(r"^\d{9,18}$", text.replace(" ", "")):
        if _in_bottom_band(bbox, page_height):
            return "ACCOUNT_NUMBER"

    # ----- Header: SELLER_NAME (top-left) -----
    if _in_top_band(bbox, page_height):
        x_center = (bbox[0] + bbox[2]) / 2 if len(bbox) >= 4 else 0
        if x_center < page_width * 0.4 and len(text) > 2 and text.isalpha():
            if "GSTIN" not in norm and "INV" not in norm and "DATE" not in norm:
                return "SELLER_NAME"

    # ----- CUSTOMER block (often right of seller or "Bill To") -----
    if "BILL TO" in norm or "CUSTOMER" in norm or "SHIP TO" in norm:
        return OTHER_LABEL
    if index > 0 and _norm(all_tokens[index - 1].get("text") or "").startswith("BILL"):
        return "CUSTOMER_NAME"
    if _in_top_band(bbox, page_height) and (bbox[0] + bbox[2]) / 2 > page_width * 0.5:
        if len(text) > 2 and not _is_amount_like(text) and not _is_date(text):
            return "CUSTOMER_NAME"

    # ----- Address-like (multi-word, comma, numbers in middle) -----
    if len(text) > 20 and ("," in text or "NO" in norm[:5]):
        if _in_top_band(bbox, page_height):
            return "SELLER_NAME"
        return "CUSTOMER_ADDRESS"

    # ----- HSN (number code) -----
    if re.match(r"^\d{4,8}$", text) and _in_top_band(bbox, page_height) is False:
        return "ITEM_HSN"

    # ----- Line item columns (qty, rate, amount) -----
    if _is_amount_like(text) and not _in_bottom_band(bbox, page_height) and not _in_top_band(bbox, page_height):
        return "ITEM_AMOUNT"

    return OTHER_LABEL
