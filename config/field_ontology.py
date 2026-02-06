"""
Invoice field ontology: semantic classes the model learns to predict.
NOT regex, NOT hardcoded labels — model learns layout + text semantics.
"""

from enum import Enum
from typing import List, Dict

# Label used for tokens that are not any invoice field
OTHER_LABEL = "O"

# All field labels (BIO not required for single-token classification; we use flat labels)
CORE_FIELDS = [
    "INVOICE_ID",
    "INVOICE_DATE",
    "CUSTOMER_NAME",
    "CUSTOMER_ADDRESS",
    "CUSTOMER_GSTIN",
    "SELLER_NAME",
    "SELLER_GSTIN",
    "SUBTOTAL",
    "CGST_AMOUNT",
    "SGST_AMOUNT",
    "IGST_AMOUNT",
    "NET_TOTAL",
    "AMOUNT_IN_WORDS",
    "BANK_NAME",
    "ACCOUNT_NUMBER",
    "IFSC_CODE",
]

LINE_ITEM_FIELDS = [
    "ITEM_DESCRIPTION",
    "ITEM_HSN",
    "ITEM_QTY",
    "ITEM_RATE",
    "ITEM_AMOUNT",
]

ALL_LABELS: List[str] = [OTHER_LABEL] + CORE_FIELDS + LINE_ITEM_FIELDS

# Map to output JSON keys (camelCase for API)
LABEL_TO_OUTPUT_KEY: Dict[str, str] = {
    "INVOICE_ID": "InvoiceId",
    "INVOICE_DATE": "InvoiceDate",
    "CUSTOMER_NAME": "CustomerName",
    "CUSTOMER_ADDRESS": "CustomerAddress",
    "CUSTOMER_GSTIN": "CustomerGstin",
    "SELLER_NAME": "SellerName",
    "SELLER_GSTIN": "SellerGstin",
    "SUBTOTAL": "Subtotal",
    "CGST_AMOUNT": "CgstAmount",
    "SGST_AMOUNT": "SgstAmount",
    "IGST_AMOUNT": "IgstAmount",
    "NET_TOTAL": "NetTotal",
    "AMOUNT_IN_WORDS": "AmountInWords",
    "BANK_NAME": "BankName",
    "ACCOUNT_NUMBER": "AccountNumber",
    "IFSC_CODE": "IfscCode",
    "ITEM_DESCRIPTION": "ItemDescription",
    "ITEM_HSN": "ItemHsn",
    "ITEM_QTY": "ItemQty",
    "ITEM_RATE": "ItemRate",
    "ITEM_AMOUNT": "ItemAmount",
    "O": None,
}

# Numeric fields for validation (recompute and compare)
NUMERIC_FIELDS = {
    "SUBTOTAL", "CGST_AMOUNT", "SGST_AMOUNT", "IGST_AMOUNT", "NET_TOTAL",
    "ITEM_QTY", "ITEM_RATE", "ITEM_AMOUNT",
}


def label2id() -> Dict[str, int]:
    return {label: i for i, label in enumerate(ALL_LABELS)}


def id2label() -> Dict[int, str]:
    return {i: label for i, label in enumerate(ALL_LABELS)}


def num_labels() -> int:
    return len(ALL_LABELS)
