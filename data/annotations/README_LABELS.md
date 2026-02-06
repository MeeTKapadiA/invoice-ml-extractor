# Labels for training

## No manual labels? Use keyword auto-labeling

The project can **train without manual labels** by auto-labeling tokens from your invoices:

- **Run:** `python scripts/auto_label_invoices.py`  
  This uses keywords and patterns (dates, GSTIN, amounts, “Total”, “Bank”, “IFSC”, layout, etc.) to assign labels to tokens in each `invoice_*.json`. Then run:

- **Train:** `python scripts/train.py --data-dir data --epochs 15`

Or use **run_prepare_and_train.bat**, which does: generate templates (OCR) → auto-label → train → start backend.

## Optional: manual labels for best accuracy

To get **even more accurate** extraction and **no mismatch**:

1. Open each `invoice_001.json` … `invoice_008.json` and correct the `"label"` for any token (e.g. set `INVOICE_ID`, `SELLER_NAME`, `NET_TOTAL`). Use `sample_invoice_001.json` as a reference.
2. Re-train: `python scripts/train.py --data-dir data --epochs 15`
3. Run backend and frontend as above.

The validation layer will flag mismatches (e.g. NET_TOTAL vs calculated total).
