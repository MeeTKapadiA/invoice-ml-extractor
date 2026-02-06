# Invoice ML Extractor

A **trainable ML-based invoice understanding system** that learns semantic meaning of invoice fields from layout, text, and position—similar to Azure Form Recognizer / Google DocAI / Amazon Textract AnalyzeExpense, built in-house.

## Philosophy

- **NOT**: regex, hardcoded labels, position-based rules  
- **IS**: multimodal field classification, layout-aware token understanding, semantic grouping

## Pipeline

```
Invoice PDF/Image → OCR + Bounding Boxes → Token Graph → LayoutLMv3 Classifier
    → Field Aggregator → Validation Engine → Structured JSON + Confidence
```

## Field ontology (model learns these)

**Core:** `INVOICE_ID`, `INVOICE_DATE`, `CUSTOMER_NAME`, `CUSTOMER_ADDRESS`, `CUSTOMER_GSTIN`, `SELLER_NAME`, `SELLER_GSTIN`, `SUBTOTAL`, `CGST_AMOUNT`, `SGST_AMOUNT`, `IGST_AMOUNT`, `NET_TOTAL`, `AMOUNT_IN_WORDS`, `BANK_NAME`, `ACCOUNT_NUMBER`, `IFSC_CODE`  
**Line items:** `ITEM_DESCRIPTION`, `ITEM_HSN`, `ITEM_QTY`, `ITEM_RATE`, `ITEM_AMOUNT`

## Quick start

### 1. Environment

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

**OCR:** Install [Tesseract](https://github.com/tesseract-ocr/tesseract) and ensure `tesseract` is on `PATH`.

**PDF support (invoices in PDF form):** The pipeline accepts PDF uploads and converts the first page to an image for OCR. You need **Poppler** for `pdf2image`:
- **Windows:** Install [Poppler for Windows](https://github.com/oschwartz10612/poppler-windows/releases/) and add the `bin` folder to `PATH`, or use `conda install poppler`.
- **macOS:** `brew install poppler`
- **Linux:** `apt install poppler-utils` or `yum install poppler-utils`

Training also supports PDFs: put PDFs in `data/images/` (e.g. `invoice_001.pdf`) with matching annotations in `data/annotations/invoice_001.json`.

### 2. Annotation format (training data)

One JSON file per invoice under `data/annotations/`, same base name as the image/PDF under `data/images/`:

```json
{
  "source_file": "invoice_001.pdf",
  "tokens": [
    { "text": "INV-2773", "bbox": [50, 30, 180, 55], "page": 0, "label": "INVOICE_ID" },
    { "text": "SIDHARTH FOOD PRODUCT", "bbox": [50, 80, 200, 100], "page": 0, "label": "SELLER_NAME" }
  ]
}
```

`bbox` can be pixel coordinates (will be normalized to 0–1000 for LayoutLMv3) or already 0–1000.

### 3. Train

```bash
# Add labeled invoices to data/images/ and data/annotations/, then:
python scripts/train.py --data-dir data --epochs 10
```

Checkpoints are saved under `checkpoints/invoice_layoutlmv3_<timestamp>`. The name of the latest run is written to `checkpoints/latest`.

### 4. Evaluate (accuracy by field)

```bash
python scripts/evaluate.py --data-dir data [--checkpoint checkpoints/invoice_layoutlmv3_YYYYMMDD_HHMMSS]
```

Use a separate `data/annotations/test/` (and `data/images/test/`) for unseen formats to test generalization.

### 5. Inference API

```bash
python -m api.main
# or: uvicorn api.main:app --host 0.0.0.0 --port 8000
```

- **POST /extract**  
  Upload a **PDF or image** (PDF preferred for invoices). Response: `fields` (key–value with confidence), `token_predictions` (for bbox visualization), `validation` (totals check), `warnings`. PDFs are converted from bytes; first page is used for extraction and preview.

### 6. Frontend (field visualization)

```bash
cd frontend
npm install
npm run dev
```

- **Left:** Invoice preview; after extraction, bounding boxes colored by predicted field.  
- **Right:** Extracted fields, confidence bars, editable values, validation warnings.

Open `http://localhost:5173` and use the proxy to the API (or point to `http://localhost:8000` if you run the API separately).

## Output format

```json
{
  "InvoiceId": { "value": "2773", "confidence": 0.98 },
  "CustomerName": { "value": "CHUNILAL UTTAMRAM GANDHI", "confidence": 0.97 },
  "NetTotal": { "value": 6287, "confidence": 0.99 }
}
```

Validation layer recomputes totals (e.g. SUBTOTAL + CGST + SGST vs NET_TOTAL) and returns `MISMATCH` when the model output disagrees with the calculation.

## Re-training and versioning

- Add new labeled invoices to `data/images/` and `data/annotations/` (or train/test subfolders).
- Run `scripts/train.py` again; a new timestamped checkpoint is created and `checkpoints/latest` is updated.
- The API always loads the checkpoint named in `checkpoints/latest`; replace that file’s content with another checkpoint name to switch.

## Project layout

```
config/           # Field ontology, settings
src/
  ocr/             # OCR + bbox extraction (Tesseract)
  graph/           # Token graph builder
  dataset/         # LayoutLMv3 dataset from annotations
  model/           # LayoutLMv3 token classification wrapper
  aggregation/     # Token → field grouping
  validation/      # Totals validation
  pipeline/        # Full inference pipeline
api/               # FastAPI app
frontend/          # React UI (preview, bboxes, fields, confidence)
scripts/           # train.py, evaluate.py
data/
  annotations/     # Per-invoice JSON labels
  images/          # Invoice PDFs/images
checkpoints/       # Saved model checkpoints
```

## Success criteria

- Learns layout meaning (position + visual cues).  
- Understands field semantics (e.g. “Total Due” / “Net Amount” → same class).  
- Generalizes to new invoice designs when trained on 10 formats and tested on 3 unseen.  
- Explainability via bounding boxes and per-field confidence.
