"""
FastAPI inference API: upload invoice PDF/image, get structured fields + confidence + validation.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Add project root for imports
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from config.settings import CHECKPOINTS_DIR
from src.model.classifier import InvoiceFieldClassifier
from src.pipeline.inference import run_inference_pipeline

app = FastAPI(
    title="Invoice ML Extractor API",
    description="Layout-aware ML invoice field extraction with confidence and validation",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy-load classifier (optional checkpoint)
_classifier = None


def get_classifier():
    global _classifier
    if _classifier is None:
        latest_file = CHECKPOINTS_DIR / "latest"
        if latest_file.exists() and latest_file.is_file():
            ckpt_name = latest_file.read_text().strip()
            ckpt_path = CHECKPOINTS_DIR / ckpt_name
            if ckpt_path.exists():
                _classifier = InvoiceFieldClassifier()
                _classifier.from_pretrained(ckpt_path)
            else:
                _classifier = InvoiceFieldClassifier()
        else:
            _classifier = InvoiceFieldClassifier()
    return _classifier


@app.get("/health")
def health():
    return {"status": "ok", "service": "invoice-ml-extractor"}


@app.post("/extract")
async def extract(file: UploadFile = File(...)):
    """
    Upload invoice (PDF or image). Returns:
    - fields: { InvoiceId: { value, confidence }, ... }
    - token_predictions: list of { token, predicted_label, confidence, bbox } for visualization
    - validation: totals check (OK / MISMATCH)
    - warnings: list of validation warnings
    """
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in (".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".bmp"):
        raise HTTPException(status_code=400, detail="Unsupported format. Use PDF or image.")
    try:
        classifier = get_classifier()
        result = run_inference_pipeline(content, classifier)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Serve frontend if built
FRONTEND_DIST = ROOT / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")
    @app.get("/")
    def index():
        return FileResponse(FRONTEND_DIST / "index.html")


if __name__ == "__main__":
    import uvicorn
    from config.settings import API_HOST, API_PORT
    uvicorn.run(app, host=API_HOST, port=API_PORT)
