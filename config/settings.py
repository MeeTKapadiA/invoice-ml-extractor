"""
Application and model settings.
"""

import os
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ANNOTATIONS_DIR = DATA_DIR / "annotations"
IMAGES_DIR = DATA_DIR / "images"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
RUNS_DIR = PROJECT_ROOT / "runs"

# Model
MODEL_NAME = "microsoft/layoutlmv3-base"
MAX_SEQ_LENGTH = 512
LAYOUTLM_BBOX_NORM = 1000  # LayoutLM expects boxes in 0-1000 scale

# Training (higher epochs + lower lr for better accuracy)
BATCH_SIZE = 4
LEARNING_RATE = 3e-5
NUM_EPOCHS = 25
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01

# OCR (Tesseract + Poppler for PDF)
OCR_ENGINE = os.environ.get("INVOICE_OCR_ENGINE", "tesseract")
TESSERACT_LANG = "eng"
# Windows: set these if Tesseract/Poppler not on PATH
POPPLER_PATH = os.environ.get("POPPLER_PATH", r"C:\Program Files\poppler-windows-25.12.0-0\bin")
TESSERACT_CMD = os.environ.get("TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe")

# API
API_HOST = "0.0.0.0"
API_PORT = 8000

# Ensure dirs
for d in (DATA_DIR, ANNOTATIONS_DIR, IMAGES_DIR, CHECKPOINTS_DIR, RUNS_DIR):
    d.mkdir(parents=True, exist_ok=True)
