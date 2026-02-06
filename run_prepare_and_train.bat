@echo off
REM Set Poppler and Tesseract paths (edit if your install is elsewhere)
set "POPPLER_PATH=C:\Program Files\poppler-windows-25.12.0-0\bin"
set "TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe"

cd /d "%~dp0"

echo Step 1: Generating annotation templates from PDFs...
python scripts/generate_annotation_templates.py
if errorlevel 1 (
    echo Generate failed. Check Poppler is at %POPPLER_PATH%
    pause
    exit /b 1
)

echo.
echo Step 2: Auto-labeling with keywords (no manual labels needed)...
python scripts/auto_label_invoices.py
if errorlevel 1 (
    echo Auto-label failed.
    pause
    exit /b 1
)

echo.
echo Step 3: Training model...
python scripts/train.py --data-dir data --epochs 15
if errorlevel 1 (
    echo Train failed.
    pause
    exit /b 1
)

echo.
echo Training done. Extraction uses keyword-inferred labels.
echo For even better accuracy you can edit data\annotations\invoice_*.json and re-run train.
echo.
echo Step 4: Starting backend (API on http://127.0.0.1:8000)...
echo In another terminal run run_frontend.bat for the UI.
python -m api.main
