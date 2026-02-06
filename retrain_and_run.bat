@echo off
REM Re-train for better accuracy then run the app.
set "POPPLER_PATH=C:\Program Files\poppler-windows-25.12.0-0\bin"
set "TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe"
cd /d "%~dp0"

echo Re-labeling invoices...
python scripts/auto_label_invoices.py

echo.
echo Training (25 epochs, ~30-45 min)...
python scripts/train.py --data-dir data --epochs 25 --lr 3e-5 --batch-size 2
if errorlevel 1 (
    echo Training failed.
    pause
    exit /b 1
)

echo.
echo Training done. Starting backend...
echo Open another terminal and run: run_frontend.bat
echo Then open http://localhost:5173
python -m api.main
