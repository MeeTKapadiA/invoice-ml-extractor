@echo off
set "POPPLER_PATH=C:\Program Files\poppler-windows-25.12.0-0\bin"
set "TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe"
cd /d "%~dp0"
python -m api.main
