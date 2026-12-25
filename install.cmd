@echo off
cd /d "%~dp0"
py -3.12 -m venv .venv
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install "fast-alpr[onnx-directml]==0.4.0" opencv-python-headless pillow
pause
