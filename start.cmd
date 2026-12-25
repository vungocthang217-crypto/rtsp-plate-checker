@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo Chua cai moi truong Python. Hay chay install.cmd.
  pause
  exit /b 1
)
start "RTSP Plate Checker" ".venv\Scripts\pythonw.exe" "%~dp0dashboard.py"
