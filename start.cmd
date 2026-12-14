@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || exit /b 1
)
".venv\Scripts\python.exe" -c "import vosk, piper_tts, onnx" >nul 2>nul
if errorlevel 1 (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || exit /b 1
)
".venv\Scripts\python.exe" setup_models.py || exit /b 1
".venv\Scripts\python.exe" server.py %*
