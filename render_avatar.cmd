@echo off
cd /d "%~dp0"
if not exist ".venv-avatar\Scripts\python.exe" (
  py -3.12 -m venv .venv-avatar || exit /b 1
)
".venv-avatar\Scripts\python.exe" -c "import ampixa_talkinghead, piper_tts" >nul 2>nul
if errorlevel 1 (
  ".venv-avatar\Scripts\python.exe" -m pip --timeout 120 install -r requirements-avatar.txt || exit /b 1
)
".venv-avatar\Scripts\python.exe" -c "import onnxruntime as ort; assert 'DmlExecutionProvider' in ort.get_available_providers()" >nul 2>nul
if errorlevel 1 (
  ".venv-avatar\Scripts\python.exe" -m pip --timeout 120 install --no-deps --force-reinstall onnxruntime-directml==1.24.4 || exit /b 1
)
".venv-avatar\Scripts\python.exe" setup_models.py || exit /b 1
".venv-avatar\Scripts\python.exe" setup_avatar.py || exit /b 1
".venv-avatar\Scripts\python.exe" -X utf8 render_avatar.py %*
