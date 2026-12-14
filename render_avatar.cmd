@echo off
cd /d "%~dp0"
set "avatar_python=models\musetalk\runtime\Scripts\python.exe"
if not exist "%avatar_python%" (
  py -3.12 -m venv models\musetalk\runtime || exit /b 1
)
"%avatar_python%" -c "import torch, torchvision; assert torch.version.cuda is not None" >nul 2>nul
if errorlevel 1 (
  "%avatar_python%" -m pip --timeout 120 install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124 || exit /b 1
)
"%avatar_python%" -c "import cv2, diffusers, imageio_ffmpeg, librosa, mediapipe, onnxruntime, piper_tts, soundfile, transformers" >nul 2>nul
if errorlevel 1 (
  "%avatar_python%" -m pip --timeout 120 install -r requirements-avatar.txt || exit /b 1
)
"%avatar_python%" -X utf8 setup_models.py || exit /b 1
"%avatar_python%" -X utf8 setup_avatar.py || exit /b 1
"%avatar_python%" -u -X utf8 render_avatar.py %*
