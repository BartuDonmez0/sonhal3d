@echo off
echo === Pro Sicht - Fotograftan 3D Burun Simulasyonu (Windows / NVIDIA GPU) ===
cd /d "%~dp0backend"
where uv >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    uv sync
    uv run python download_assets.py
) else (
    python -m venv .venv
    call .venv\Scripts\activate
    pip install fastapi "uvicorn[standard]" python-multipart numpy scipy opencv-python-headless mediapipe torch pillow pillow-heif trimesh pygltflib
    python download_assets.py
)

cd /d "%~dp0frontend"
call npm install
call npm run build

echo.
echo Uygulama hazir: http://127.0.0.1:8000
cd /d "%~dp0backend"
where uv >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
) else (
    .venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
)
