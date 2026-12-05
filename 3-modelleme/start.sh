#!/usr/bin/env bash
set -e

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
echo "=== Pro Sicht • Fotoğraftan 3D Burun Simülasyonu Başlatılıyor ==="

cd "$ROOT_DIR/backend"
uv sync
uv run python download_assets.py

cd "$ROOT_DIR/frontend"
npm install
npm run build

echo ""
echo "Uygulama hazır -> http://127.0.0.1:8000 adresini tarayıcıda açabilirsiniz."
cd "$ROOT_DIR/backend"
exec uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
