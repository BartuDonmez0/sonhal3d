#!/usr/bin/env bash
# macOS / Linux: sunucuyu baslatir (yalniz 127.0.0.1, KVKK). Tarayici: http://127.0.0.1:8000
cd "$(dirname "$0")"
exec .venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port "${PORT:-8000}"
