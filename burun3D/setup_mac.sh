#!/usr/bin/env bash
# macOS (Apple Silicon) gelistirme ortami. Windows icin: setup_env.ps1
# Kullanim: bash setup_mac.sh  ->  sonra: bash run.sh
set -e
cd "$(dirname "$0")"
command -v uv >/dev/null || { echo "uv gerekli: brew install uv"; exit 1; }
[ -d .venv ] || uv venv -p 3.12 .venv
uv pip install -p .venv torch torchvision -r requirements.txt
[ -d third_party/vggt ] || git clone --depth 1 https://github.com/facebookresearch/vggt.git third_party/vggt
.venv/bin/python tools/download_models.py
echo "FLAME dosyalarini assets/flame/ altina koyun, sonra: .venv/bin/python tools/make_uv.py"
