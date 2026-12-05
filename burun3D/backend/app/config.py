"""Proje genelinde kullanilan yollar ve sabitler."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
SESSIONS = ROOT / "sessions"
BENCH_DIR = ROOT / "tools" / "bench"
FRONTEND_DIR = ROOT / "frontend"   # derlemesiz ES modulleri, FastAPI dogrudan sunar
THIRD_PARTY = ROOT / "third_party"

MP_FACE_LANDMARKER = ASSETS / "mediapipe" / "face_landmarker.task"
MP_SELFIE_MULTICLASS = ASSETS / "mediapipe" / "selfie_multiclass_256x256.tflite"
FLAME_DIR = Path(os.environ.get("BURUN3D_FLAME_DIR", ASSETS / "flame"))  # testler sahte FLAME icin degistirir
VGGT_WEIGHTS = ASSETS / "vggt" / "model.pt"
LAMA_WEIGHTS = ASSETS / "lama" / "big-lama.pt"   # LaMa TorchScript (Apache 2.0)

def best_device() -> str:
    """Windows/Linux NVIDIA -> cuda, Apple Silicon -> mps, aksi halde cpu. BURUN3D_DEVICE ile zorlanabilir."""
    forced = os.environ.get("BURUN3D_DEVICE")
    if forced:
        return forced
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# KVKK: sunucu yalniz bu makineden erisilebilir
HOST = "127.0.0.1"
PORT = 8000
