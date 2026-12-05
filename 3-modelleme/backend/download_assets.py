"""Downloads open-source 3D template & MediaPipe landmark assets if missing after a fresh git clone."""
from pathlib import Path
import urllib.request

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

URLS = {
    "head_template.obj": "https://raw.githubusercontent.com/yfeng95/DECA/master/data/head_template.obj",
    "uv_face_mask.png": "https://raw.githubusercontent.com/yfeng95/DECA/master/data/uv_face_mask.png",
    "uv_face_eye_mask.png": "https://raw.githubusercontent.com/yfeng95/DECA/master/data/uv_face_eye_mask.png",
    "landmark_embedding.npy": "https://raw.githubusercontent.com/yfeng95/DECA/master/data/landmark_embedding.npy",
    "mediapipe_landmark_embedding.npz": "https://raw.githubusercontent.com/Kartik-Teotia/STEER/main/steer/flame/mediapipe/mediapipe_landmark_embedding.npz",
    "canonical_face_model.obj": "https://raw.githubusercontent.com/google-ai-edge/mediapipe/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
}


def main() -> None:
    for name, url in URLS.items():
        dest = ASSETS_DIR / name
        if dest.exists() and dest.stat().st_size > 100:
            print(f"[OK] {name}")
            continue
        print(f"[İNDİRİLİYOR] {name} ...")
        urllib.request.urlretrieve(url, str(dest))
    print("Tüm model ve şablon varlıkları hazır.")


if __name__ == "__main__":
    main()
