"""Oturumun modelini 6 aciden (on, sol/sag profil, arka, ust, sag 45) render eder -> tek PNG (gorsel kontrol).

Kullanim: python tools/render_session.py sessions/kisi1/<zaman> [--out x.jpg] [--labels]
--labels: FLAME bolgeleri (sac derisi sari, ten yesil, boyun mavi, kulak mor) dokunun ustune bindirilir.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.config import FLAME_DIR  # noqa: E402
from backend.app.pipeline.camera import Camera, init_rotation  # noqa: E402
from backend.app.pipeline.flame import find_flame_files, load_masks, load_pickle, load_uv_template  # noqa: E402
from backend.app.pipeline.render import render  # noqa: E402

VIEWS = {"on": (0, 0), "sol90": (-90, 0), "sag90": (90, 0), "arka": (180, 0), "ust": (0, -70), "sag45": (45, 10)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--out", default=None)
    ap.add_argument("--labels", action="store_true")
    ap.add_argument("--size", type=int, default=520)
    a = ap.parse_args()
    s = Path(a.session)
    files = find_flame_files(FLAME_DIR)
    faces = np.asarray(load_pickle(files["model"])["f"], np.int64)
    uvt = load_uv_template(files["template"])
    verts = np.load(s / "verts_flame.npy")
    tex = cv2.imread(str(s / "texture.jpg"))
    if a.labels:
        m = load_masks(files["masks"])
        lab = np.zeros(len(verts), np.int32)
        pal = np.array([[90, 90, 90], [255, 0, 0], [0, 255, 255], [0, 200, 0], [255, 0, 255]], np.uint8)
        for k, i in (("neck", 1), ("scalp", 2), ("face", 3), ("left_ear", 4), ("right_ear", 4)):
            lab[m[k]] = i
        vc = pal[lab].astype(np.float32)
        S = tex.shape[0]
        # kose rengini UV'ye bas: ucgen basina (kaba, yeterli)
        img = np.zeros_like(tex)
        for f, t in zip(faces, uvt.ft):
            pts = (np.stack([uvt.vt[t][:, 0] * S, (1 - uvt.vt[t][:, 1]) * S], 1)).astype(np.int32)
            cv2.fillConvexPoly(img, pts, vc[f].mean(0).tolist())
        tex = cv2.addWeighted(tex, 0.55, img, 0.45, 0)
    # FLAME: y yukari, z ileri (burun +z) varsayimi; merkez = kafa merkezi
    c = (verts.min(0) + verts.max(0)) / 2
    tiles = []
    for name, (yaw, pitch) in VIEWS.items():
        R = init_rotation(yaw, pitch)
        d = 1.2
        f = a.size * d / 0.34
        t = -R @ c + np.array([0, 0, d])
        cam = Camera(R, t, f, a.size, a.size, name)
        img = render(verts, faces, uvt.vt, uvt.ft, tex, cam, bg=245, shade=0.2)
        cv2.putText(img, name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
        tiles.append(img)
    out = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    p = a.out or str(s / ("render_labels.jpg" if a.labels else "render6.jpg"))
    cv2.imwrite(p, out)
    print(p)


if __name__ == "__main__":
    main()
