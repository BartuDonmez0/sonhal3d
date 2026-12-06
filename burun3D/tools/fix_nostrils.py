"""Var olan oturumlarda burun deligi golgesini uygular (yeni akis bunu zaten yapar). Yalniz doku degisir:
texture.jpg ve model.glb yeniden yazilir, geometri (verts_flame.npy) aynen kullanilir. Ilk calismada orijinal doku
texture_orig.jpg olarak saklanir; tekrar calistirmak sonucu degistirmez (hep orijinalden uretir).

Kullanim: python tools/fix_nostrils.py sessions/kisi1/<zaman> [sessions/kisi2/<zaman> ...]
          python tools/fix_nostrils.py --latest      (her kisinin en son oturumu)
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.config import FLAME_DIR  # noqa: E402
from backend.app.pipeline import export, texture  # noqa: E402
from backend.app.pipeline.flame import find_flame_files, load_masks, load_pickle, load_uv_template  # noqa: E402
from backend.app.pipeline.run import _match_template_faces  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="*")
    ap.add_argument("--latest", action="store_true")
    a = ap.parse_args()
    sess = [Path(s) for s in a.sessions]
    if a.latest:
        for person in sorted((ROOT / "sessions").iterdir()):
            runs = sorted(d for d in person.iterdir() if (d / "verts_flame.npy").exists()) if person.is_dir() else []
            if runs:
                sess.append(runs[-1])
    if not sess:
        ap.error("oturum verin ya da --latest kullanin")

    files = find_flame_files(FLAME_DIR)
    model = load_pickle(files["model"])
    faces = np.asarray(model["f"], np.int64)
    masks = load_masks(files["masks"])
    uvt = _match_template_faces(load_uv_template(files["template"]), faces)
    w = texture.nostril_weights(np.asarray(model["v_template"]), faces, masks["nose"],
                                FLAME_DIR / "cache" / "nostril_w.npz")
    ring = texture.nostril_ring(np.asarray(model["v_template"]), w, masks["nose"])
    for s in sess:
        verts = np.load(s / "verts_flame.npy")
        orig = s / "texture_orig.jpg"
        meta_info = json.loads((s / "meta.json").read_text(encoding="utf-8")).get("info", {}) if (s / "meta.json").exists() else {}
        if not orig.exists() and "nostril_shade_texels" in meta_info.get("texture", {}):
            print(f"{s}: atlandi (golge akista zaten uygulanmis; orijinal doku yok, yeniden calistirin)")
            continue
        if not orig.exists():
            shutil.copy2(s / "texture.jpg", orig)
        tex = cv2.imread(str(orig))
        uv = texture.uv_cache(uvt.vt, uvt.ft, tex.shape[0], FLAME_DIR / "cache" / f"uv_raster_{tex.shape[0]}.npz")
        out, n = texture.shade_nostrils(tex, uv, faces, w, ring)
        cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(s / "texture.jpg"))
        g = export.write_glb(s / "model.glb", verts, faces, uvt.vt, uvt.ft, out)
        meta_p = s / "meta.json"
        if meta_p.exists():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            meta.setdefault("info", {}).setdefault("texture", {})["nostril_shade_texels"] = n
            meta["glb_to_flame"] = g.pop("glb_to_flame")
            meta["glb"] = g
            export.write_json(meta_p, meta)
        print(f"{s}: {n} texel golgelendi")


if __name__ == "__main__":
    main()
