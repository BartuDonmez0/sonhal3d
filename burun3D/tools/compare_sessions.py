"""Oturumlarin dogrulama metriklerini yan yana yazar (kalite degisikliklerini olcmek icin).
Kullanim: python tools/compare_sessions.py sessions/kisi1/A sessions/kisi1/B ...
"""
import json
import sys
from pathlib import Path

KEYS = ("lmk_rms_px", "lmk_nose_rms_px", "sil_iou", "head_iou", "ssim_face", "nose_contour_mm")


def row(s):
    m = json.loads((Path(s) / "validation" / "metrics.json").read_text())
    meta = json.loads((Path(s) / "meta.json").read_text())
    out = {}
    for k in KEYS:
        vals = [v[k] for n, v in m["views"].items() if isinstance(v, dict) and v.get(k) is not None and not n.startswith("video")]
        out[k] = round(sum(vals) / len(vals), 3) if vals else None
    out["n_views"] = len(m["views"])
    out["vggt"] = meta["info"].get("vggt", {}).get("rms_mm")
    out["cov"] = meta["info"].get("texture", {}).get("coverage")
    return out


for s in sys.argv[1:]:
    print(s.split("sessions/")[-1], row(s))
