"""Fotograf uzerinde simulasyon icin varliklar.

Her girdi fotografi icin (video kareleri haric):
  photos/<gorunum>.jpg     — EXIF yonu uygulanmis, uzun kenar <= MAX_SIDE
  photos/<gorunum>_bg.jpg  — burun bolgesi doldurulmus (inpaint) arka plan: burun kuculunce acilan pikseller
                             (profilde burun onundeki hava, onden yanak) buradan gelir
ve meta.json'a "photos": [{name, url, bg_url, width, height, f, R, t}] (kamera, hizalanmis model uzayinda).

Tarayicida duzenlenmis model fotograf kamerasindan cizilir; her piksel ORIJINAL kose konumunun fotograftaki
izdusumunden orneklenir (geri esleme). Degismeyen bolgeler piksel piksel fotografin kendisidir.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

log = logging.getLogger("burun3d.photosim")
MAX_SIDE = 1600
PHOTO_VIEWS = ("front", "right45", "left45", "right90", "left90")
# Burun cevresinde model silueti ile kisi maskesi kenari arasi ortalama uzaklik bundan buyukse fotograf
# uzerinde simulasyon o gorunumde guvenilmez (kamera/yaw hatasi): arayuzde gosterilmez.
ALIGN_OK_PX = 5.0

# Doldurma (inpaint) yontemi: varsayilan OpenCV Telea; LaMa yuklenirse onu kullanir (set_inpainter).
_INPAINTER: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None


def set_inpainter(fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]]) -> None:
    global _INPAINTER
    _INPAINTER = fn


def _inpaint(img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, str]:
    if _INPAINTER is not None:
        try:
            return _INPAINTER(img, mask), "lama"
        except Exception as e:  # noqa: BLE001
            log.warning("LaMa doldurma basarisiz, Telea: %s", e)
    return cv2.inpaint(img, mask, 7, cv2.INPAINT_TELEA), "telea"


def strong_region(tools: dict, frac: float = 0.15) -> np.ndarray:
    """Araclarin belirgin hareket ettirdigi koseler (kuyruk/falloff haric). Tum kuyruk dahil edilirse
    doldurma maskesi gozlere tasar ve LaMa kirpik/goz cukurunu bulasik doldurur (45 derecede koyu kama)."""
    out = []
    for tl in tools.values():
        idx = np.asarray(tl.get("idx", []), int)
        if not len(idx):
            continue
        if "d" in tl:
            m = np.linalg.norm(np.asarray(tl["d"], float).reshape(len(idx), -1), axis=1)
        elif "w" in tl:
            m = np.abs(np.asarray(tl["w"], float))
        else:
            out.append(idx)
            continue
        out.append(idx[m >= frac * max(m.max(), 1e-12)])
    return np.unique(np.concatenate(out)) if out else np.zeros(0, int)


_EYE_L = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
_EYE_R = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]


def align_2d(uv_all: np.ndarray, z_all: np.ndarray, faces: np.ndarray, region_idx: np.ndarray,
             person_mask: Optional[np.ndarray], shape: tuple[int, int]) -> tuple[float, np.ndarray, np.ndarray, float, float]:
    """Model dis silueti ile kisi maskesi kenarinin burun cevresindeki uyumu (chamfer, px).

    Kamera fit'i birkac px / derece kayabilir (ozellikle tam olmayan profil). Fotograf uzerinde simulasyonda
    bu, burnun yaninda hayalet kenar ya da tasan model olarak gorunur. Burun bolgesindeki model dis siluet
    pikselleri ile kisi maskesi kenari arasindaki ortalama uzaklik (chamfer) olculur.
    Donus: s, c, d, kalan hata, ilk hata (px; NaN = siluet arka plana karsi degil, olculmedi).
    """
    h, w = shape
    none = (1.0, np.zeros(2), np.zeros(2), float("nan"), float("nan"))
    if person_mask is None:
        return none
    sil = np.zeros((h, w), np.uint8)
    tri = uv_all[faces]
    ok = (z_all[faces] > 0).all(1)
    cv2.fillPoly(sil, [t.astype(np.int32) for t in tri[ok]], 255)
    # yalniz dis siluet (goz/agiz bosluklari ic kenar uretmesin)
    cnts, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    sil = np.zeros_like(sil)
    cv2.drawContours(sil, cnts, -1, 255, thickness=cv2.FILLED)
    reg = np.zeros((h, w), np.uint8)
    pr = uv_all[region_idx][z_all[region_idx] > 0]
    if len(pr) < 3:
        return none
    cv2.fillConvexPoly(reg, cv2.convexHull(pr.astype(np.float32)).astype(np.int32), 255)
    k = max(15, int(round(0.03 * max(h, w))))
    reg = cv2.dilate(reg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    edge = cv2.morphologyEx(sil, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    pm = (person_mask > 0).astype(np.uint8) * 255
    pedge = cv2.morphologyEx(pm, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    # yalniz arka plana karsi olan model kenari (kisi maskesi kenarina yakin olan) kullanilir
    kn = max(8, k // 2)
    near = cv2.dilate(pedge, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kn + 1, 2 * kn + 1)))
    ys, xs = np.nonzero((edge > 0) & (reg > 0) & (near > 0))
    if len(xs) < 40:
        return none
    P = np.stack([xs, ys], 1).astype(np.float32)
    c = pr.mean(0).astype(np.float32)
    dt = cv2.distanceTransform(255 - pedge, cv2.DIST_L2, 3)

    def cost(sv, d):
        Q = (P - c) * sv + c + d
        qi = np.clip(np.round(Q).astype(int), 0, [w - 1, h - 1])
        return float(np.mean(np.minimum(dt[qi[:, 1], qi[:, 0]], 25.0)))

    # Not: kayma/olcek aramasi denendi; burun kenari boyunca kayarak yanlis eslesmeye gidiyordu (Kisi 3'te
    # 18-20 px dikey kayma). Bu yuzden yalniz olculur ve guvenilirlik kapisi olarak kullanilir.
    err = cost(1.0, np.zeros(2))
    log.info("fotograf hizasi (burun siluet chamfer): %.2f px", err)
    return 1.0, c, np.zeros(2), err, err


def region_mask(cam, verts: np.ndarray, region_idx: np.ndarray, scale: float, shape: tuple[int, int],
                person_mask: Optional[np.ndarray], landmarks: Optional[np.ndarray] = None,
                adj=None) -> np.ndarray:
    """Burun araclarinin etki bolgesinin fotograftaki izdusumu (dis bukey ortu, genisletilmis)."""
    h, w = shape
    uv, z = cam.project(verts[region_idx])
    uv = uv[z > 0] * scale
    if adj is not None:
        sv, c, d = adj
        uv = (uv - c) * sv + c + d
    m = np.zeros((h, w), np.uint8)
    if len(uv) < 3:
        return m
    hull = cv2.convexHull(uv.astype(np.float32)).astype(np.int32)
    cv2.fillConvexPoly(m, hull, 255)
    core = m.copy()
    k = max(9, int(round(0.012 * max(h, w))))
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    if landmarks is not None and len(landmarks) >= 468:
        # gorunen goz + kirpik doldurulmasin (LaMa kirpigi silip koyu bulasik birakiyordu); burnun
        # arkasinda kalan goz kosesi (cekirdek ortu icinde) yine doldurulur
        eyes = np.zeros_like(m)
        for ring in (_EYE_L, _EYE_R):
            pts = (np.asarray(landmarks)[ring, :2] * scale).astype(np.int32)
            cv2.fillConvexPoly(eyes, cv2.convexHull(pts), 255)
        ke = max(5, int(round(0.008 * max(h, w))))
        eyes = cv2.dilate(eyes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ke + 1, 4 * ke + 1)))
        m[(eyes > 0) & (core == 0)] = 0
    return m


def write_photo_assets(out_dir: Path, views: list, cams: dict, verts: np.ndarray,
                       region_idx: np.ndarray, faces: Optional[np.ndarray] = None) -> dict:
    pdir = out_dir / "photos"
    pdir.mkdir(parents=True, exist_ok=True)
    items, methods = [], set()
    for v in views:
        if v.name not in PHOTO_VIEWS or v.name not in cams or v.image is None:
            continue
        cam = cams[v.name]
        img = v.image
        h0, w0 = img.shape[:2]
        s = min(1.0, MAX_SIDE / float(max(h0, w0)))
        if s < 1.0:
            img = cv2.resize(img, (int(round(w0 * s)), int(round(h0 * s))), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        pm = None
        if getattr(v, "mask", None) is not None:
            pm = cv2.resize(v.mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        sv, c, d, aerr, aerr0 = 1.0, np.zeros(2), np.zeros(2), float("nan"), float("nan")
        if faces is not None and pm is not None:
            uv_all, z_all = cam.project(verts)
            sv, c, d, aerr, aerr0 = align_2d(uv_all * s, z_all, np.asarray(faces), region_idx, pm, (h, w))
        m = region_mask(cam, verts, region_idx, s, (h, w), pm, getattr(v, "landmarks", None), (sv, c, d))
        bg, how = _inpaint(img, m)
        methods.add(how)
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 94])[1].tofile(str(pdir / f"{v.name}.jpg"))
        cv2.imencode(".jpg", bg, [cv2.IMWRITE_JPEG_QUALITY, 94])[1].tofile(str(pdir / f"{v.name}_bg.jpg"))
        # kisi maskesi: model silueti gercek burundan tasarsa yuzey arka plani orneklemesin (uc/sirt kenar cizgisi)
        if pm is not None:
            # 1-3 px duvar seridi (kenar yumusatmasi) cikarilir: uc kalkinca bu serit beyaz cizgi olarak gerilirdi
            e = max(2, int(round(0.002 * max(h, w))))
            mk = cv2.erode((pm > 0).astype(np.uint8) * 255,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1, 2 * e + 1)))
        else:
            mk = np.full((h, w), 255, np.uint8)
        cv2.imencode(".png", mk)[1].tofile(str(pdir / f"{v.name}_mask.png"))
        # kamera: piksel olcegi s ile kuculur (merkez = goruntu ortasi, camera.py kurali)
        sx, sy = w / float(w0), h / float(h0)
        # 2B hizalama kameraya katlanir: p' = s*(p - c) + c + d  ->  f' = s*f, ofset = (s-1)*(W/2 - c) + d
        off = (sv - 1.0) * (np.array([w, h], np.float32) * 0.5 - c) + d
        items.append({"name": v.name, "url": f"photos/{v.name}.jpg", "bg_url": f"photos/{v.name}_bg.jpg",
                      "mask_url": f"photos/{v.name}_mask.png", "offset": [float(off[0]), float(off[1])],
                      "align_px": None if np.isnan(aerr) else round(aerr, 2),
                      "align_px_before": None if np.isnan(aerr0) else round(aerr0, 2),
                      "reliable": bool(np.isnan(aerr) or aerr <= ALIGN_OK_PX),
                      "width": w, "height": h, "f": float(cam.f) * 0.5 * (sx + sy) * sv,
                      "R": np.asarray(cam.R).tolist(), "t": np.asarray(cam.t).tolist()})
    order = {n: i for i, n in enumerate(PHOTO_VIEWS)}
    items.sort(key=lambda d: order.get(d["name"], 99))
    return {"items": items, "inpaint": sorted(methods)}
