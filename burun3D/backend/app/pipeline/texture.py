"""Cok acili UV dokusu (kisinin kendi fotograflarindan), torch ile GPU'da.

UV texel -> 3D nokta -> her goruntuye izdusum (orijinal cozunurluk, bilinear); z-buffer gorunurlugu (1,5 mm);
siyirma acisi (cos < 0,3) ve siluet kenari dislanir; segmentasyon maskesi 5 px asindirilir (arka plan sizmasi yok);
fotograflar arasi renk esitleme (ortusme bolgesinde kanal ortalama/std); her texel icin EN IYI goruntu secilir ve
Laplacian piramidi (Burt-Adelson cok bantli) ile harmanlanir: ayrinti tek goruntuden, dikis alcak frekansta yumusar
(ortalama alma yok -> bulaniklik ve hayalet kulak yok). Bosluklar: sac derisinde sac rengi, digerlerinde ten rengi.
FLAME albedo/doku uzayi KULLANILMAZ (NC lisans).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .camera import Camera
from .raster import rasterize, rasterize_uv

ZBUF_SIDE = int(__import__("os").environ.get("BURUN3D_ZBUF", 2048))   # gorunurluk derinlik haritasi (hiz puani yok: 1024 -> 2048)
COS_POW = 4.0
DEPTH_TOL = 0.004       # m, genel (kavisli boyunda 1,5 mm gorunurlugu ucgen ucgen kesip yama birakti)
DEPTH_TOL_HARD = 0.0015 # m, kulak + sac derisi (4 mm'de kulak arkasi 'hayalet kulak' aliyordu)
FACE_SOFT_POW = 2.0     # yuz bolgesi harmanlama agirligi W^p (eski ortalama ile ayni keskinlik)
LOCAL_COLOR_RES = 48    # video yerel renk duzeltme haritasi cozunurlugu (alcak frekans)
COS_MIN = 0.3           # siyirma acisi: bundan kucuk texeller dislanir
MASK_ERODE_FRAC = 0.006   # segmentasyon maskesi asindirma (uzun kenarin orani; 4032 px -> 24 px; yaka sizmasi)
EDGE_FEATHER_PX = 12.0  # (ZBUF_SIDE olceginde) siluet kenarindan bu kadar iceride tam agirlik
COS_MIN_EAR_BACK = 0.75   # kulak arkasi halkasi icin siyirma esigi
HAIR_PATCH_FRAC = 1 / 16   # gorulmeyen sac icin desen yamasi (UV kenarinin orani)
COLOR_SHIFT_MAX = 12.0     # fotograflar arasi renk esitlemede en fazla kanal kaymasi (0-255); video kareleri haric


def hair_prior(verts: np.ndarray, masks: dict) -> np.ndarray:
    """Kose basina 0..1: gorulmeyen bolge SAC mi (1) TEN mi (0). FLAME 'scalp' maskesi enseye ve boyun arkasina
    kadar iner; orada sac boyamak Kisi 1'de kahverengi boyun yapti. Sac tabani ~ kulak memesi yuksekligi:
    kulak yuksekliginin %20'sinden %50'sine yumusak gecis (FLAME y yukari). Yuz ve kulak hep 0."""
    from ..nose.regions import smoothstep

    p = np.zeros(len(verts), np.float32)
    if "scalp" not in masks:
        return p
    ears = [masks[k] for k in ("left_ear", "right_ear") if k in masks]
    sc = np.asarray(masks["scalp"])
    if ears:
        ey = verts[np.concatenate(ears), 1]
        lo, hi = float(ey.min()), float(ey.max())
        h = max(hi - lo, 1e-3)
        p[sc] = smoothstep((verts[sc, 1] - (lo + 0.2 * h)) / (0.3 * h))
    else:
        p[sc] = 1.0
    for k in ("face", "left_ear", "right_ear", "nose"):
        if k in masks:
            p[masks[k]] = 0.0
    return p


def _hair_detail(tex: np.ndarray, good: np.ndarray, frac: float = HAIR_PATCH_FRAC):
    """Gozlenen sacin en temiz kare yamasi -> aynalanarak dosenmis yuksek frekans deseni (S,S,3) float32 veya None.
    Gorulmeyen kafa ustu/arkasi duz tek renk kalmasin (gercek tel deseni, kisinin kendi sacindan)."""
    S = tex.shape[0]
    best = None
    for f in (frac, frac * 0.75, frac * 0.5):     # once buyuk ve temiz yama; yoksa kucult
        P = max(16, int(S * f))
        g = cv2.blur(good.astype(np.float32), (P, P))
        h0 = P // 2
        g[:h0] = 0; g[-h0:] = 0; g[:, :h0] = 0; g[:, -h0:] = 0
        y, x = np.unravel_index(int(np.argmax(g)), g.shape)
        if best is None or g[y, x] > best[0] + 0.05:
            best = (float(g[y, x]), P, y, x)
        if g[y, x] >= 0.95:
            break
    score, P, y, x = best
    if score < 0.6:
        return None, score
    h0 = P // 2
    sl = (slice(y - h0, y - h0 + P), slice(x - h0, x - h0 + P))
    patch = tex[sl].astype(np.float32)
    pm = cv2.erode(good[sl].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)

    sig = P / 8
    # yamanin kendi yuksek frekansi (maskeli bulanik: kulak deligi/arka plan tabana karismasin)
    low = cv2.GaussianBlur(patch * pm[..., None], (0, 0), sig) / np.maximum(cv2.GaussianBlur(pm, (0, 0), sig), 1e-3)[..., None]
    dp = (patch - low) * cv2.GaussianBlur(pm, (0, 0), 2)[..., None]
    # ortusen, rastgele kaydirilmis kopyalar, Hann penceresiyle ust uste: aynali dosemedeki
    # simetri izleri olmasin. Varyans korunur: toplam / sqrt(sum w^2).
    rng = np.random.default_rng(0)
    hw = np.hanning(P + 2)[1:-1].astype(np.float32)
    win = np.outer(hw, hw)
    pad = P
    acc = np.zeros((S + 3 * pad, S + 3 * pad, 3), np.float32)   # son kopya + rastgele kayma tasmasin
    w2 = np.full((S + 3 * pad, S + 3 * pad), 1e-6, np.float32)
    st = max(4, P // 3)
    for yy in range(0, S + pad, st):
        for xx in range(0, S + pad, st):
            q = dp   # donme/ayna yok: tel yonu korunur (donme kafes, ayna X deseni yapiyordu); rastgele kayma yeter
            oy, ox = yy + int(rng.integers(st)), xx + int(rng.integers(st))
            acc[oy:oy + P, ox:ox + P] += q * win[..., None]
            w2[oy:oy + P, ox:ox + P] += win * win
    det = (acc / np.sqrt(w2)[..., None])[pad:pad + S, pad:pad + S]
    # Hann toplamlarinin olcegi: tek kopya genligine geri cek
    det *= float(np.sqrt((win ** 2).mean()) / max(np.sqrt((win ** 2).mean()), 1e-6))
    return np.clip(det, -70, 70), score


NOSTRIL_RAY_LEN = 0.010      # m: ortam kapanmasi isin boyu (dudak/yanak kivrimi karismasin, delik borusu kapali kalsin)
NOSTRIL_DARK_BGR = (0.86, 0.84, 0.76)   # tam kapali texelde kanal basina karartma (kirmizi biraz kalir: sicak golge)


def _ambient_occlusion(V: np.ndarray, F: np.ndarray, idx: np.ndarray, center: np.ndarray,
                       rays: int = 128, ray_len: float = NOSTRIL_RAY_LEN, radius: float = 0.05) -> np.ndarray:
    """Secilen koselerde yarim kure isinlarinin kacinin ray_len icinde yuzeye CARPMADAN kactigi (0..1)."""
    tri = V[F]
    T = tri[np.linalg.norm(tri.mean(1) - center, axis=1) < radius]
    e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    vn = _vertex_normals(V, F)
    rng = np.random.default_rng(0)
    u1, u2 = rng.random(rays), rng.random(rays)
    loc = np.stack([np.sqrt(u1) * np.cos(2 * np.pi * u2), np.sqrt(u1) * np.sin(2 * np.pi * u2), np.sqrt(1 - u1)], 1)
    out = np.ones(len(idx))
    for j, i in enumerate(idx):
        n = vn[i]
        a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
        t1 = np.cross(n, a); t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1)
        D = loc[:, :1] * t1 + loc[:, 1:2] * t2 + loc[:, 2:] * n
        s = V[i] + n * 1e-5 - T[:, 0]
        p = np.cross(D[:, None], e2[None])
        det = (e1[None] * p).sum(-1)
        inv = 1 / np.where(np.abs(det) < 1e-14, 1e-14, det)
        uu = (s[None] * p).sum(-1) * inv
        q = np.cross(s, e1)
        vv = (D[:, None] * q[None]).sum(-1) * inv
        tt = (e2 * q).sum(-1)[None] * inv
        hit = (uu >= 0) & (vv >= 0) & (uu + vv <= 1) & (tt > 2e-5) & (tt < ray_len)
        out[j] = 1 - hit.any(1).mean()
    return out


def nostril_weights(template_v: np.ndarray, faces: np.ndarray, nose_idx: np.ndarray,
                    cache_path: Optional[Path] = None) -> np.ndarray:
    """Kose basina 0..1 burun deligi boslugu agirligi. Delik ici hicbir fotografta gorunmez; dolgu acik ten rengi
    kalip 'ici bos boru' gibi duruyordu. FLAME topolojisi sabit: sablon uzerinde ortam kapanmasi (AO) ile bir kez
    hesaplanir, onbellege yazilir. Kenarda yumusak gecis (komsu ortalamasi)."""
    import hashlib

    import scipy.sparse as sp
    from scipy.spatial import cKDTree

    key = hashlib.sha1(np.ascontiguousarray(template_v, np.float32).tobytes()
                       + np.ascontiguousarray(nose_idx, np.int64).tobytes()).hexdigest()[:16]
    if cache_path is not None and cache_path.exists():
        d = np.load(cache_path)
        if str(d["key"]) == key and len(d["w"]) == len(template_v):
            return d["w"].astype(np.float32)
    V = np.asarray(template_v, np.float64)
    nose_idx = np.asarray(nose_idx, np.int64)
    dist, _ = cKDTree(V[nose_idx]).query(V)
    cand = np.flatnonzero(dist < 0.006)
    ao = np.ones(len(V))
    ao[cand] = _ambient_occlusion(V, faces, cand, V[nose_idx].mean(0))
    x = np.clip((0.72 - ao) / 0.55, 0, 1)
    w = x * x * (3 - 2 * x)
    E = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    E = np.concatenate([E, E[:, ::-1]])
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(len(V), len(V))).tocsr()
    A.data[:] = 1
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    for _ in range(3):
        w = 0.5 * w + 0.5 * (A @ w) / deg
    w = np.clip(w * 1.25, 0, 1).astype(np.float32)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, w=w, key=key)
    return w


NOSTRIL_RING_MM = 6.0         # delik agzinin cevresinde koyu leke temizleme halkasi (yalniz burun maskesi: biyik haric)


def nostril_ring(template_v: np.ndarray, w_vert: np.ndarray, nose_idx: np.ndarray) -> np.ndarray:
    """Delik agzi cevresindeki burun derisi (kolumella yanlari, kanat alti, agiz kenari) 0..1."""
    from scipy.spatial import cKDTree

    cav = np.flatnonzero(w_vert > 0.5)
    r = np.zeros(len(w_vert), np.float32)
    if not len(cav):
        return r
    nose_idx = np.asarray(nose_idx, np.int64)
    d, _ = cKDTree(template_v[cav]).query(template_v[nose_idx])
    x = np.clip(1.5 - d / (NOSTRIL_RING_MM * 0.001) * 1.5, 0, 1)   # ilk 2 mm tam, 6 mm'de sifir
    r[nose_idx] = (x * x * (3 - 2 * x)) * np.clip((0.8 - w_vert[nose_idx]) / 0.4, 0, 1)
    return r


def shade_nostrils(tex: np.ndarray, uv: "UVCache", faces: np.ndarray, w_vert: np.ndarray,
                   ring_vert: Optional[np.ndarray] = None) -> tuple[np.ndarray, int]:
    """Dokuda burun deligi boslugunu kisinin kendi ten renginden sicak, derinlige gore koyulasan golgeye cevirir.
    ring_vert (nostril_ring) verilirse delik agzi cevresindeki deride koyu lekeler (on fotodaki gercek delik golgesi, model deligi
    biraz farkli yerde oldugu icin kolumella yanina / kanat altina dusuyordu) cevre ten rengiyle temizlenir.
    Yalniz doku degisir; geometri dokunulmaz. Donus: (doku, etkilenen texel sayisi)."""
    S = uv.size
    if tex.shape[0] != S:
        raise ValueError("doku ve UV onbellegi boyutu farkli")
    valid = uv.face_id >= 0
    fv = faces[uv.face_id[valid]]

    def to_tex(wv):
        t = np.zeros((S, S), np.float32)
        t[valid] = (wv[fv] * uv.bary[valid]).sum(1)
        # ada kenarindaki bos texeller de (bilinear ornekleme dikiste acik cizgi birakmasin)
        return np.where(valid, t, cv2.dilate(t, np.ones((5, 5), np.uint8)))

    out = tex.astype(np.float32)
    if ring_vert is not None:
        rt = to_tex(ring_vert)
        ring = rt > 0.2
        if ring.sum() > 200:
            L = cv2.cvtColor(tex, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
            thr = np.percentile(L[ring], 40)
            good = (ring & (L >= thr)).astype(np.float32)
            sig = max(2.0, S / 256)
            den = cv2.GaussianBlur(good, (0, 0), sig)
            ref = cv2.GaussianBlur(out * good[..., None], (0, 0), sig) / np.maximum(den, 1e-4)[..., None]
            Lref = cv2.GaussianBlur(L * good, (0, 0), sig) / np.maximum(den, 1e-4)
            fallback = np.median(out[ring & (L >= thr)], 0)
            ok = (den > 0.05)[..., None]
            ref = np.where(ok, ref, fallback)
            Lref = np.where(den > 0.05, Lref, float(np.median(L[ring & (L >= thr)])))
            d = np.clip((Lref - L - 12) / 30, 0, 1) * np.clip(rt, 0, 1)
            out = out + (ref - out) * d[..., None]
    wt = to_tex(w_vert)
    mult = 1 - wt[..., None] * np.array(NOSTRIL_DARK_BGR, np.float32)
    out = np.clip(out * mult, 0, 255).astype(np.uint8)
    return out, int((wt > 0.05).sum())


@dataclass
class TexView:
    name: str
    image: np.ndarray            # BGR uint8
    camera: Camera
    valid_mask: Optional[np.ndarray] = None   # (H,W) uint8: renk alinabilir pikseller (segmentasyon)
    bias: float = 1.0            # on goruntu biraz tercih edilir
    hair_mask: Optional[np.ndarray] = None    # (H,W) uint8: segmentasyon sac sinifi (sac rengi/deseni olcumu)


@dataclass
class UVCache:
    size: int
    face_id: np.ndarray   # (size,size)
    bary: np.ndarray      # (size,size,3)


def _uv_hash(vt: np.ndarray, ft: np.ndarray) -> str:
    import hashlib

    return hashlib.sha1(np.ascontiguousarray(vt, np.float32).tobytes() + np.ascontiguousarray(ft, np.int64).tobytes()).hexdigest()[:16]


def uv_cache(vt: np.ndarray, ft: np.ndarray, size: int, cache_path: Optional[Path] = None) -> UVCache:
    h = _uv_hash(vt, ft)
    if cache_path is not None and cache_path.exists():
        d = np.load(cache_path)
        if int(d["size"]) == size and d["face_id"].shape == (size, size) and str(d.get("uv_hash", "")) == h:
            return UVCache(size, d["face_id"], d["bary"])
    face_id, bary = rasterize_uv(vt, ft, size)
    face_id = face_id.astype(np.int32)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, size=size, face_id=face_id, bary=bary, uv_hash=h)
    return UVCache(size, face_id, bary)


def _vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    t = V[F]
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def _to_lab(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)


def _from_lab(lab: np.ndarray) -> np.ndarray:
    lab = np.clip(lab, 0, 255).astype(np.uint8).reshape(-1, 1, 3)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR).reshape(-1, 3).astype(np.float32)


def push_pull(img: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Agirlikli bosluk doldurma (piramit). img (H,W,C) float, w (H,W) 0..1."""
    levels = []
    cur_i, cur_w = img * w[..., None], w.copy()
    while min(cur_w.shape) > 4:
        levels.append((cur_i, cur_w))
        h, wd = cur_w.shape
        cur_i = cv2.resize(cur_i, (wd // 2, h // 2), interpolation=cv2.INTER_AREA)
        cur_w = cv2.resize(cur_w, (wd // 2, h // 2), interpolation=cv2.INTER_AREA)
    filled = cur_i / np.maximum(cur_w[..., None], 1e-8)
    if (cur_w <= 1e-8).all():
        filled[:] = img.reshape(-1, img.shape[2]).mean(0)
    for li, lw in reversed(levels):
        up = cv2.resize(filled, (lw.shape[1], lw.shape[0]), interpolation=cv2.INTER_LINEAR)
        a = np.clip(lw, 0, 1)[..., None]
        filled = li / np.maximum(lw[..., None], 1e-8) * a + up * (1 - a)
    return filled


def _tdev():
    import torch

    return torch, torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _down(x):
    import torch.nn.functional as F

    return F.avg_pool2d(x, 2, ceil_mode=True)


def _up(x, shape):
    import torch.nn.functional as F

    return F.interpolate(x, size=shape, mode="bilinear", align_corners=False)


def push_pull_t(img, w):
    """Agirlikli bosluk doldurma (torch). img (B,C,H,W), w (B,1,H,W) 0..1."""
    levels = []
    ci, cw = img * w, w
    while min(cw.shape[-2:]) > 4:
        levels.append((ci, cw))
        ci, cw = _down(ci), _down(cw)
    filled = ci / cw.clamp(min=1e-8)
    for li, lw in reversed(levels):
        up = _up(filled, lw.shape[-2:])
        a = lw.clamp(0, 1)
        filled = li / lw.clamp(min=1e-8) * a + up * (1 - a)
    return filled


def multiband(imgs, masks, n_levels: int = 6):
    """Burt-Adelson: imgs (K,3,H,W) (bosluklari dolu), masks (K,1,H,W) toplami 1 (kazanan maskeleri)."""
    out = None
    gi, gm = imgs, masks
    lap_bands = []
    for _ in range(n_levels):
        nxt = _down(gi)
        lap_bands.append((gi - _up(nxt, gi.shape[-2:]), gm))
        gi, gm = nxt, _down(gm)
    base = (gi * gm).sum(0, keepdim=True) / gm.sum(0, keepdim=True).clamp(min=1e-6)
    out = base
    for lap, m in reversed(lap_bands):
        band = (lap * m).sum(0, keepdim=True) / m.sum(0, keepdim=True).clamp(min=1e-6)
        out = _up(out, lap.shape[-2:]) + band
    return out[0]


def bake_texture(verts: np.ndarray, faces: np.ndarray, uv: UVCache, views: list[TexView],
                 ref_view: str = "front", skin_region: Optional[np.ndarray] = None,
                 hair_region: Optional[np.ndarray] = None, hard_region: Optional[np.ndarray] = None,
                 hair_prior: Optional[np.ndarray] = None, ear_regions: Optional[list] = None,
                 ear_back: Optional[np.ndarray] = None,
                 detail_regions: Optional[dict[str, np.ndarray]] = None,
                 ear_layout: Optional[dict] = None) -> tuple[np.ndarray, dict]:
    """Donus: doku (size,size,3) BGR uint8, istatistikler. Kose maskeleri (bool): skin_region (ten rengi),
    hair_region (sac rengi dolgu), hard_region (yalniz en iyi goruntu: kulak + sac derisi)."""
    torch, dev = _tdev()
    import torch.nn.functional as F

    t0 = time.perf_counter()
    size = uv.size
    valid = uv.face_id >= 0
    vidx = torch.tensor(np.flatnonzero(valid), device=dev)
    fid = torch.tensor(uv.face_id[valid], device=dev, dtype=torch.long)
    b = torch.tensor(uv.bary[valid], device=dev, dtype=torch.float32)
    Ft = torch.tensor(faces, device=dev, dtype=torch.long)
    Vt = torch.tensor(verts, device=dev, dtype=torch.float32)
    tri = Ft[fid]
    P = (Vt[tri] * b[:, :, None]).sum(1)
    vn = torch.tensor(_vertex_normals(verts, faces), device=dev, dtype=torch.float32)
    N = F.normalize((vn[tri] * b[:, :, None]).sum(1), dim=1)
    face_tex = None
    if skin_region is not None:
        face_tex = torch.tensor(skin_region, device=dev)[tri].all(1)
    hair_tex = torch.tensor(hair_region, device=dev)[tri].all(1) if hair_region is not None else None
    hard_tex = torch.tensor(hard_region, device=dev)[tri].any(1) if hard_region is not None else None

    hp_tex = None
    if hair_prior is not None:
        hp_tex = (torch.tensor(np.asarray(hair_prior, np.float32), device=dev)[tri] * b).sum(1)
    eb_tex = torch.tensor(np.asarray(ear_back, bool), device=dev)[tri].any(1) if ear_back is not None else None
    tol = torch.full((len(b),), DEPTH_TOL, device=dev)
    if hard_tex is not None:
        tol[hard_tex] = DEPTH_TOL_HARD
    protected_tex = None
    if detail_regions:
        pr = np.logical_or.reduce([np.asarray(region, bool) for region in detail_regions.values()])
        protected_tex = (torch.tensor(pr, device=dev)[tri].float()*b).sum(1) > 0.05
    all_ear_tex = None
    if ear_layout and ear_regions:
        er = np.logical_or.reduce([np.asarray(region, bool) for region in ear_regions])
        all_ear_tex = (torch.tensor(er, device=dev)[tri].float()*b).sum(1) > 0.5
    names, cols, wts, hairs, stats = [], [], [], [], {}
    for v in views:
        cam = v.camera
        H, W = v.image.shape[:2]
        s = ZBUF_SIDE / max(H, W)
        Hs, Ws = int(round(H * s)), int(round(W * s))
        p_full, z_v = cam.project(verts)
        _, _, zbuf = rasterize(p_full * s, z_v, faces, Hs, Ws)
        cover = np.isfinite(zbuf).astype(np.uint8)
        edge_dt = torch.tensor(cv2.distanceTransform(cover, cv2.DIST_L2, 3), device=dev)
        zbuf_t = torch.tensor(np.where(np.isfinite(zbuf), zbuf, 1e9), device=dev, dtype=torch.float32)
        R = torch.tensor(cam.R, device=dev, dtype=torch.float32)
        tc = torch.tensor(cam.t, device=dev, dtype=torch.float32)
        Xc = P @ R.T + tc
        z = Xc[:, 2]
        uvp = cam.f * Xc[:, :2] / z.clamp(min=1e-6)[:, None] + torch.tensor(cam.center, device=dev, dtype=torch.float32)
        xi = (uvp[:, 0] * s).round().long().clamp(0, Ws - 1)
        yi = (uvp[:, 1] * s).round().long().clamp(0, Hs - 1)
        inside = (uvp[:, 0] >= 0) & (uvp[:, 0] <= W - 1) & (uvp[:, 1] >= 0) & (uvp[:, 1] <= H - 1)
        visible = inside & (z <= zbuf_t[yi, xi] + tol)
        to_cam = F.normalize(torch.tensor(cam.position(), device=dev, dtype=torch.float32)[None] - P, dim=1)
        cos = (N * to_cam).sum(1)
        w = torch.where(cos >= COS_MIN, cos.clamp(0, 1) ** COS_POW, torch.zeros_like(cos))
        if eb_tex is not None:
            # kulak arkasi: yalniz neredeyse dik bakis. Egik bakista one cikik gercek kulak, modelin kulak arkasi
            # derisine dusup pembe leke birakiyordu (Kisi 3 sag, 54 derecelik foto)
            w = torch.where(eb_tex & (cos < COS_MIN_EAR_BACK), torch.zeros_like(w), w)
        w = w * visible * (edge_dt[yi, xi] / (EDGE_FEATHER_PX * ZBUF_SIDE / 1024)).clamp(0, 1) * v.bias
        # An observed ear must project only onto ear mesh, not a second copy
        # on cheek/scalp when template ear position differs from the photo.
        sampling_uv = uvp.clone()
        observed_weight = w.clone()
        source_parts = (ear_layout or {}).get(v.name, {})
        observed_ears = source_parts.get("_source_mask")
        for side, layout in source_parts.items():
            if side.startswith("_"):continue
            region = np.zeros(len(verts), bool)
            region[layout["vertices"]] = True
            et = (torch.tensor(region, device=dev)[tri].float() * b).sum(1) > 0.5
            source_ear = cv2.resize(layout["source_mask"].astype(np.uint8), (Ws, Hs), interpolation=cv2.INTER_NEAREST)
            source_ear = cv2.dilate(source_ear, np.ones((21, 21), np.uint8))
            origin = torch.tensor(layout["origin"], device=dev, dtype=torch.float32)
            source_origin = torch.tensor(layout["source_origin"], device=dev, dtype=torch.float32)
            scale_ear = torch.tensor(layout["scale"], device=dev, dtype=torch.float32)
            # Register the surrounding skin continuously too; moving only the
            # ear samples leaves the old ear projected onto neighbouring skin.
            from scipy.spatial import cKDTree
            distance = cKDTree(verts[layout["vertices"]]).query(verts)[0]
            blend = np.clip(1-distance/.035, 0, 1)
            blend = blend*blend*(3-2*blend)
            bt = (torch.tensor(blend, device=dev, dtype=torch.float32)[tri]*b).sum(1)
            if protected_tex is not None:bt = bt.masked_fill(protected_tex, 0)
            mapped = (uvp-origin)*scale_ear+source_origin
            model_size = torch.tensor(layout["source_size"] / layout["scale"], device=dev, dtype=torch.float32)
            source_size = torch.tensor(layout["source_size"], device=dev, dtype=torch.float32)
            shift = source_origin + source_size*.5 - (origin + model_size*.5)
            sampling_uv += bt[:,None]*shift
            sampling_uv[et] = mapped[et]
            ex = (sampling_uv[:, 0] * s).round().long().clamp(0, Ws-1)
            ey = (sampling_uv[:, 1] * s).round().long().clamp(0, Hs-1)
            w = w.masked_fill(et & ~torch.tensor(source_ear, device=dev)[ey, ex].bool(), 0)
        if observed_ears is not None and all_ear_tex is not None:
            observed = cv2.resize(observed_ears.astype(np.uint8), (Ws, Hs), interpolation=cv2.INTER_NEAREST)
            observed = cv2.dilate(observed, np.ones((7,7), np.uint8))
            sx = (sampling_uv[:,0]*s).round().long().clamp(0,Ws-1)
            sy = (sampling_uv[:,1]*s).round().long().clamp(0,Hs-1)
            missing_surface = torch.tensor(observed, device=dev)[sy,sx].bool() & ~all_ear_tex
            fill_weight = observed_weight * (0.05 if "_filled_image" in source_parts else 0.)
            w = torch.where(missing_surface, torch.minimum(w,fill_weight), w)
        sampling_inside = ((sampling_uv[:, 0] >= 0) & (sampling_uv[:, 0] <= W-1)
                           & (sampling_uv[:, 1] >= 0) & (sampling_uv[:, 1] <= H-1))
        w *= sampling_inside
        # orijinal cozunurlukte bilinear ornekleme (grid_sample)
        img_t = torch.tensor(v.image, device=dev).permute(2, 0, 1)[None].float()
        grid = torch.stack([sampling_uv[:, 0] / (W - 1) * 2 - 1, sampling_uv[:, 1] / (H - 1) * 2 - 1], 1)[None, None]
        col = F.grid_sample(img_t, grid, mode="bilinear", align_corners=True)[0, :, 0].T     # (M,3)
        if "_filled_image" in source_parts and all_ear_tex is not None:
            clean_t = torch.tensor(source_parts["_filled_image"], device=dev).permute(2,0,1)[None].float()
            clean_col = F.grid_sample(clean_t, grid, mode="bilinear", align_corners=True)[0,:,0].T
            col = torch.where(all_ear_tex[:,None], col, clean_col)
            del clean_t, clean_col
        if v.valid_mask is not None:
            k = max(3, int(round(MASK_ERODE_FRAC * max(H, W))) * 2 + 1)
            em = cv2.erode(v.valid_mask.astype(np.uint8), np.ones((k, k), np.uint8))
            em_t = torch.tensor(em, device=dev).float()[None, None]
            mv = F.grid_sample(em_t, grid, mode="nearest", align_corners=True)[0, 0, 0]
            w = w * (mv > 0.5)
        if hp_tex is not None:
            # sac bolgesinde ten/sac olamayacak renk (yesil/mavi/doygun kirmizi: arka plan, kamera kaymasi -
            # Kisi 3 sag profil kulak arkasi) o goruntuden alinmaz
            lab = torch.tensor(cv2.cvtColor(np.clip(col.detach().cpu().numpy(), 0, 255).astype(np.uint8)[None], cv2.COLOR_BGR2LAB)[0],
                               device=dev, dtype=torch.float32) - torch.tensor([0., 128., 128.], device=dev)
            bad = (hp_tex > 0.3) & ((lab[:, 1] < -4) | (lab[:, 2] < -6) | (lab[:, 1] > 30))
            w = w * (~bad)
        if v.hair_mask is not None:
            hm_t = torch.tensor(v.hair_mask.astype(np.float32), device=dev)[None, None]
            hairs.append(F.grid_sample(hm_t, grid, mode="nearest", align_corners=True)[0, 0, 0])
        else:
            hairs.append(None)
        names.append(v.name); cols.append(col); wts.append(w)
        stats[v.name] = {"texels": int((w > 0.05).sum())}
    Wst = torch.stack(wts, 1)                                     # (M,K)
    Cst = torch.stack(cols, 1)                                    # (M,K,3)

    # ---- fotograflar arasi renk esitleme (referans: on foto), ortusme bolgesinde kanal ortalama/std
    ref = names.index(ref_view) if ref_view in names else int(Wst.sum(0).argmax())
    for k, n in enumerate(names):
        if k == ref:
            continue
        ov = (Wst[:, ref] > 0.15) & (Wst[:, k] > 0.15)
        if int(ov.sum()) < 500:
            stats[n]["color_match"] = "ortusme yok"
            continue
        a, c = Cst[ov, ref], Cst[ov, k]
        gain = (a.std(0) / c.std(0).clamp(min=1e-3)).clamp(0.7, 1.4)
        shift = a.mean(0) - c.mean(0)
        if not n.startswith("video"):
            # kisi bas cevirirken isik yonu degisir: on fotoda golgede kalan yanak ortusme bolgesinde, yan fotoyu
            # butunuyle karartiyordu (m-4 sol taraf -40..-60 seviye). Fotolar ayni cekimden: kaymayi sinirla.
            shift = shift.clamp(-COLOR_SHIFT_MAX, COLOR_SHIFT_MAX)
            gain = gain.clamp(0.85, 1.15)
        Cst[:, k] = ((Cst[:, k] - c.mean(0)) * gain + c.mean(0) + shift).clamp(0, 255)
        stats[n]["color_match"] = {"dB_G_R": [round(float(x), 1) for x in (a.mean(0) - c.mean(0))]}

    # ---- video karelerinde YEREL renk duzeltmesi: fotograf uzlasisina gore alcak frekansli fark haritasi
    #      (kucuk kare, UV'de push-pull ile yayilir). Kisi 1: video0 boyunda tek goren kareydi, koyu yama birakti.
    S = size
    photo = [k for k, n in enumerate(names) if not n.startswith("video")]
    if photo and len(photo) < len(names):
        pw = Wst[:, photo] ** 2
        pc = (Cst[:, photo] * pw[:, :, None]).sum(1) / pw.sum(1, keepdim=True).clamp(min=1e-12)
        pv = Wst[:, photo].max(1).values > 0.15
        LR = LOCAL_COLOR_RES
        for k, n in enumerate(names):
            if k in photo:
                continue
            ov = pv & (Wst[:, k] > 0.05)
            if int(ov.sum()) < 500:
                continue
            d = torch.zeros(3, S * S, device=dev); m = torch.zeros(1, S * S, device=dev)
            d[:, vidx[ov]] = (pc[ov] - Cst[ov, k]).T
            m[0, vidx[ov]] = 1.0
            d = F.adaptive_avg_pool2d(d.view(1, 3, S, S), LR); m = F.adaptive_avg_pool2d(m.view(1, 1, S, S), LR)
            off = push_pull_t(d / m.clamp(min=1e-6), (m > 1e-3).float())
            off = _up(off, (S, S)).view(3, -1)[:, vidx].T
            Cst[:, k] = (Cst[:, k] + off).clamp(0, 255)
            stats[n]["local_offset_mean"] = round(float(off.abs().mean()), 1)

    # ---- harmanlama maskeleri: yuzde yumusak (W^2, goruntuler arasi kucuk kaymalar sert gecis yapmasin),
    #      kulak ve sac derisinde yalniz EN IYI goruntu (hayalet kulak/cift kontur olmasin)
    K = len(names)
    best = Wst.argmax(1)
    has = Wst.max(1).values > 1e-4
    soft = Wst ** FACE_SOFT_POW
    soft = soft / soft.sum(1, keepdim=True).clamp(min=1e-12)
    hard = torch.nn.functional.one_hot(best, K).float()
    if hard_tex is not None:
        msk = torch.where(hard_tex[:, None], hard, soft) * has[:, None]
    else:
        msk = soft * has[:, None]
    # her kulak TEK fotograftan (o kulagi toplamda en cok goren): texel basina en iyi goruntu kulak icinde 45/90
    # derece arasinda parca parca degisip cift kulak konturu birakiyordu (Kisi 1)
    for er in (ear_regions or []):
        et = (torch.tensor(np.asarray(er, bool), device=dev)[tri].float() * b).sum(1) > 0.5
        if int(et.sum()) < 50:
            continue
        ks = int(Wst[et].sum(0).argmax())
        ok = et & (Wst[:, ks] > 0.02)
        msk[ok] = torch.nn.functional.one_hot(torch.full((int(ok.sum()),), ks, device=dev), K).float()
        stats.setdefault("ear_view", []).append(names[ks])
    # Moving eyelids/irises must come from one coherent source, rather than
    # averaging photographs taken with different gaze or blink positions.
    for label, region in (detail_regions or {}).items():
        rt = torch.tensor(np.asarray(region, bool), device=dev)[tri].any(1)
        if not bool(rt.any()):
            continue
        scores = Wst[rt].sum(0)
        photos = [k for k, name in enumerate(names) if not name.startswith("video")]
        candidates = [k for k in photos if scores[k] >= scores.max() * 0.6]
        frontal = next((k for k, name in enumerate(names) if name == "front"), None)
        if (label.endswith("_eye") or label == "nose") and frontal is not None and scores[frontal] >= scores.max() * 0.4:
            ks = frontal
        else:
            ks = max(candidates, key=lambda k: float(scores[k])) if candidates else int(scores.argmax())
        ok = rt & (Wst[:, ks] > 0.02)
        msk[ok] = F.one_hot(torch.full((int(ok.sum()),), ks, device=dev), K).float()
        stats.setdefault("detail_view", {})[label] = names[ks]
    masks = torch.zeros(K, 1, S * S, device=dev)
    masks[:, 0, vidx] = msk.T
    masks = masks.view(K, 1, S, S)
    anywin = masks.sum(0, keepdim=True)
    masks = push_pull_t(masks.permute(1, 0, 2, 3), anywin.clamp(0, 1)).permute(1, 0, 2, 3)
    masks = masks / masks.sum(0, keepdim=True).clamp(min=1e-6)
    del soft, hard, msk
    # her goruntunun UV gorseli kendi bosluklarini push-pull ile doldurur (fp16 saklanir; bellek)
    imgs = torch.empty(K, 3, S, S, device=dev, dtype=torch.float16)
    for k in range(K):
        ik = torch.zeros(3, S * S, device=dev)
        wk = torch.zeros(1, S * S, device=dev)
        ik[:, vidx] = Cst[:, k].T
        wk[0, vidx] = (Wst[:, k] > 1e-4).float()
        imgs[k] = push_pull_t(ik.view(1, 3, S, S), wk.view(1, 1, S, S))[0].half()
        del ik, wk
    tex = torch.cat([multiband(imgs[:, c:c + 1].float(), masks, n_levels=6) for c in range(3)], 0)   # (3,S,S)
    conf = anywin[0, 0]

    # ---- bosluk dolgusu. Ten: yuzde yuz medyani, digerinde (boyun/omuz) BOYUN medyani (yuz daha kirmizi; omuz
    #      halkasi pembe kaliyordu). Sac: segmentasyonun SAC sinifindan olculen renk (eski 'scalp medyani' tenle
    #      karisip acik kahve cikiyordu) + kisinin kendi sacindan aynali desen; nerede sac olacagi hair_prior'dan.
    covered = has
    tex_flat = tex.view(3, -1)
    def med(sel):
        return tex_flat[:, vidx[sel]].median(1).values if int(sel.sum()) > 100 else None
    hk = [k for k, h in enumerate(hairs) if h is not None]
    hairp = None
    if hk:
        Hst = torch.stack([hairs[k] for k in hk], 1)
        Wh = Wst[:, hk]
        hairp = (Wh * Hst).sum(1) / Wh.sum(1).clamp(min=1e-6)
        hairp = torch.where(Wh.sum(1) > 1e-4, hairp, torch.full_like(hairp, -1.0))
        del Hst, Wh
    skin = med(covered & face_tex & (Wst[:, ref] > 0.3)) if face_tex is not None else None
    if skin is None:
        skin = med(covered) if int(covered.sum()) > 100 else torch.tensor([150., 170., 200.], device=dev)
    hair = None
    if hairp is not None:
        hs = covered & (hairp > 0.8) & (Wst.max(1).values > 0.2)
        if int(hs.sum()) > 100:   # ortalama: medyan parlak telleri atip neredeyse siyah veriyordu (Kisi 1: 16,16,18)
            hair = tex_flat[:, vidx[hs]].mean(1)
    if hair is None and hair_tex is not None:
        hair = med(covered & hair_tex)
    body = covered & ~face_tex if face_tex is not None else covered.clone()
    if hairp is not None:
        body &= (hairp >= 0) & (hairp < 0.2)
    if hard_tex is not None:
        body &= ~hard_tex
    neck = med(body)
    if neck is None:
        neck = skin
    fillc = neck[:, None].expand(3, S * S).clone()
    soft_fill = None
    if face_tex is not None:
        freg = torch.zeros(S * S, device=dev, dtype=torch.bool)
        freg[vidx[face_tex]] = True
        fillc[:, freg] = skin[:, None]
    # gorulen dokuya yakin bosluklar (cene alti: sakal ortuyor, alttan foto yok): duz medyan renk sakalin yaninda
    # keskin kenarli yama veriyordu. Renk 3D yuzey uzerinde (koseler arasi) gorulen komsulardan yayilir; UV adalari
    # arasindaki dikis yumusak gecer. Uzak bosluklar medyanda kalir.
    seen = (conf >= 0.5).view(S, S)
    if int(seen.sum()) > 100:
        nv = len(verts)
        sv = seen.view(-1)[vidx].float()
        wv = (b * sv[:, None]).reshape(-1)
        vc = torch.zeros(nv, 3, device=dev).index_add_(0, tri.reshape(-1), (tex_flat[:, vidx].T[:, None, :] * (b * sv[:, None])[:, :, None]).reshape(-1, 3))
        vw = torch.zeros(nv, device=dev).index_add_(0, tri.reshape(-1), wv)
        known = vw > 0.05
        vc = torch.where(known[:, None], vc / vw.clamp(min=1e-6)[:, None], torch.zeros_like(vc))
        e = torch.cat([Ft[:, [0, 1]], Ft[:, [1, 2]], Ft[:, [2, 0]]])
        e = torch.cat([e, e.flip(1)])
        have = known.float()
        for _ in range(400):   # Jacobi: bilinmeyen koseler komsu ortalamasina, bilinenler sabit
            sc = torch.zeros(nv, 3, device=dev).index_add_(0, e[:, 0], vc[e[:, 1]] * have[e[:, 1], None])
            sw = torch.zeros(nv, device=dev).index_add_(0, e[:, 0], have[e[:, 1]])
            upd = ~known & (sw > 0)
            vc = torch.where(upd[:, None], sc / sw.clamp(min=1e-6)[:, None], vc)
            have = torch.where(upd, torch.ones_like(have), have)
        reach = (have[tri] > 0).all(1)
        diffused = (vc[tri] * b[:, :, None]).sum(1).T
        dseen = cv2.distanceTransform((~seen).cpu().numpy().astype(np.uint8), cv2.DIST_L2, 3).reshape(-1)
        near = torch.tensor(dseen, device=dev)[vidx] < S * 0.04
        if face_tex is not None:
            near |= face_tex
        sel = near & reach
        if hp_tex is not None:          # sac derisi kendi desenli dolgusunu alir (asagida)
            sel &= hp_tex < 0.3
        elif hair_tex is not None:
            sel &= ~hair_tex
        # yuzeyden yayilan renk koseler duzeyinde kaba: ada icinde gorulen texellerle farki (artik) UV'de yayip
        # ekle, dolgu gorulen dokuya kenarsiz baglansin
        full = torch.zeros(3, S * S, device=dev); full[:, vidx] = diffused
        res = push_pull_t((tex_flat - full).view(1, 3, S, S), seen.float().view(1, 1, S, S))[0].reshape(3, -1)
        fillc[:, vidx[sel]] = diffused[:, sel] + res[:, vidx[sel]]
        soft_fill = torch.zeros(S * S, device=dev, dtype=torch.bool); soft_fill[vidx[sel]] = True
        # duz dolgu sakal/ten deseninin yaninda yine yama gibi duruyordu: her dolgu parcasina hemen yanindaki
        # gorulen dokunun yuksek frekansi (sac deseni ile ayni yontem) eklenir
        selm = soft_fill.view(S, S).cpu().numpy().astype(np.uint8)
        seen_np = seen.cpu().numpy()
        n, lab, st, _ = cv2.connectedComponentsWithStats(selm)
        big = [i for i in np.argsort(-st[1:, cv2.CC_STAT_AREA])[:4] + 1 if st[i, cv2.CC_STAT_AREA] > 1500]
        tex_np = tex_flat.view(3, S, S).permute(1, 2, 0).cpu().numpy()
        for i in big:
            comp = lab == i
            good = seen_np & (cv2.distanceTransform((~comp).astype(np.uint8), cv2.DIST_L2, 3) < S * 0.03)
            if good.sum() < 400:
                continue
            try:
                det, _ = _hair_detail(tex_np, good, 0.03)
            except Exception:  # noqa: BLE001  (susleme: akisi durdurmasin)
                det = None
            if det is not None:
                ci = torch.tensor(np.flatnonzero(comp), device=dev)
                fillc[:, ci] += torch.tensor(det, device=dev).permute(2, 0, 1).reshape(3, -1)[:, ci]
    hair_patch_score = 0.0
    if hair is not None:
        if hp_tex is not None:
            hp = hp_tex
        elif hair_tex is not None:
            hp = hair_tex.float()
        else:
            hp = torch.zeros(len(vidx), device=dev)
        ah = torch.zeros(S * S, device=dev)
        ah[vidx] = hp
        hair_img = hair[:, None].expand(3, S * S).clone()
        if hairp is not None:
            good = torch.zeros(S * S, device=dev)
            # yalniz sac derisi (hp>0.5): segmentasyon kaslari da 'sac' sayiyor, yama goz/kas aliyordu
            good[vidx] = ((hairp > 0.7) & (Wst.max(1).values > 0.1) & (hp > 0.5)).float()
            try:   # desen suslemedir: hata akisi durdurmasin (Kisi 1 garantisi), duz sac rengiyle devam
                det, hair_patch_score = _hair_detail(tex.permute(1, 2, 0).cpu().numpy(), good.view(S, S).cpu().numpy() > 0.5)
            except Exception as e:  # noqa: BLE001
                det = None
                stats["hair_detail_error"] = f"{type(e).__name__}: {e}"
            if det is not None:
                hair_img = hair_img + torch.tensor(det, device=dev).permute(2, 0, 1).reshape(3, -1)
        fillc = fillc * (1 - ah) + hair_img * ah
    hole = (conf < 0.5).view(-1)
    if hairp is not None and hair is not None:
        # sac bolgesinde zayif gorulen ve sac SAYILMAYAN texeller (siyirma aciyla duvar/ten): bosluk say
        weak = torch.zeros(S * S, device=dev, dtype=torch.bool)
        weak[vidx] = (hp > 0.5) & (hairp < 0.5) & (Wst.max(1).values < 0.25)
        hole |= weak
    # gorulmeyen bolge: komsudan uzaklastikca dolgu rengine
    holes_np = hole.view(S, S).cpu().numpy().astype(np.uint8)
    dist = torch.tensor(cv2.distanceTransform(holes_np, cv2.DIST_L2, 3), device=dev).view(-1)
    a = (dist / (S * 0.02)).clamp(0, 1) * hole
    if soft_fill is not None:
        a = torch.where(soft_fill & hole, torch.ones_like(a), a)   # bu dolgu zaten gorulen dokuya bagli
    tex_flat = tex_flat * (1 - a) + fillc * a
    out = tex_flat.view(3, S, S).permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy()
    import os
    if os.environ.get("BURUN3D_TEXDEBUG"):
        dbg = np.zeros((S * S, 3), np.uint8)
        pal = np.array([[0, 0, 255], [0, 255, 0], [255, 0, 0], [0, 255, 255], [255, 0, 255], [255, 255, 0],
                        [128, 128, 255], [128, 255, 128], [255, 128, 128], [0, 128, 255], [255, 255, 255]], np.uint8)
        bi = best.cpu().numpy(); hv = has.cpu().numpy(); vi = vidx.cpu().numpy()
        dbg[vi[hv]] = pal[bi[hv] % len(pal)]
        dbg[vi[~hv]] = (40, 40, 40)
        cv2.imwrite(os.environ["BURUN3D_TEXDEBUG"], dbg.reshape(S, S, 3))
        stats["debug_names"] = names
    stats["coverage"] = float(has.float().mean())
    stats["skin_bgr"] = [round(float(x), 1) for x in skin]
    stats["hair_bgr"] = None if hair is None else [round(float(x), 1) for x in hair]
    stats["neck_bgr"] = [round(float(x), 1) for x in neck]
    stats["hair_patch_score"] = round(hair_patch_score, 3)
    stats["winner_share"] = {n: round(float(((best == k) & has).float().mean()), 3) for k, n in enumerate(names)}
    stats["elapsed_s"] = round(time.perf_counter() - t0, 3)
    del imgs, masks, Cst, Wst
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out, stats
