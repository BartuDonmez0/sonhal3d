"""Uctan uca akis: kontrol sonucu -> FLAME fit -> (VGGT) -> burun ince ayari -> hizalama -> doku -> GLB.

Modeller (FLAME, segmenter, VGGT) bir kez yuklenir ve sicak tutulur (HeadPipeline).
Her asama job.timings'e sure yazar. Guclendiriciler (VGGT, burun ince ayari, siluet) hata verirse
atlanir ve sebebi meta.json'a yazilir: Kisi 1 modeli her durumda uretilmeli.
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from ..config import FLAME_DIR, VGGT_WEIGHTS
from ..nose.regions import build_tools, measure_vertices
from . import align as align_mod
from . import export, fit, nose_fit, quality, seg, texture
from .flame import FLAME, find_flame_files, landmarks_3d, load_embedding, load_masks, load_uv_template

log = logging.getLogger("burun3d.pipeline")
TEX_SIZE = 2048


# hiz puani kalkti (2-3 dk yeter): iterasyonlar artirildi. Ortamdan degistirilebilir (karsilastirma olcumleri).
FIT_ITERS_CAM = int(os.environ.get("BURUN3D_FIT_CAM", 300))     # eski 150
FIT_ITERS_ALL = int(os.environ.get("BURUN3D_FIT_ALL", 800))     # eski 350
NOSE_ITERS = int(os.environ.get("BURUN3D_NOSE_ITERS", 500))     # eski 250
HAIR_ITERS = int(os.environ.get("BURUN3D_HAIR_ITERS", 300))     # eski 150
HAIR_SIDE = int(os.environ.get("BURUN3D_HAIR_SIDE", 960))       # eski 640
FLAME_N_SHAPE = int(os.environ.get("BURUN3D_NSHAPE", 100))
FLAME_N_EXP = int(os.environ.get("BURUN3D_NEXP", 50))
VIEW_GATE_MARGIN = 0.05   # video karesi en kotu fotograftan bu kadar dusuk uyumluysa atilir
VIEW_GATE_SHIFT_PX = 60.0 # ya da kamerasi bu kadar (orijinal px) kaymissa
PROFILE_SAT_YAW = 58.0   # MediaPipe gercek profilde ~61-64'te doyar; altinda olculen aci/noktalar kullanilir

class HeadPipeline:
    def __init__(self, device: Optional[str] = None, load_vggt: bool = True):
        import torch

        self.torch = torch
        # FLAME fit/burun ayari kucuk tensorler: cuda'da hizli, MPS'te CPU'dan yavas -> MPS'te fit CPU'da kalir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        files = find_flame_files(FLAME_DIR)
        t = time.perf_counter()
        self.flame = FLAME(files["model"], n_shape=FLAME_N_SHAPE, n_exp=FLAME_N_EXP, device=self.device)
        self.masks = load_masks(files["masks"])
        self.emb = load_embedding(files["embedding"])
        self.uvt = load_uv_template(files["template"])
        if len(self.uvt.f) != len(self.flame.faces) or not np.array_equal(self.uvt.f, self.flame.faces):
            # sablonun yuz sirasi farkliysa: FLAME yuzleri, sablondan ft eslenir
            self.uvt = _match_template_faces(self.uvt, self.flame.faces)
        self.uv = texture.uv_cache(self.uvt.vt, self.uvt.ft, TEX_SIZE, FLAME_DIR / "cache" / f"uv_raster_{TEX_SIZE}.npz")
        self.segmenter = seg.Segmenter()
        parser_weights = FLAME_DIR.parent / "mediapipe" / "parsing_bisenet.pth"
        self.face_parser = None
        if parser_weights.is_file():
            from .face_parse import FaceParser
            self.face_parser = FaceParser(parser_weights)
        from . import quality as _q
        self.analyzer = _q.FaceAnalyzer()   # nokta iyilestirme (tam cozunurluk yuz kirpimlari)
        self.load_s = time.perf_counter() - t
        self.vggt = None
        self.vggt_error = None
        if load_vggt:
            self.try_load_vggt()
        self.lama_error = None
        self.inpainter = None
        self.try_load_lama()

    def try_load_lama(self):
        """Fotograf simulasyonu icin LaMa doldurma (yoksa OpenCV Telea)."""
        from ..config import LAMA_WEIGHTS, best_device
        from . import photosim

        if not LAMA_WEIGHTS.exists():
            self.lama_error = "ağırlık dosyası yok"
            return
        try:
            from .lama import LamaInpainter

            self.inpainter = LamaInpainter(LAMA_WEIGHTS, best_device())
            photosim.set_inpainter(self.inpainter)
        except Exception as e:  # noqa: BLE001
            self.lama_error = f"{type(e).__name__}: {e}"
            log.warning("LaMa yuklenemedi: %s", e)

    def try_load_vggt(self):
        if self.vggt is not None or not VGGT_WEIGHTS.exists():
            self.vggt_error = None if VGGT_WEIGHTS.exists() else "ağırlık dosyası yok"
            return
        try:
            from .vggt_stage import VGGTRunner

            from ..config import best_device

            self.vggt = VGGTRunner(best_device())
            self.vggt.warmup()
            self.vggt_error = None
        except Exception as e:  # noqa: BLE001
            self.vggt, self.vggt_error = None, f"{type(e).__name__}: {e}"
            log.warning("VGGT yuklenemedi: %s", e)
            if self.torch.cuda.is_available():
                self.torch.cuda.empty_cache()

    def warmup(self):
        """Kucuk bir sahte fit ile CUDA cekirdeklerini isit."""
        h = 1000
        v = fit.ViewObs("front", None, h, h, 0.0)
        L = landmarks_3d(self.flame(), self.flame.faces_t, self.torch.tensor(self.emb.face_idx, device=self.device),
                         self.torch.tensor(self.emb.bary, device=self.device)).detach().cpu().numpy()
        lm = np.zeros((478, 3))
        lm[self.emb.mp_idx, 0] = L[:, 0] * 2500 + h / 2
        lm[self.emb.mp_idx, 1] = -L[:, 1] * 2500 + h / 2
        v.landmarks = lm
        fit.fit_flame(self.flame, self.emb, [v], iters_cam=5, iters_all=5)


def _template_verts(p) -> np.ndarray:
    vt = p.flame.v_template
    return vt.detach().cpu().numpy() if hasattr(vt, "detach") else np.asarray(vt)


def _match_template_faces(uvt, faces):
    key = {tuple(sorted(f)): i for i, f in enumerate(uvt.f.tolist())}
    order = [key[tuple(sorted(f))] for f in faces.tolist()]
    ft = []
    for fi, f in zip(order, faces.tolist()):
        tf, tft = uvt.f[fi].tolist(), uvt.ft[fi].tolist()
        ft.append([tft[tf.index(v)] for v in f])
    return type(uvt)(uvt.vt, np.array(ft, np.int64), np.array(faces, np.int64))


def run_head(p: HeadPipeline, out_dir: Path, photos: dict, checks: dict, video_frames: list,
             timings: dict, progress: Callable[[str], None] = lambda s: None,
             focal35: Optional[dict] = None) -> dict:
    """photos: gorunum -> BGR; checks: gorunum -> PhotoCheck; video_frames: video.Candidate listesi."""
    torch = p.torch
    info: dict = {"stages": {}}

    vram: dict = {}
    info["vram_peak_gb"] = vram

    def stage(key, name):
        progress(name)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        return time.perf_counter()

    def done(key, t):
        timings[key] = time.perf_counter() - t
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            vram[key] = round(torch.cuda.max_memory_reserved() / 2**30, 2)   # asama tepe (PyTorch ayrilmis)
            torch.cuda.empty_cache()

    # ---------------- gorunumler + segmentasyon
    t = stage("views", "Yüz noktaları ve siluetler hazırlanıyor")
    views: list[fit.ViewObs] = []
    refined: dict = {}
    for name, img in photos.items():
        c = checks.get(name)
        lm = c.face.landmarks if (c is not None and c.face is not None) else None
        yaw = c.yaw if (c is not None and c.yaw is not None) else fit_default_yaw(name)
        pitch = c.pitch if (c is not None and c.pitch is not None) else 0.0
        if name in ("right90", "left90") and (lm is None or c.yaw is None or abs(c.yaw) >= PROFILE_SAT_YAW):
            # MediaPipe gercek profilde yaw'i ~61-64'te doyurur ve noktalari yanlis yerlestirir (Kisi 2: siluet
            # IoU 0.62). Profilde noktalar KULLANILMAZ: kamera siluetten, aci nominal +-90'dan baslar.
            # Ama olculen aci doymadiysa (Kisi 3 'sag profil': 54 derece, iki goz gorunur) foto gercek profil degil:
            # 90 varsaymak kamerayi kaydirip duvari kafaya boyuyordu -> noktalar ve olculen aciyla devam.
            lm, yaw, pitch = None, fit_default_yaw(name), 0.0
        if lm is not None and not os.environ.get("BURUN3D_NOREFINE"):
            lm, nref = quality.refine_landmarks(p.analyzer, img, lm)
            refined[name] = nref
        cat = p.segmenter.categories(img)
        views.append(fit.ViewObs(name, lm, img.shape[1], img.shape[0], yaw, pitch, 1.0, img,
                                 seg.person_mask(cat), seg.skin_hair_mask(cat),
                                 (focal35 or {}).get(name), seg.hair_mask(cat)))
        views[-1].face_skin = (cat == seg.FACE_SKIN).astype(np.uint8)
    for k, fr in enumerate(video_frames):
        cat = p.segmenter.categories(fr.image)
        # Video kareleri noktalariyla kalir: ~65 olculen kareler gercekte ~70-75 (tam profil degil); siluet yoluna
        # (aci 85 varsayimi) almak konturu kotulestirdi (Kisi 2: 1.7 -> 5.9 mm). Bkz. docs/notlar.md.
        lm, yaw, pitch = fr.landmarks, fr.yaw, fr.pitch
        if lm is not None and not os.environ.get("BURUN3D_NOREFINE"):
            lm, nref = quality.refine_landmarks(p.analyzer, fr.image, lm)
            refined[f"video{k}"] = nref
        v = fit.ViewObs(f"video{k}", lm, fr.image.shape[1], fr.image.shape[0], yaw, pitch, 0.5,
                        fr.image, seg.person_mask(cat), seg.skin_hair_mask(cat), hair=seg.hair_mask(cat))
        v.face_skin = (cat == seg.FACE_SKIN).astype(np.uint8)
        views.append(v)
    info["landmark_refine_crops"] = refined
    done("views", t)

    # ---------------- kaba fit
    t = stage("fit", "3D kafa şablonu oturtuluyor")
    fr = fit.fit_flame(p.flame, p.emb, views, iters_cam=FIT_ITERS_CAM, iters_all=FIT_ITERS_ALL)
    cams = dict(fr.cameras)
    ref = cams.get("front") or next(iter(cams.values()))
    prof_info = {}
    for v in views:
        # yalniz noktasi olmayan (profil) fotograflar. Denendi/birakildi: doymus video karelerinde de arama ->
        # Kisi 3 video9 yanlis poza kaydi (burun konturu 1,5 -> 2,5 mm)
        if v.name not in cams:
            cams[v.name] = fit.camera_for_profile(fr.verts, v, ref)
            # aci/egim/olcek aramasi (profil 65-75 derece cekilmis olabilir; Kisi 3). Hata akisi durdurmaz.
            if v.mask is not None and v.face_skin is not None and not os.environ.get("BURUN3D_NO_PROFSEARCH"):
                try:
                    from .profile_cam import search_profile_camera

                    cams[v.name], prof_info[v.name] = search_profile_camera(fr.verts, p.flame.faces, p.masks,
                                                                            cams[v.name], v.mask, v.face_skin)
                except Exception as e:  # noqa: BLE001
                    prof_info[v.name] = {"error": f"{type(e).__name__}: {e}"}
    # gorunum uyum kapisi: video karesi modelle uyusmuyorsa (kamera/nokta hatasi) burun, sac ve dokudan cikar
    from .profile_cam import view_score
    vscore = {}
    for v in views:
        if v.mask is not None and v.face_skin is not None and v.name in cams:
            try:
                vscore[v.name] = view_score(fr.verts, p.flame.faces, p.masks, cams[v.name], v.mask, v.face_skin)
            except Exception as e:  # noqa: BLE001
                vscore[v.name] = {"error": f"{type(e).__name__}: {e}"}
    ph = [x["score"] for n, x in vscore.items() if "score" in x and not n.startswith("video")]
    if ph:
        floor = min(ph) - VIEW_GATE_MARGIN
        drop = [n for n, x in vscore.items() if n.startswith("video") and "score" in x
                and (x["score"] < floor or x["shift_px"] > VIEW_GATE_SHIFT_PX)]
        if drop and not os.environ.get("BURUN3D_NO_VIEWGATE"):
            views = [v for v in views if v.name not in drop]
        info["view_gate"] = {"scores": vscore, "floor": round(floor, 4), "dropped": drop}
    verts = fr.verts
    info["fit"] = {"landmark_err_px": {k: round(x, 2) for k, x in fr.lmk_err_px.items()},
                   "elapsed_s": round(fr.elapsed_s, 3), "iters": fr.iters,
                   "focal35_mm": {k: round(fit.f35_from_norm(c.f / c.S, c.width, c.height), 1) for k, c in fr.cameras.items()},
                   "focal_source": {v.name: ("exif" if v.focal35 else "26mm varsayim+fit") for v in views},
                   "profile_search": prof_info}
    done("fit", t)

    # ---------------- VGGT (guclendirici)
    t = stage("vggt", "Derinlik bilgisi çıkarılıyor (VGGT)")
    vg_points = None
    if p.vggt is None:
        info["vggt"] = {"used": False, "reason": p.vggt_error or "yüklü değil"}
    else:
        try:
            from .vggt_stage import VGGTInput, run_vggt

            # Arka plan beyaz: kafa donerken arka plan sabit -> katı sahne degil; maskeleme VGGT guvenini
            # on planda medyan 1,0 -> 1,4-1,9'a cikariyor (tools/test_vggt.py, Kisi 1)
            inputs = [VGGTInput(v.name, _white_bg(v.image, v.mask),
                                v.landmarks[:, :2] if v.landmarks is not None else None,
                                _mask_bbox(v.mask)) for v in views]
            L = landmarks_3d(torch.tensor(verts, device=p.device), p.flame.faces_t,
                             torch.tensor(p.emb.face_idx, device=p.device),
                             torch.tensor(p.emb.bary, device=p.device)).cpu().numpy()
            vr = run_vggt(p.vggt, inputs, L, p.emb.mp_idx, verts[p.masks["nose"]])
            info["vggt"] = vr.to_dict()
            vg_points = vr.points if vr.used else None
        except Exception as e:  # noqa: BLE001  (OOM dahil: VGGT atlanir, model yine uretilir)
            info["vggt"] = {"used": False, "reason": f"{type(e).__name__}: {e}"}
            vg_points = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    done("vggt", t)

    # ---------------- burun ince ayari
    t = stage("nose", "Burun kişiye göre ince ayarlanıyor")
    try:
        nr = nose_fit.refine_nose(verts, p.flame.faces, p.masks, p.emb, views, cams, vg_points, device="cpu",
                                  iters=NOSE_ITERS)
        verts, cams = nr.verts, nr.cameras
        info["nose_fit"] = {"max_shift_mm": round(nr.max_shift_mm, 2), "mean_shift_mm": round(nr.mean_shift_mm, 3),
                            "losses": nr.losses, "used": nr.used, "elapsed_s": round(nr.elapsed_s, 3)}
    except Exception as e:  # noqa: BLE001
        info["nose_fit"] = {"skipped": f"{type(e).__name__}: {e}"}
        log.exception("burun ince ayari atlandi")
    done("nose", t)

    # ---------------- sac hacmi (yalniz sac derisi; yuz/burun/kulak sabit)
    t = stage("hair", "Saç hacmi siluete oturtuluyor")
    try:
        from .hair import fit_hair

        if os.environ.get("BURUN3D_NO_HAIR"):   # karsilastirma olcumleri icin
            raise RuntimeError("BURUN3D_NO_HAIR")

        hr = fit_hair(verts, p.flame.faces, p.masks, views, cams, iters=HAIR_ITERS, max_side=HAIR_SIDE)
        verts = hr.verts
        info["hair_fit"] = {"max_mm": round(hr.max_mm, 1), "mean_mm": round(hr.mean_mm, 2), "views": hr.views,
                            "elapsed_s": round(hr.elapsed_s, 2)}
    except Exception as e:  # noqa: BLE001
        info["hair_fit"] = {"skipped": f"{type(e).__name__}: {e}"}
        log.exception("sac hacmi atlandi")
    done("hair", t)

    # ---------------- hizalama + olcek
    t = stage("align", "Model hizalanıyor")
    al = align_mod.compute_alignment(verts, p.masks)
    verts = al.apply(verts)
    cams = {k: al.apply_camera(c) for k, c in cams.items()}
    info["align"] = al.to_dict()
    done("align", t)

    # ---------------- doku
    t = stage("texture", "Ten dokusu fotoğraflardan oluşturuluyor")
    tv = []
    for v in views:
        bias = 1.3 if v.name == "front" else (1.0 if not v.name.startswith("video") else 0.6)
        tv.append(texture.TexView(v.name, v.image, cams[v.name], v.valid, bias, getattr(v, "hair", None)))
    from .ear_fit import ear_sampling_layout, refine_from_masks
    ear_layout = ear_sampling_layout(verts, p.masks, views, cams, p.face_parser, p.inpainter)
    verts, info["ear_fit"] = refine_from_masks(verts, p.masks, views, cams, ear_layout, p.flame.faces)
    for name, items in ear_layout.items():
        for side, layout in items.items():
            if side.startswith("_"):continue
            projected = cams[name].project(verts[layout["vertices"]])[0]
            layout["origin"] = projected.min(0)
            layout["scale"] = layout["source_size"] / np.maximum(projected.max(0)-projected.min(0), 1.)
    info["ear_sampling"] = {name: {side: layout["scale"].tolist() for side, layout in items.items() if not side.startswith("_")}
                            for name, items in ear_layout.items()}
    face_mask = np.zeros(len(verts), bool)
    face_mask[p.masks.get("face", np.arange(len(verts)))] = True
    hair_mask = None
    if "scalp" in p.masks:
        hair_mask = np.zeros(len(verts), bool)
        hair_mask[p.masks["scalp"]] = True
    hard_mask = np.zeros(len(verts), bool)
    for k in ("scalp", "left_ear", "right_ear"):
        if k in p.masks:
            hard_mask[p.masks[k]] = True
    # kulak cevresi (25 mm): 45 derece fotodaki kulak, model kulagi tam ortusmeyince yanaga 'hayalet kulak' dusuruyordu
    ears = np.concatenate([p.masks[k] for k in ("left_ear", "right_ear") if k in p.masks] or [np.zeros(0, int)])
    if len(ears):
        from scipy.spatial import cKDTree
        dist, _ = cKDTree(verts[ears]).query(verts)
        hard_mask |= dist < 0.025
        hard_mask[p.masks.get("nose", [])] = False
        # kulagin ARKASI (kulak merkezinden geride, z-) 20 mm halka; kulak koseleri haric
        ear_back = (dist < 0.020) & ~np.isin(np.arange(len(verts)), ears) & (verts[:, 2] < verts[ears, 2].mean())
    else:
        ear_back = None
    hair_prior = texture.hair_prior(verts, p.masks)
    info["ear_texture_completion"] = {
        "registration_radius_mm": 35,
        "hidden_surface_fill": "LaMa" if p.inpainter is not None else "UV extrapolation",
        "filled_sample_weight": 0.05 if p.inpainter is not None else 0.0,
    }
    detail_regions = {}
    for side in ("left", "right"):
        region = np.zeros(len(verts), bool)
        for key in (f"{side}_eye_region", f"{side}_eyeball"):
            region[p.masks.get(key, [])] = True
        detail_regions[f"{side}_eye"] = region
    detail_regions["nose"] = np.isin(np.arange(len(verts)), p.masks["nose"])
    tex, tstats = texture.bake_texture(verts, p.flame.faces, p.uv, tv, "front", face_mask, hair_mask, hard_mask,
                                       hair_prior=hair_prior,
                                       ear_regions=[np.isin(np.arange(len(verts)), p.masks[k])
                                                    for k in ("left_ear", "right_ear") if k in p.masks],
                                       ear_back=ear_back, detail_regions=detail_regions, ear_layout=ear_layout)
    try:   # burun deligi ici: hicbir fotoda gorunmez -> derinlige gore sicak golge (yalniz doku; susleme, akisi durdurmaz)
        nw = texture.nostril_weights(_template_verts(p), p.flame.faces, p.masks["nose"],
                                     FLAME_DIR / "cache" / "nostril_w.npz")
        ring = texture.nostril_ring(_template_verts(p), nw, p.masks["nose"])
        tex, n_tex = texture.shade_nostrils(tex, p.uv, p.flame.faces, nw, ring)
        tstats["nostril_shade_texels"] = n_tex
    except Exception as e:  # noqa: BLE001
        tstats["nostril_shade_error"] = f"{type(e).__name__}: {e}"
    info["texture"] = tstats
    done("texture", t)

    # ---------------- kendi kendini dogrulama (her girdi acisindan render + metrikler)
    t = stage("validate", "Model fotoğraflarla karşılaştırılıyor")
    try:
        from .validate import run_validation

        info["validation"] = run_validation(out_dir, verts, p.flame.faces, p.uvt.vt, p.uvt.ft, tex, p.emb,
                                            p.masks.get("face", np.arange(len(verts))), views, cams)
    except Exception as e:  # noqa: BLE001
        info["validation"] = {"error": f"{type(e).__name__}: {e}"}
        log.exception("dogrulama yapilamadi")
    done("validate", t)

    # ---------------- disa aktarma
    t = stage("export", "3D model kaydediliyor")
    out_dir.mkdir(parents=True, exist_ok=True)
    import cv2

    cv2.imencode(".jpg", tex, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(out_dir / "texture.jpg"))
    g = export.write_glb(out_dir / "model.glb", verts, p.flame.faces, p.uvt.vt, p.uvt.ft, tex)
    from ..nose import regions as _rg
    if _rg.TEMPLATE_V is None:
        _rg.set_template(p.flame.v_template.detach().cpu().numpy() if hasattr(p.flame.v_template, "detach")
                         else np.asarray(p.flame.v_template))
    tools, lms = build_tools(verts, p.masks["nose"], p.masks.get("face", np.arange(len(verts))), p.flame.faces)
    meta = {
        "version": 1, "units": "meter", "mm_per_unit": 1000,
        "video_used": len(video_frames) > 0, "video_frames_used": len(video_frames),
        "axes": "x: kisinin solu, y: yukari, z: ileri; orijin: goz merkezleri ortasi",
        "glb_to_flame": g.pop("glb_to_flame"), "glb": g,
        "landmarks": lms, "tools": tools,
        "measure": measure_vertices(verts, {k: np.array(v) for k, v in lms.items()},
                                    p.masks.get("face", np.arange(len(verts)))),
        "nose_vertices": p.masks["nose"].tolist(),
        "cameras": {k: c.to_dict() for k, c in cams.items()},
        "scale": {"ipd_mm": round(al.ipd_after_mm, 2), "ipd_before_mm": round(al.ipd_before_mm, 2),
                  "note": "Mutlak ölçek göz bebekleri arası ~63 mm varsayımıyla (±%8) kalibre edildi."},
        "info": info,
    }
    # fotograf uzerinde simulasyon: foto + doldurulmus arka plan + kamera (hizalanmis uzay)
    try:
        from . import photosim

        region = photosim.strong_region(tools)
        meta["photos"] = photosim.write_photo_assets(out_dir, views, cams, verts, region, p.flame.faces)
    except Exception as e:  # noqa: BLE001
        meta["photos"] = {"items": [], "error": f"{type(e).__name__}: {e}"}
        log.exception("fotograf varliklari yazilamadi")
    export.write_json(out_dir / "meta.json", meta)
    np.save(out_dir / "verts_flame.npy", verts.astype(np.float32))
    # baslangic changes.json (arayuz her disa aktarmada exports/ altina gunceli yazar)
    import datetime as _dt
    import json as _json

    (out_dir / "changes.json").write_text(_json.dumps({
        "person": out_dir.parent.name, "session": f"{out_dir.parent.name}/{out_dir.name}",
        "created": _dt.datetime.now().isoformat(timespec="seconds"), "model": "model.glb (düzenlenmemiş)",
        "video_used": len(video_frames) > 0, "video_frames_used": len(video_frames),
        "values": {k: 0 for k in tools}, "changes": []}, ensure_ascii=False, indent=2), encoding="utf-8")
    done("export", t)

    # ---------------- pafta (6 gorunum + olcumler, PNG + PDF) oturum klasorune: kuyrukta arayuz acilmadan da hazir
    t = stage("pafta", "Pafta hazırlanıyor")
    try:
        from . import pafta as pafta_mod

        k = out_dir.parent.name
        title = f"Estetik3D — {k.replace('kisi', 'Kişi ')} — 6 görünüm ({out_dir.name})"
        info["pafta"] = pafta_mod.write_session_pafta(out_dir, verts, p.flame.faces, p.uvt.vt, p.uvt.ft, tex,
                                                      meta["measure"], title)
    except Exception as e:  # noqa: BLE001
        info["pafta"] = {"error": f"{type(e).__name__}: {e}"}
        log.exception("pafta yazilamadi")
    done("pafta", t)
    return {"model_url": "model.glb", "meta_url": "meta.json", "texture_url": "texture.jpg",
            "coverage": tstats.get("coverage"), "vggt_used": info["vggt"].get("used", False),
            "nose_fit": info["nose_fit"], "landmark_err_px": info["fit"]["landmark_err_px"],
            "validation": info.get("validation")}


def fit_default_yaw(name: str) -> float:
    from .quality import VIEW_YAW

    return VIEW_YAW.get(name, 0.0)


def _white_bg(img, mask):
    if mask is None or not mask.any():
        return img
    out = img.copy()
    out[mask == 0] = 255
    return out


def _mask_bbox(m):
    if m is None or not m.any():
        return None
    ys, xs = np.nonzero(m)
    return (xs.min(), ys.min(), xs.max(), ys.max())
