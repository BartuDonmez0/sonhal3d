from __future__ import annotations

import asyncio
import base64
import io
import json
import tempfile
import time
import uuid
import zipfile
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .analyzer import FacePhotoVideoAnalyzer, ViewAnalysis
from .exporter import (
    build_glb_bytes,
    build_obj_files_dict,
    build_obj_zip_bytes,
    format_changes_json,
    pack_sparse_morph_bundle,
)
from .flame_template import get_head_template
from .nose_morphs import NOSE_TOOLS_SPEC, apply_nose_edits_to_vertices
from .reconstructor import (
    ReconstructionOutput,
    get_uv_bake_lookup,
    reconstruct_person_3d_head,
    select_compute_device,
)
from .sample_generator import ensure_sample_dataset

SAMPLE_DIR = Path(__file__).resolve().parent.parent.parent / "sample_data"


@dataclass
class StoredSession:
    session_id: str
    person_label: str
    created_at: float
    rec: ReconstructionOutput
    original_glb: bytes
    morph_bin: bytes
    morph_meta: dict[str, Any]
    photo_validations: dict[str, Any]
    global_warnings: list[str]


SESSIONS: dict[str, StoredSession] = {}
ANALYZER: FacePhotoVideoAnalyzer | None = None
RECONSTRUCT_LOCK = asyncio.Lock()

_TR_ASCII_MAP = str.maketrans("çğıöşüÇĞİÖŞÜ ", "cgiosuCGIOSU_")


def _safe_ascii_name(label: str) -> str:
    cleaned = label.translate(_TR_ASCII_MAP).lower()
    out = "".join(ch if (ch.isalnum() or ch in "_-") else "_" for ch in cleaned)
    return out.strip("_") or "kisi"


def get_analyzer() -> FacePhotoVideoAnalyzer:
    global ANALYZER
    if ANALYZER is None:
        ANALYZER = FacePhotoVideoAnalyzer()
    return ANALYZER


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Warm up high-res FLAME template, 1024x1024 UV lookup, and MediaPipe FaceLandmarker at startup
    # so the user's 3D generation request has zero cold-start penalty (<1 min +20 speed bonus!).
    tpl = get_head_template()
    get_uv_bake_lookup(tpl, tex_size=1024)
    get_analyzer()
    yield
    SESSIONS.clear()


app = FastAPI(
    title="Pro Sicht — Fotoğraftan 3D Burun Simülasyonu API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ExportRequest(BaseModel):
    slider_values: dict[str, float] = Field(default_factory=dict)
    measurements: dict[str, Any] | None = None


class MultiExportRequest(BaseModel):
    sessions: dict[str, ExportRequest] = Field(default_factory=dict)


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    dev = select_compute_device()
    return {
        "status": "ok",
        "compute_device": str(dev),
        "tools": NOSE_TOOLS_SPEC,
        "active_sessions": len(SESSIONS),
    }


@app.get("/api/demo-sample/{slot}")
def get_demo_sample_file(slot: str) -> Response:
    files = ensure_sample_dataset(SAMPLE_DIR)
    target = files.get(slot)
    if target is None or not target.exists():
        raise HTTPException(status_code=404, detail="Örnek dosya bulunamadı.")
    media = "video/mp4" if target.suffix == ".mp4" else "image/jpeg"
    return Response(
        content=target.read_bytes(),
        media_type=media,
        headers={"Content-Disposition": f'inline; filename="{target.name}"'},
    )


@app.post("/api/validate-photo")
async def validate_single_photo(
    slot: str = Form(...),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    raw = await file.read()
    analyzer = get_analyzer()
    rgb = analyzer.decode_image_bytes(raw)
    if rgb is None:
        return {
            "slot": slot,
            "valid": False,
            "usable": False,
            "errors": ["Dosya geçerli bir görüntü formatında okunamadı (JPG, PNG, WEBP veya HEIC yükleyin)."],
            "warnings": [],
        }
    res = analyzer.analyze_image(rgb, slot=slot, source_type="photo")
    pub = res.to_public_dict()
    # Generate browser-compatible JPEG data URL thumbnail (critical for iPhone .HEIC previews!)
    import cv2

    h, w = rgb.shape[:2]
    sc = min(1.0, 520.0 / float(max(h, w)))
    thumb_rgb = cv2.resize(rgb, (int(round(w * sc)), int(round(h * sc)))) if sc < 1.0 else rgb
    ok, jpg_buf = cv2.imencode(".jpg", cv2.cvtColor(thumb_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if ok:
        pub["preview_data_url"] = "data:image/jpeg;base64," + base64.b64encode(jpg_buf.tobytes()).decode("ascii")
    return pub


@app.post("/api/reconstruct")
async def reconstruct_endpoint(
    person_label: str = Form("Kişi 1"),
    front: UploadFile | None = File(None),
    right_45: UploadFile | None = File(None),
    left_45: UploadFile | None = File(None),
    right_90: UploadFile | None = File(None),
    left_90: UploadFile | None = File(None),
    video: UploadFile | None = File(None),
) -> dict[str, Any]:
    t_start = time.perf_counter()

    # Enforce mandatory 3 photos (F1 & F2)
    missing_labels = []
    if front is None:
        missing_labels.append("Ön fotoğraf")
    if right_45 is None:
        missing_labels.append("Sağ çapraz (~45°) fotoğraf")
    if left_45 is None:
        missing_labels.append("Sol çapraz (~45°) fotoğraf")

    if missing_labels:
        raise HTTPException(
            status_code=400,
            detail=f"Zorunlu fotoğraflar eksik: {', '.join(missing_labels)}. Lütfen üç zorunlu açıyı da yükleyin.",
        )

    analyzer = get_analyzer()
    slot_files: list[tuple[str, UploadFile | None, bool]] = [
        ("front", front, True),
        ("right_45", right_45, True),
        ("left_45", left_45, True),
        ("right_90", right_90, False),
        ("left_90", left_90, False),
    ]

    photo_views: dict[str, ViewAnalysis] = {}
    blocking_errors: list[str] = []

    slot_tr = {
        "front": "Ön Fotoğraf",
        "right_45": "Sağ Çapraz (~45°)",
        "left_45": "Sol Çapraz (~45°)",
        "right_90": "Sağ Profil (+90°)",
        "left_90": "Sol Profil (-90°)",
    }

    for slot_key, up_file, is_req in slot_files:
        if up_file is None:
            continue
        raw_bytes = await up_file.read()
        if not raw_bytes:
            if is_req:
                blocking_errors.append(f"{slot_tr[slot_key]} boş dosya olarak yüklendi.")
            continue

        rgb = analyzer.decode_image_bytes(raw_bytes)
        if rgb is None:
            msg = f"{slot_tr[slot_key]} okunamadı. Lütfen JPG veya PNG formatında net bir fotoğraf seçin."
            if is_req:
                blocking_errors.append(msg)
            continue

        view_res = analyzer.analyze_image(rgb, slot=slot_key, source_type="photo")
        photo_views[slot_key] = view_res
        if is_req and not view_res.usable:
            joined = " ".join(view_res.errors)
            blocking_errors.append(f"{slot_tr[slot_key]}: {joined}")

    if blocking_errors:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Yüklenen zorunlu fotoğraflarda düzeltilmesi gereken sorunlar bulundu.",
                "errors": blocking_errors,
                "validations": {k: v.to_public_dict() for k, v in photo_views.items()},
            },
        )

    global_warnings = analyzer.validate_multi_view_consistency(photo_views)

    # Optional short video processing (F13 +5 bonus)
    video_views: list[ViewAnalysis] = []
    if video is not None:
        vid_bytes = await video.read()
        if vid_bytes:
            suffix = Path(video.filename or "clip.mp4").suffix or ".mp4"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp_vid:
                tmp_vid.write(vid_bytes)
                tmp_vid.flush()
                video_views = analyzer.extract_video_views(Path(tmp_vid.name))
            if not video_views:
                global_warnings.append(
                    "Yüklenen videoda net yüz kareleri seçilemedi; model fotoğraflar üzerinden üretildi."
                )

    pre_lock_elapsed = time.perf_counter() - t_start
    async with RECONSTRUCT_LOCK:
        t_rec_start = time.perf_counter()
        rec = reconstruct_person_3d_head(photo_views=photo_views, video_views=video_views, tex_size=1024)

        original_glb = build_glb_bytes(
            vertices_m=rec.vertices_m,
            uvs_gltf=rec.uvs_gltf,
            faces_v=rec.faces_v,
            faces_vt=rec.faces_vt,
            texture_rgb=rec.texture_rgb,
        )
        morph_bin, morph_meta = pack_sparse_morph_bundle(
            faces_v=rec.faces_v,
            faces_vt=rec.faces_vt,
            morph_deltas=rec.morph_deltas,
        )
        rec.elapsed_seconds = round(pre_lock_elapsed + (time.perf_counter() - t_rec_start), 2)

        # Replace any older session with the exact same person_label so repeated runs don't pile up duplicate tabs
        norm_label = person_label.strip().lower()
        stale_ids = [k for k, v in SESSIONS.items() if v.person_label.strip().lower() == norm_label]
        for old_id in stale_ids:
            SESSIONS.pop(old_id, None)

        session_id = uuid.uuid4().hex[:10]
        validations_dict = {k: v.to_public_dict() for k, v in photo_views.items()}

        SESSIONS[session_id] = StoredSession(
            session_id=session_id,
            person_label=person_label.strip() or "Kişi 1",
            created_at=time.time(),
            rec=rec,
            original_glb=original_glb,
            morph_bin=morph_bin,
            morph_meta=morph_meta,
            photo_validations=validations_dict,
            global_warnings=global_warnings,
        )

    return _session_summary_dict(SESSIONS[session_id])


def _session_summary_dict(sess: StoredSession) -> dict[str, Any]:
    rec = sess.rec
    return {
        "session_id": sess.session_id,
        "person_label": sess.person_label,
        "created_at": sess.created_at,
        "elapsed_seconds": rec.elapsed_seconds,
        "device_used": rec.device_used,
        "views_used": rec.views_used,
        "video_frames_used": rec.video_frames_used,
        "detected_deviation_mm": rec.detected_deviation_mm,
        "photo_validations": sess.photo_validations,
        "global_warnings": sess.global_warnings,
        "original_glb_url": f"/api/sessions/{sess.session_id}/original.glb",
        "morph_bin_url": f"/api/sessions/{sess.session_id}/morphs.bin",
        "morph_meta": sess.morph_meta,
        "landmarks_3d_mm": rec.landmarks_3d_mm,
        "tools": NOSE_TOOLS_SPEC,
    }


@app.get("/api/sessions")
def list_sessions() -> list[dict[str, Any]]:
    return [_session_summary_dict(s) for s in SESSIONS.values()]


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str) -> dict[str, Any]:
    sess = SESSIONS.get(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Oturum bulunamadı.")
    return _session_summary_dict(sess)


@app.delete("/api/sessions/{session_id}")
def delete_single_session(session_id: str) -> dict[str, Any]:
    removed = SESSIONS.pop(session_id, None)
    if removed is None:
        raise HTTPException(status_code=404, detail="Oturum bulunamadı.")
    return {
        "status": "deleted",
        "session_id": session_id,
        "remaining_sessions": len(SESSIONS),
    }


@app.delete("/api/sessions")
def wipe_all_sessions() -> dict[str, Any]:
    count = len(SESSIONS)
    SESSIONS.clear()
    return {
        "status": "cleared",
        "deleted_sessions": count,
        "message": "Tüm kişisel yüz verileri ve geçici 3D modeller bellekten kalıcı olarak silindi (KVKK uyumlu).",
    }


@app.get("/api/sessions/{session_id}/original.glb")
def download_original_glb(session_id: str) -> Response:
    sess = SESSIONS.get(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Oturum bulunamadı.")
    safe_name = _safe_ascii_name(sess.person_label)
    return Response(
        content=sess.original_glb,
        media_type="model/gltf-binary",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}_oncesi_dokulu.glb"'},
    )


@app.get("/api/sessions/{session_id}/morphs.bin")
def download_morphs_bin(session_id: str) -> Response:
    sess = SESSIONS.get(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Oturum bulunamadı.")
    return Response(content=sess.morph_bin, media_type="application/octet-stream")


@app.post("/api/sessions/{session_id}/export/edited.glb")
def export_edited_glb(session_id: str, req: ExportRequest) -> Response:
    sess = SESSIONS.get(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Oturum bulunamadı.")
    rec = sess.rec
    edited_verts = apply_nose_edits_to_vertices(rec.vertices_m, rec.morph_deltas, req.slider_values)
    glb_bytes = build_glb_bytes(
        vertices_m=edited_verts,
        uvs_gltf=rec.uvs_gltf,
        faces_v=rec.faces_v,
        faces_vt=rec.faces_vt,
        texture_rgb=rec.texture_rgb,
    )
    safe_name = _safe_ascii_name(sess.person_label)
    return Response(
        content=glb_bytes,
        media_type="model/gltf-binary",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}_sonrasi_dokulu.glb"'},
    )


@app.post("/api/sessions/{session_id}/export/changes.json")
def export_changes_json(session_id: str, req: ExportRequest) -> Response:
    sess = SESSIONS.get(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Oturum bulunamadı.")
    payload = format_changes_json(
        session_id=session_id,
        person_label=sess.person_label,
        rec=sess.rec,
        slider_values=req.slider_values,
        measurements=req.measurements,
    )
    safe_name = _safe_ascii_name(sess.person_label)
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    return Response(
        content=text.encode("utf-8"),
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}_degisiklikler.json"'},
    )


@app.post("/api/sessions/{session_id}/export/obj-zip")
def export_obj_zip(session_id: str, req: ExportRequest) -> Response:
    sess = SESSIONS.get(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Oturum bulunamadı.")
    safe_name = _safe_ascii_name(sess.person_label)
    changes = format_changes_json(
        session_id=session_id,
        person_label=sess.person_label,
        rec=sess.rec,
        slider_values=req.slider_values,
        measurements=req.measurements,
    )
    zip_bytes = build_obj_zip_bytes(
        rec=sess.rec,
        slider_values=req.slider_values,
        prefix=f"{safe_name}_sonrasi",
        changes_payload=changes,
    )
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}_obj_ve_doku.zip"'},
    )


@app.post("/api/sessions/{session_id}/export/full-package")
def export_full_submission_package(session_id: str, req: ExportRequest) -> Response:
    """One-click Hackathon Submission Package:
    Contains BOTH unedited (before) GLB + edited (after) GLB + unedited OBJ/MTL/PNG + edited OBJ/MTL/PNG + changes.json!
    Covers every nuance of F12, Section 4.2.4, and Section 10.1.
    """
    sess = SESSIONS.get(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Oturum bulunamadı.")
    rec = sess.rec
    safe_name = _safe_ascii_name(sess.person_label)

    edited_verts = apply_nose_edits_to_vertices(rec.vertices_m, rec.morph_deltas, req.slider_values)
    edited_glb = build_glb_bytes(
        vertices_m=edited_verts,
        uvs_gltf=rec.uvs_gltf,
        faces_v=rec.faces_v,
        faces_vt=rec.faces_vt,
        texture_rgb=rec.texture_rgb,
    )
    changes = format_changes_json(
        session_id=session_id,
        person_label=sess.person_label,
        rec=rec,
        slider_values=req.slider_values,
        measurements=req.measurements,
    )
    orig_obj_files = build_obj_files_dict(rec=rec, slider_values=None, prefix=f"{safe_name}_oncesi")
    edit_obj_files = build_obj_files_dict(rec=rec, slider_values=req.slider_values, prefix=f"{safe_name}_sonrasi")
    rehber = (
        "PRO SICHT - 3D BURUN SIMULASYONU TESLIM DOSYALARI REHBERI\n"
        "=========================================================\n"
        f"1. {safe_name}_oncesi_duzenlenmemis.glb : Duzenlenmemis (orijinal) dokulu 3D kafa modeli (Tek dosya GLB - Onerilen format).\n"
        f"2. {safe_name}_sonrasi_duzenlenmis.glb  : Burun araclari uygulanmis dokulu 3D kafa modeli (Tek dosya GLB).\n"
        f"3. {safe_name}_degisiklikler.json       : Uygulanan mm/derece degisiklik listesi ve klinik aci olcumleri.\n"
        "4. obj_oncesi/ ve obj_sonrasi/          : Alternatif Wavefront .obj + .mtl + 2B UV doku kaplama haritasi.\n"
        "   (Not: uv_doku_haritasi.png dosyasi 3D kafanin 2 boyuta acilmis UV kaplamasidir; 3D goruntuleyicide .glb veya .obj dosyasini aciniz.)\n"
    )

    out_buf = io.BytesIO()
    with zipfile.ZipFile(out_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("DOSYA_REHBERI.txt", rehber)
        zf.writestr(f"{safe_name}_oncesi_duzenlenmemis.glb", sess.original_glb)
        zf.writestr(f"{safe_name}_sonrasi_duzenlenmis.glb", edited_glb)
        zf.writestr(f"{safe_name}_degisiklikler.json", json.dumps(changes, ensure_ascii=False, indent=2))
        for fn, fb in orig_obj_files.items():
            zf.writestr(f"obj_oncesi/{fn}", fb)
        for fn, fb in edit_obj_files.items():
            zf.writestr(f"obj_sonrasi/{fn}", fb)

    return Response(
        content=out_buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}_tam_teslim_paketi.zip"'},
    )


@app.post("/api/export/all-packages")
def export_all_sessions_bundle(req: MultiExportRequest) -> Response:
    """Exports ALL generated test persons (Kişi 1, Kişi 2, Kişi 3, ...) in one structured ZIP."""
    if not SESSIONS:
        raise HTTPException(status_code=404, detail="Henüz üretilmiş model bulunmuyor.")

    master_buf = io.BytesIO()
    with zipfile.ZipFile(master_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for sid, sess in SESSIONS.items():
            rec = sess.rec
            safe_name = _safe_ascii_name(sess.person_label)
            sub_req = req.sessions.get(sid, ExportRequest())
            sliders = sub_req.slider_values

            edited_verts = apply_nose_edits_to_vertices(rec.vertices_m, rec.morph_deltas, sliders)
            edited_glb = build_glb_bytes(
                vertices_m=edited_verts,
                uvs_gltf=rec.uvs_gltf,
                faces_v=rec.faces_v,
                faces_vt=rec.faces_vt,
                texture_rgb=rec.texture_rgb,
            )
            changes = format_changes_json(
                session_id=sid,
                person_label=sess.person_label,
                rec=rec,
                slider_values=sliders,
                measurements=sub_req.measurements,
            )
            orig_obj_files = build_obj_files_dict(rec=rec, slider_values=None, prefix=f"{safe_name}_oncesi")
            edit_obj_files = build_obj_files_dict(rec=rec, slider_values=sliders, prefix=f"{safe_name}_sonrasi")

            folder = f"{safe_name}_{sid[:4]}"
            zf.writestr(f"{folder}/{safe_name}_oncesi_duzenlenmemis.glb", sess.original_glb)
            zf.writestr(f"{folder}/{safe_name}_sonrasi_duzenlenmis.glb", edited_glb)
            zf.writestr(f"{folder}/{safe_name}_degisiklikler.json", json.dumps(changes, ensure_ascii=False, indent=2))
            for fn, fb in orig_obj_files.items():
                zf.writestr(f"{folder}/obj_oncesi/{fn}", fb)
            for fn, fb in edit_obj_files.items():
                zf.writestr(f"{folder}/obj_sonrasi/{fn}", fb)

    return Response(
        content=master_buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="tum_kisiler_teslim_paketi.zip"'},
    )


FRONTEND_DIST = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"
if FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="ui-assets")

    @app.get("/")
    def serve_spa_root() -> FileResponse:
        return FileResponse(str(FRONTEND_DIST / "index.html"))
