from __future__ import annotations

import io
import json
import struct
import zipfile
from typing import Any

import cv2
import numpy as np
from PIL import Image
from pygltflib import (
    ARRAY_BUFFER,
    ELEMENT_ARRAY_BUFFER,
    FLOAT,
     GLTF2,
    UNSIGNED_INT,
    Accessor,
    Asset,
    Attributes,
    Buffer,
    BufferView,
    Image as GLTFImage,
    Material,
    Mesh,
    Node,
    PbrMetallicRoughness,
    Primitive,
    Sampler,
    Scene,
    Texture,
    TextureInfo,
)

from .flame_template import _compute_vertex_normals
from .nose_morphs import NOSE_TOOLS_SPEC, apply_nose_edits_to_vertices
from .reconstructor import ReconstructionOutput


def build_unified_render_buffers(
    faces_v: np.ndarray, faces_vt: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unifies (v_idx, vt_idx) pairs into a single indexed render vertex list for GLTF/Three.js.
    Returns:
      render_v_idx: (N_r,) int32 -> index into 3D vertices
      render_vt_idx: (N_r,) int32 -> index into UVs
      render_faces: (N_f, 3) uint32 -> triangle indices into [0..N_r-1]
    """
    pairs = np.stack([faces_v.ravel(), faces_vt.ravel()], axis=1)  # (3*N_f, 2)
    # Encode pair into 64-bit integer for fast vectorized np.unique
    keys = pairs[:, 0].astype(np.int64) * 1_000_000 + pairs[:, 1].astype(np.int64)
    uniq_keys, inverse = np.unique(keys, return_inverse=True)
    render_v_idx = (uniq_keys // 1_000_000).astype(np.int32)
    render_vt_idx = (uniq_keys % 1_000_000).astype(np.int32)
    render_faces = inverse.reshape(-1, 3).astype(np.uint32)
    return render_v_idx, render_vt_idx, render_faces


def build_glb_bytes(
    vertices_m: np.ndarray,
    uvs_gltf: np.ndarray,
    faces_v: np.ndarray,
    faces_vt: np.ndarray,
    texture_rgb: np.ndarray,
) -> bytes:
    """Packages a watertight textured 3D head mesh into a binary GLTF 2.0 (.glb) file
    with realistic matte skin PBR material (roughness=0.68, metallic=0.0) and embedded PNG texture.
    """
    normals_3d = _compute_vertex_normals(vertices_m, faces_v)
    r_v, r_vt, r_faces = build_unified_render_buffers(faces_v, faces_vt)

    pos = np.ascontiguousarray(vertices_m[r_v], dtype=np.float32)
    nrm = np.ascontiguousarray(normals_3d[r_v], dtype=np.float32)
    uv = np.ascontiguousarray(uvs_gltf[r_vt], dtype=np.float32)
    idx = np.ascontiguousarray(r_faces.ravel(), dtype=np.uint32)

    # Encode texture as high-quality PNG bytes
    pil_img = Image.fromarray(texture_rgb, mode="RGB")
    img_buf = io.BytesIO()
    pil_img.save(img_buf, format="PNG", optimize=False)
    png_bytes = img_buf.getvalue()

    def pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b + (b"\x00" * (4 - rem) if rem else b"")

    pos_b = pad4(pos.tobytes())
    nrm_b = pad4(nrm.tobytes())
    uv_b = pad4(uv.tobytes())
    idx_b = pad4(idx.tobytes())
    img_b = pad4(png_bytes)

    off_pos = 0
    off_nrm = off_pos + len(pos_b)
    off_uv = off_nrm + len(nrm_b)
    off_idx = off_uv + len(uv_b)
    off_img = off_idx + len(idx_b)
    total_len = off_img + len(img_b)

    blob = pos_b + nrm_b + uv_b + idx_b + img_b

    gltf = GLTF2(
        asset=Asset(version="2.0", generator="ProSicht-3D-Rhinoplasty-Simulator"),
        buffers=[Buffer(byteLength=total_len)],
        bufferViews=[
            BufferView(buffer=0, byteOffset=off_pos, byteLength=pos.nbytes, target=ARRAY_BUFFER),
            BufferView(buffer=0, byteOffset=off_nrm, byteLength=nrm.nbytes, target=ARRAY_BUFFER),
            BufferView(buffer=0, byteOffset=off_uv, byteLength=uv.nbytes, target=ARRAY_BUFFER),
            BufferView(buffer=0, byteOffset=off_idx, byteLength=idx.nbytes, target=ELEMENT_ARRAY_BUFFER),
            BufferView(buffer=0, byteOffset=off_img, byteLength=len(png_bytes)),
        ],
        accessors=[
            Accessor(
                bufferView=0,
                byteOffset=0,
                componentType=FLOAT,
                count=len(pos),
                type="VEC3",
                min=pos.min(axis=0).tolist(),
                max=pos.max(axis=0).tolist(),
            ),
            Accessor(
                bufferView=1,
                byteOffset=0,
                componentType=FLOAT,
                count=len(nrm),
                type="VEC3",
            ),
            Accessor(
                bufferView=2,
                byteOffset=0,
                componentType=FLOAT,
                count=len(uv),
                type="VEC2",
            ),
            Accessor(
                bufferView=3,
                byteOffset=0,
                componentType=UNSIGNED_INT,
                count=len(idx),
                type="SCALAR",
            ),
        ],
        images=[GLTFImage(bufferView=4, mimeType="image/png", name="person_skin_texture")],
        samplers=[Sampler(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)],
        textures=[Texture(sampler=0, source=0)],
        materials=[
            Material(
                name="PersonalSkinMaterial",
                pbrMetallicRoughness=PbrMetallicRoughness(
                    baseColorTexture=TextureInfo(index=0),
                    metallicFactor=0.0,
                    roughnessFactor=0.72,
                ),
                doubleSided=False,
            )
        ],
        meshes=[
            Mesh(
                name="PersonalizedHead3D",
                primitives=[
                    Primitive(
                        attributes=Attributes(POSITION=0, NORMAL=1, TEXCOORD_0=2),
                        indices=3,
                        material=0,
                    )
                ],
            )
        ],
        nodes=[Node(mesh=0, name="HeadRoot")],
        scenes=[Scene(nodes=[0])],
        scene=0,
    )
    gltf.set_binary_blob(blob)
    return b"".join(gltf.save_to_bytes())


def pack_sparse_morph_bundle(
    faces_v: np.ndarray,
    faces_vt: np.ndarray,
    morph_deltas: dict[str, np.ndarray],
) -> tuple[bytes, dict[str, Any]]:
    """Packs the active nose render-vertex displacements for all 12 tools into a compact
    binary buffer (~400 KB) so Three.js updates the nose at 120 FPS with exact backend parity.

    Binary layout:
      - uint32 active_render_indices[N_active]
      - float32 displacements[N_channels, N_active, 3]
    """
    r_v, _, _ = build_unified_render_buffers(faces_v, faces_vt)

    channel_order = [
        "dorsal_hump",
        "tip_projection",
        "tip_rotation_tan",
        "tip_rotation_rad",
        "tip_width",
        "alar_base_width",
        "bridge_width",
        "radix_height",
        "nose_length",
        "columella_show",
        "alar_flare",
        "deviation_fix",
        "supratip_break",
    ]

    # Identify all render vertices where at least one nose morph channel is non-negligible
    active_3d = np.zeros(len(morph_deltas["dorsal_hump"]), dtype=bool)
    for ch in channel_order:
        d = morph_deltas[ch]
        active_3d |= np.sum(d * d, axis=1) > 1e-13

    active_render_mask = active_3d[r_v]
    active_render_idx = np.nonzero(active_render_mask)[0].astype(np.uint32)
    mapped_3d_idx = r_v[active_render_idx]

    n_active = len(active_render_idx)
    n_ch = len(channel_order)
    disp_arr = np.empty((n_ch, n_active, 3), dtype=np.float32)
    for c_i, ch in enumerate(channel_order):
        disp_arr[c_i] = morph_deltas[ch][mapped_3d_idx]

    header = struct.pack("<II", n_active, n_ch)
    payload = header + active_render_idx.tobytes() + disp_arr.tobytes()
    meta = {
        "render_vertex_count": int(len(r_v)),
        "active_vertex_count": int(n_active),
        "channels": channel_order,
    }
    return payload, meta


def build_obj_files_dict(
    rec: ReconstructionOutput,
    slider_values: dict[str, float] | None = None,
    prefix: str = "head_model",
) -> dict[str, bytes]:
    """Builds Wavefront OBJ, MTL, and UV skin texture PNG bytes for direct folder or ZIP writing."""
    if slider_values:
        verts = apply_nose_edits_to_vertices(rec.vertices_m, rec.morph_deltas, slider_values)
    else:
        verts = rec.vertices_m

    normals = _compute_vertex_normals(verts, rec.faces_v)
    tex_filename = "uv_doku_haritasi.png"

    obj_lines = [
        "# Pro Sicht 3D Burun Simulasyonu - Dokulu 3D Kafa Modeli",
        "# Olcek: 1 birim = 1 metre (0.001 birim = 1 mm)",
        f"mtllib {prefix}.mtl",
        "usemtl skin_mat",
    ]
    for vx, vy, vz in verts:
        obj_lines.append(f"v {vx:.6f} {vy:.6f} {vz:.6f}")
    for u, v in rec.uvs_obj:
        obj_lines.append(f"vt {u:.6f} {v:.6f}")
    for nx, ny, nz in normals:
        obj_lines.append(f"vn {nx:.5f} {ny:.5f} {nz:.5f}")
    for (v0, v1, v2), (t0, t1, t2) in zip(rec.faces_v + 1, rec.faces_vt + 1):
        obj_lines.append(f"f {v0}/{t0}/{v0} {v1}/{t1}/{v1} {v2}/{t2}/{v2}")

    mtl_text = "\n".join(
        [
            "# Pro Sicht Skin Material",
            "newmtl skin_mat",
            "Ka 1.000 1.000 1.000",
            "Kd 1.000 1.000 1.000",
            "Ks 0.040 0.040 0.040",
            "Ns 18.0",
            "d 1.0",
            f"map_Kd {tex_filename}",
        ]
    )

    bgr = cv2.cvtColor(rec.texture_rgb, cv2.COLOR_RGB2BGR)
    ok, png_arr = cv2.imencode(".png", bgr)
    png_bytes = png_arr.tobytes() if ok else b""

    return {
        f"{prefix}.obj": "\n".join(obj_lines).encode("utf-8"),
        f"{prefix}.mtl": mtl_text.encode("utf-8"),
        tex_filename: png_bytes,
    }


def build_obj_zip_bytes(
    rec: ReconstructionOutput,
    slider_values: dict[str, float] | None = None,
    prefix: str = "head_model",
    changes_payload: dict[str, Any] | None = None,
) -> bytes:
    """Exports standard Wavefront OBJ + MTL + PNG texture (+ changes.json) inside a clean ZIP."""
    files_map = build_obj_files_dict(rec, slider_values=slider_values, prefix=prefix)
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname, fbytes in files_map.items():
            zf.writestr(fname, fbytes)
        if changes_payload is not None:
            zf.writestr(
                "degisiklikler.json",
                json.dumps(changes_payload, ensure_ascii=False, indent=2),
            )
    return zbuf.getvalue()


def format_changes_json(
    session_id: str,
    person_label: str,
    rec: ReconstructionOutput,
    slider_values: dict[str, float],
    measurements: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Builds the structured JSON list of applied nose modifications required by F12 & Section 4.2."""
    applied_list = []
    all_tools = []
    for spec in NOSE_TOOLS_SPEC:
        key = spec["key"]
        raw_val = float(slider_values.get(key, 0.0))
        val = round(float(np.clip(raw_val, spec["min"], spec["max"])), 2)
        entry = {
            "key": key,
            "label": spec["label"],
            "value": val,
            "unit": spec["unit"],
            "tier": spec["tier"],
            "reference_view": spec["reference_views_label"],
            "modified": abs(val) > 1e-4,
        }
        all_tools.append(entry)
        if entry["modified"]:
            applied_list.append(entry)

    payload: dict[str, Any] = {
        "project": "Pro Sicht - Fotoğraftan 3D Burun Simülasyonu",
        "session_id": session_id,
        "person_label": person_label,
        "scale_convention": "1.0 GLTF/OBJ unit = 1.0 meter (1000.0 mm)",
        "generation_time_seconds": rec.elapsed_seconds,
        "compute_device": rec.device_used,
        "views_used": rec.views_used,
        "video_frames_used": rec.video_frames_used,
        "detected_initial_deviation_mm": rec.detected_deviation_mm,
        "modified_tools_count": len(applied_list),
        "applied_changes": applied_list,
        "all_tool_values": all_tools,
    }
    if measurements is not None:
        payload["clinical_measurements"] = measurements
    return payload
