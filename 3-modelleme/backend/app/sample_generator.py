from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .flame_template import _compute_vertex_normals, get_head_template
from .nose_morphs import compute_nose_morph_deltas


def _procedural_realistic_face_uv_texture(tex_size: int = 1024) -> np.ndarray:
    """Synthesizes a clean, 100% open-license procedural studio portrait UV texture
    (realistic skin tone, irises/pupils, eyebrows, eyelashes, vermilion lips, nostrils)
     onto the FLAME UV layout so MediaPipe FaceLandmarker detects multi-angle renders & video!
    """
    tpl = get_head_template()
    s = tex_size

    # Base warm Mediterranean skin tone with subtle pore micro-texture
    rng = np.random.default_rng(7)
    canvas = np.zeros((s, s, 3), dtype=np.float32)
    canvas[:, :] = [219.0, 179.0, 156.0]
    pores = rng.normal(0.0, 2.5, size=(s, s, 1)).astype(np.float32)
    pores = cv2.GaussianBlur(pores, (3, 3), 0.7)[:, :, None]
    canvas += pores

    # Map every triangle's 3D anatomical coordinates onto UV canvas for feature painting
    uv_px = np.empty_like(tpl.uvs, dtype=np.float32)
    uv_px[:, 0] = tpl.uvs[:, 0] * (s - 1)
    uv_px[:, 1] = (1.0 - tpl.uvs[:, 1]) * (s - 1)

    mp = tpl.mp468_canonical_3d
    # Paint facial features in UV space per vertex and rasterize smoothly
    v_col = np.broadcast_to(np.array([219.0, 179.0, 156.0], dtype=np.float32), (len(tpl.vertices), 3)).copy()
    v = tpl.vertices

    # Cheek warmth & forehead/chin natural tonal variation
    for side in (-1.0, 1.0):
        cheek_c = np.array([side * 0.045, 0.008, 0.058], dtype=np.float32)
        d2 = np.sum(((v - cheek_c) / np.array([0.032, 0.026, 0.035])) ** 2, axis=1)
        blush = np.exp(-1.2 * d2)[:, None]
        v_col = v_col * (1.0 - 0.14 * blush) + np.array([214.0, 142.0, 132.0]) * (0.14 * blush)

    # Eyebrows (dark brown arches above eyes -> crucial for MediaPipe detection!)
    brow_ids_l = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
    brow_ids_r = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
    for b_ids in (brow_ids_l, brow_ids_r):
        b_pts = mp[b_ids]
        d_min = np.min(np.linalg.norm(v[:, None, :] - b_pts[None, :, :], axis=2), axis=1)
        w_b = np.exp(-((d_min / 0.0048) ** 2))[:, None]
        v_col = v_col * (1.0 - 0.82 * w_b) + np.array([46.0, 34.0, 28.0]) * (0.82 * w_b)

    # Eyelash / eyeliner rim around eyelids
    lid_ids_l = [33, 160, 158, 133, 153, 144]
    lid_ids_r = [263, 387, 385, 362, 380, 373]
    for l_ids in (lid_ids_l, lid_ids_r):
        l_pts = mp[l_ids]
        d_min = np.min(np.linalg.norm(v[:, None, :] - l_pts[None, :, :], axis=2), axis=1)
        w_l = np.exp(-((d_min / 0.0024) ** 2)) * (~tpl.is_eye_vertex)
        v_col = v_col * (1.0 - 0.72 * w_l[:, None]) + np.array([38.0, 26.0, 24.0]) * (0.72 * w_l[:, None])

    # Eyeballs: crisp white sclera + rich hazel-brown iris + dark pupil!
    eye_mask = tpl.is_eye_vertex
    if np.any(eye_mask):
        ev = v[eye_mask]
        ecol = np.broadcast_to(np.array([244.0, 241.0, 238.0], dtype=np.float32), (len(ev), 3)).copy()
        for eye_c_ids in ([33, 133], [263, 362]):
            ec = 0.5 * (mp[eye_c_ids[0]] + mp[eye_c_ids[1]])
            # Front pole of eye looks along +Z at (ec_x, ec_y + 1mm)
            r_xy = np.sqrt((ev[:, 0] - ec[0]) ** 2 + (ev[:, 1] - (ec[1] + 0.0005)) ** 2)
            front_hem = ev[:, 2] > (ec[2] - 0.006)
            iris = front_hem & (r_xy < 0.0058)
            pupil = front_hem & (r_xy < 0.0023)
            limbus = front_hem & (r_xy >= 0.0049) & (r_xy < 0.0059)
            ecol[iris] = [96.0, 68.0, 44.0]
            ecol[limbus] = [44.0, 32.0, 24.0]
            ecol[pupil] = [16.0, 14.0, 14.0]
        v_col[eye_mask] = ecol

    # Vermilion lips (upper & lower lip landmarks)
    lip_ids = [
        61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
        146, 91, 181, 84, 17, 314, 405, 321, 375, 78, 13, 14, 308,
    ]
    l_pts = mp[lip_ids]
    d_lip = np.min(np.linalg.norm(v[:, None, :] - l_pts[None, :, :], axis=2), axis=1)
    w_lip = np.exp(-((d_lip / 0.0052) ** 2))[:, None]
    v_col = v_col * (1.0 - 0.68 * w_lip) + np.array([182.0, 98.0, 96.0]) * (0.68 * w_lip)

    # Hair cap on scalp & back of head so silhouette looks like a real person
    hair_w = np.clip((v[:, 1] - 0.068) / 0.022, 0.0, 1.0)
    hair_back = np.clip((-0.005 - v[:, 2]) / 0.025, 0.0, 1.0) * np.clip((v[:, 1] + 0.06) / 0.03, 0.0, 1.0)
    w_hair = np.maximum(hair_w, hair_back)[:, None] * (~tpl.is_eye_vertex)[:, None]
    v_col = v_col * (1.0 - 0.88 * w_hair) + np.array([42.0, 32.0, 27.0]) * (0.88 * w_hair)

    # Nostril shadow
    subnasale = mp[2]
    tip = mp[4]
    for sign in (-1.0, 1.0):
        nc = np.array([sign * 0.0085, 0.5 * (subnasale[1] + tip[1]) - 0.003, 0.5 * (subnasale[2] + tip[2]) - 0.003])
        dn = np.sum(((v - nc) / np.array([0.0045, 0.0035, 0.0055])) ** 2, axis=1)
        wn = np.exp(-1.5 * dn)[:, None]
        v_col *= 1.0 - 0.65 * wn

    # Rasterize vertex colors onto UV map
    for f_idx in range(len(tpl.faces_vt)):
        pts = np.round(uv_px[tpl.faces_vt[f_idx]]).astype(np.int32)
        fc = np.mean(v_col[tpl.faces_v[f_idx]], axis=0)
        cv2.fillConvexPoly(canvas, pts, (float(fc[0]), float(fc[1]), float(fc[2])))

    canvas = cv2.GaussianBlur(canvas, (5, 5), 1.0)
    canvas += pores * 0.8
    return np.clip(canvas, 0.0, 255.0).astype(np.uint8)


def _render_perspective_head_shot(
    verts_m: np.ndarray,
    normals: np.ndarray,
    uvs_gltf: np.ndarray,
    faces_v: np.ndarray,
    faces_vt: np.ndarray,
    tex_rgb: np.ndarray,
    yaw_deg: float,
    pitch_deg: float = 0.0,
    img_w: int = 720,
    img_h: int = 900,
) -> np.ndarray:
    """Fast software Z-buffer renderer producing clean studio-lit portrait photos at any yaw angle."""
    # Rotate head around Y by yaw_deg, then around X by pitch_deg
    ya = np.radians(yaw_deg)
    pa = np.radians(pitch_deg)
    cy, sy = np.cos(ya), np.sin(ya)
    cp, sp = np.cos(pa), np.sin(pa)
    R_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    R_x = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
    R = R_x @ R_y

    rv = verts_m @ R.T
    rn = normals @ R.T

    cam_dist = 0.56
    f_px = 1.22 * max(img_w, img_h)
    cx, cy_p = img_w * 0.5, img_h * 0.50

    zc = cam_dist - rv[:, 2]
    px = f_px * (rv[:, 0] / zc) + cx
    py = f_px * (-rv[:, 1] / zc) + cy_p

    # Soft studio background gradient
    yy = np.linspace(0.0, 1.0, img_h, dtype=np.float32)[:, None]
    bg = (238.0 - 22.0 * yy)[:, :, None] * np.array([[[0.97, 0.98, 1.0]]], dtype=np.float32)
    img = np.broadcast_to(bg, (img_h, img_w, 3)).astype(np.uint8).copy()

    # Back-to-front painter's sort on triangles with back-face culling (fast & clean in OpenCV!)
    v0 = rv[faces_v[:, 0]]
    v1 = rv[faces_v[:, 1]]
    v2 = rv[faces_v[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    front_facing = fn[:, 2] > 0.0
    vis_f = np.nonzero(front_facing)[0]

    tri_z = (zc[faces_v[vis_f, 0]] + zc[faces_v[vis_f, 1]] + zc[faces_v[vis_f, 2]]) / 3.0
    # Sort farthest to nearest
    order = vis_f[np.argsort(-tri_z)]

    # Sample per-face color from UV texture + studio 3-point lighting
    ts = tex_rgb.shape[0]
    tri_uv_mid = np.mean(uvs_gltf[faces_vt[order]], axis=1)
    ux = np.clip((tri_uv_mid[:, 0] * (ts - 1)).astype(np.int32), 0, ts - 1)
    uy = np.clip((tri_uv_mid[:, 1] * (ts - 1)).astype(np.int32), 0, ts - 1)
    base_cols = tex_rgb[uy, ux].astype(np.float32)

    tri_n = np.mean(rn[faces_v[order]], axis=1)
    tri_n /= np.maximum(np.linalg.norm(tri_n, axis=1, keepdims=True), 1e-8)

    key_dir = np.array([0.22, 0.32, 0.92], dtype=np.float32)
    fill_dir = np.array([-0.35, 0.10, 0.93], dtype=np.float32)
    shade = (
        0.52
        + 0.36 * np.clip(tri_n @ key_dir, 0.0, 1.0)
        + 0.16 * np.clip(tri_n @ fill_dir, 0.0, 1.0)
    )
    lit_cols = np.clip(base_cols * shade[:, None], 0.0, 255.0).astype(np.uint8)

    pts2d_all = np.stack([px, py], axis=1)
    tri_pts = np.round(pts2d_all[faces_v[order]]).astype(np.int32)

    for pts, col in zip(tri_pts, lit_cols):
        cv2.fillConvexPoly(img, pts, (int(col[0]), int(col[1]), int(col[2])), lineType=cv2.LINE_AA)

    return img


def ensure_sample_dataset(out_dir: Path) -> dict[str, Path]:
    """Generates a complete, ready-to-test multi-view portrait + 5s video dataset of a test volunteer
    with a distinct dorsal hump (+3.2 mm kemer), slight droop (-5 deg), and slight nasal axis tilt
    so all 12 tools, validation, video extraction, and clinical views can be tested immediately.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    expected = {
        "front": out_dir / "ornek_on_0.jpg",
        "right_45": out_dir / "ornek_sag_capraz_45.jpg",
        "left_45": out_dir / "ornek_sol_capraz_45.jpg",
        "right_90": out_dir / "ornek_sag_profil_90.jpg",
        "left_90": out_dir / "ornek_sol_profil_90.jpg",
        "video": out_dir / "ornek_kisa_video.mp4",
    }
    if all(p.exists() for p in expected.values()):
        return expected

    tpl = get_head_template()
    morphs = compute_nose_morph_deltas(tpl.vertices, tpl.is_eye_vertex, tpl.mp468_canonical_3d)

    # Give our demo volunteer a clear dorsal hump (+3.2mm kemer), slightly wider alar base (+1.8mm),
    # slight tip droop (-6 deg), and slight X deviation so surgical before/after tools shine!
    verts = tpl.vertices.copy()
    verts += 3.2 * morphs["dorsal_hump"]
    verts += 1.6 * morphs["alar_base_width"]
    verts += 1.2 * morphs["tip_width"]
    rad = np.radians(-6.0)
    verts += float(np.sin(rad)) * morphs["tip_rotation_tan"] + float(np.cos(rad) - 1.0) * morphs["tip_rotation_rad"]
    # Slight broader jaw/cheekbone identity so volunteer is distinct from base template
    verts[:, 0] *= 1.04
    verts[:, 1] *= 0.98

    normals = _compute_vertex_normals(verts, tpl.faces_v)
    uvs_gltf = tpl.uvs.copy()
    uvs_gltf[:, 1] = 1.0 - uvs_gltf[:, 1]
    tex_rgb = _procedural_realistic_face_uv_texture(tex_size=1024)

    angle_map = {
        "front": 0.0,
        "right_45": 40.0,
        "left_45": -40.0,
        "right_90": 68.0,
        "left_90": -68.0,
    }
    for key, yaw in angle_map.items():
        rgb = _render_perspective_head_shot(
            verts, normals, uvs_gltf, tpl.faces_v, tpl.faces_vt, tex_rgb, yaw_deg=yaw
        )
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(expected[key]), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    # Generate 5-second head turn MP4 video (15 fps * 5s = 75 frames, smooth turn from -55 to +55 deg)
    vid_w, vid_h = 540, 675
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(expected["video"]), fourcc, 15.0, (vid_w, vid_h))
    for yaw in np.linspace(-52.0, 52.0, 45):
        rgb = _render_perspective_head_shot(
            verts, normals, uvs_gltf, tpl.faces_v, tpl.faces_vt, tex_rgb, yaw_deg=float(yaw), img_w=vid_w, img_h=vid_h
        )
        writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    writer.release()

    return expected
