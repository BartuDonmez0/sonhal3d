from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"


@dataclass
class HeadTemplateData:
    # Subdivided high-res mesh topology (1 unit = 1 meter = 1000 mm, centered at head pivot)
    vertices: np.ndarray  # (N_v, 3) float32 in meters
    uvs: np.ndarray  # (N_vt, 2) float32 in [0, 1]
    faces_v: np.ndarray  # (N_f, 3) int32 indices into vertices
    faces_vt: np.ndarray  # (N_f, 3) int32 indices into uvs
    is_eye_vertex: np.ndarray  # (N_v,) bool
    is_eye_face: np.ndarray  # (N_f,) bool
    # All 468 MediaPipe landmarks mapped onto subdivided mesh via (face_idx, bary_coords)
    mp468_face_idx: np.ndarray  # (468,) int32
    mp468_bary: np.ndarray  # (468, 3) float32
    mp468_canonical_3d: np.ndarray  # (468, 3) float32 in meters on base template
    # 105 direct FLAME-MediaPipe high-confidence landmark indices
    direct105_indices: np.ndarray  # (105,) int32
    # UV masks
    uv_face_mask: np.ndarray  # (256, 256) float32 [0..1]
    uv_face_eye_mask: np.ndarray  # (256, 256) float32 [0..1]


def _compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(vertices, dtype=np.float64)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (vn / norms).astype(np.float32)


def _subdivide_uv_mesh_phong(
    vertices: np.ndarray,
    uvs: np.ndarray,
    faces_v: np.ndarray,
    faces_vt: np.ndarray,
    is_eye_vertex: np.ndarray,
    phong_alpha: float = 0.38,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """1-step curved Phong midpoint subdivision on both 3D geometry and UV islands simultaneously.
    Turns 9,976 triangles into 39,904 silky-smooth organic triangles while preserving UV seams cleanly.
    """
    normals = _compute_vertex_normals(vertices, faces_v)

    # Build unique 3D edges and unique UV edges
    v_edge_map: dict[tuple[int, int], int] = {}
    vt_edge_map: dict[tuple[int, int], int] = {}

    new_v_list: list[np.ndarray] = []
    new_eye_list: list[bool] = []
    new_vt_list: list[np.ndarray] = []

    n_v0 = len(vertices)
    n_vt0 = len(uvs)

    def get_v_mid(i0: int, i1: int) -> int:
        key = (i0, i1) if i0 < i1 else (i1, i0)
        idx = v_edge_map.get(key)
        if idx is not None:
            return idx
        p0, p1 = vertices[i0], vertices[i1]
        n0, n1 = normals[i0], normals[i1]
        mid_lin = 0.5 * (p0 + p1)
        # Phong tangent plane projection for smooth organic curvature
        d01 = p1 - p0
        q0 = mid_lin - 0.5 * np.dot(d01, n0) * n0
        q1 = mid_lin + 0.5 * np.dot(d01, n1) * n1
        mid_phong = (1.0 - phong_alpha) * mid_lin + phong_alpha * 0.5 * (q0 + q1)
        idx = n_v0 + len(new_v_list)
        v_edge_map[key] = idx
        new_v_list.append(mid_phong)
        new_eye_list.append(bool(is_eye_vertex[i0] and is_eye_vertex[i1]))
        return idx

    def get_vt_mid(t0: int, t1: int) -> int:
        key = (t0, t1) if t0 < t1 else (t1, t0)
        idx = vt_edge_map.get(key)
        if idx is not None:
            return idx
        mid_uv = 0.5 * (uvs[t0] + uvs[t1])
        idx = n_vt0 + len(new_vt_list)
        vt_edge_map[key] = idx
        new_vt_list.append(mid_uv)
        return idx

    sub_fv = np.empty((len(faces_v) * 4, 3), dtype=np.int32)
    sub_fvt = np.empty((len(faces_vt) * 4, 3), dtype=np.int32)

    for f_idx in range(len(faces_v)):
        v0, v1, v2 = int(faces_v[f_idx, 0]), int(faces_v[f_idx, 1]), int(faces_v[f_idx, 2])
        t0, t1, t2 = int(faces_vt[f_idx, 0]), int(faces_vt[f_idx, 1]), int(faces_vt[f_idx, 2])

        vm01 = get_v_mid(v0, v1)
        vm12 = get_v_mid(v1, v2)
        vm20 = get_v_mid(v2, v0)

        tm01 = get_vt_mid(t0, t1)
        tm12 = get_vt_mid(t1, t2)
        tm20 = get_vt_mid(t2, t0)

        base = f_idx * 4
        sub_fv[base + 0] = [v0, vm01, vm20]
        sub_fv[base + 1] = [v1, vm12, vm01]
        sub_fv[base + 2] = [v2, vm20, vm12]
        sub_fv[base + 3] = [vm01, vm12, vm20]

        sub_fvt[base + 0] = [t0, tm01, tm20]
        sub_fvt[base + 1] = [t1, tm12, tm01]
        sub_fvt[base + 2] = [t2, tm20, tm12]
        sub_fvt[base + 3] = [tm01, tm12, tm20]

    all_v = np.vstack([vertices, np.array(new_v_list, dtype=np.float32)]).astype(np.float32)
    all_vt = np.vstack([uvs, np.array(new_vt_list, dtype=np.float32)]).astype(np.float32)
    all_eye = np.concatenate([is_eye_vertex, np.array(new_eye_list, dtype=bool)])
    return all_v, all_vt, sub_fv, sub_fvt, all_eye


def _sculpt_anatomical_nostrils(vertices: np.ndarray, is_eye_vertex: np.ndarray, mp468_pts: np.ndarray) -> np.ndarray:
    """Adds subtle, realistic anatomical nostril concavities on the basal nose surface
    between the columella (MP 94/19/2) and left/right alar wings (MP 129/358) so the Alt (basal)
    view clearly displays natural nostril openings without breaking watertight topology.
    """
    verts = vertices.copy()
    subnasale = mp468_pts[2]
    columella = mp468_pts[94]
    tip = mp468_pts[4]
    alar_l = mp468_pts[129]  # -X side
    alar_r = mp468_pts[358]  # +X side

    # Left and right nostril centers in meters
    c_y = 0.45 * subnasale[1] + 0.55 * columella[1] + 0.0012
    c_z = 0.52 * subnasale[2] + 0.48 * tip[2] - 0.0035
    x_off = 0.44 * 0.5 * (abs(alar_l[0]) + abs(alar_r[0]))  # ~9 mm from midline

    centers = [
        np.array([-x_off, c_y, c_z], dtype=np.float32),
        np.array([+x_off, c_y, c_z], dtype=np.float32),
    ]
    # Ellipsoidal radii (rx=4.8mm, ry=3.5mm, rz=6.2mm), rotated slightly inward toward tip
    radii = np.array([0.0046, 0.0034, 0.0062], dtype=np.float32)
    normals = _compute_vertex_normals(verts, np.zeros((1, 3), dtype=np.int32))  # unused placeholder
    del normals

    head_mask = ~is_eye_vertex
    hv = verts[head_mask]

    for sign, center in zip([-1.0, 1.0], centers):
        diff = hv - center[None, :]
        # Slight inward yaw tilt of elongated nostril oval (~22 deg toward nasal tip)
        ang = sign * np.radians(-22.0)
        ca, sa = np.cos(ang), np.sin(ang)
        lx = ca * diff[:, 0] + sa * diff[:, 2]
        ly = diff[:, 1]
        lz = -sa * diff[:, 0] + ca * diff[:, 2]

        # Only affect underside-facing region below tip height
        r2 = (lx / radii[0]) ** 2 + (ly / radii[1]) ** 2 + (lz / radii[2]) ** 2
        inside = r2 < 2.2
        if np.any(inside):
            w = np.exp(-1.35 * r2[inside])
            # Indent upward (+Y) and slightly inward (-Z) along nostril canal (~3.2 mm depth)
            hv[inside, 1] += w * 0.0031
            hv[inside, 2] -= w * 0.0014

    verts[head_mask] = hv
    return verts


_CACHED_TEMPLATE: HeadTemplateData | None = None


def get_head_template() -> HeadTemplateData:
    global _CACHED_TEMPLATE
    if _CACHED_TEMPLATE is not None:
        return _CACHED_TEMPLATE

    obj_path = ASSETS_DIR / "head_template.obj"
    mp_emb_path = ASSETS_DIR / "mediapipe_landmark_embedding.npz"
    canon_path = ASSETS_DIR / "canonical_face_model.obj"
    uv_face_path = ASSETS_DIR / "uv_face_mask.png"
    uv_eye_path = ASSETS_DIR / "uv_face_eye_mask.png"

    vs_list, vts_list, fv_list, fvt_list = [], [], [], []
    with open(obj_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                vs_list.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("vt "):
                vts_list.append([float(x) for x in line.split()[1:3]])
            elif line.startswith("f "):
                parts = line.split()[1:4]
                fv_list.append([int(p.split("/")[0]) - 1 for p in parts])
                fvt_list.append([int(p.split("/")[1]) - 1 for p in parts])

    raw_v = np.array(vs_list, dtype=np.float32)  # (5023, 3)
    raw_vt = np.array(vts_list, dtype=np.float32)  # (5118, 2)
    raw_fv = np.array(fv_list, dtype=np.int32)  # (9976, 3)
    raw_fvt = np.array(fvt_list, dtype=np.int32)  # (9976, 3)

    # Vertices [3931:5023] in FLAME topology are the left and right eyeballs
    raw_is_eye = np.zeros(len(raw_v), dtype=bool)
    raw_is_eye[3931:] = True

    # Center the head around a clean anatomical pivot (X=0 midline, Y=nose-center, Z=ear-to-face center)
    mp_emb = np.load(mp_emb_path)
    idx105 = mp_emb["landmark_indices"].astype(np.int32)
    f105 = mp_emb["lmk_face_idx"].astype(np.int32)
    b105 = mp_emb["lmk_b_coords"].astype(np.float32)
    pts105_raw = np.einsum("ij,ijk->ik", b105, raw_v[raw_fv[f105]])

    # Center around midpoint of head bounding box in Z, nose bridge/tip center in Y, exact X=0 symmetry
    head_only_v = raw_v[~raw_is_eye]
    pivot = np.array(
        [
            0.0,
            float(0.5 * (head_only_v[:, 1].min() + head_only_v[:, 1].max()) + 0.015),
            float(0.5 * (head_only_v[:, 2].min() + head_only_v[:, 2].max()) + 0.015),
        ],
        dtype=np.float32,
    )
    raw_v = raw_v - pivot[None, :]
    pts105 = pts105_raw - pivot[None, :]

    # Map all 468 MediaPipe canonical face landmarks onto centered FLAME head
    cvs_list = []
    with open(canon_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                cvs_list.append([float(x) for x in line.split()[1:4]])
    canon_v = np.array(cvs_list, dtype=np.float32)  # (468, 3)

    tps = RBFInterpolator(canon_v[idx105], pts105, kernel="thin_plate_spline", smoothing=1e-6)
    approx_mp468 = tps(canon_v).astype(np.float32)
    # Enforce exact X symmetry for midline landmarks
    midline_mp = [10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 164, 0, 11, 12, 13, 14, 15, 16, 17, 18, 200, 199, 175, 152]
    for m_id in midline_mp:
        approx_mp468[m_id, 0] = 0.0

    # Subdivide mesh (Phong curved midpoint subdivision -> 39,904 smooth triangles)
    sub_v, sub_vt, sub_fv, sub_fvt, sub_is_eye = _subdivide_uv_mesh_phong(
        raw_v, raw_vt, raw_fv, raw_fvt, raw_is_eye, phong_alpha=0.36
    )

    # Project 468 landmarks onto subdivided outer head surface (excluding eyeball spheres)
    head_face_mask = ~np.any(sub_is_eye[sub_fv], axis=1)
    head_face_indices = np.nonzero(head_face_mask)[0]
    head_tris = sub_v[sub_fv[head_face_mask]]  # (N_hf, 3, 3)
    centroids = head_tris.mean(axis=1)
    tree = cKDTree(centroids)
    _, cand_ids = tree.query(approx_mp468, k=16)  # (468, 16)

    mp468_face_idx = np.empty(len(approx_mp468), dtype=np.int32)
    closest_pts = np.empty_like(approx_mp468)
    for i in range(len(approx_mp468)):
        c_tris = head_tris[cand_ids[i]]  # (16, 3, 3)
        q_pts = np.repeat(approx_mp468[i : i + 1], 16, axis=0)
        c_proj = trimesh.triangles.closest_point(c_tris, q_pts)
        dists = np.sum((c_proj - approx_mp468[i]) ** 2, axis=1)
        best = int(np.argmin(dists))
        mp468_face_idx[i] = head_face_indices[cand_ids[i, best]]
        closest_pts[i] = c_proj[best]

    tris = sub_v[sub_fv[mp468_face_idx]]
    mp468_bary = trimesh.triangles.points_to_barycentric(tris, closest_pts).astype(np.float32)

    # Sculpt subtle anatomical nostril cavities so the basal (Alt) view looks clean and realistic
    mp468_on_surf = np.einsum("ij,ijk->ik", mp468_bary, sub_v[sub_fv[mp468_face_idx]])
    sub_v = _sculpt_anatomical_nostrils(sub_v, sub_is_eye, mp468_on_surf)
    mp468_canonical_3d = np.einsum("ij,ijk->ik", mp468_bary, sub_v[sub_fv[mp468_face_idx]]).astype(np.float32)

    uv_face = cv2.imread(str(uv_face_path), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    uv_eye = cv2.imread(str(uv_eye_path), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0

    is_eye_face = np.any(sub_is_eye[sub_fv], axis=1)

    _CACHED_TEMPLATE = HeadTemplateData(
        vertices=sub_v,
        uvs=sub_vt,
        faces_v=sub_fv,
        faces_vt=sub_fvt,
        is_eye_vertex=sub_is_eye,
        is_eye_face=is_eye_face,
        mp468_face_idx=mp468_face_idx,
        mp468_bary=mp468_bary,
        mp468_canonical_3d=mp468_canonical_3d,
        direct105_indices=idx105,
        uv_face_mask=uv_face,
        uv_face_eye_mask=uv_eye,
    )
    return _CACHED_TEMPLATE
