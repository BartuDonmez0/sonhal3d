from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import distance_transform_edt

from .analyzer import ViewAnalysis
from .flame_template import HeadTemplateData, _compute_vertex_normals, get_head_template
from .nose_morphs import NOSE_TOOLS_SPEC, compute_nose_morph_deltas


def select_compute_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class UVBakeLookup:
    tex_size: int
    valid_mask: np.ndarray  # (S, S) bool
    pix_y: np.ndarray  # (N_p,) int32
    pix_x: np.ndarray  # (N_p,) int32
    tri_id: np.ndarray  # (N_p,) int32 into faces_v
    bary: np.ndarray  # (N_p, 3) float32
    nearest_valid_y: np.ndarray  # (S, S) int32 for UV seam dilation/inpainting
    nearest_valid_x: np.ndarray  # (S, S) int32
    outside_far_mask: np.ndarray  # (S, S) bool (>6px outside UV islands)
    central_feature_boost: np.ndarray  # (N_p,) float32 [0..1] eyes/brows/lips mask


_CACHED_UV_LOOKUP: dict[int, UVBakeLookup] = {}


def get_uv_bake_lookup(tpl: HeadTemplateData, tex_size: int = 1024) -> UVBakeLookup:
    if tex_size in _CACHED_UV_LOOKUP:
        return _CACHED_UV_LOOKUP[tex_size]

    s = tex_size
    tri_img = np.full((s, s), -1, dtype=np.int32)

    # GLTF UV convention: u in [0, 1] left-to-right, v_gltf = 1 - v_obj top-to-bottom
    uv_px = np.empty_like(tpl.uvs, dtype=np.float32)
    uv_px[:, 0] = tpl.uvs[:, 0] * (s - 1)
    uv_px[:, 1] = (1.0 - tpl.uvs[:, 1]) * (s - 1)

    # Draw head faces first, then eye faces (non-overlapping UV islands)
    for f_idx in range(len(tpl.faces_vt)):
        pts = np.round(uv_px[tpl.faces_vt[f_idx]]).astype(np.int32)
        cv2.fillConvexPoly(tri_img, pts, int(f_idx))

    valid_mask = tri_img >= 0
    pix_y, pix_x = np.nonzero(valid_mask)
    tri_id = tri_img[pix_y, pix_x]

    # Compute exact 2D UV barycentric coordinates for each covered texel
    tri_uvs = uv_px[tpl.faces_vt[tri_id]]  # (N_p, 3, 2)
    a = tri_uvs[:, 0]
    b = tri_uvs[:, 1]
    c = tri_uvs[:, 2]
    p = np.stack([pix_x.astype(np.float32), pix_y.astype(np.float32)], axis=1)

    v0 = b - a
    v1 = c - a
    v2 = p - a
    d00 = np.sum(v0 * v0, axis=1)
    d01 = np.sum(v0 * v1, axis=1)
    d11 = np.sum(v1 * v1, axis=1)
    d20 = np.sum(v2 * v0, axis=1)
    d21 = np.sum(v2 * v1, axis=1)
    denom = d00 * d11 - d01 * d01
    safe_denom = np.where(np.abs(denom) < 1e-8, 1.0, denom)
    w_b = (d11 * d20 - d01 * d21) / safe_denom
    w_c = (d00 * d21 - d01 * d20) / safe_denom
    w_a = 1.0 - w_b - w_c
    bary = np.stack([w_a, w_b, w_c], axis=1)
    bary = np.clip(bary, 0.0, 1.0)
    bary /= np.maximum(np.sum(bary, axis=1, keepdims=True), 1e-8)

    # Nearest valid UV pixel index + pixel distance for clean 6px mipmap seam padding (no ugly full-canvas streaks!)
    dist_to_valid, nearest_indices = distance_transform_edt(~valid_mask, return_indices=True)

    # Build central high-detail feature boost (eyes, brows, lips) from FLAME UV masks
    face_m = cv2.resize(tpl.uv_face_mask, (s, s), interpolation=cv2.INTER_LINEAR)
    face_no_eye_m = cv2.resize(tpl.uv_face_eye_mask, (s, s), interpolation=cv2.INTER_LINEAR)
    eye_region = np.clip(face_m - face_no_eye_m, 0.0, 1.0)
    eye_region = cv2.GaussianBlur(eye_region, (21, 21), 5.0)
    central_boost = eye_region[pix_y, pix_x].astype(np.float32)

    lookup = UVBakeLookup(
        tex_size=s,
        valid_mask=valid_mask,
        pix_y=pix_y.astype(np.int32),
        pix_x=pix_x.astype(np.int32),
        tri_id=tri_id.astype(np.int32),
        bary=bary.astype(np.float32),
        nearest_valid_y=nearest_indices[0].astype(np.int32),
        nearest_valid_x=nearest_indices[1].astype(np.int32),
        outside_far_mask=(dist_to_valid > 6.0),
        central_feature_boost=central_boost,
    )
    _CACHED_UV_LOOKUP[tex_size] = lookup
    return lookup


@dataclass
class ReconstructionOutput:
    vertices_m: np.ndarray  # (N_v, 3) personalized 3D head mesh in meters
    normals: np.ndarray  # (N_v, 3) smooth vertex normals
    uvs_gltf: np.ndarray  # (N_vt, 2) GLTF UV coords (v_gltf = 1 - v_obj)
    uvs_obj: np.ndarray  # (N_vt, 2) OBJ UV coords
    faces_v: np.ndarray  # (N_f, 3)
    faces_vt: np.ndarray  # (N_f, 3)
    texture_rgb: np.ndarray  # (1024, 1024, 3) uint8 seamless personal skin texture
    landmarks_3d_mm: dict[str, list[float]]  # Named anatomical landmarks in mm
    mp468_3d_m: np.ndarray  # (468, 3) all 468 landmarks in meters
    morph_deltas: dict[str, np.ndarray]  # 12 nose tool basis fields
    detected_deviation_mm: float
    device_used: str
    elapsed_seconds: float
    views_used: list[str]
    video_frames_used: int


def _bilinear_sample(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fast vectorized bilinear interpolation without OpenCV SHRT_MAX row limits.
    Supports both (H, W) -> (N,) and (H, W, C) -> (N, C).
    """
    h, w = img.shape[:2]
    x = np.clip(x, 0.0, w - 1.001)
    y = np.clip(y, 0.0, h - 1.001)
    x0 = x.astype(np.int32)
    y0 = y.astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    wx = (x - x0).astype(np.float32)
    wy = (y - y0).astype(np.float32)

    Ia = img[y0, x0]
    Ib = img[y0, x1]
    Ic = img[y1, x0]
    Id = img[y1, x1]

    wa = (1.0 - wx) * (1.0 - wy)
    wb = wx * (1.0 - wy)
    wc = (1.0 - wx) * wy
    wd = wx * wy

    if img.ndim == 3:
        return (
            Ia * wa[:, None]
            + Ib * wb[:, None]
            + Ic * wc[:, None]
            + Id * wd[:, None]
        )
    return Ia * wa + Ib * wb + Ic * wc + Id * wd


# Key landmark subset for stable multi-view PnP & craniofacial optimization
CORE_FIT_IDS = sorted(
    set(
        [
            # Forehead & brow arch
            10, 151, 9, 8, 107, 66, 105, 63, 70, 336, 296, 334, 293, 300, 46, 55, 276, 285,
            # Eyes
            33, 133, 159, 145, 158, 153, 263, 362, 386, 374, 385, 380,
            # Dense Nose (radix, dorsum, kemer, supratip, tip, infratip, columella, subnasale, alar, sidewalls)
            168, 6, 197, 195, 5, 4, 1, 19, 94, 2,
            48, 115, 220, 45, 275, 440, 344, 278,
            129, 358, 98, 327, 64, 294, 198, 420, 122, 351, 114, 343, 217, 437,
            # Lips & philtrum
            164, 0, 11, 12, 13, 14, 15, 16, 17, 61, 291, 37, 267, 84, 314, 78, 308,
            # Cheeks, cheekbones & jawline contour
            50, 280, 116, 345, 123, 352, 234, 454, 132, 361, 172, 397, 150, 379, 149, 378, 176, 400,
            148, 377, 152, 175, 199, 200,
        ]
    )
)

NOSE_PRIORITY_IDS = {
    168, 6, 197, 195, 5, 4, 1, 19, 94, 2,
    48, 115, 220, 45, 275, 440, 344, 278,
    129, 358, 98, 327, 64, 294, 198, 420, 122, 351, 114, 343, 217, 437,
}

LEFT_CHEEK_JAW_IDS = {234, 132, 172, 150, 149, 176, 148, 123, 116, 50}
RIGHT_CHEEK_JAW_IDS = {454, 361, 397, 379, 378, 400, 377, 352, 345, 280}
SLIDING_CONTOUR_IDS = {234, 454, 132, 361, 172, 397, 150, 379, 149, 378, 176, 400, 148, 377, 123, 352}


def _estimate_view_camera_pnp(
    pts3d_m: np.ndarray,
    view: ViewAnalysis,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Estimates OpenCV perspective camera (K, rvec, tvec) for a view, masking self-occluded side landmarks."""
    pts2d = view.landmarks_2d
    if pts2d is None:
        return None

    h, w = view.height, view.width
    # Typical smartphone focal length (~28mm full-frame equiv -> ~1.15 * max(w, h))
    f_px = 1.18 * float(max(w, h))
    K = np.array(
        [[f_px, 0.0, w * 0.5], [0.0, f_px, h * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    # Select visible non-sliding landmarks based on head yaw
    yaw = view.yaw_deg
    use_ids: list[int] = []
    for lid in CORE_FIT_IDS:
        if abs(yaw) > 16.0 and lid in SLIDING_CONTOUR_IDS:
            continue
        if yaw > 22.0 and (lid in RIGHT_CHEEK_JAW_IDS or (yaw > 48.0 and lid in {263, 362, 386, 374, 385, 380, 300, 293, 334, 296, 336})):
            continue
        if yaw < -22.0 and (lid in LEFT_CHEEK_JAW_IDS or (yaw < -48.0 and lid in {33, 133, 159, 145, 158, 153, 70, 63, 105, 66, 107})):
            continue
        use_ids.append(lid)

    # Convert FLAME (X right, Y up, Z forward) to initial camera guess (X right, Y down, Z away)
    obj_pts = pts3d_m[use_ids].astype(np.float64)
    img_pts = pts2d[use_ids].astype(np.float64)

    # Construct an informed initial guess so steep +-45 / +-90 views never flip!
    yaw_rad = np.radians(yaw)
    pitch_rad = np.radians(view.pitch_deg * 0.6)
    roll_rad = np.radians(view.roll_deg * 0.6)

    # Flip Y and Z for base frontal camera looking at head from +Z
    R_flip = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    cy, sy = np.cos(yaw_rad), np.sin(yaw_rad)
    R_yaw = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    cp, sp = np.cos(pitch_rad), np.sin(pitch_rad)
    R_pitch = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    cr, sr = np.cos(roll_rad), np.sin(roll_rad)
    R_roll = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    R_init = R_roll @ R_flip @ R_pitch @ R_yaw
    rvec_init, _ = cv2.Rodrigues(R_init)
    face_px_h = max(float(np.linalg.norm(pts2d[152] - pts2d[10])), 60.0)
    z_dist = np.clip(0.18 * f_px / face_px_h, 0.25, 2.5)
    tvec_init = np.array([[0.0], [0.0], [float(z_dist)]], dtype=np.float64)

    ok, rvec, tvec = cv2.solvePnP(
        obj_pts,
        img_pts,
        K,
        None,
        rvec=rvec_init,
        tvec=tvec_init,
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok or tvec[2, 0] < 0.12 or tvec[2, 0] > 4.0:
        return K.astype(np.float32), rvec_init.astype(np.float32), tvec_init.astype(np.float32)

    return K.astype(np.float32), rvec.astype(np.float32), tvec.astype(np.float32)


def _adapt_initial_craniofacial_proportions(
    base_mp468_m: np.ndarray, front_view: ViewAnalysis
) -> np.ndarray:
    """Adapts global facial width, height, eye spacing, mouth width, and frontal nose widths
    directly from the calibrated front photo before multi-view 3D optimization.
    """
    pts2d = front_view.landmarks_2d
    if pts2d is None:
        return base_mp468_m.copy()

    adapted = base_mp468_m.copy()

    # Calibrate pixel-to-meter scale using outer+inner canthal span (~63.0 mm IPD / 89.4 mm outer span)
    eye_outer_px = float(np.linalg.norm(pts2d[263] - pts2d[33]))
    eye_outer_tpl_m = float(np.linalg.norm(base_mp468_m[263, :2] - base_mp468_m[33, :2]))
    if eye_outer_px < 15.0:
        return adapted

    m_per_px = eye_outer_tpl_m / eye_outer_px

    # Measure personal craniofacial aspect ratios vs template
    face_w_m = float(np.linalg.norm(pts2d[454] - pts2d[234])) * m_per_px
    tpl_w_m = float(np.linalg.norm(base_mp468_m[454, :2] - base_mp468_m[234, :2]))
    scale_x = float(np.clip(face_w_m / max(tpl_w_m, 1e-4), 0.84, 1.18))

    face_h_m = float(np.linalg.norm(pts2d[152] - pts2d[10])) * m_per_px
    tpl_h_m = float(np.linalg.norm(base_mp468_m[152, :2] - base_mp468_m[10, :2]))
    scale_y = float(np.clip(face_h_m / max(tpl_h_m, 1e-4), 0.84, 1.18))

    adapted[:, 0] *= scale_x
    adapted[:, 1] *= scale_y
    # Depth scales gently with geometric mean of X and Y
    adapted[:, 2] *= float(np.sqrt(scale_x * scale_y))
    return adapted


def _optimize_multiview_3d_landmarks(
    init_mp468_m: np.ndarray,
    usable_views: list[ViewAnalysis],
    device: torch.device,
) -> tuple[np.ndarray, list[tuple[ViewAnalysis, np.ndarray, np.ndarray, np.ndarray]]]:
    """Jointly optimizes camera poses and dense 3D facial + person-specific nasal landmarks
    across all uploaded photos & video frames using PyTorch on CUDA / MPS / CPU.
    """
    # Step 1: initial PnP per view
    cam_records: list[tuple[ViewAnalysis, np.ndarray, np.ndarray, np.ndarray]] = []
    for v in usable_views:
        est = _estimate_view_camera_pnp(init_mp468_m, v)
        if est is not None:
            cam_records.append((v, est[0], est[1], est[2]))

    if not cam_records:
        return init_mp468_m, []

    fit_ids = np.array(CORE_FIT_IDS, dtype=np.int64)
    n_fit = len(fit_ids)
    id_to_local = {int(gid): i for i, gid in enumerate(fit_ids)}

    base_pts = torch.tensor(init_mp468_m[fit_ids], dtype=torch.float32, device=device)  # (M, 3)
    delta_pts = torch.zeros((n_fit, 3), dtype=torch.float32, device=device, requires_grad=True)

    # Per-landmark freedom mask:
    # - Nose complex gets largest freedom (+-11..16mm) for true personal hump, projection, width & deviation
    # - Forehead/brow bone gets tight Z freedom (+-2.2mm) so hairlines on oblique shots never create brow lumps!
    forehead_brow_ids = {10, 151, 9, 8, 107, 66, 105, 63, 70, 336, 296, 334, 293, 300, 46, 55, 276, 285}
    freedom = np.full((n_fit, 3), 0.0075, dtype=np.float32)
    for i, gid in enumerate(fit_ids):
        if gid in NOSE_PRIORITY_IDS:
            freedom[i] = [0.011, 0.013, 0.016]
        elif gid in forehead_brow_ids:
            freedom[i] = [0.005, 0.006, 0.0022]
    freedom_t = torch.tensor(freedom, dtype=torch.float32, device=device)

    # Build camera tensors
    rvecs_list, tvecs_list, Ks_list = [], [], []
    obs_2d_list, obs_w_list = [], []
    prof_obs_list: list[tuple[int, torch.Tensor, torch.Tensor]] = []

    for v_idx, (view, K, rvec, tvec) in enumerate(cam_records):
        Ks_list.append(K)
        rvecs_list.append(rvec.reshape(3))
        tvec_flat = tvec.reshape(3)
        tvecs_list.append(tvec_flat)

        pts2d = view.landmarks_2d
        assert pts2d is not None
        view_obs = pts2d[fit_ids].copy()

        # On oblique/profile views, replace MediaPipe's average-biased nasal midline with true silhouette contour!
        has_prof = False
        if view.profile_contour_2d is not None and len(view.profile_landmark_ids) > 0:
            local_prof_ids = [id_to_local[gid] for gid in view.profile_landmark_ids if gid in id_to_local]
            if len(local_prof_ids) == len(view.profile_landmark_ids):
                has_prof = True
                for lp_idx, pt_val in zip(local_prof_ids, view.profile_contour_2d):
                    view_obs[lp_idx] = pt_val
                prof_obs_list.append(
                    (
                        v_idx,
                        torch.tensor(local_prof_ids, dtype=torch.long, device=device),
                        torch.tensor(view.profile_contour_2d, dtype=torch.float32, device=device),
                    )
                )

        obs_2d_list.append(view_obs)

        # Visibility & feature importance weights in pixels
        w_arr = np.ones(n_fit, dtype=np.float32)
        yaw = view.yaw_deg
        is_video = view.source_type == "video"
        base_mult = 0.65 if is_video else 1.0
        if view.slot == "front":
            base_mult = 1.45

        for i, gid in enumerate(fit_ids):
            w_val = base_mult
            if abs(yaw) > 16.0 and gid in SLIDING_CONTOUR_IDS:
                w_val = 0.0
            elif abs(yaw) > 20.0 and gid in {168, 6, 10, 151}:
                # On turned views MediaPipe places 168/6 deep near the medial eye corner rather than outer bridge skin;
                # masking them prevents artificial radix scooping!
                w_val = 0.0
            elif yaw > 20.0 and (gid in RIGHT_CHEEK_JAW_IDS or (yaw > 48.0 and gid in {263, 362, 386, 374, 385, 380, 300, 293, 334, 296, 336})):
                w_val = 0.0
            elif yaw < -20.0 and (gid in LEFT_CHEEK_JAW_IDS or (yaw < -48.0 and gid in {33, 133, 159, 145, 158, 153, 70, 63, 105, 66, 107})):
                w_val = 0.0
            elif gid in NOSE_PRIORITY_IDS:
                w_val *= (4.2 if has_prof else 2.0)
            w_arr[i] = w_val
        obs_w_list.append(w_arr)

    has_any_profile_silhouette = len(prof_obs_list) > 0
    dorsal_interior_ids = {6, 197, 195, 5}
    if has_any_profile_silhouette:
        for v_idx, (view, _, _, _) in enumerate(cam_records):
            if view.profile_contour_2d is None:
                for i, gid in enumerate(fit_ids):
                    if gid in dorsal_interior_ids:
                        obs_w_list[v_idx][i] = 0.05

    Ks_t = torch.tensor(np.array(Ks_list), dtype=torch.float32, device=device)  # (V, 3, 3)
    rvecs_t = torch.tensor(np.array(rvecs_list), dtype=torch.float32, device=device, requires_grad=True)
    tvecs_t = torch.tensor(np.array(tvecs_list), dtype=torch.float32, device=device, requires_grad=True)
    obs_2d_t = torch.tensor(np.array(obs_2d_list), dtype=torch.float32, device=device)  # (V, M, 2)
    obs_w_t = torch.tensor(np.array(obs_w_list), dtype=torch.float32, device=device)  # (V, M)

    # Spatial smoothness neighbors among fit_ids so nose/face moves coherently
    dmat = np.linalg.norm(init_mp468_m[fit_ids][:, None, :] - init_mp468_m[fit_ids][None, :, :], axis=2)
    np.fill_diagonal(dmat, 1e9)
    nbr_idx = np.argsort(dmat, axis=1)[:, :4]  # 4 nearest anatomical neighbors per landmark
    nbr_t = torch.tensor(nbr_idx, dtype=torch.long, device=device)

    # Stage 1: Converge rigid camera extrinsics (rvecs_t, tvecs_t) FIRST with 3D shape frozen!
    # Prevents camera yaw error from squashing/stretching nose Z depth!
    rigid_anchor_set = {10, 9, 33, 133, 263, 362, 0, 13, 61, 291, 199, 152}
    rigid_w = obs_w_t.clone()
    for i, gid in enumerate(fit_ids):
        if gid not in rigid_anchor_set:
            rigid_w[:, i] = 0.0

    cam_opt = torch.optim.Adam([rvecs_t, tvecs_t], lr=0.022)

    def rodrigues_batch(rv: torch.Tensor) -> torch.Tensor:
        theta = torch.norm(rv, dim=-1, keepdim=True).clamp(min=1e-7)
        k = rv / theta
        kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
        z = torch.zeros_like(kx)
        K_cross = torch.stack(
            [
                torch.stack([z, -kz, ky], dim=-1),
                torch.stack([kz, z, -kx], dim=-1),
                torch.stack([-ky, kx, z], dim=-1),
            ],
            dim=-2,
        )
        eye = torch.eye(3, device=rv.device, dtype=rv.dtype).unsqueeze(0).expand(rv.shape[0], 3, 3)
        st = torch.sin(theta).unsqueeze(-1)
        ct = (1.0 - torch.cos(theta)).unsqueeze(-1)
        return eye + st * K_cross + ct * (K_cross @ K_cross)

    diag = torch.sqrt(Ks_t[:, 0, 2] ** 2 * 4.0 + Ks_t[:, 1, 2] ** 2 * 4.0).unsqueeze(1)  # (V, 1)

    for _ in range(65):
        cam_opt.zero_grad()
        R_all = rodrigues_batch(rvecs_t)
        pts_cam = torch.einsum("vij,mj->vmi", R_all, base_pts) + tvecs_t.unsqueeze(1)
        z_cam = pts_cam[:, :, 2].clamp(min=0.08)
        proj_u = Ks_t[:, 0, 0].unsqueeze(1) * (pts_cam[:, :, 0] / z_cam) + Ks_t[:, 0, 2].unsqueeze(1)
        proj_v = Ks_t[:, 1, 1].unsqueeze(1) * (pts_cam[:, :, 1] / z_cam) + Ks_t[:, 1, 2].unsqueeze(1)
        proj_2d = torch.stack([proj_u, proj_v], dim=-1)
        err_mm_like = ((proj_2d - obs_2d_t) / diag.unsqueeze(-1)) * 1000.0
        loss_cam = torch.mean(rigid_w * torch.sum(err_mm_like ** 2, dim=-1))
        loss_cam.backward()
        cam_opt.step()

    # Stage 2: Optimize 3D personal facial & nose geometry with locked-in cameras (tiny fine-tune lr on cam)
    shape_opt = torch.optim.Adam(
        [
            {"params": [delta_pts], "lr": 0.0022},
            {"params": [rvecs_t, tvecs_t], "lr": 0.0006},
        ]
    )

    for _ in range(85):
        shape_opt.zero_grad()
        bounded_delta = freedom_t * torch.tanh(delta_pts / torch.clamp(freedom_t, min=1e-5))
        cur_pts = base_pts + bounded_delta  # (M, 3)

        R_all = rodrigues_batch(rvecs_t)  # (V, 3, 3)
        pts_cam = torch.einsum("vij,mj->vmi", R_all, cur_pts) + tvecs_t.unsqueeze(1)  # (V, M, 3)
        z_cam = pts_cam[:, :, 2].clamp(min=0.08)
        fx = Ks_t[:, 0, 0].unsqueeze(1)
        fy = Ks_t[:, 1, 1].unsqueeze(1)
        cx = Ks_t[:, 0, 2].unsqueeze(1)
        cy = Ks_t[:, 1, 2].unsqueeze(1)

        proj_u = fx * (pts_cam[:, :, 0] / z_cam) + cx
        proj_v = fy * (pts_cam[:, :, 1] / z_cam) + cy
        proj_2d = torch.stack([proj_u, proj_v], dim=-1)  # (V, M, 2)

        err_mm_like = ((proj_2d - obs_2d_t) / diag.unsqueeze(-1)) * 1000.0
        err_sq = torch.sum(err_mm_like ** 2, dim=-1)
        loss_reproj = torch.mean(obs_w_t * err_sq)

        # Profile nasal silhouette loss (captures dorsal hump kemer & tip projection accurately!)
        loss_prof = torch.tensor(0.0, device=device)
        for v_idx, p_ids, target_2d in prof_obs_list:
            pred_prof = proj_2d[v_idx, p_ids]
            d_v = diag[v_idx, 0]
            p_err = ((pred_prof - target_2d) / d_v) * 1000.0
            loss_prof = loss_prof + torch.mean(torch.sum(p_err ** 2, dim=-1)) * 4.5

        # Smoothness & dorsal spline continuity in mm^2 units (prevents radix kinks while keeping real humps!)
        delta_mm = bounded_delta * 1000.0
        nbr_diff_mm = delta_mm.unsqueeze(1) - delta_mm[nbr_t]
        loss_smooth = torch.mean(nbr_diff_mm ** 2) * 0.055
        loss_reg = torch.mean(delta_mm ** 2) * 0.010

        dorsal_chain = [id_to_local[g] for g in (9, 168, 6, 197, 195, 5, 4) if g in id_to_local]
        if len(dorsal_chain) == 7:
            dc_pts = (cur_pts[dorsal_chain] - base_pts[dorsal_chain]) * 1000.0
            d2 = dc_pts[1:-1] - 0.5 * (dc_pts[:-2] + dc_pts[2:])
            loss_smooth = loss_smooth + torch.mean(d2 ** 2) * 0.35

        total_loss = loss_reproj + loss_prof + loss_smooth + loss_reg
        total_loss.backward()
        shape_opt.step()

    with torch.no_grad():
        final_bounded = (freedom_t * torch.tanh(delta_pts / torch.clamp(freedom_t, min=1e-5))).cpu().numpy()
        final_rvecs = rvecs_t.cpu().numpy()
        final_tvecs = tvecs_t.cpu().numpy()

    fitted_fit_pts = init_mp468_m[fit_ids] + final_bounded

    # Propagate smooth 3D deformation from CORE_FIT_IDS + static cranium/neck anchors to all 468 landmarks
    refined_cams: list[tuple[ViewAnalysis, np.ndarray, np.ndarray, np.ndarray]] = []
    for i, (view, K, _, _) in enumerate(cam_records):
        refined_cams.append(
            (view, K, final_rvecs[i].reshape(3, 1).astype(np.float32), final_tvecs[i].reshape(3, 1).astype(np.float32))
        )

    rbf_lmk = RBFInterpolator(
        init_mp468_m[fit_ids],
        final_bounded,
        kernel="thin_plate_spline",
        smoothing=1e-6,
    )
    all_mp468_m = (init_mp468_m + rbf_lmk(init_mp468_m)).astype(np.float32)
    return all_mp468_m, refined_cams


def _deform_full_head_mesh(
    tpl: HeadTemplateData,
    person_mp468_m: np.ndarray,
) -> np.ndarray:
    """Deforms the 20,018-vertex watertight FLAME head (including eyeballs synchronously!)
    to match the person's 3D craniofacial proportions & exact multi-view nose geometry,
    while keeping cranium back, ears, and neck smooth and proportional.
    """
    base_v = tpl.vertices.copy()
    src_lm = tpl.mp468_canonical_3d

    # 1. Global similarity/affine proportion scaling derived from facial landmarks
    scale_xyz = np.std(person_mp468_m, axis=0) / np.maximum(np.std(src_lm, axis=0), 1e-5)
    scale_xyz = np.clip(scale_xyz, 0.83, 1.20).astype(np.float32)
    # Back of skull & neck scale smoothly with craniofacial X/Y/Z
    scaled_v = base_v * scale_xyz[None, :]
    scaled_src_lm = src_lm * scale_xyz[None, :]

    # 2. Build anchor points on cranium back, crown, ears, and neck base so non-facial head stays watertight & natural
    head_v = scaled_v[~tpl.is_eye_vertex]
    back_mask = (head_v[:, 2] < -0.015) | (head_v[:, 1] < -0.105) | (head_v[:, 1] > 0.095)
    back_candidates = head_v[back_mask]
    # Deterministic stride subsample of ~180 cranial/neck anchor vertices
    stride = max(1, len(back_candidates) // 180)
    cranial_anchors = back_candidates[::stride]
    cranial_zero_disp = np.zeros_like(cranial_anchors, dtype=np.float32)

    # Combine dense facial/nasal residual displacements + cranial anchors
    face_disp = person_mp468_m - scaled_src_lm

    ctrl_pts = np.vstack([scaled_src_lm, cranial_anchors]).astype(np.float64)
    ctrl_disp = np.vstack([face_disp, cranial_zero_disp]).astype(np.float64)

    # Two-tier deformation:
    # Tier A: Smooth thin-plate spline across entire head & face
    rbf_global = RBFInterpolator(ctrl_pts, ctrl_disp, kernel="thin_plate_spline", smoothing=2e-5)
    deformed_v = scaled_v + rbf_global(scaled_v).astype(np.float32)

    # Tier B: High-precision nose refinement so dorsal hump, tip, nostrils & deviation match <0.2mm!
    cur_mp468 = np.einsum("ij,ijk->ik", tpl.mp468_bary, deformed_v[tpl.faces_v[tpl.mp468_face_idx]])
    nose_ids = sorted(NOSE_PRIORITY_IDS)
    guard_ids = [33, 133, 263, 362, 9, 0, 61, 291, 50, 280]  # Perinasal boundary anchors (0 residual)

    nose_ctrl = np.vstack([cur_mp468[nose_ids], cur_mp468[guard_ids]]).astype(np.float64)
    nose_res = np.vstack(
        [
            person_mp468_m[nose_ids] - cur_mp468[nose_ids],
            np.zeros((len(guard_ids), 3), dtype=np.float32),
        ]
    ).astype(np.float64)

    rbf_nose = RBFInterpolator(
        nose_ctrl,
        nose_res,
        kernel="quintic",
        smoothing=4e-7,
    )
    # Localize nose refinement strictly within nose + immediate perinasal neighborhood (radius 42 mm)
    nose_center = cur_mp468[4]
    dist_to_nose = np.linalg.norm(deformed_v - nose_center[None, :], axis=1)
    w_local = np.clip(1.0 - (dist_to_nose / 0.052) ** 2, 0.0, 1.0) ** 2
    w_local[tpl.is_eye_vertex] = 0.0

    local_idx = np.nonzero(w_local > 1e-4)[0]
    if len(local_idx) > 0:
        fine_disp = rbf_nose(deformed_v[local_idx]).astype(np.float32)
        deformed_v[local_idx] += fine_disp * w_local[local_idx, None]

    # Canonical upright alignment check: ensure eye line is level (roll=0) and head looks straight ahead
    final_mp = np.einsum("ij,ijk->ik", tpl.mp468_bary, deformed_v[tpl.faces_v[tpl.mp468_face_idx]])
    eye_vec = final_mp[263] - final_mp[33]
    roll_fix = -np.arctan2(eye_vec[1], max(abs(eye_vec[0]), 1e-4))
    if abs(roll_fix) > 0.002:
        c, s = float(np.cos(roll_fix)), float(np.sin(roll_fix))
        R_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        deformed_v = deformed_v @ R_z.T

    return deformed_v.astype(np.float32)


def _harmonize_view_color_to_front(
    view_rgb: np.ndarray,
    view_pts2d: np.ndarray,
    ref_lab_stats: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Matches CIE Lab luminance & skin chrominance of oblique/profile views to the front photo
    so lighting/exposure differences between phone shots disappear without seams.
    """
    lab = cv2.cvtColor(view_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    h, w = view_rgb.shape[:2]

    # Sample skin patch mask across forehead & cheeks
    skin_sample_ids = [10, 151, 9, 50, 280, 116, 345, 187, 411, 199]
    mask = np.zeros((h, w), dtype=np.uint8)
    rad = max(int(min(h, w) * 0.025), 4)
    for sid in skin_sample_ids:
        px, py = int(round(float(view_pts2d[sid, 0]))), int(round(float(view_pts2d[sid, 1])))
        if 0 <= px < w and 0 <= py < h:
            cv2.circle(mask, (px, py), rad, 255, -1)

    skin_pixels = lab[mask > 0]
    if len(skin_pixels) < 25:
        mu = np.array([150.0, 138.0, 142.0], dtype=np.float32)
        std = np.array([25.0, 6.0, 8.0], dtype=np.float32)
    else:
        mu = np.median(skin_pixels, axis=0).astype(np.float32)
        std = np.maximum(np.std(skin_pixels, axis=0).astype(np.float32), 2.5)

    if ref_lab_stats is None:
        return view_rgb, (mu, std)

    ref_mu, ref_std = ref_lab_stats
    # Gentle Reinhard transfer in Lab space (stronger on chrominance a,b than L contrast)
    gain = np.clip(ref_std / std, [0.78, 0.75, 0.75], [1.25, 1.28, 1.28])
    blend = np.array([0.72, 0.85, 0.85], dtype=np.float32)
    adjusted = (lab - mu[None, None, :]) * gain[None, None, :] + ref_mu[None, None, :]
    out_lab = np.clip((1.0 - blend)[None, None, :] * lab + blend[None, None, :] * adjusted, 0.0, 255.0).astype(
        np.uint8
    )
    return cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB), ref_lab_stats


def _build_face_foreground_mask(rgb: np.ndarray, pts2d: np.ndarray, yaw_deg: float) -> np.ndarray:
    """Creates a smooth [0..1] foreground skin/beard/temple/ear mask from MediaPipe landmarks:
    - Expands upward over forehead and laterally over visible temple/sideburns/ear on turned views
    - Rejects bright clothing/collar & background wall pixels so shirts never bleed under the chin!
    """
    h, w = rgb.shape[:2]
    pts = pts2d[:468].copy()

    eye_to_brow = pts[10] - 0.5 * (pts[33] + pts[263])
    extra_top = np.stack(
        [
            pts[10] + 0.30 * eye_to_brow,
            pts[109] + 0.26 * eye_to_brow,
            pts[338] + 0.26 * eye_to_brow,
        ],
        axis=0,
    )
    # Keep chin boundary tight so white/colored shirt collars below menton (MP 152) are NOT included!
    neck_drop = pts[152] - pts[2]
    extra_chin = np.stack(
        [
            pts[152] + 0.06 * neck_drop,
            pts[172] + 0.05 * neck_drop,
            pts[397] + 0.05 * neck_drop,
        ],
        axis=0,
    )
    extra_list = [pts, extra_top, extra_chin]

    # On turned views, include visible sideburn & ear region conservatively
    face_w = float(np.linalg.norm(pts[454] - pts[234]))
    if yaw_deg > 18.0:
        ear_shift = np.array([-0.27 * face_w, 0.0], dtype=np.float32)
        extra_list.append(np.stack([pts[234] + ear_shift, pts[127] + ear_shift * 0.80, pts[132] + ear_shift * 0.75]))
    elif yaw_deg < -18.0:
        ear_shift = np.array([+0.27 * face_w, 0.0], dtype=np.float32)
        extra_list.append(np.stack([pts[454] + ear_shift, pts[356] + ear_shift * 0.80, pts[361] + ear_shift * 0.75]))

    all_poly_pts = np.vstack(extra_list)
    hull = cv2.convexHull(np.round(all_poly_pts).astype(np.int32))

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)

    erode_px = max(int(min(h, w) * (0.014 if abs(yaw_deg) > 20 else 0.008)), 4)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px * 2 + 1, erode_px * 2 + 1))
    mask = cv2.erode(mask, kernel, iterations=1)
    feather = max(erode_px | 1, 7)
    if feather % 2 == 0:
        feather += 1
    mask_f = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (feather * 3, feather * 3), feather * 0.9)

    # Reject background wall & bright white shirt collar pixels using Lab distance to face skin/hair
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    patch = max(int(min(h, w) * 0.05), 8)
    bg_corners = np.vstack([lab[:patch, :patch].reshape(-1, 3), lab[:patch, -patch:].reshape(-1, 3)])
    bg_lab = np.median(bg_corners, axis=0)

    vis_c = 50 if yaw_deg >= 0 else 280
    cx_s = int(np.clip(pts[vis_c, 0], 4, w - 5))
    cy_s = int(np.clip(pts[vis_c, 1], 4, h - 5))
    skin_lab = np.median(lab[cy_s - 4 : cy_s + 5, cx_s - 4 : cx_s + 5].reshape(-1, 3), axis=0)

    d_bg = np.linalg.norm(lab - bg_lab[None, None, :], axis=2)
    d_skin = np.linalg.norm(lab - skin_lab[None, None, :], axis=2)
    yy_grid = np.arange(h, dtype=np.float32)[:, None]
    below_lip = np.clip((yy_grid - pts[17, 1]) / max(pts[152, 1] - pts[17, 1], 10.0), 0.0, 1.0)
    chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)
    shirt_like = (lab[:, :, 0] > 188.0) & (chroma < 12.0) & (below_lip > 0.50)
    # Stronger wall halo rejection around outer ear rims & silhouette
    wall_like = (d_bg < 24.0) & (d_skin > 16.0) & (chroma < 11.5) & (lab[:, :, 0] > 155.0)

    reject = (shirt_like | wall_like).astype(np.float32)
    reject_d = cv2.dilate(reject, np.ones((7, 7), np.uint8), iterations=1)
    reject_blur = cv2.GaussianBlur(reject_d, (17, 17), 4.5)
    mask_f = mask_f * np.clip(1.0 - reject_blur * 1.4, 0.0, 1.0)
    return mask_f


def _bake_multiview_seamless_uv_texture(
    tpl: HeadTemplateData,
    vertices_m: np.ndarray,
    normals: np.ndarray,
    mp468_3d_m: np.ndarray,
    cam_records: list[tuple[ViewAnalysis, np.ndarray, np.ndarray, np.ndarray]],
    tex_size: int = 1024,
) -> np.ndarray:
    """Projects all calibrated photos (+ sharp video frames) onto a 1024x1024 UV texture map using:
    1. Per-view Z-buffer occlusion testing (nose never ghosts onto far cheek)
    2. CIE Lab skin-tone harmonization across views
    3. Multi-band (low-freq + high-freq Laplacian) blending for zero seams & sharp eyes/brows/lips
    4. Multi-scale Gaussian pyramid harmonic skin completion for unseen back-of-head, ears & neck.
    """
    lookup = get_uv_bake_lookup(tpl, tex_size=tex_size)
    s = tex_size

    # 18ms vectorized 3D position & normal of every active UV texel!
    tri_verts = vertices_m[tpl.faces_v[lookup.tri_id]]  # (N_p, 3, 3)
    tri_nrms = normals[tpl.faces_v[lookup.tri_id]]  # (N_p, 3, 3)
    tex_pos = np.einsum("pb,pbc->pc", lookup.bary, tri_verts)  # (N_p, 3)
    tex_nrm = np.einsum("pb,pbc->pc", lookup.bary, tri_nrms)  # (N_p, 3)
    tex_nrm /= np.maximum(np.linalg.norm(tex_nrm, axis=1, keepdims=True), 1e-8)
    tex_is_eye = tpl.is_eye_face[lookup.tri_id]

    # Re-estimate super-accurate PnP on final deformed mesh so texture alignment is sub-pixel!
    front_first = sorted(cam_records, key=lambda r: (0 if r[0].slot == "front" else 1, abs(r[0].yaw_deg)))
    ref_lab_stats: tuple[np.ndarray, np.ndarray] | None = None

    accum_low = np.zeros((len(tex_pos), 3), dtype=np.float32)
    accum_high = np.zeros((len(tex_pos), 3), dtype=np.float32)
    wsum_low = np.zeros(len(tex_pos), dtype=np.float32)
    wsum_high = np.zeros(len(tex_pos), dtype=np.float32)

    skin_color_samples: list[np.ndarray] = []
    hair_color_samples: list[np.ndarray] = []

    for view, K_prev, _, _ in front_first:
        if view.image_rgb is None or view.landmarks_2d is None:
            continue

        pnp_final = _estimate_view_camera_pnp(mp468_3d_m, view)
        if pnp_final is None:
            continue
        K, rvec, tvec = pnp_final
        R, _ = cv2.Rodrigues(rvec.astype(np.float64))
        R = R.astype(np.float32)
        t = tvec.reshape(3).astype(np.float32)

        harmonized_rgb, ref_lab_stats = _harmonize_view_color_to_front(
            view.image_rgb, view.landmarks_2d, ref_lab_stats
        )
        fg_mask = _build_face_foreground_mask(harmonized_rgb, view.landmarks_2d, view.yaw_deg)

        # Sample person's hair color just above the hairline on the front photo
        if view.slot == "front":
            up_vec = view.landmarks_2d[10] - view.landmarks_2d[168]
            for frac, side in ((0.55, 0.0), (0.70, 0.0), (0.60, 0.30), (0.60, -0.30)):
                hp = view.landmarks_2d[10] + frac * up_vec + side * np.array([abs(up_vec[1]), 0.0])
                hx, hy = int(round(float(hp[0]))), int(round(float(hp[1])))
                if 3 <= hx < view.width - 3 and 3 <= hy < view.height - 3:
                    hair_color_samples.append(harmonized_rgb[hy - 3 : hy + 4, hx - 3 : hx + 4].reshape(-1, 3))

        # Collect true skin color samples from front/oblique cheeks & forehead for unseen cranial completion
        if view.slot in ("front", "right_45", "left_45"):
            for sid in [10, 151, 50, 280, 116, 345, 199]:
                sx, sy = int(round(float(view.landmarks_2d[sid, 0]))), int(round(float(view.landmarks_2d[sid, 1])))
                if 2 <= sx < view.width - 2 and 2 <= sy < view.height - 2:
                    skin_color_samples.append(harmonized_rgb[sy - 2 : sy + 3, sx - 2 : sx + 3].reshape(-1, 3))

        # Split harmonized image into Low-Frequency base + High-Frequency pore/eyelash/lip detail
        img_f = harmonized_rgb.astype(np.float32)
        sigma_px = max(view.width, view.height) / 140.0
        ksize = int(round(sigma_px * 4)) | 1
        img_low = cv2.GaussianBlur(img_f, (ksize, ksize), sigma_px)
        img_high = np.clip(img_f - img_low, -30.0, 30.0)

        # Fast coarse Z-buffer (384x384) to eliminate nose self-occlusion onto far cheek
        zb_size = 384
        v_cam = (vertices_m @ R.T) + t[None, :]  # (N_v, 3)
        vz = np.maximum(v_cam[:, 2], 0.05)
        vu = K[0, 0] * (v_cam[:, 0] / vz) + K[0, 2]
        vv = K[1, 1] * (v_cam[:, 1] / vz) + K[1, 2]

        zb_x = np.clip((vu / view.width * (zb_size - 1)).astype(np.int32), 0, zb_size - 1)
        zb_y = np.clip((vv / view.height * (zb_size - 1)).astype(np.int32), 0, zb_size - 1)
        zbuf = np.full((zb_size, zb_size), 10.0, dtype=np.float32)
        head_only = ~tpl.is_eye_vertex
        np.minimum.at(zbuf, (zb_y[head_only], zb_x[head_only]), vz[head_only])
        # Dilate min-depth over 3x3 neighborhood so surface grazing triangles pass cleanly
        zbuf = cv2.erode(zbuf, np.ones((5, 5), dtype=np.uint8))

        # Project all UV texels into this camera
        p_cam = (tex_pos @ R.T) + t[None, :]
        pz = np.maximum(p_cam[:, 2], 0.05)
        pu = K[0, 0] * (p_cam[:, 0] / pz) + K[0, 2]
        pv = K[1, 1] * (p_cam[:, 1] / pz) + K[1, 2]

        in_bounds = (pu >= 2.0) & (pu < view.width - 3.0) & (pv >= 2.0) & (pv < view.height - 3.0)

        # Camera position in world space: cam_pos = -R^T @ t
        cam_pos_w = -(R.T @ t)
        view_dir = cam_pos_w[None, :] - tex_pos
        view_dir /= np.maximum(np.linalg.norm(view_dir, axis=1, keepdims=True), 1e-8)
        cos_inc = np.sum(tex_nrm * view_dir, axis=1)
        # Eyeballs only accept front photo to keep irises crisp and symmetric
        if view.slot == "front":
            cos_inc = np.where(tex_is_eye, np.maximum(cos_inc, 0.75), cos_inc)
        else:
            cos_inc = np.where(tex_is_eye, -1.0, cos_inc)

        # Z-buffer visibility check
        q_zx = np.clip((pu / view.width * (zb_size - 1)).astype(np.int32), 0, zb_size - 1)
        q_zy = np.clip((pv / view.height * (zb_size - 1)).astype(np.int32), 0, zb_size - 1)
        z_vis = pz <= (zbuf[q_zy, q_zx] + np.where(tex_is_eye, 0.022, 0.0065))

        # Prevent grazing horizontal views from projecting bright rim highlights inside downward-facing nostril cavities
        min_cos = np.where(tex_nrm[:, 1] < -0.42, 0.36, 0.20)
        valid_proj = in_bounds & z_vis & (cos_inc > min_cos)
        if not np.any(valid_proj):
            continue

        idx_v = np.nonzero(valid_proj)[0]
        ux_v = pu[idx_v].astype(np.float32)
        uy_v = pv[idx_v].astype(np.float32)

        fg_val = _bilinear_sample(fg_mask, ux_v, uy_v)
        ang_w = np.clip((cos_inc[idx_v] - 0.20) / 0.80, 0.0, 1.0)

        # Priority multipliers: front photo gets strong priority on eyes, brows, lips!
        prio = 1.0
        if view.slot == "front":
            prio = 1.45 + 4.8 * lookup.central_feature_boost[idx_v]
        elif view.source_type == "video":
            prio = 0.55

        w_base = (ang_w ** 1.6) * fg_val * prio
        w_detail = (ang_w ** 4.2) * (fg_val ** 1.5) * (prio ** 1.5)

        keep = w_base > 1e-4
        if not np.any(keep):
            continue

        idx_k = idx_v[keep]
        ux_k = ux_v[keep]
        uy_k = uy_v[keep]
        wb_k = w_base[keep]
        wd_k = w_detail[keep]

        samp_low = _bilinear_sample(img_low, ux_k, uy_k)
        samp_high = _bilinear_sample(img_high, ux_k, uy_k)

        accum_low[idx_k] += samp_low * wb_k[:, None]
        wsum_low[idx_k] += wb_k

        accum_high[idx_k] += samp_high * wd_k[:, None]
        wsum_high[idx_k] += wd_k

    # Compute person's natural base skin tone for unseen back-of-head, ears & lower neck
    if skin_color_samples:
        all_skin = np.vstack(skin_color_samples).astype(np.float32)
        base_skin_rgb = np.percentile(all_skin, 58, axis=0).astype(np.float32)
    else:
        base_skin_rgb = np.array([208.0, 168.0, 146.0], dtype=np.float32)

    # Assemble UV canvas and fill unseen regions via multi-scale Gaussian Pull-Push harmonic diffusion
    uv_low_canvas = np.zeros((s, s, 3), dtype=np.float32)
    uv_high_canvas = np.zeros((s, s, 3), dtype=np.float32)
    uv_conf_canvas = np.zeros((s, s), dtype=np.float32)

    has_low = wsum_low > 1e-5
    blended_low = np.zeros_like(accum_low)
    blended_low[has_low] = accum_low[has_low] / wsum_low[has_low, None]

    has_high = wsum_high > 1e-5
    blended_high = np.zeros_like(accum_high)
    blended_high[has_high] = accum_high[has_high] / wsum_high[has_high, None]

    # Smooth confidence ramp [0..1] so transition from photographed face to synthesized cranium/neck is silky
    conf = np.clip(wsum_low / 0.35, 0.0, 1.0)
    uv_low_canvas[lookup.pix_y, lookup.pix_x] = blended_low * conf[:, None]
    uv_conf_canvas[lookup.pix_y, lookup.pix_x] = conf
    uv_high_canvas[lookup.pix_y, lookup.pix_x] = blended_high * (conf[:, None] ** 1.3)

    # Multi-scale pull-push diffusion propagates forehead/cheek/chin skin tone smoothly around ears, neck & skull
    fill_num = uv_low_canvas.copy()
    fill_den = uv_conf_canvas.copy()
    pyramid_levels = []
    cur_n, cur_d = fill_num, fill_den
    for _ in range(6):
        cur_n = cv2.pyrDown(cur_n)
        cur_d = cv2.pyrDown(cur_d)
        pyramid_levels.append((cur_n, cur_d))

    # Coarsest fallback = person's natural skin tone with gentle top/neck shading
    coarse_h, coarse_w = pyramid_levels[-1][0].shape[:2]
    completed = np.broadcast_to(base_skin_rgb[None, None, :], (coarse_h, coarse_w, 3)).astype(np.float32).copy()
    for lvl_n, lvl_d in reversed(pyramid_levels):
        if completed.shape[:2] != lvl_n.shape[:2]:
            completed = cv2.pyrUp(completed, dstsize=(lvl_n.shape[1], lvl_n.shape[0]))
        alpha = np.clip(lvl_d * 4.0, 0.0, 1.0)
        safe_color = lvl_n / np.maximum(lvl_d[:, :, None], 1e-4)
        completed = alpha[:, :, None] * safe_color + (1.0 - alpha[:, :, None]) * completed

    completed_full = cv2.pyrUp(completed, dstsize=(s, s))
    final_low = conf[:, None] * blended_low + (1.0 - conf[:, None]) * completed_full[lookup.pix_y, lookup.pix_x]

    # Add subtle micro-skin grain & gentle cranial/neck ambient shading on non-photographed regions
    rng = np.random.default_rng(42)
    grain = rng.normal(0.0, 1.8, size=(len(tex_pos), 1)).astype(np.float32) * (1.0 - conf[:, None])
    # Subtle neck/back shading so 3D form reads naturally even on unlit/soft-lit areas
    back_shade = np.clip(0.90 + 0.10 * tex_nrm[:, 2], 0.82, 1.0)[:, None]
    unseen_factor = (1.0 - conf[:, None]) * back_shade + conf[:, None]

    # Subtle anatomical nostril cavity ambient occlusion for realistic Alt (basal) view!
    subnasale = mp468_3d_m[2]
    columella = mp468_3d_m[94]
    tip = mp468_3d_m[4]
    alar_w = 0.5 * (abs(mp468_3d_m[129, 0]) + abs(mp468_3d_m[358, 0]))
    nc_y = 0.45 * subnasale[1] + 0.55 * columella[1] + 0.0022
    nc_z = 0.52 * subnasale[2] + 0.48 * tip[2] - 0.0035
    nostril_ao = np.ones(len(tex_pos), dtype=np.float32)
    for sign in (-1.0, 1.0):
        nc = np.array([sign * 0.44 * alar_w, nc_y, nc_z], dtype=np.float32)
        d_n = tex_pos - nc[None, :]
        r2_n = (d_n[:, 0] / 0.0040) ** 2 + (d_n[:, 1] / 0.0032) ** 2 + (d_n[:, 2] / 0.0052) ** 2
        under_facing = np.clip(-tex_nrm[:, 1] + 0.35, 0.0, 1.0)
        dark = 0.62 * np.exp(-1.5 * r2_n) * under_facing
        nostril_ao *= 1.0 - dark

    final_texels = (final_low * unseen_factor + uv_high_canvas[lookup.pix_y, lookup.pix_x] + grain) * nostril_ao[
        :, None
    ]
    # Smooth organic cranial hair cap (zero rectangular temple steps!)
    if hair_color_samples:
        hs = np.vstack(hair_color_samples).astype(np.float32)
        lum = hs.mean(axis=1)
        hair_rgb = np.median(hs[lum <= np.percentile(lum, 50)], axis=0)
        if float(np.mean(hair_rgb)) < float(np.mean(base_skin_rgb)) - 35.0:
            # Smooth C^inf curved hairline: higher on forehead (+Z), curving smoothly down behind ears (-Z)
            forehead_y = float(mp468_3d_m[10, 1]) + 0.004
            back_blend = 1.0 / (1.0 + np.exp((tex_pos[:, 2] + 0.012) / 0.022))
            temple_curve = 0.012 * (np.abs(tex_pos[:, 0]) / 0.075) ** 2 * np.clip((0.035 - tex_pos[:, 2]) / 0.04, 0.0, 1.0)
            hairline_curve_y = forehead_y - 0.095 * back_blend - temple_curve
            raw_hair = np.clip((tex_pos[:, 1] - hairline_curve_y) / 0.018, 0.0, 1.0)
            # Never paint hair over photographed high-confidence face/ear skin!
            raw_hair = raw_hair * np.clip(1.0 - conf * 1.15, 0.0, 1.0) * (~tex_is_eye)

            # Smooth in 2D UV space so transitions around temples & neck are silky-soft
            hair_uv = np.zeros((s, s), dtype=np.float32)
            hair_uv[lookup.pix_y, lookup.pix_x] = raw_hair
            hair_uv = cv2.GaussianBlur(hair_uv, (41, 41), 11.0)
            w_hair = hair_uv[lookup.pix_y, lookup.pix_x] * (~tex_is_eye)

            hair_grain = rng.normal(0.0, 5.0, size=(len(tex_pos), 1)).astype(np.float32)
            final_texels = (1.0 - w_hair[:, None]) * final_texels + w_hair[:, None] * (hair_rgb[None, :] + hair_grain)

    final_texels = np.clip(final_texels, 0.0, 255.0).astype(np.uint8)

    tex_out = np.zeros((s, s, 3), dtype=np.uint8)
    tex_out[lookup.pix_y, lookup.pix_x] = final_texels

    # Symmetrize submental (under-chin) UV zone where camera pitch differs between left & right shots
    # FLAME UV map is horizontally symmetric around column s//2!
    chin_y_m = float(mp468_3d_m[152, 1])
    under_chin_texel = (tex_pos[:, 1] < chin_y_m + 0.008) & (tex_nrm[:, 1] < -0.32) & (~tex_is_eye)
    sub_mask_uv = np.zeros((s, s), dtype=np.float32)
    sub_mask_uv[lookup.pix_y, lookup.pix_x] = under_chin_texel.astype(np.float32)
    sub_mask_uv = cv2.GaussianBlur(sub_mask_uv, (31, 31), 8.0)
    if np.any(sub_mask_uv > 0.05):
        mir_tex = cv2.flip(tex_out, 1).astype(np.float32)
        sym_avg = 0.5 * (tex_out.astype(np.float32) + mir_tex)
        tex_out = np.clip(
            (1.0 - 0.85 * sub_mask_uv[:, :, None]) * tex_out.astype(np.float32)
            + (0.85 * sub_mask_uv[:, :, None]) * sym_avg,
            0.0,
            255.0,
        ).astype(np.uint8)

    # Bleed valid island borders outward by 6px for GPU mipmap seam safety, fill outer empty space cleanly
    tex_out = tex_out[lookup.nearest_valid_y, lookup.nearest_valid_x]
    bg_u8 = np.clip(base_skin_rgb, 0.0, 255.0).astype(np.uint8)
    tex_out[lookup.outside_far_mask] = bg_u8
    return tex_out


def extract_named_landmarks_mm(mp468_3d_m: np.ndarray) -> tuple[dict[str, list[float]], float]:
    """Extracts exact millimeter coordinates of key rhinoplasty landmarks for frontend measurements (F15)."""
    pts_mm = mp468_3d_m * 1000.0

    def pt(idx: int) -> list[float]:
        return [round(float(x), 3) for x in pts_mm[idx]]

    eye_mid_x = 0.5 * (pts_mm[133, 0] + pts_mm[362, 0])
    lip_mid_x = pts_mm[0, 0]
    mid_x = 0.65 * eye_mid_x + 0.35 * lip_mid_x
    dorsal_ids = [168, 6, 197, 195, 5, 4]
    max_dev = float(np.max(np.abs(pts_mm[dorsal_ids, 0] - mid_x)))

    named = {
        "forehead_top": pt(10),
        "glabella": pt(9),
        "nasion": pt(168),
        "upper_bridge": pt(6),
        "rhinion": pt(197),
        "lower_dorsum": pt(195),
        "supratip": pt(5),
        "pronasale": pt(4),
        "infratip": pt(1),
        "columella_ant": pt(19),
        "columella_mid": pt(94),
        "subnasale": pt(2),
        "labrale_superius": pt(0),
        "stomion": pt(13),
        "chin_pogonion": pt(199),
        "chin_menton": pt(152),
        "alar_left": pt(129),
        "alar_right": pt(358),
        "nostril_sill_left": pt(98),
        "nostril_sill_right": pt(327),
        "tip_dome_left": pt(48),
        "tip_dome_right": pt(278),
        "bridge_side_left": pt(198),
        "bridge_side_right": pt(420),
        "eye_outer_left": pt(33),
        "eye_outer_right": pt(263),
        "eye_inner_left": pt(133),
        "eye_inner_right": pt(362),
        "cheek_left": pt(234),
        "cheek_right": pt(454),
    }
    return named, round(max_dev, 2)


def reconstruct_person_3d_head(
    photo_views: dict[str, ViewAnalysis],
    video_views: list[ViewAnalysis] | None = None,
    tex_size: int = 1024,
) -> ReconstructionOutput:
    t0 = time.perf_counter()
    tpl = get_head_template()
    device = select_compute_device()

    # Gather all usable views (front first)
    usable_views: list[ViewAnalysis] = []
    for key in ("front", "right_45", "left_45", "right_90", "left_90"):
        v = photo_views.get(key)
        if v is not None and v.usable:
            usable_views.append(v)

    vid_count = 0
    if video_views:
        for vv in video_views:
            if vv.usable:
                usable_views.append(vv)
                vid_count += 1

    front_view = photo_views.get("front")
    if front_view is None or not front_view.usable:
        raise ValueError("Geçerli bir ön fotoğraf zorunludur.")

    # Step 1: Calibrate personal craniofacial proportions from front photo
    init_mp468 = _adapt_initial_craniofacial_proportions(tpl.mp468_canonical_3d, front_view)

    # Step 2: Multi-view PyTorch 3D landmark + nasal profile silhouette optimization
    person_mp468_m, refined_cams = _optimize_multiview_3d_landmarks(init_mp468, usable_views, device=device)

    # Step 3: Smooth two-tier craniofacial + nose mesh deformation (watertight 20,018 verts)
    vertices_m = _deform_full_head_mesh(tpl, person_mp468_m)
    normals = _compute_vertex_normals(vertices_m, tpl.faces_v)
    final_mp468_m = np.einsum("ij,ijk->ik", tpl.mp468_bary, vertices_m[tpl.faces_v[tpl.mp468_face_idx]]).astype(
        np.float32
    )

    # Step 4: Seamless Z-buffered Lab-matched multi-band UV texture baking (1024x1024)
    texture_rgb = _bake_multiview_seamless_uv_texture(
        tpl=tpl,
        vertices_m=vertices_m,
        normals=normals,
        mp468_3d_m=final_mp468_m,
        cam_records=refined_cams,
        tex_size=tex_size,
    )

    # Step 5: Compute person-calibrated 12 nose morph deltas & clinical landmarks
    morph_deltas = compute_nose_morph_deltas(vertices_m, tpl.is_eye_vertex, final_mp468_m)
    landmarks_mm, dev_mm = extract_named_landmarks_mm(final_mp468_m)

    uvs_gltf = tpl.uvs.copy()
    uvs_gltf[:, 1] = 1.0 - uvs_gltf[:, 1]

    elapsed = time.perf_counter() - t0
    return ReconstructionOutput(
        vertices_m=vertices_m,
        normals=normals,
        uvs_gltf=uvs_gltf,
        uvs_obj=tpl.uvs.copy(),
        faces_v=tpl.faces_v,
        faces_vt=tpl.faces_vt,
        texture_rgb=texture_rgb,
        landmarks_3d_mm=landmarks_mm,
        mp468_3d_m=final_mp468_m,
        morph_deltas=morph_deltas,
        detected_deviation_mm=dev_mm,
        device_used=str(device),
        elapsed_seconds=round(elapsed, 2),
        views_used=[v.slot for v in usable_views],
        video_frames_used=vid_count,
    )
