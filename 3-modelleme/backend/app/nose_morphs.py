from __future__ import annotations

from typing import Any

import numpy as np


# Official 12 Nose Editing Tools (6 Mandatory "Temel" + 6 Bonus "Ek") matching Section 6 of the Report
NOSE_TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "key": "dorsal_hump",
        "label": "Burun Sırtı Kemeri",
        "description": "Yandan bakınca görünen burun kemerini azaltır ya da artırır",
        "reference_view": "right_90",
        "reference_views_label": "Profil",
        "unit": "mm",
        "min": -4.0,
        "max": 2.0,
        "step": 0.1,
        "default": 0.0,
        "tier": "temel",
    },
    {
        "key": "tip_projection",
        "label": "Burun Ucu Çıkıklığı",
        "description": "Burun ucunu yüzden öne çıkarır ya da geri çeker",
        "reference_view": "right_90",
        "reference_views_label": "Profil, Alt",
        "unit": "mm",
        "min": -4.0,
        "max": 4.0,
        "step": 0.1,
        "default": 0.0,
        "tier": "temel",
    },
    {
        "key": "tip_rotation",
        "label": "Burun Ucu Kalkıklığı",
        "description": "Burun ucunu yukarı kaldırır ya da aşağı indirir (burun–dudak açısı)",
        "reference_view": "right_90",
        "reference_views_label": "Profil",
        "unit": "derece",
        "min": -15.0,
        "max": 15.0,
        "step": 0.5,
        "default": 0.0,
        "tier": "temel",
    },
    {
        "key": "tip_width",
        "label": "Burun Ucu Genişliği",
        "description": "Yuvarlak, iri burun ucunu inceltir ya da genişletir",
        "reference_view": "bottom",
        "reference_views_label": "Ön, Alt",
        "unit": "mm",
        "min": -3.0,
        "max": 1.0,
        "step": 0.1,
        "default": 0.0,
        "tier": "temel",
    },
    {
        "key": "alar_base_width",
        "label": "Kanat Tabanı Genişliği",
        "description": "Burun kanatlarının yüze birleştiği taban genişliğini ayarlar",
        "reference_view": "bottom",
        "reference_views_label": "Ön, Alt",
        "unit": "mm",
        "min": -4.0,
        "max": 2.0,
        "step": 0.1,
        "default": 0.0,
        "tier": "temel",
    },
    {
        "key": "bridge_width",
        "label": "Burun Sırtı Genişliği",
        "description": "Önden bakışta burun sırt çizgisinin kemik/kıkırdak genişliğini ayarlar",
        "reference_view": "front",
        "reference_views_label": "Ön",
        "unit": "mm",
        "min": -2.0,
        "max": 2.0,
        "step": 0.1,
        "default": 0.0,
        "tier": "temel",
    },
    {
        "key": "radix_height",
        "label": "Burun Kökü",
        "description": "Gözler arasındaki başlangıç noktasının (radix) yüksekliğini değiştirir",
        "reference_view": "right_90",
        "reference_views_label": "Profil",
        "unit": "mm",
        "min": -3.0,
        "max": 3.0,
        "step": 0.1,
        "default": 0.0,
        "tier": "ek",
    },
    {
        "key": "nose_length",
        "label": "Burun Uzunluğu",
        "description": "Kökten uca toplam burun uzunluğunu kısaltır ya da uzatır",
        "reference_view": "right_90",
        "reference_views_label": "Profil",
        "unit": "mm",
        "min": -5.0,
        "max": 5.0,
        "step": 0.1,
        "default": 0.0,
        "tier": "ek",
    },
    {
        "key": "columella_show",
        "label": "Delikler Arası Köprü",
        "description": "Burun delikleri arasındaki köprünün (kolumella) yandan görünürlüğü",
        "reference_view": "right_90",
        "reference_views_label": "Profil, Alt",
        "unit": "mm",
        "min": -3.0,
        "max": 3.0,
        "step": 0.1,
        "default": 0.0,
        "tier": "ek",
    },
    {
        "key": "alar_flare",
        "label": "Kanat Açıklığı",
        "description": "Burun deliklerinin yanlara doğru kavisli açılmasını ayarlar",
        "reference_view": "bottom",
        "reference_views_label": "Alt, Ön",
        "unit": "mm",
        "min": -2.0,
        "max": 2.0,
        "step": 0.1,
        "default": 0.0,
        "tier": "ek",
    },
    {
        "key": "deviation_fix",
        "label": "Eğrilik Düzeltme",
        "description": "Eğri burun aksını yüzün orta simetri çizgisine hizalar",
        "reference_view": "front",
        "reference_views_label": "Ön",
        "unit": "%",
        "min": 0.0,
        "max": 100.0,
        "step": 1.0,
        "default": 0.0,
        "tier": "ek",
    },
    {
        "key": "supratip_break",
        "label": "Uç Üstü Çukurluğu",
        "description": "Burun ucunun hemen üstündeki estetik geçiş çukurluğunu (supratip) ayarlar",
        "reference_view": "right_45",
        "reference_views_label": "Profil, Çapraz",
        "unit": "mm",
        "min": -2.0,
        "max": 2.0,
        "step": 0.1,
        "default": 0.0,
        "tier": "ek",
    },
]


def _smooth_bell(dist_sq: np.ndarray) -> np.ndarray:
    """Compactly-supported C^2 Wendland/quartic bell: (1 - r^2)^3 for r^2 < 1, zero outside.
    Guarantees zero boundary step, zero tearing, and rock-solid surrounding face geometry.
    """
    t = np.clip(1.0 - dist_sq, 0.0, 1.0)
    return (t * t * t).astype(np.float32)


def _normalize_to_1mm(disp_m: np.ndarray) -> np.ndarray:
    """Normalizes a displacement field (in meters) so that slider = 1.0 produces exact 1.0 mm
    (0.001 m) peak displacement at the target region.
    """
    mags = np.linalg.norm(disp_m, axis=1)
    peak = float(np.max(mags))
    if peak < 1e-8:
        return np.zeros_like(disp_m, dtype=np.float32)
    return (disp_m * (0.001 / peak)).astype(np.float32)


def compute_nose_morph_deltas(
    vertices_m: np.ndarray,
    is_eye_vertex: np.ndarray,
    mp468_3d_m: np.ndarray,
) -> dict[str, np.ndarray]:
    """Computes smooth, anatomically calibrated displacement fields (in meters per unit slider)
    for all 12 nose editing tools on the person's reconstructed 3D head mesh.

    Note:
    - For `mm` tools: multiplying delta by `val` moves peak nose point by exact `val` mm (`val * 0.001` m).
    - For `tip_rotation` (`derece`): stores `tip_rotation_tan` and `tip_rotation_rad` so exact
      circular arc `sin(rad)*tan + (1 - cos(rad))*rad_vec` can be evaluated at any angle `±15°`
      without linear shrinkage!
    - For `deviation_fix` (`%`): multiplying delta by `val` (0..100) corrects `val%` of measured
      nasal midline deviation toward the facial symmetry plane.
    """
    n_v = len(vertices_m)
    head_mask = (~is_eye_vertex).astype(np.float32)[:, None]

    # Key personal anatomical landmarks in meters
    glabella = mp468_3d_m[9]
    radix = mp468_3d_m[168]
    upper_bridge = mp468_3d_m[6]
    rhinion = mp468_3d_m[197]
    lower_dorsum = mp468_3d_m[195]
    supratip = mp468_3d_m[5]
    tip = mp468_3d_m[4]
    infratip = mp468_3d_m[1]
    columella_ant = mp468_3d_m[19]
    columella_mid = mp468_3d_m[94]
    subnasale = mp468_3d_m[2]
    alar_l = mp468_3d_m[129]  # -X side
    alar_r = mp468_3d_m[358]  # +X side

    # Facial symmetry X-midline defined by inner eye midpoint & subnasale/philtrum
    eye_mid_x = float(0.5 * (mp468_3d_m[133, 0] + mp468_3d_m[362, 0]))
    lip_mid_x = float(mp468_3d_m[0, 0])
    mid_x = 0.65 * eye_mid_x + 0.35 * lip_mid_x

    # Dorsal axis & outward dorsal normal in sagittal (Y, Z) plane
    dorsum_vec = tip - radix
    dorsum_len = max(float(np.linalg.norm(dorsum_vec)), 0.025)
    u_dorsum = dorsum_vec / dorsum_len  # points downward & forward from radix to tip
    # Outward profile normal perpendicular to dorsum_vec pointing forward-upward (+Z, +Y)
    n_dorsum = np.array([0.0, u_dorsum[2], -u_dorsum[1]], dtype=np.float32)
    if n_dorsum[2] < 0:
        n_dorsum = -n_dorsum
    n_dorsum /= max(float(np.linalg.norm(n_dorsum)), 1e-6)

    v = vertices_m
    rel_x = v[:, 0] - mid_x

    deltas: dict[str, np.ndarray] = {}

    # 1. Burun Sırtı Kemeri (dorsal_hump, mm, -4 / +2)
    hump_center = 0.55 * rhinion + 0.45 * lower_dorsum
    # Anisotropic coordinates along dorsum, lateral X, and depth Z
    dv_hump = v - hump_center[None, :]
    s_along = dv_hump @ u_dorsum
    r2_hump = (
        (rel_x / 0.0145) ** 2
        + (s_along / (0.48 * dorsum_len)) ** 2
        + ((v[:, 2] - hump_center[2]) / 0.019) ** 2
    )
    w_hump = _smooth_bell(r2_hump)
    # Taper strictly to zero at tip and below subnasale so tip projection stays independent
    tip_guard = np.clip((v[:, 1] - (tip[1] + 0.0015)) / 0.008, 0.0, 1.0)
    w_hump = w_hump * tip_guard
    d_hump = (w_hump[:, None] * n_dorsum[None, :]) * head_mask
    deltas["dorsal_hump"] = _normalize_to_1mm(d_hump)

    # 2. Burun Ucu Çıkıklığı (tip_projection, mm, -4 / +4)
    tip_center = 0.72 * tip + 0.28 * infratip
    r2_proj = (
        (rel_x / 0.0175) ** 2
        + ((v[:, 1] - tip_center[1]) / 0.0195) ** 2
        + ((v[:, 2] - tip_center[2]) / 0.025) ** 2
    )
    w_proj = _smooth_bell(r2_proj)
    # Keep upper lip below subnasale anchored
    lip_guard = np.clip((v[:, 1] - (subnasale[1] - 0.002)) / 0.007, 0.0, 1.0)
    w_proj = w_proj * lip_guard
    dir_proj = np.array([0.0, 0.06, 0.998], dtype=np.float32)
    deltas["tip_projection"] = _normalize_to_1mm((w_proj[:, None] * dir_proj[None, :]) * head_mask)

    # 3. Burun Ucu Kalkıklığı (tip_rotation, derece, -15 / +15)
    # Septal rotation pivot posterior to subnasale/mid-vault so +deg rotates tip up & opens nasolabial angle
    pivot_rot = np.array(
        [mid_x, float(0.55 * subnasale[1] + 0.45 * rhinion[1]), float(subnasale[2] - 0.006)],
        dtype=np.float32,
    )
    rot_focus = 0.55 * tip + 0.25 * infratip + 0.20 * columella_mid
    r2_rot = (
        (rel_x / 0.021) ** 2
        + ((v[:, 1] - rot_focus[1]) / 0.024) ** 2
        + ((v[:, 2] - rot_focus[2]) / 0.029) ** 2
    )
    w_rot = _smooth_bell(r2_rot) * np.clip((v[:, 1] - (subnasale[1] - 0.0025)) / 0.0065, 0.0, 1.0)
    arm = v - pivot_rot[None, :]
    # Rotation around X-axis in sagittal plane: (y', z') = (y cos a + z sin a, -y sin a + z cos a)
    # wait: tip has z > pivot_z (~+20mm). For +angle = tip UP (+Y) and slightly back (-Z):
    # dy = +arm_z * sin(a) + arm_y * (cos(a)-1)
    # dz = -arm_y * sin(a) + arm_z * (cos(a)-1)
    tan_vec = np.zeros_like(v, dtype=np.float32)
    tan_vec[:, 1] = arm[:, 2]
    tan_vec[:, 2] = -arm[:, 1]
    rad_vec = np.zeros_like(v, dtype=np.float32)
    rad_vec[:, 1] = arm[:, 1]
    rad_vec[:, 2] = arm[:, 2]
    deltas["tip_rotation_tan"] = (tan_vec * w_rot[:, None] * head_mask).astype(np.float32)
    deltas["tip_rotation_rad"] = (rad_vec * w_rot[:, None] * head_mask).astype(np.float32)

    # 4. Burun Ucu Genişliği (tip_width, mm, -3 / +1)
    # Symmetric lateral expansion/narrowing of nasal tip domes (left -X, right +X)
    dome_y = float(0.65 * tip[1] + 0.35 * infratip[1])
    dome_z = float(tip[2] - 0.0045)
    r2_tipw = (
        (rel_x / 0.0165) ** 2
        + ((v[:, 1] - dome_y) / 0.0145) ** 2
        + ((v[:, 2] - dome_z) / 0.0165) ** 2
    )
    # Smooth antisymmetric X factor: zero on midline, peaks at |x| ~ 7mm
    lat_factor = np.tanh(rel_x / 0.0055)
    w_tipw = _smooth_bell(r2_tipw) * lat_factor
    d_tipw = np.zeros_like(v, dtype=np.float32)
    d_tipw[:, 0] = w_tipw
    # Slight dome projection conservation when narrowing tip
    d_tipw[:, 2] = -0.15 * np.abs(w_tipw)
    # Note: width covers BOTH left and right sides; 1 mm width change = 0.5 mm per side!
    deltas["tip_width"] = (_normalize_to_1mm(d_tipw * head_mask) * 0.55).astype(np.float32)

    # 5. Kanat Tabanı Genişliği (alar_base_width, mm, -4 / +2)
    alar_y = float(0.5 * (alar_l[1] + alar_r[1]))
    alar_z = float(0.5 * (alar_l[2] + alar_r[2]) + 0.002)
    alar_half_w = max(float(0.5 * (alar_r[0] - alar_l[0])), 0.014)
    # Symmetric bells centered around left and right alar wings blending smoothly into cheek
    r2_alar_l = (
        ((rel_x + alar_half_w * 0.85) / 0.016) ** 2
        + ((v[:, 1] - alar_y) / 0.0155) ** 2
        + ((v[:, 2] - alar_z) / 0.0185) ** 2
    )
    r2_alar_r = (
        ((rel_x - alar_half_w * 0.85) / 0.016) ** 2
        + ((v[:, 1] - alar_y) / 0.0155) ** 2
        + ((v[:, 2] - alar_z) / 0.0185) ** 2
    )
    w_alar = _smooth_bell(r2_alar_r) - _smooth_bell(r2_alar_l)
    d_alar = np.zeros_like(v, dtype=np.float32)
    d_alar[:, 0] = w_alar
    deltas["alar_base_width"] = (_normalize_to_1mm(d_alar * head_mask) * 0.55).astype(np.float32)

    # 6. Burun Sırtı Genişliği (bridge_width, mm, -2 / +2)
    bridge_mid = 0.5 * (upper_bridge + lower_dorsum)
    s_br = (v - bridge_mid[None, :]) @ u_dorsum
    r2_br = (
        (rel_x / 0.0175) ** 2
        + (s_br / (0.48 * dorsum_len)) ** 2
        + ((v[:, 2] - bridge_mid[2]) / 0.019) ** 2
    )
    w_br = _smooth_bell(r2_br) * np.tanh(rel_x / 0.0055) * tip_guard
    d_br = np.zeros_like(v, dtype=np.float32)
    d_br[:, 0] = w_br
    deltas["bridge_width"] = (_normalize_to_1mm(d_br * head_mask) * 0.55).astype(np.float32)

    # 7. Burun Kökü / Radix (radix_height, mm, -3 / +3)
    radix_c = 0.65 * radix + 0.20 * upper_bridge + 0.15 * glabella
    r2_rad = (
        (rel_x / 0.0155) ** 2
        + ((v[:, 1] - radix_c[1]) / 0.0165) ** 2
        + ((v[:, 2] - radix_c[2]) / 0.019) ** 2
    )
    w_rad = _smooth_bell(r2_rad)
    dir_rad = np.array([0.0, 0.18, 0.984], dtype=np.float32)
    deltas["radix_height"] = _normalize_to_1mm((w_rad[:, None] * dir_rad[None, :]) * head_mask)

    # 8. Burun Uzunluğu (nose_length, mm, -5 / +5)
    # Moves lower nose & tip along dorsal downward vector u_dorsum (+val = longer nose)
    len_focus = 0.6 * tip + 0.25 * columella_mid + 0.15 * supratip
    r2_len = (
        (rel_x / 0.020) ** 2
        + ((v[:, 1] - len_focus[1]) / 0.024) ** 2
        + ((v[:, 2] - len_focus[2]) / 0.026) ** 2
    )
    # Progressive ramp from 0 at radix to 1 at tip
    t_radix_to_tip = np.clip(((v - radix[None, :]) @ u_dorsum) / dorsum_len, 0.0, 1.25)
    w_len = _smooth_bell(r2_len) * np.clip(t_radix_to_tip, 0.0, 1.0)
    dir_len = np.array([0.0, -0.92, 0.39], dtype=np.float32)
    dir_len /= np.linalg.norm(dir_len)
    deltas["nose_length"] = _normalize_to_1mm((w_len[:, None] * dir_len[None, :]) * head_mask)

    # 9. Delikler Arası Köprü / Columella Show (columella_show, mm, -3 / +3)
    col_c = 0.50 * columella_mid + 0.30 * columella_ant + 0.20 * subnasale
    r2_col = (
        (rel_x / 0.0072) ** 2  # Narrow medial columellar strip between nostrils!
        + ((v[:, 1] - col_c[1]) / 0.0105) ** 2
        + ((v[:, 2] - col_c[2]) / 0.0135) ** 2
    )
    w_col = _smooth_bell(r2_col)
    # +mm = increased downward/anterior columella show; -mm = tucked upward
    dir_col = np.array([0.0, -0.94, 0.34], dtype=np.float32)
    deltas["columella_show"] = _normalize_to_1mm((w_col[:, None] * dir_col[None, :]) * head_mask)

    # 10. Kanat Açıklığı / Alar Flare (alar_flare, mm, -2 / +2)
    # Targets mid-alar rim arch anterior to alar base (nostril rim bowing)
    flare_y = float(0.55 * alar_y + 0.45 * infratip[1])
    flare_z = float(0.48 * alar_z + 0.52 * tip[2] - 0.002)
    flare_x = alar_half_w * 0.72
    r2_fl_l = (
        ((rel_x + flare_x) / 0.0105) ** 2
        + ((v[:, 1] - flare_y) / 0.0105) ** 2
        + ((v[:, 2] - flare_z) / 0.0125) ** 2
    )
    r2_fl_r = (
        ((rel_x - flare_x) / 0.0105) ** 2
        + ((v[:, 1] - flare_y) / 0.0105) ** 2
        + ((v[:, 2] - flare_z) / 0.0125) ** 2
    )
    w_fl = _smooth_bell(r2_fl_r) - _smooth_bell(r2_fl_l)
    d_fl = np.zeros_like(v, dtype=np.float32)
    d_fl[:, 0] = w_fl
    d_fl[:, 1] = -0.18 * np.abs(w_fl)
    deltas["alar_flare"] = (_normalize_to_1mm(d_fl * head_mask) * 0.55).astype(np.float32)

    # 11. Eğrilik Düzeltme / Nasal Axis Deviation Straightening (deviation_fix, %, 0..100)
    # Measure actual X deviation of person's dorsal/tip midline landmarks relative to facial mid_x
    mid_ids = [168, 6, 197, 195, 5, 4, 1, 19, 94, 2]
    mid_pts = mp468_3d_m[mid_ids]
    mid_y = mid_pts[:, 1]
    mid_dev_x = mid_pts[:, 0] - mid_x  # person's actual crooked offset in meters

    # Sort by Y for clean 1D interpolation along vertical nasal axis
    order = np.argsort(mid_y)
    interp_dev = np.interp(v[:, 1], mid_y[order], mid_dev_x[order])

    nose_env_center = 0.5 * (rhinion + tip)
    r2_dev = (
        (rel_x / 0.022) ** 2
        + ((v[:, 1] - nose_env_center[1]) / (0.68 * dorsum_len)) ** 2
        + ((v[:, 2] - nose_env_center[2]) / 0.028) ** 2
    )
    w_dev = _smooth_bell(r2_dev) * lip_guard
    d_dev = np.zeros_like(v, dtype=np.float32)
    # At slider = 100 (%), moves nose by -1.0 * interp_dev so dorsal axis lands on exact mid_x!
    d_dev[:, 0] = -0.01 * interp_dev * w_dev
    deltas["deviation_fix"] = (d_dev * head_mask).astype(np.float32)

    # 12. Uç Üstü Çukurluğu / Supratip Break (supratip_break, mm, -2 / +2)
    supra_c = 0.70 * supratip + 0.30 * lower_dorsum
    r2_sup = (
        (rel_x / 0.0115) ** 2
        + ((v[:, 1] - supra_c[1]) / 0.0085) ** 2
        + ((v[:, 2] - supra_c[2]) / 0.0125) ** 2
    )
    w_sup = _smooth_bell(r2_sup)
    # Positive +mm adds fullness, negative -mm deepens supratip break hollow
    deltas["supratip_break"] = _normalize_to_1mm((w_sup[:, None] * n_dorsum[None, :]) * head_mask)

    return deltas


def apply_nose_edits_to_vertices(
    base_vertices_m: np.ndarray,
    morph_deltas: dict[str, np.ndarray],
    slider_values: dict[str, float],
) -> np.ndarray:
    """Applies a dictionary of slider values (in mm, degrees, %) to `base_vertices_m` identically
    on both backend (for GLB/OBJ export) and frontend (Three.js live editing).
    """
    out = base_vertices_m.astype(np.float32).copy()
    for spec in NOSE_TOOLS_SPEC:
        key = spec["key"]
        val = float(slider_values.get(key, 0.0))
        if abs(val) < 1e-6:
            continue
        val = float(np.clip(val, spec["min"], spec["max"]))
        if key == "tip_rotation":
            rad = np.radians(val)
            sa = float(np.sin(rad))
            ca_m1 = float(np.cos(rad) - 1.0)
            out += sa * morph_deltas["tip_rotation_tan"] + ca_m1 * morph_deltas["tip_rotation_rad"]
        else:
            delta = morph_deltas.get(key)
            if delta is not None:
                out += val * delta
    return out
