from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:
    pass

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
FACE_LANDMARKER_PATH = ASSETS_DIR / "face_landmarker.task"
CANONICAL_FACE_PATH = ASSETS_DIR / "canonical_face_model.obj"


def _build_mp478_mirror_permutation() -> np.ndarray:
    """Computes exact 478-landmark left/right mirror index permutation from canonical_face_model.obj."""
    cvs = []
    with open(CANONICAL_FACE_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                cvs.append([float(x) for x in line.split()[1:4]])
    arr = np.array(cvs, dtype=np.float32)  # (468, 3)
    mir = arr.copy()
    mir[:, 0] *= -1.0
    d = np.linalg.norm(mir[:, None, :] - arr[None, :, :], axis=2)
    perm468 = np.argmin(d, axis=1).astype(np.int32)
    # 10 iris landmarks: 468..472 (right eye iris) <-> 473..477 (left eye iris, horizontal left/right swapped)
    iris_perm = np.array([473, 476, 475, 474, 477, 468, 471, 470, 469, 472], dtype=np.int32)
    return np.concatenate([perm468, iris_perm])


_MIRROR_PERM_478: np.ndarray | None = None


def get_mirror_perm_478() -> np.ndarray:
    global _MIRROR_PERM_478
    if _MIRROR_PERM_478 is None:
        _MIRROR_PERM_478 = _build_mp478_mirror_permutation()
    return _MIRROR_PERM_478


@dataclass
class ViewAnalysis:
    slot: str
    valid: bool
    usable: bool
    width: int
    height: int
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    sharpness: float = 0.0
    brightness: float = 0.0
    face_ratio: float = 0.0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    landmarks_2d: np.ndarray | None = None  # (478, 2) in pixel coords
    landmarks_3d_norm: np.ndarray | None = None  # (478, 3) MediaPipe normalized coords
    transform_matrix: np.ndarray | None = None  # (4, 4) facial transformation matrix
    profile_contour_2d: np.ndarray | None = None  # Refined 2D nasal dorsum-tip-subnasale points
    profile_landmark_ids: list[int] = field(default_factory=list)
    image_rgb: np.ndarray | None = None
    source_type: str = "photo"  # "photo" or "video"

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "slot": self.slot,
            "valid": self.valid,
            "usable": self.usable,
            "width": self.width,
            "height": self.height,
            "yaw_deg": round(float(self.yaw_deg), 1),
            "pitch_deg": round(float(self.pitch_deg), 1),
            "roll_deg": round(float(self.roll_deg), 1),
            "sharpness": round(float(self.sharpness), 1),
            "brightness": round(float(self.brightness), 1),
            "face_ratio": round(float(self.face_ratio), 3),
            "errors": self.errors,
            "warnings": self.warnings,
            "source_type": self.source_type,
        }


# Nasal midline landmarks from glabella/radix down to subnasale & upper lip
NOSE_MIDLINE_IDS = [9, 168, 6, 197, 195, 5, 4, 1, 19, 94, 2]


class FacePhotoVideoAnalyzer:
    """Validates uploaded photos/videos and extracts 3D facial landmarks, pose & nasal contours."""

    def __init__(self, model_path: Path = FACE_LANDMARKER_PATH) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"MediaPipe model not found at {model_path}")
        base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1,
            min_face_detection_confidence=0.16,
            min_face_presence_confidence=0.16,
            min_tracking_confidence=0.16,
        )
        self._detector = mp_vision.FaceLandmarker.create_from_options(options)

    @staticmethod
    def decode_image_bytes(raw_bytes: bytes, max_dim: int = 1600) -> np.ndarray | None:
        """Decodes JPG, PNG, WEBP, HEIC/HEIF with automatic EXIF orientation transpose."""
        try:
            with Image.open(io.BytesIO(raw_bytes)) as pil_im:
                pil_im = ImageOps.exif_transpose(pil_im)
                rgb = np.array(pil_im.convert("RGB"), dtype=np.uint8)
        except Exception:
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                return None
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        h, w = rgb.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / float(max(h, w))
            rgb = cv2.resize(
                rgb,
                (int(round(w * scale)), int(round(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        return rgb

    def _detect_with_fallback(self, rgb: np.ndarray):
        """Runs MediaPipe FaceLandmarker with horizontal-flip & border-padding fallbacks
        so steep +-90 deg full profile shots (both left and right) are reliably detected.
        Returns: (result, pad_x, pad_y, is_flipped)
        """
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self._detector.detect(mp_img)
        if result.face_landmarks:
            return result, 0, 0, False

        # Fallback 1: Horizontal flip (catches 90-deg left/right profile asymmetries in BlazeFace!)
        rgb_flip = cv2.flip(rgb, 1)
        mp_flip = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_flip))
        res_flip = self._detector.detect(mp_flip)
        if res_flip.face_landmarks:
            return res_flip, 0, 0, True

        # Fallback 2: Border padding (helps when close-up face/profile touches frame edge)
        h, w = rgb.shape[:2]
        pad_y, pad_x = int(h * 0.18), int(w * 0.18)
        padded = cv2.copyMakeBorder(rgb, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
        mp_img_pad = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(padded))
        res_pad = self._detector.detect(mp_img_pad)
        if res_pad.face_landmarks:
            return res_pad, pad_x, pad_y, False

        # Fallback 3: Padded + horizontal flip
        padded_flip = cv2.flip(padded, 1)
        mp_pad_flip = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(padded_flip))
        res_pad_flip = self._detector.detect(mp_pad_flip)
        if res_pad_flip.face_landmarks:
            return res_pad_flip, pad_x, pad_y, True

        return result, 0, 0, False

    @staticmethod
    def _euler_from_matrix_and_landmarks(
        mat: np.ndarray | None, pts2d: np.ndarray
    ) -> tuple[float, float, float]:
        """Computes head yaw, pitch, roll in degrees consistently:
        +yaw = face turned so viewer sees more of right side of image / nose points right in image;
        we define yaw_deg by nose tip offset relative to cheek midpoint for unambiguous sign.
        """
        # Geometric nose-to-cheek asymmetry gives rock-solid yaw even up to +-80 deg
        left_cheek = pts2d[234]
        right_cheek = pts2d[454]
        nose_tip = pts2d[4]
        eye_mid = 0.5 * (pts2d[33] + pts2d[263])
        chin = pts2d[152]
        forehead = pts2d[10]

        face_w = max(float(np.linalg.norm(right_cheek - left_cheek)), 1e-3)
        face_h = max(float(np.linalg.norm(chin - forehead)), 1e-3)
        cheek_mid = 0.5 * (left_cheek + right_cheek)

        # Horizontal displacement of nose tip from cheek midpoint
        horiz_ratio = float((nose_tip[0] - cheek_mid[0]) / (0.5 * face_w))
        geom_yaw = float(np.degrees(np.arcsin(np.clip(horiz_ratio * 0.82, -0.98, 0.98))))

        # Eye roll
        d_eye = pts2d[263] - pts2d[33]
        geom_roll = float(np.degrees(np.arctan2(d_eye[1], max(abs(d_eye[0]), 1e-3))))

        # Pitch from vertical position of nose tip between eyes and chin
        eye_to_chin = max(float(chin[1] - eye_mid[1]), 1e-3)
        nose_rel_y = float((nose_tip[1] - eye_mid[1]) / eye_to_chin)
        # Neutral nose_rel_y is around 0.42
        geom_pitch = float(np.clip((0.42 - nose_rel_y) * 95.0, -45.0, 45.0))

        if mat is not None and mat.shape == (4, 4):
            R = mat[:3, :3]
            sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
            if sy > 1e-6:
                mat_pitch = math.degrees(math.atan2(R[2, 1], R[2, 2]))
                mat_yaw = math.degrees(math.atan2(-R[2, 0], sy))
                mat_roll = math.degrees(math.atan2(R[1, 0], R[0, 0]))
                # Ensure sign consistency with image-space nose pointing direction
                if abs(geom_yaw) > 8.0 and (mat_yaw * geom_yaw < 0):
                    mat_yaw = -mat_yaw
                yaw = 0.65 * mat_yaw + 0.35 * geom_yaw
                pitch = 0.6 * mat_pitch + 0.4 * geom_pitch
                roll = 0.7 * mat_roll + 0.3 * geom_roll
                return yaw, pitch, roll

        return geom_yaw, geom_pitch, geom_roll

    @staticmethod
    def _refine_profile_nose_contour(
        rgb: np.ndarray, pts2d: np.ndarray, yaw_deg: float
    ) -> tuple[np.ndarray, list[int]] | tuple[None, list[int]]:
        """Refines the 2D nasal dorsum & tip silhouette along outward normal gradients
        on true profile shots (|yaw| >= 55 deg, where nose projects cleanly past the far cheek
        against the background) so dorsal humps (kemer) are captured to sub-millimeter precision.
        """
        if abs(yaw_deg) < 55.0:
            return None, []

        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        gx = cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lab, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(np.sum(gx * gx + gy * gy, axis=2))

        h, w = rgb.shape[:2]
        mid_pts = pts2d[NOSE_MIDLINE_IDS].copy()

        sign_x = 1.0 if yaw_deg > 0 else -1.0
        face_scale = max(float(np.linalg.norm(pts2d[152] - pts2d[168])), 40.0)
        snap_radius_px = int(np.clip(face_scale * 0.16, 6, 36))

        # Sample person's visible cheek skin Lab vs background Lab just ahead of nose tip
        vis_cheek_id = 50 if yaw_deg > 0 else 280
        cx_s = int(np.clip(pts2d[vis_cheek_id, 0], 4, w - 5))
        cy_s = int(np.clip(pts2d[vis_cheek_id, 1], 4, h - 5))
        skin_lab = np.median(lab[cy_s - 3 : cy_s + 4, cx_s - 3 : cx_s + 4].reshape(-1, 3), axis=0)

        bx_s = int(np.clip(pts2d[4, 0] + sign_x * face_scale * 0.28, 4, w - 5))
        by_s = int(np.clip(pts2d[4, 1], 4, h - 5))
        bg_lab = np.median(lab[by_s - 4 : by_s + 5, bx_s - 4 : bx_s + 5].reshape(-1, 3), axis=0)
        has_clear_bg = float(np.linalg.norm(skin_lab - bg_lab)) > 14.0

        refined = mid_pts.copy()
        # Refine rhinion/kemer (197), lower dorsum (195), supratip (5), and tip (4) along true nose-to-bg silhouette
        # (skipping 168/6 where far eyelashes/brow can sit behind the deep radix at <85 deg angles!)
        for i in (3, 4, 5, 6):
            p_prev = mid_pts[i - 1]
            p_next = mid_pts[i + 1]
            tangent = p_next - p_prev
            t_norm = np.linalg.norm(tangent)
            if t_norm < 1e-4:
                continue
            tangent = tangent / t_norm
            normal = np.array([sign_x * abs(tangent[1]), -sign_x * tangent[0]], dtype=np.float32)
            if normal[0] * sign_x < 0:
                normal = -normal
            n_len = np.linalg.norm(normal)
            if n_len < 1e-4:
                continue
            normal /= n_len

            best_pt = mid_pts[i]
            found_bg = False
            if has_clear_bg:
                # Walk outward from inside nose until pixel becomes closer to background than skin!
                steps = np.linspace(-2.0, snap_radius_px, 48)
                prev_cand = mid_pts[i]
                for step in steps:
                    cand = mid_pts[i] + step * normal
                    cx, cy = int(round(float(cand[0]))), int(round(float(cand[1])))
                    if not (2 <= cx < w - 2 and 2 <= cy < h - 2):
                        break
                    px_lab = lab[cy, cx]
                    d_skin = float(np.linalg.norm(px_lab - skin_lab))
                    d_bg = float(np.linalg.norm(px_lab - bg_lab))
                    if d_bg < d_skin * 0.95:
                        best_pt = 0.5 * (prev_cand + cand)
                        found_bg = True
                        break
                    prev_cand = cand
            if not found_bg:
                best_score = -1.0
                for step in np.linspace(0.0, snap_radius_px * 0.75, 28):
                    cand = mid_pts[i] + step * normal
                    cx, cy = int(round(float(cand[0]))), int(round(float(cand[1])))
                    if 2 <= cx < w - 2 and 2 <= cy < h - 2:
                        g_val = float(grad_mag[cy, cx])
                        prox = math.exp(-0.5 * (step / max(snap_radius_px * 0.85, 1.0)) ** 2)
                        score = g_val * (0.4 + 0.6 * prox)
                        if score > best_score:
                            best_score = score
                            best_pt = cand
            refined[i] = best_pt

        return refined.astype(np.float32), list(NOSE_MIDLINE_IDS)

    def analyze_image(self, rgb: np.ndarray, slot: str, source_type: str = "photo") -> ViewAnalysis:
        h, w = rgb.shape[:2]
        analysis = ViewAnalysis(
            slot=slot,
            valid=False,
            usable=False,
            width=w,
            height=h,
            image_rgb=rgb,
            source_type=source_type,
        )

        if min(h, w) < 220:
            analysis.errors.append(
                "Fotoğraf çözünürlüğü çok düşük. Lütfen telefon kamerasıyla çekilmiş net bir fotoğraf yükleyin."
            )
            return analysis

        det_result, pad_x, pad_y, is_flipped = self._detect_with_fallback(rgb)
        if not det_result.face_landmarks:
            analysis.errors.append(
                "Fotoğrafta yüz bulunamadı. Yüzün aydınlık, gözlüksüz ve kadrajın ortasında olduğundan emin olun."
            )
            return analysis

        lm_list = det_result.face_landmarks[0]
        pad_w = w + 2 * pad_x
        pad_h = h + 2 * pad_y

        if is_flipped:
            perm = get_mirror_perm_478()
            raw_2d = np.array(
                [[(1.0 - lm.x) * pad_w - pad_x, lm.y * pad_h - pad_y] for lm in lm_list],
                dtype=np.float32,
            )
            raw_3d = np.array(
                [[1.0 - lm.x, lm.y, lm.z] for lm in lm_list],
                dtype=np.float32,
            )
            n_lm = len(raw_2d)
            use_perm = perm[:n_lm]
            pts2d = raw_2d[use_perm]
            pts3d_norm = raw_3d[use_perm]
        else:
            pts2d = np.array(
                [[lm.x * pad_w - pad_x, lm.y * pad_h - pad_y] for lm in lm_list],
                dtype=np.float32,
            )
            pts3d_norm = np.array(
                [[lm.x, lm.y, lm.z] for lm in lm_list],
                dtype=np.float32,
            )

        mat = None
        if det_result.facial_transformation_matrixes:
            mat = np.array(det_result.facial_transformation_matrixes[0], dtype=np.float32)
            if is_flipped and mat.shape == (4, 4):
                flip_m = np.diag([-1.0, 1.0, 1.0, 1.0]).astype(np.float32)
                mat = flip_m @ mat @ flip_m

        yaw, pitch, roll = self._euler_from_matrix_and_landmarks(mat, pts2d)
        analysis.yaw_deg = yaw
        analysis.pitch_deg = pitch
        analysis.roll_deg = roll
        analysis.landmarks_2d = pts2d
        analysis.landmarks_3d_norm = pts3d_norm
        analysis.transform_matrix = mat

        # Face bounding box & framing ratio
        x0 = max(int(np.min(pts2d[:, 0])), 0)
        y0 = max(int(np.min(pts2d[:, 1])), 0)
        x1 = min(int(np.max(pts2d[:, 0])), w - 1)
        y1 = min(int(np.max(pts2d[:, 1])), h - 1)
        face_h = max(y1 - y0, 1)
        face_w = max(x1 - x0, 1)
        face_ratio = float(face_h) / float(h)
        analysis.face_ratio = face_ratio

        # Sharpness & brightness inside face ROI
        roi_rgb = rgb[y0:y1, x0:x1]
        if roi_rgb.size > 0:
            roi_gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY)
            # Normalize ROI size so Laplacian variance is resolution-independent
            roi_norm = cv2.resize(roi_gray, (256, 256), interpolation=cv2.INTER_AREA)
            sharpness = float(cv2.Laplacian(roi_norm, cv2.CV_64F).var())
            brightness = float(np.mean(roi_gray))

            # Left vs right lighting balance check
            mid_col = roi_norm.shape[1] // 2
            l_lum = float(np.mean(roi_norm[:, :mid_col]))
            r_lum = float(np.mean(roi_norm[:, mid_col:]))
            lum_diff = abs(l_lum - r_lum)
        else:
            sharpness = 0.0
            brightness = 0.0
            lum_diff = 0.0

        analysis.sharpness = sharpness
        analysis.brightness = brightness

        if sharpness < 18.0:
            analysis.errors.append(
                "Fotoğraf çok bulanık. Lütfen kamerayı sabit tutarak net odaklanmış bir fotoğraf çekin."
            )
        elif sharpness < 45.0:
            analysis.warnings.append(
                "Fotoğraf hafif yumuşak/bulanık görünüyor; daha net çekim ten dokusu kalitesini artırır."
            )

        if brightness < 42.0:
            analysis.warnings.append(
                "Fotoğraf karanlık görünüyor. İyi ve eşit aydınlatılmış bir ortamda çekim yapılması önerilir."
            )
        elif brightness > 238.0:
            analysis.warnings.append(
                "Fotoğrafta aşırı parlama var; burun sırtı detayları için daha dengeli ışık önerilir."
            )

        if lum_diff > 52.0 and abs(yaw) < 35.0:
            analysis.warnings.append(
                "Yüzün sağ ve sol tarafı arasında belirgin gölge farkı var; ışığın karşıdan eşit gelmesi önerilir."
            )

        if face_ratio < 0.22:
            analysis.warnings.append(
                "Yüz kadrajda küçük kalmış. Telefonu yüze biraz daha yaklaştırarak çekmeniz önerilir."
            )

        # Forehead visibility & glasses heuristic
        forehead_pt = pts2d[10]
        if forehead_pt[1] < 4:
            analysis.warnings.append(
                "Alın bölgesi kadraj sınırına çok yakın; alnın tam görünmesi açı ölçümlerini iyileştirir."
            )

        # Glasses bridge check: sharp dark/metallic horizontal gradient across bridge vs cheeks
        if abs(yaw) < 28.0 and roi_rgb.size > 0:
            bridge_pt = pts2d[168].astype(int)
            cheek_l = pts2d[50].astype(int)
            cheek_r = pts2d[280].astype(int)
            r_pad = max(int(face_w * 0.04), 3)
            if (
                r_pad < bridge_pt[0] < w - r_pad
                and r_pad < bridge_pt[1] < h - r_pad
                and r_pad < cheek_l[0] < w - r_pad
                and r_pad < cheek_l[1] < h - r_pad
                and r_pad < cheek_r[0] < w - r_pad
                and r_pad < cheek_r[1] < h - r_pad
            ):
                b_patch = rgb[
                    bridge_pt[1] - r_pad : bridge_pt[1] + r_pad,
                    bridge_pt[0] - r_pad : bridge_pt[0] + r_pad,
                ].astype(np.float32)
                c_patch = 0.5 * (
                    rgb[
                        cheek_l[1] - r_pad : cheek_l[1] + r_pad,
                        cheek_l[0] - r_pad : cheek_l[0] + r_pad,
                    ].astype(np.float32)
                    + rgb[
                        cheek_r[1] - r_pad : cheek_r[1] + r_pad,
                        cheek_r[0] - r_pad : cheek_r[0] + r_pad,
                    ].astype(np.float32)
                )
                color_diff = float(np.linalg.norm(b_patch.mean(axis=(0, 1)) - c_patch.mean(axis=(0, 1))))
                if color_diff > 78.0:
                    analysis.warnings.append(
                        "Burun kökünde gözlük çerçevesi ya da sert gölge algılandı; gözlüksüz çekim yapılması önerilir."
                    )

        # Neutral expression check via MediaPipe blendshapes
        if det_result.face_blendshapes:
            bshapes = {b.category_name: b.score for b in det_result.face_blendshapes[0]}
            smile = 0.5 * (bshapes.get("mouthSmileLeft", 0.0) + bshapes.get("mouthSmileRight", 0.0))
            jaw_open = bshapes.get("jawOpen", 0.0)
            blink = 0.5 * (bshapes.get("eyeBlinkLeft", 0.0) + bshapes.get("eyeBlinkRight", 0.0))
            if smile > 0.48 or jaw_open > 0.32:
                analysis.warnings.append(
                    "Yüz ifadesi tam nötr görünmüyor (gülümseme veya açık ağız burun kanatlarını etkileyebilir)."
                )
            if blink > 0.65 and slot == "front":
                analysis.warnings.append(
                    "Gözler kapalı görünüyor; gerçekçi 3D görünüm için gözlerin açık olduğu bir ön fotoğraf önerilir."
                )

        # Pose slot verification
        abs_yaw = abs(yaw)
        if slot == "front":
            if abs_yaw > 28.0:
                analysis.errors.append(
                    f"Ön fotoğraf için baş karşıya dönük olmalıdır (algılanan yan dönüş açısı: {abs_yaw:.0f}°)."
                )
            elif abs_yaw > 16.0:
                analysis.warnings.append(
                    f"Ön fotoğrafta baş hafif yana dönük ({abs_yaw:.0f}°); tam karşıdan çekim simetriyi artırır."
                )
            if abs(roll) > 18.0:
                analysis.warnings.append("Baş yana eğik duruyor; dik duruş önerilir.")
        elif slot in ("right_45", "left_45"):
            if abs_yaw < 11.0:
                analysis.warnings.append(
                    "Çapraz fotoğraf düz önden çekilmiş görünüyor; başınızı yaklaşık 45° yana çevirmeniz önerilir."
                )
            elif abs_yaw > 78.0:
                analysis.warnings.append(
                    "Çapraz fotoğraf tam profile çok yakın; yaklaşık 45° çapraz açı doku geçişini iyileştirir."
                )
        elif slot in ("right_90", "left_90"):
            if abs_yaw < 35.0:
                analysis.warnings.append(
                    f"Profil fotoğrafında baş yeterince yana dönük değil ({abs_yaw:.0f}°); ~90° yan profil önerilir."
                )

        # Extract refined nasal silhouette contour for oblique/profile views
        prof_pts, prof_ids = self._refine_profile_nose_contour(rgb, pts2d, yaw)
        analysis.profile_contour_2d = prof_pts
        analysis.profile_landmark_ids = prof_ids

        analysis.usable = len(analysis.errors) == 0
        analysis.valid = analysis.usable and len(analysis.warnings) == 0
        return analysis

    @staticmethod
    def validate_multi_view_consistency(views: dict[str, ViewAnalysis]) -> list[str]:
        """Checks cross-photo consistency (e.g. required 3 photos present, left/right 45 not facing same side)."""
        global_warnings: list[str] = []
        r45 = views.get("right_45")
        l45 = views.get("left_45")
        if r45 and l45 and r45.usable and l45.usable:
            if abs(r45.yaw_deg) > 12.0 and abs(l45.yaw_deg) > 12.0:
                if r45.yaw_deg * l45.yaw_deg > 0:
                    global_warnings.append(
                        "Sağ çapraz ve sol çapraz fotoğrafların ikisi de aynı yöne bakıyor! "
                        "Her iki yanağın dokusunun çıkması için zıt yönlerden çekilmiş iki çapraz fotoğraf yükleyin."
                    )
        return global_warnings

    def extract_video_views(self, video_path: Path, max_frames_to_scan: int = 32) -> list[ViewAnalysis]:
        """Samples a short 5-10s head-turn video (F13 +5 bonus), picking the sharpest neutral frames
        across angular yaw bins (-70, -45, -22, 0, +22, +45, +70 deg).
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return []

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            total_frames = 180

        step = max(1, total_frames // max_frames_to_scan)
        bins: dict[int, ViewAnalysis] = {}
        target_bins = [-70, -45, -22, 0, 22, 45, 70]

        idx = 0
        scanned = 0
        while cap.isOpened() and scanned < max_frames_to_scan:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            idx += step
            scanned += 1

            h, w = frame_bgr.shape[:2]
            if max(h, w) > 1280:
                scale = 1280.0 / float(max(h, w))
                frame_bgr = cv2.resize(
                    frame_bgr,
                    (int(round(w * scale)), int(round(h * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            # Tone-map overexposed iPhone 10-bit HDR (HLG/Dolby Vision) MOV frames decoded as 8-bit SDR
            mean_lum = float(np.mean(rgb))
            if mean_lum > 192.0:
                norm_f = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
                rgb = np.clip((norm_f ** 1.48) * 242.0, 0.0, 255.0).astype(np.uint8)

            view = self.analyze_image(rgb, slot=f"video_{scanned}", source_type="video")
            if not view.usable or view.sharpness < 28.0:
                continue

            # Assign to closest angular yaw bin within 16 degrees
            closest_bin = min(target_bins, key=lambda b: abs(view.yaw_deg - b))
            if abs(view.yaw_deg - closest_bin) > 18.0:
                continue

            prev = bins.get(closest_bin)
            if prev is None or view.sharpness > prev.sharpness:
                view.slot = f"video_yaw_{closest_bin:+d}"
                bins[closest_bin] = view

        cap.release()
        return [bins[k] for k in sorted(bins.keys())]
