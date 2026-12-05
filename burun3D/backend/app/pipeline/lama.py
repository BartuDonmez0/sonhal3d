"""LaMa (Resolution-robust Large Mask Inpainting, Apache 2.0) ile burun bolgesinin arka planini doldurma.

Fotograf uzerinde simulasyonda burun kuculunce acilan pikseller bu dolgudan gelir. OpenCV Telea kenardan
bulaniklastirarak doldurur; LaMa gercekci ten / arka plan dokusu uretir. Yalniz maske cevresindeki kirpimda
calisir (<= 768 px) -> 1600 px fotografta ~0,1-0,4 s.
Agirlik: assets/lama/big-lama.pt (TorchScript). Yoksa akis Telea ile devam eder.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("burun3d.lama")
WORK_SIDE = 768


class LamaInpainter:
    def __init__(self, weights: Path, device: str):
        import torch

        self.torch = torch
        self.device = device
        try:
            self.model = torch.jit.load(str(weights), map_location=device).eval()
            self._run(np.zeros((64, 64, 3), np.uint8), np.zeros((64, 64), np.uint8))
        except Exception as e:  # noqa: BLE001  (MPS'te FFT destegi eksikse CPU)
            if device == "cpu":
                raise
            log.warning("LaMa %s uzerinde calismadi (%s), CPU", device, e)
            self.device = "cpu"
            self.model = torch.jit.load(str(weights), map_location="cpu").eval()

    def _run(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        torch = self.torch
        h, w = rgb.shape[:2]
        ph, pw = (-h) % 8, (-w) % 8
        img = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        m = np.pad(mask, ((0, ph), (0, pw)), mode="constant")
        x = torch.from_numpy(img).float().permute(2, 0, 1)[None].to(self.device) / 255.0
        mk = torch.from_numpy((m > 127).astype(np.float32))[None, None].to(self.device)
        with torch.no_grad():
            out = self.model(x, mk)
        out = out[0].permute(1, 2, 0).float().cpu().numpy()
        return np.clip(out * 255.0, 0, 255).astype(np.uint8)[:h, :w]

    def __call__(self, bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """bgr: tam goruntu, mask: 255 = doldur. Donus: doldurulmus tam goruntu."""
        t = time.perf_counter()
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return bgr.copy()
        H, W = mask.shape
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        side = int(max(x1 - x0, y1 - y0) * 2.0)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        X0, Y0 = max(0, cx - side // 2), max(0, cy - side // 2)
        X1, Y1 = min(W, X0 + side), min(H, Y0 + side)
        crop, mcrop = bgr[Y0:Y1, X0:X1], mask[Y0:Y1, X0:X1]
        s = min(1.0, WORK_SIDE / float(max(crop.shape[:2])))
        if s < 1.0:
            sz = (int(round(crop.shape[1] * s)), int(round(crop.shape[0] * s)))
            c_small = cv2.resize(crop, sz, interpolation=cv2.INTER_AREA)
            m_small = cv2.resize(mcrop, sz, interpolation=cv2.INTER_NEAREST)
        else:
            c_small, m_small = crop, mcrop
        filled = self._run(c_small[..., ::-1].copy(), m_small)[..., ::-1]
        if s < 1.0:
            filled = cv2.resize(filled, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_CUBIC)
        # yalniz maske icini degistir, kenarda yumusak gecis
        a = cv2.GaussianBlur((mcrop > 127).astype(np.float32), (0, 0), 2.0)[..., None]
        out = bgr.copy()
        out[Y0:Y1, X0:X1] = (filled.astype(np.float32) * a + crop.astype(np.float32) * (1 - a)).astype(np.uint8)
        log.info("LaMa doldurma %.2f s (%dx%d kirpim, %s)", time.perf_counter() - t, crop.shape[1], crop.shape[0], self.device)
        return out
