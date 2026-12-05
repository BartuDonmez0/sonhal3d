"""VGGT asamasi tek basina (FLAME gerekmez): yukleme, warm-up, gercek fotograflarla cikarim, sure ve VRAM.

Kullanim: python tools/test_vggt.py C:\\Users\\kadir\\Desktop\\bendata
Gecerse: "VGGT: TAMAM" ve tepe VRAM < 7 GB.
"""
from __future__ import annotations

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.pipeline import quality, seg  # noqa: E402
from backend.app.pipeline.run import _white_bg  # noqa: E402
from backend.app.pipeline.vggt_stage import SIDE, VGGTInput, VGGTRunner, _crop  # noqa: E402

IMG = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}


def main() -> int:
    import torch

    from backend.app.config import best_device

    dev = best_device()
    cuda = dev == "cuda"

    def sync():
        if cuda:
            torch.cuda.synchronize()
        elif dev == "mps":
            torch.mps.synchronize()

    folder = Path(sys.argv[1])
    t = time.perf_counter()
    runner = VGGTRunner(dev)
    t_load = time.perf_counter() - t
    t = time.perf_counter()
    runner.warmup()
    sync()
    t_warm = time.perf_counter() - t
    mem = torch.cuda.memory_allocated() if cuda else (torch.mps.current_allocated_memory() if dev == "mps" else 0)
    print(f"Cihaz {dev}; yukleme {t_load:.1f} s, warm-up {t_warm:.1f} s, bellek (agirliklar) {mem / 2**30:.2f} GB")

    an = quality.FaceAnalyzer()
    sg = seg.Segmenter()
    crops = []
    for p in sorted(x for x in folder.iterdir() if x.suffix.lower() in IMG):
        img = quality.load_image_path(p)
        img = _white_bg(img, seg.person_mask(sg.categories(img)))   # akistaki gibi
        dets = an.detect(img)
        det = dets[0] if dets else None
        inp = VGGTInput(name=p.name, image=img, landmarks=None if det is None else det.landmarks[:, :2],
                        bbox=None if det is None else det.bbox)
        rgb, *_ = _crop(inp)
        crops.append(rgb)
        print(f"  {p.name[:40]:40s} yuz {'var' if det is not None else 'YOK (tam kare)'}")

    x = torch.tensor(np.stack(crops), device=dev).permute(0, 3, 1, 2).float() / 255.0
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    pts, conf = runner.infer(x)
    sync()
    t_inf = time.perf_counter() - t
    peak = (torch.cuda.max_memory_allocated() if cuda else
            (torch.mps.driver_allocated_memory() if dev == "mps" else 0)) / 2**30
    pts, conf = pts.float().cpu(), conf.float().cpu()
    ok = bool(torch.isfinite(pts).all()) and pts.shape[:3] == (len(crops), SIDE, SIDE)
    print(f"Cikarim {len(crops)} kare: {t_inf:.2f} s, tepe VRAM {peak:.2f} GB, nokta {tuple(pts.shape)}, "
          f"guven medyan {conf.median().item():.2f}")
    for i in range(len(crops)):
        q = torch.quantile(conf[i].flatten()[::7], torch.tensor([0.5, 0.75, 0.9, 0.99], device=conf.device))
        print(f"  kare {i}: guven p50/p75/p90/p99 = " + " / ".join(f"{v:.2f}" for v in q.tolist()))
    limit = 7 if cuda else 12   # Mac: birlesik bellek (16 GB)
    print(f"VGGT: {'TAMAM' if ok and peak < limit else 'SORUN'}")
    return 0 if ok and peak < limit else 1


if __name__ == "__main__":
    sys.exit(main())
