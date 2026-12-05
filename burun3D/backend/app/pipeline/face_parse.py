"""FaceXlib BiSeNet masks in original image coordinates (face crop at 512px)."""
from pathlib import Path
import cv2
import numpy as np
import torch


class FaceParser:
    def __init__(self, weights: Path):
        from third_party.face_parsing.bisenet import BiSeNet
        self.model = BiSeNet(num_class=19).eval()
        self.model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))

    @torch.inference_mode()
    def categories(self, image, projected_face):
        h, w = image.shape[:2]
        lo = projected_face.min(0); hi = projected_face.max(0)
        center = (lo + hi) * .5; size = max(hi - lo) * 1.25
        x0, y0 = np.floor(np.maximum(center - size/2, 0)).astype(int)
        x1, y1 = np.ceil(np.minimum(center + size/2, [w, h])).astype(int)
        if x1 <= x0 or y1 <= y0:
            return np.zeros((h, w), np.uint8)
        crop = cv2.resize(image[y0:y1, x0:x1], (512, 512))[:, :, ::-1].copy()
        tensor = torch.from_numpy(crop).permute(2, 0, 1)[None].float()/255.
        mean = tensor.new_tensor([.485, .456, .406]).view(1,3,1,1)
        std = tensor.new_tensor([.229, .224, .225]).view(1,3,1,1)
        tensor = (tensor-mean)/std
        labels = self.model(tensor)[0].argmax(1)[0].cpu().numpy().astype(np.uint8)
        out = np.zeros((h, w), np.uint8)
        out[y0:y1, x0:x1] = cv2.resize(labels, (x1-x0, y1-y0), interpolation=cv2.INTER_NEAREST)
        return out
