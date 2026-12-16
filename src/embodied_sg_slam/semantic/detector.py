"""Open-vocabulary 2D->3D object detector (YOLO-World + OpenCLIP + depth-aware foreground segmentation)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from embodied_sg_slam.slam.config import select_safe_device


DEFAULT_VOCAB = [
    "chair",
    "desk",
    "table",
    "monitor",
    "laptop",
    "keyboard",
    "computer mouse",
    "sofa",
    "couch",
    "bed",
    "cabinet",
    "bookshelf",
    "plant",
    "potted plant",
    "tv",
    "television",
    "refrigerator",
    "mug",
    "cup",
    "bottle",
    "lamp",
    "trash can",
    "backpack",
    "book",
    "box",
    "stool",
    "bench",
    "cushion",
    "pillow",
    "sink",
    "toilet",
    "bathtub",
    "counter",
]


@dataclass
class FrameDetection3D:
    label: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]
    clip_emb: np.ndarray     # (D,) float32 L2-normalized
    pts_cam: np.ndarray      # (N, 3) float64 foreground 3D points in camera frame


class OpenVocabDetector3D:
    """Extracts 3D foreground object observations + OpenCLIP embeddings per keyframe."""

    def __init__(
        self,
        vocab: list[str] | None = None,
        conf_thresh: float = 0.22,
        prefer_gpu: bool = True,
        min_free_vram_mb: int = 14000,
        weights_dir: str = "/home/xianchangdeng/workspace/embodied-ai/embodied-sg-slam/data/weights",
    ):
        self.vocab = vocab or list(DEFAULT_VOCAB)
        self.conf_thresh = conf_thresh
        self.device = select_safe_device(prefer_gpu, min_free_vram_mb)

        from pathlib import Path
        from ultralytics import YOLOWorld
        import open_clip

        wdir = Path(weights_dir)
        wdir.mkdir(parents=True, exist_ok=True)
        model_path = wdir / "yolov8s-worldv2.pt"
        self.yolo = YOLOWorld(str(model_path if model_path.exists() else "yolov8s-worldv2.pt"))
        self.yolo.set_classes(self.vocab)

        self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k", device=self.device
        )
        self.clip_model.eval()
        self.clip_tokenizer = open_clip.get_tokenizer("ViT-B-32")

    def encode_text(self, text: str) -> np.ndarray:
        tokens = self.clip_tokenizer([text]).to(self.device)
        with torch.inference_mode():
            emb = self.clip_model.encode_text(tokens)[0]
            emb = emb / emb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return emb.detach().cpu().numpy().astype(np.float32)

    def encode_image_crops(self, pil_crops: list[Image.Image]) -> np.ndarray:
        if not pil_crops:
            return np.zeros((0, 512), dtype=np.float32)
        batch = torch.stack([self.clip_preprocess(c) for c in pil_crops]).to(self.device)
        with torch.inference_mode():
            feats = self.clip_model.encode_image(batch)
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return feats.detach().cpu().numpy().astype(np.float32)

    def detect(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        min_depth: float = 0.25,
        max_depth: float = 4.5,
        max_pts_per_obj: int = 64,
    ) -> list[FrameDetection3D]:
        h, w = depth_m.shape
        results = self.yolo.predict(rgb, conf=self.conf_thresh, device=self.device, verbose=False)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []

        boxes = results[0].boxes
        xyxy_arr = boxes.xyxy.detach().cpu().numpy()
        cls_arr = boxes.cls.detach().cpu().numpy().astype(int)
        conf_arr = boxes.conf.detach().cpu().numpy()

        pil_img = Image.fromarray(rgb)
        valid_entries = []
        crops = []
        for idx in range(len(xyxy_arr)):
            x1, y1, x2, y2 = [int(round(v)) for v in xyxy_arr[idx]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 - x1 < 14 or y2 - y1 < 14:
                continue

            # Inner 75% crop for depth foreground clustering (avoids bbox edge wall leakage)
            bw, bh = x2 - x1, y2 - y1
            ix1, ix2 = x1 + int(0.12 * bw), x2 - int(0.12 * bw)
            iy1, iy2 = y1 + int(0.12 * bh), y2 - int(0.12 * bh)
            sub_d = depth_m[iy1:iy2:2, ix1:ix2:2]
            ys = np.arange(iy1, iy2, 2)
            xs = np.arange(ix1, ix2, 2)
            gx, gy = np.meshgrid(xs, ys)
            valid = np.isfinite(sub_d) & (sub_d >= min_depth) & (sub_d <= max_depth)
            if int(valid.sum()) < 12:
                continue

            d_vals = sub_d[valid]
            # Keep foreground object cluster around 35th percentile depth (rejects background walls)
            d_fg = float(np.percentile(d_vals, 35))
            fg_tol = max(0.30, 0.22 * d_fg)
            fg_mask = valid & (np.abs(sub_d - d_fg) <= fg_tol)
            if int(fg_mask.sum()) < 10:
                continue

            df = sub_d[fg_mask].astype(np.float64)
            xf = (gx[fg_mask].astype(np.float64) - cx) / fx * df
            yf = (gy[fg_mask].astype(np.float64) - cy) / fy * df
            pts_cam = np.stack([xf, yf, df], axis=-1)
            if len(pts_cam) > max_pts_per_obj:
                step = max(1, len(pts_cam) // max_pts_per_obj)
                pts_cam = pts_cam[::step][:max_pts_per_obj]

            lbl = self.vocab[cls_arr[idx]] if 0 <= cls_arr[idx] < len(self.vocab) else "object"
            valid_entries.append((lbl, float(conf_arr[idx]), (x1, y1, x2, y2), pts_cam))
            crops.append(pil_img.crop((x1, y1, x2, y2)))

        if not valid_entries:
            return []

        embs = self.encode_image_crops(crops)
        out: list[FrameDetection3D] = []
        for (lbl, conf, bbox, pts_cam), emb in zip(valid_entries, embs):
            out.append(
                FrameDetection3D(
                    label=lbl,
                    confidence=conf,
                    bbox_xyxy=bbox,
                    clip_emb=emb,
                    pts_cam=pts_cam,
                )
            )
        return out
