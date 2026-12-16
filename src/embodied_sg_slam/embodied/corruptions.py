"""Realistic RGB-D sensor corruption suite for closed-loop embodied robustness stress testing."""

from __future__ import annotations

import cv2
import numpy as np


class SensorCorruptor:
    """Applies reproducible motion blur, lighting/exposure flicker, and depth noise/dropouts."""

    def __init__(
        self,
        enabled: bool = False,
        seed: int = 42,
        motion_blur_prob: float = 0.55,
        exposure_prob: float = 0.50,
        depth_noise_std: float = 0.025,
        depth_dropout_prob: float = 0.08,
    ):
        self.enabled = enabled
        self.rng = np.random.default_rng(seed)
        self.motion_blur_prob = motion_blur_prob
        self.exposure_prob = exposure_prob
        self.depth_noise_std = depth_noise_std
        self.depth_dropout_prob = depth_dropout_prob

    def apply(self, rgb: np.ndarray, depth_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self.enabled:
            return rgb, depth_m

        rgb_out = rgb.copy()
        depth_out = depth_m.copy()

        # 1. Motion blur kernel (simulates fast angular turn blur)
        if self.rng.random() < self.motion_blur_prob:
            ksize = int(self.rng.choice([7, 11, 15]))
            angle = float(self.rng.uniform(0.0, 180.0))
            kernel = np.zeros((ksize, ksize), dtype=np.float32)
            kernel[ksize // 2, :] = 1.0
            M = cv2.getRotationMatrix2D((ksize / 2.0 - 0.5, ksize / 2.0 - 0.5), angle, 1.0)
            kernel = cv2.warpAffine(kernel, M, (ksize, ksize))
            s = float(kernel.sum())
            if s > 1e-6:
                kernel /= s
            rgb_out = cv2.filter2D(rgb_out, -1, kernel)

        # 2. Gamma / exposure flicker + sensor noise
        if self.rng.random() < self.exposure_prob:
            gamma = float(self.rng.uniform(0.55, 1.85))
            img_f = np.clip(rgb_out.astype(np.float32) / 255.0, 1e-4, 1.0) ** gamma
            gain = float(self.rng.uniform(0.85, 1.15))
            rgb_out = np.clip(img_f * gain * 255.0, 0, 255).astype(np.uint8)

        # 3. Depth distance-proportional Gaussian noise + random specular dropout
        valid = depth_out > 0.1
        if valid.any():
            sigma = self.depth_noise_std * np.clip(depth_out[valid], 0.5, 4.0)
            noise = self.rng.normal(0.0, 1.0, size=int(valid.sum())).astype(np.float32) * sigma
            depth_out[valid] = np.maximum(0.0, depth_out[valid] + noise)
            drop = self.rng.random(size=depth_out.shape) < self.depth_dropout_prob
            depth_out[drop] = 0.0

        return rgb_out, depth_out
