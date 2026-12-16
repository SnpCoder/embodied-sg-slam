"""Configuration and shared GPU safety helpers for Embodied-SG-SLAM."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field

import torch


def select_safe_device(prefer_gpu: bool = True, min_free_mb: int = 14000) -> str:
    """Return 'cuda:<id>' only if a GPU has >= min_free_mb free VRAM; otherwise 'cpu'."""
    if not prefer_gpu or not torch.cuda.is_available():
        return "cpu"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        )
        best_gpu = None
        best_free = -1
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2:
                gid, free_mb = int(parts[0]), int(parts[1])
                if free_mb >= min_free_mb and free_mb > best_free:
                    best_free = free_mb
                    best_gpu = gid
        if best_gpu is not None:
            return f"cuda:{best_gpu}"
    except Exception:
        pass
    return "cpu"


@dataclass
class SLAMConfig:
    # Camera intrinsics (default: TUM Freiburg1)
    fx: float = 517.3
    fy: float = 516.5
    cx: float = 318.6
    cy: float = 255.3
    width: int = 640
    height: int = 480
    min_depth: float = 0.25
    max_depth: float = 4.5

    # Core ablation switches
    use_icp: bool = True
    use_local_ba: bool = True
    use_loop_closure: bool = True
    use_cpp: bool = True

    # Frontend tracking & ICP
    orb_nfeatures: int = 1500
    lowe_ratio: float = 0.75
    pnp_reproj_thresh_px: float = 4.0
    pnp_min_inliers: int = 15
    icp_stride: int = 6
    icp_max_iters: int = 20
    icp_max_corr_dist: float = 0.05
    icp_huber_delta: float = 0.015

    # Keyframe policy
    keyframe_trans_m: float = 0.08
    keyframe_rot_deg: float = 6.0
    keyframe_max_gap: int = 15

    # Sliding-window Ceres Local BA
    ba_window_size: int = 8
    ba_max_iters: int = 15
    ba_huber_px: float = 2.0

    # Loop closure & GTSAM PGO
    loop_min_gap: int = 20
    loop_cooldown_kfs: int = 4
    loop_sim_thresh: float = 0.76
    loop_top_k: int = 4
    loop_min_pnp_inliers: int = 25
    loop_min_icp_inlier_ratio: float = 0.35
    loop_max_icp_rmse: float = 0.045
    loop_descriptor: str = "dinov2"  # 'dinov2' or 'orb_vlad'
    prefer_gpu: bool = True
    min_free_vram_mb: int = 14000

    # TSDF dense mapping
    enable_tsdf: bool = False
    tsdf_voxel_m: float = 0.03
    tsdf_trunc_m: float = 0.12

    # Optional extra tags
    name: str = "full_slam"
    metadata: dict = field(default_factory=dict)

    def K(self):
        import numpy as np
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
