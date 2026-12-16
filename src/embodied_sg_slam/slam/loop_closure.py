"""Visual Loop Closure Detection: DINOv2 global descriptor retrieval + geometric PnP/ICP verification."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch

import _slam_cpp as slam_cpp
from embodied_sg_slam.slam.config import SLAMConfig, select_safe_device
from embodied_sg_slam.slam.frontend import Keyframe, RGBDFrontend


@dataclass
class LoopCandidate:
    query_kf_id: int
    match_kf_id: int
    similarity: float
    T_match_query: np.ndarray  # Relative pose T_{match, query}
    pnp_inliers: int
    icp_inlier_ratio: float
    icp_rmse: float


class VisualLoopDetector:
    """Retrieves top visual loop candidates via DINOv2 embeddings and verifies via 3D geometry."""

    def __init__(self, cfg: SLAMConfig, frontend: RGBDFrontend):
        self.cfg = cfg
        self.frontend = frontend
        self.device = select_safe_device(cfg.prefer_gpu, cfg.min_free_vram_mb)
        self.model = None
        self.transform = None
        self.kf_ids: list[int] = []
        self.descriptors: list[np.ndarray] = []
        self.last_loop_kf_id: int = -1000

        if cfg.use_loop_closure and cfg.loop_descriptor == "dinov2":
            self._init_dinov2()

    def _init_dinov2(self) -> None:
        try:
            import timm

            model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0)
            model.eval().to(self.device)
            data_cfg = timm.data.resolve_model_data_config(model)
            self.transform = timm.data.create_transform(**data_cfg, is_training=False)
            self.model = model
        except Exception as exc:
            print(f"[LoopDetector] DINOv2 init fallback to ORB+Color histogram ({exc})")
            self.model = None

    def compute_descriptor(self, rgb: np.ndarray, orb_des: np.ndarray | None = None) -> np.ndarray:
        if self.model is not None and self.transform is not None:
            from PIL import Image

            img = Image.fromarray(rgb)
            inp = self.transform(img).unsqueeze(0).to(self.device)
            with torch.inference_mode():
                feat = self.model(inp)[0].detach().cpu().numpy().astype(np.float32)
            norm = float(np.linalg.norm(feat))
            return feat / max(norm, 1e-8)

        # Fallback: spatial color + gradient histogram descriptor (L2 normalized)
        small = cv2.resize(rgb, (64, 48))
        hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
        hist_hs = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten()
        if orb_des is not None and len(orb_des) > 0:
            bit_means = np.unpackbits(orb_des, axis=1).mean(axis=0).astype(np.float32)
            vec = np.concatenate([hist_hs / (np.linalg.norm(hist_hs) + 1e-8), bit_means])
        else:
            vec = hist_hs.astype(np.float32)
        return (vec / (np.linalg.norm(vec) + 1e-8)).astype(np.float32)

    def add_and_detect(
        self,
        curr_kf: Keyframe,
        all_keyframes: dict[int, Keyframe],
    ) -> LoopCandidate | None:
        if not self.cfg.use_loop_closure:
            return None

        desc = self.compute_descriptor(curr_kf.rgb, curr_kf.descriptors)
        self.kf_ids.append(curr_kf.kf_id)
        self.descriptors.append(desc)

        if len(self.kf_ids) <= self.cfg.loop_min_gap:
            return None
        if curr_kf.kf_id - self.last_loop_kf_id < self.cfg.loop_cooldown_kfs:
            return None

        # Compare against earlier keyframes outside temporal exclusion window
        valid_count = len(self.kf_ids) - self.cfg.loop_min_gap
        db_mat = np.stack(self.descriptors[:valid_count], axis=0)
        sims = db_mat @ desc
        top_indices = np.argsort(-sims)[: self.cfg.loop_top_k]

        for idx in top_indices:
            sim = float(sims[idx])
            if sim < self.cfg.loop_sim_thresh:
                continue
            cand_kf_id = self.kf_ids[int(idx)]
            cand_kf = all_keyframes[cand_kf_id]

            # Geometric verification Step 1: ORB PnP-RANSAC (query curr -> match cand)
            ok_pnp, T_cand_curr_pnp, inliers = self.frontend.estimate_relative_pnp(
                cand_kf.pts_cam,
                cand_kf.valid_3d,
                cand_kf.descriptors,
                curr_kf.kps_uv,
                curr_kf.descriptors,
                min_inliers=self.cfg.loop_min_pnp_inliers,
            )
            if not ok_pnp:
                continue

            # Reject implausible teleport matches (local loops should be within 1.8m relative jump)
            if np.linalg.norm(T_cand_curr_pnp[:3, 3]) > 1.8:
                continue

            # Geometric verification Step 2: C++17 Point-to-Plane ICP refinement
            T_cand_curr, icp_ratio, icp_rmse, _ = slam_cpp.refine_pose_icp(
                curr_kf.dense_pts_cam,
                cand_kf.dense_pts_cam,
                cand_kf.dense_normals_cam,
                T_cand_curr_pnp,
                self.cfg.icp_max_iters,
                0.10,
                self.cfg.icp_huber_delta,
            )
            if icp_ratio < self.cfg.loop_min_icp_inlier_ratio or icp_rmse > self.cfg.loop_max_icp_rmse:
                continue

            self.last_loop_kf_id = curr_kf.kf_id
            return LoopCandidate(
                query_kf_id=curr_kf.kf_id,
                match_kf_id=cand_kf_id,
                similarity=sim,
                T_match_query=T_cand_curr,
                pnp_inliers=len(inliers),
                icp_inlier_ratio=float(icp_ratio),
                icp_rmse=float(icp_rmse),
            )
        return None
