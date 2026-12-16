"""RGB-D visual-geometric frontend: ORB PnP-RANSAC + C++17 Point-to-Plane ICP + Landmark linking."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

import _slam_cpp as slam_cpp
from embodied_sg_slam.geometry import (
    backproject_depth_points,
    refine_pose_icp_python,
    se3_inverse,
)
from embodied_sg_slam.slam.config import SLAMConfig


@dataclass
class Keyframe:
    kf_id: int
    frame_id: int
    timestamp: float
    T_wc: np.ndarray
    rgb: np.ndarray
    depth_m: np.ndarray
    kps_uv: np.ndarray       # (M, 2) float64
    descriptors: np.ndarray  # (M, 32) uint8
    pts_cam: np.ndarray      # (M, 3) float64 (z<=0 if invalid)
    valid_3d: np.ndarray     # (M,) bool
    dense_pts_cam: np.ndarray
    dense_normals_cam: np.ndarray
    lm_ids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))


@dataclass
class MapLandmark:
    lm_id: int
    pos_w: np.ndarray
    observations: dict[int, tuple[float, float]] = field(default_factory=dict)  # kf_id -> (u, v)


def _rotation_angle_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    tr = float(np.clip(0.5 * (np.trace(R1.T @ R2) - 1.0), -1.0, 1.0))
    return float(np.degrees(np.arccos(tr)))


class RGBDFrontend:
    """Tracks camera pose w.r.t. the most recent reference keyframe using ORB PnP + ICP."""

    def __init__(self, cfg: SLAMConfig):
        self.cfg = cfg
        self.K = cfg.K()
        self.orb = cv2.ORB_create(nfeatures=cfg.orb_nfeatures)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    def extract_features(self, rgb: np.ndarray, depth_m: np.ndarray):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        kps, des = self.orb.detectAndCompute(gray, None)
        if not kps or des is None or len(kps) == 0:
            return (
                np.zeros((0, 2), dtype=np.float64),
                np.zeros((0, 32), dtype=np.uint8),
                np.zeros((0, 3), dtype=np.float64),
                np.zeros(0, dtype=bool),
            )
        uv = np.array([kp.pt for kp in kps], dtype=np.float64)
        u_int = np.clip(np.round(uv[:, 0]).astype(int), 0, self.cfg.width - 1)
        v_int = np.clip(np.round(uv[:, 1]).astype(int), 0, self.cfg.height - 1)
        d = depth_m[v_int, u_int].astype(np.float64)
        valid = np.isfinite(d) & (d >= self.cfg.min_depth) & (d <= self.cfg.max_depth)
        pts = np.zeros((len(uv), 3), dtype=np.float64)
        pts[:, 0] = (uv[:, 0] - self.cfg.cx) / self.cfg.fx * d
        pts[:, 1] = (uv[:, 1] - self.cfg.cy) / self.cfg.fy * d
        pts[:, 2] = d
        return uv, des, pts, valid

    def extract_dense_cloud(self, depth_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        normals = slam_cpp.estimate_normals_depth(
            depth_m.astype(np.float32),
            self.cfg.fx,
            self.cfg.fy,
            self.cfg.cx,
            self.cfg.cy,
            float(self.cfg.min_depth),
            float(self.cfg.max_depth),
        )
        pts, nrms = backproject_depth_points(
            depth_m,
            self.cfg.fx,
            self.cfg.fy,
            self.cfg.cx,
            self.cfg.cy,
            stride=self.cfg.icp_stride,
            min_depth=self.cfg.min_depth,
            max_depth=self.cfg.max_depth,
            normals_hw3=normals,
        )
        assert nrms is not None
        return pts, nrms

    def match_descriptors(self, des_a: np.ndarray, des_b: np.ndarray) -> list[tuple[int, int]]:
        if len(des_a) < 2 or len(des_b) < 2:
            return []
        raw = self.bf.knnMatch(des_a, des_b, k=2)
        good = []
        for pair in raw:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < self.cfg.lowe_ratio * n.distance:
                good.append((m.queryIdx, m.trainIdx))
        return good

    def estimate_relative_pnp(
        self,
        pts3d_ref: np.ndarray,
        valid_ref: np.ndarray,
        des_ref: np.ndarray,
        uv_curr: np.ndarray,
        des_curr: np.ndarray,
        min_inliers: int | None = None,
    ) -> tuple[bool, np.ndarray, list[tuple[int, int]]]:
        """Estimate T_{ref, curr} (mapping curr camera points into ref camera frame)."""
        matches = self.match_descriptors(des_ref, des_curr)
        if min_inliers is None:
            min_inliers = self.cfg.pnp_min_inliers

        obj_pts = []
        img_pts = []
        matched_pairs = []
        for q_idx, t_idx in matches:
            if valid_ref[q_idx]:
                obj_pts.append(pts3d_ref[q_idx])
                img_pts.append(uv_curr[t_idx])
                matched_pairs.append((q_idx, t_idx))

        if len(obj_pts) < max(8, min_inliers):
            return False, np.eye(4, dtype=np.float64), matches

        obj_arr = np.asarray(obj_pts, dtype=np.float64)
        img_arr = np.asarray(img_pts, dtype=np.float64)
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj_arr,
            img_arr,
            self.K,
            None,
            iterationsCount=150,
            reprojectionError=self.cfg.pnp_reproj_thresh_px,
            confidence=0.99,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inliers is None or len(inliers) < min_inliers:
            return False, np.eye(4, dtype=np.float64), matches
        if (
            not np.all(np.isfinite(rvec))
            or not np.all(np.isfinite(tvec))
            or float(np.max(np.abs(tvec))) > 2.0
        ):
            return False, np.eye(4, dtype=np.float64), matches

        R_cr, _ = cv2.Rodrigues(rvec)
        T_cr = np.eye(4, dtype=np.float64)
        T_cr[:3, :3] = R_cr
        T_cr[:3, 3] = tvec.reshape(3)
        T_rc = se3_inverse(T_cr)
        if not np.all(np.isfinite(T_rc)) or float(np.max(np.abs(T_rc[:3, 3]))) > 2.0:
            return False, np.eye(4, dtype=np.float64), matches
        inlier_pairs = [matched_pairs[int(idx)] for idx in inliers.reshape(-1)]
        return True, T_rc, inlier_pairs

    def track_frame(
        self,
        ref_kf: Keyframe,
        last_T_wc: np.ndarray,
        rgb: np.ndarray,
        depth_m: np.ndarray,
    ) -> tuple[np.ndarray, bool, dict]:
        """Track current frame w.r.t. ref_kf, returning (T_wc_curr, tracked_ok, info)."""
        uv, des, pts_cam, valid = self.extract_features(rgb, depth_m)
        ok_pnp, T_ref_curr_pnp, inliers = self.estimate_relative_pnp(
            ref_kf.pts_cam, ref_kf.valid_3d, ref_kf.descriptors, uv, des
        )

        T_ref_curr_init = T_ref_curr_pnp if ok_pnp else (se3_inverse(ref_kf.T_wc) @ last_T_wc)
        # Guard against wildly divergent or non-finite PnP jumps before ICP
        if ok_pnp and (
            not np.all(np.isfinite(T_ref_curr_init))
            or float(np.max(np.abs(T_ref_curr_init[:3, 3]))) > 1.2
            or float(np.linalg.norm(T_ref_curr_init[:3, 3])) > 1.2
        ):
            T_ref_curr_init = se3_inverse(ref_kf.T_wc) @ last_T_wc
            ok_pnp = False

        if self.cfg.use_icp:
            pts_curr_dense, nrm_curr_dense = self.extract_dense_cloud(depth_m)
            if self.cfg.use_cpp:
                T_ref_curr, icp_ratio, icp_rmse, _ = slam_cpp.refine_pose_icp(
                    pts_curr_dense,
                    ref_kf.dense_pts_cam,
                    ref_kf.dense_normals_cam,
                    T_ref_curr_init,
                    self.cfg.icp_max_iters,
                    self.cfg.icp_max_corr_dist,
                    self.cfg.icp_huber_delta,
                )
            else:
                T_ref_curr, icp_ratio, icp_rmse, _ = refine_pose_icp_python(
                    pts_curr_dense,
                    ref_kf.dense_pts_cam,
                    ref_kf.dense_normals_cam,
                    T_ref_curr_init,
                    self.cfg.icp_max_iters,
                    self.cfg.icp_max_corr_dist,
                    self.cfg.icp_huber_delta,
                )
            # Accept ICP refinement when geometric overlap is clean and avoids planar drift
            delta_t = float(np.linalg.norm(T_ref_curr[:3, 3] - T_ref_curr_init[:3, 3]))
            if ok_pnp and (icp_ratio < 0.55 or icp_rmse > 0.024 or delta_t > 0.015):
                T_ref_curr = T_ref_curr_init
        else:
            pts_curr_dense = np.zeros((0, 3), dtype=np.float64)
            nrm_curr_dense = np.zeros((0, 3), dtype=np.float64)
            T_ref_curr = T_ref_curr_init
            icp_ratio, icp_rmse = 0.0, 0.0

        T_wc_curr = ref_kf.T_wc @ T_ref_curr
        if not np.all(np.isfinite(T_wc_curr)) or float(np.max(np.abs(T_wc_curr[:3, 3]))) > 1e4:
            T_wc_curr = last_T_wc.copy()
            ok_pnp = False
        tracked_ok = ok_pnp or (self.cfg.use_icp and icp_ratio >= 0.25)
        info = {
            "uv": uv,
            "des": des,
            "pts_cam": pts_cam,
            "valid": valid,
            "dense_pts_cam": pts_curr_dense,
            "dense_normals_cam": nrm_curr_dense,
            "pnp_inliers": len(inliers),
            "icp_ratio": float(icp_ratio),
            "icp_rmse": float(icp_rmse),
        }
        return T_wc_curr, tracked_ok, info

    def should_insert_keyframe(self, ref_kf: Keyframe, T_wc_curr: np.ndarray, frame_id: int) -> bool:
        if frame_id - ref_kf.frame_id >= self.cfg.keyframe_max_gap:
            return True
        T_rel = se3_inverse(ref_kf.T_wc) @ T_wc_curr
        trans = float(np.linalg.norm(T_rel[:3, 3]))
        rot = _rotation_angle_deg(np.eye(3), T_rel[:3, :3])
        return trans >= self.cfg.keyframe_trans_m or rot >= self.cfg.keyframe_rot_deg

    def create_keyframe(
        self,
        kf_id: int,
        frame_id: int,
        timestamp: float,
        T_wc: np.ndarray,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        precomputed: dict | None = None,
    ) -> Keyframe:
        if precomputed is not None:
            uv = precomputed["uv"]
            des = precomputed["des"]
            pts_cam = precomputed["pts_cam"]
            valid = precomputed["valid"]
            dense_pts = precomputed["dense_pts_cam"]
            dense_nrms = precomputed["dense_normals_cam"]
        else:
            uv, des, pts_cam, valid = self.extract_features(rgb, depth_m)
            dense_pts, dense_nrms = self.extract_dense_cloud(depth_m)

        if len(dense_pts) == 0:
            dense_pts, dense_nrms = self.extract_dense_cloud(depth_m)

        return Keyframe(
            kf_id=kf_id,
            frame_id=frame_id,
            timestamp=timestamp,
            T_wc=T_wc.copy(),
            rgb=rgb,
            depth_m=depth_m,
            kps_uv=uv,
            descriptors=des,
            pts_cam=pts_cam,
            valid_3d=valid,
            dense_pts_cam=dense_pts,
            dense_normals_cam=dense_nrms,
            lm_ids=np.full(len(uv), -1, dtype=np.int64),
        )

    def link_keyframe_landmarks(
        self,
        curr_kf: Keyframe,
        recent_kfs: list[Keyframe],
        landmarks: dict[int, MapLandmark],
        next_lm_id: int,
    ) -> int:
        """Associate features between curr_kf and recent keyframes to build multi-view BA landmarks."""
        R_cw_curr = se3_inverse(curr_kf.T_wc)
        _ = R_cw_curr

        for ref_kf in reversed(recent_kfs):
            matches = self.match_descriptors(ref_kf.descriptors, curr_kf.descriptors)
            for q_idx, t_idx in matches:
                lm_id = int(ref_kf.lm_ids[q_idx])
                if lm_id >= 0:
                    if curr_kf.lm_ids[t_idx] < 0:
                        curr_kf.lm_ids[t_idx] = lm_id
                        landmarks[lm_id].observations[curr_kf.kf_id] = (
                            float(curr_kf.kps_uv[t_idx, 0]),
                            float(curr_kf.kps_uv[t_idx, 1]),
                        )
                elif ref_kf.valid_3d[q_idx] and curr_kf.lm_ids[t_idx] < 0:
                    p_cam = ref_kf.pts_cam[q_idx]
                    p_w = ref_kf.T_wc[:3, :3] @ p_cam + ref_kf.T_wc[:3, 3]
                    # Check geometric consistency with curr_kf if curr_kf also has 3D depth
                    if curr_kf.valid_3d[t_idx]:
                        p_w2 = curr_kf.T_wc[:3, :3] @ curr_kf.pts_cam[t_idx] + curr_kf.T_wc[:3, 3]
                        if np.linalg.norm(p_w - p_w2) > 0.15:
                            continue
                    lm = MapLandmark(
                        lm_id=next_lm_id,
                        pos_w=p_w,
                        observations={
                            ref_kf.kf_id: (float(ref_kf.kps_uv[q_idx, 0]), float(ref_kf.kps_uv[q_idx, 1])),
                            curr_kf.kf_id: (float(curr_kf.kps_uv[t_idx, 0]), float(curr_kf.kps_uv[t_idx, 1])),
                        },
                    )
                    landmarks[next_lm_id] = lm
                    ref_kf.lm_ids[q_idx] = next_lm_id
                    curr_kf.lm_ids[t_idx] = next_lm_id
                    next_lm_id += 1
        return next_lm_id
