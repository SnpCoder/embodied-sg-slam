"""SLAM Optimization Backend: C++17 Ceres Sliding-Window Local BA + GTSAM Global Pose Graph Optimization."""

from __future__ import annotations

import gtsam
import numpy as np
from gtsam.symbol_shorthand import X

import _slam_cpp as slam_cpp
from embodied_sg_slam.geometry import se3_inverse, solve_local_ba_python
from embodied_sg_slam.slam.config import SLAMConfig
from embodied_sg_slam.slam.frontend import Keyframe, MapLandmark
from embodied_sg_slam.slam.loop_closure import LoopCandidate


class SLAMBackend:
    """Maintains factor graph for global PGO and runs C++17 Ceres Local BA over keyframe windows."""

    def __init__(self, cfg: SLAMConfig):
        self.cfg = cfg
        self.graph = gtsam.NonlinearFactorGraph()
        self.estimates = gtsam.Values()

        self.prior_noise = gtsam.noiseModel.Diagonal.Sigmas(
            np.array([1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4])
        )
        self.odom_noise = gtsam.noiseModel.Diagonal.Sigmas(
            np.array([0.03, 0.03, 0.03, 0.025, 0.025, 0.025])
        )
        base_loop_noise = gtsam.noiseModel.Diagonal.Sigmas(
            np.array([0.015, 0.015, 0.015, 0.012, 0.012, 0.012])
        )
        self.loop_noise = gtsam.noiseModel.Robust.Create(
            gtsam.noiseModel.mEstimator.Huber.Create(1.345),
            base_loop_noise,
        )

        self.ba_times_ms: list[float] = []
        self.loop_edges: list[tuple[int, int, float]] = []

    def add_keyframe_node(
        self,
        kf: Keyframe,
        prev_kf: Keyframe | None,
    ) -> None:
        pose3 = gtsam.Pose3(kf.T_wc)
        self.estimates.insert(X(kf.kf_id), pose3)
        if prev_kf is None:
            self.graph.add(gtsam.PriorFactorPose3(X(kf.kf_id), pose3, self.prior_noise))
        else:
            T_prev_curr = se3_inverse(prev_kf.T_wc) @ kf.T_wc
            self.graph.add(
                gtsam.BetweenFactorPose3(
                    X(prev_kf.kf_id),
                    X(kf.kf_id),
                    gtsam.Pose3(T_prev_curr),
                    self.odom_noise,
                )
            )

    def run_local_ba(
        self,
        window_kfs: list[Keyframe],
        landmarks: dict[int, MapLandmark],
    ) -> dict[int, np.ndarray]:
        """Optimize active keyframe window + co-visible 3D landmarks via Ceres SPARSE_SCHUR."""
        if not self.cfg.use_local_ba or len(window_kfs) < 2:
            return {}

        kf_id_to_local = {kf.kf_id: idx for idx, kf in enumerate(window_kfs)}
        window_kf_ids = set(kf_id_to_local.keys())

        # Collect landmarks observed by >= 2 keyframes in the active window
        active_lms: list[MapLandmark] = []
        lm_id_to_local: dict[int, int] = {}
        obs_tuples: list[tuple[int, int, float, float]] = []

        for kf in window_kfs:
            for lm_id in kf.lm_ids:
                lid = int(lm_id)
                if lid < 0 or lid in lm_id_to_local:
                    continue
                lm = landmarks.get(lid)
                if lm is None:
                    continue
                in_win = [k for k in lm.observations.keys() if k in window_kf_ids]
                if len(in_win) >= 2:
                    # Reject outlier matches whose initial reprojection error exceeds 5 px
                    valid_obs = []
                    for k in in_win:
                        kf_k = window_kfs[kf_id_to_local[k]]
                        T_cw_k = se3_inverse(kf_k.T_wc)
                        pc = T_cw_k[:3, :3] @ lm.pos_w + T_cw_k[:3, 3]
                        if pc[2] <= 0.25:
                            continue
                        up = self.cfg.fx * pc[0] / pc[2] + self.cfg.cx
                        vp = self.cfg.fy * pc[1] / pc[2] + self.cfg.cy
                        u, v = lm.observations[k]
                        if (up - u) ** 2 + (vp - v) ** 2 <= 25.0:
                            valid_obs.append((kf_id_to_local[k], u, v))
                    if len(valid_obs) >= 2:
                        pt_local = len(active_lms)
                        lm_id_to_local[lid] = pt_local
                        active_lms.append(lm)
                        for p_loc, u, v in valid_obs:
                            obs_tuples.append((p_loc, pt_local, float(u), float(v)))

        if len(obs_tuples) < 20 or len(active_lms) < 8:
            return {}

        poses_cw_init = [se3_inverse(kf.T_wc) for kf in window_kfs]
        points_w_init = np.array([lm.pos_w for lm in active_lms], dtype=np.float64)

        if self.cfg.use_cpp:
            poses_cw_opt, points_w_opt, _init_e, _final_e, elapsed_ms = slam_cpp.solve_local_ba(
                poses_cw_init,
                points_w_init,
                obs_tuples,
                self.cfg.fx,
                self.cfg.fy,
                self.cfg.cx,
                self.cfg.cy,
                [0],
                self.cfg.ba_max_iters,
                self.cfg.ba_huber_px,
                45.0,
            )
        else:
            poses_cw_opt, points_w_opt, _init_e, _final_e, elapsed_ms = solve_local_ba_python(
                poses_cw_init,
                points_w_init,
                obs_tuples,
                self.cfg.fx,
                self.cfg.fy,
                self.cfg.cx,
                self.cfg.cy,
                [0],
                self.cfg.ba_max_iters,
                self.cfg.ba_huber_px,
            )

        self.ba_times_ms.append(float(elapsed_ms))

        updated_poses: dict[int, np.ndarray] = {}
        for idx, kf in enumerate(window_kfs):
            if idx == 0:
                continue
            T_wc_new = se3_inverse(poses_cw_opt[idx])
            kf.T_wc = T_wc_new
            updated_poses[kf.kf_id] = T_wc_new
            if self.estimates.exists(X(kf.kf_id)):
                self.estimates.update(X(kf.kf_id), gtsam.Pose3(T_wc_new))

        for pt_idx, lm in enumerate(active_lms):
            lm.pos_w = points_w_opt[pt_idx].copy()

        return updated_poses

    def add_loop_and_optimize(
        self,
        loop: LoopCandidate,
        all_keyframes: dict[int, Keyframe],
    ) -> dict[int, np.ndarray]:
        """Insert verified loop factor into GTSAM graph, optimize with LM, return updated keyframe poses."""
        # BetweenFactorPose3(match, query, Pose3(T_match_query)) -> T_wc_match^{-1} * T_wc_query = T_match_query
        self.graph.add(
            gtsam.BetweenFactorPose3(
                X(loop.match_kf_id),
                X(loop.query_kf_id),
                gtsam.Pose3(loop.T_match_query),
                self.loop_noise,
            )
        )
        self.loop_edges.append((loop.match_kf_id, loop.query_kf_id, loop.similarity))

        params = gtsam.LevenbergMarquardtParams()
        params.setMaxIterations(100)
        optimizer = gtsam.LevenbergMarquardtOptimizer(self.graph, self.estimates, params)
        result = optimizer.optimize()
        self.estimates = result

        updated: dict[int, np.ndarray] = {}
        for kf_id, kf in all_keyframes.items():
            T_opt = result.atPose3(X(kf_id)).matrix()
            kf.T_wc = T_opt
            updated[kf_id] = T_opt
        return updated
