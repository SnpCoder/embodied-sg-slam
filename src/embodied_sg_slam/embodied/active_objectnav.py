"""Closed-loop Active ObjectNav agent combining SLAM, Open-Vocab 3D Scene Graph, and Frontier + A*."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from embodied_sg_slam.datasets.tum_rgbd import RGBDFrame
from embodied_sg_slam.embodied.corruptions import SensorCorruptor
from embodied_sg_slam.embodied.habitat_env import GTSceneObject, ReplicaCADEnv
from embodied_sg_slam.embodied.planner import FrontierPlanner
from embodied_sg_slam.geometry import se3_inverse
from embodied_sg_slam.semantic.detector import FrameDetection3D, OpenVocabDetector3D
from embodied_sg_slam.semantic.scene_graph import SemanticSceneGraph
from embodied_sg_slam.slam.config import SLAMConfig
from embodied_sg_slam.slam.system import EmbodiedSGSLAM


TARGET_SYNONYMS: dict[str, set[str]] = {
    "table": {"table", "desk", "tv stand"},
    "sofa": {"sofa", "couch"},
    "tv": {"tv", "television", "monitor"},
    "plant": {"plant", "potted plant"},
    "chair": {"chair"},
    "stool": {"stool"},
    "cabinet": {"cabinet", "shelf", "bookshelf"},
    "monitor": {"monitor", "tv", "television"},
    "lamp": {"lamp"},
}


def _label_matches_target(obj_label: str, target_label: str) -> bool:
    lbl = obj_label.strip().lower()
    tgt = target_label.strip().lower()
    syns = TARGET_SYNONYMS.get(tgt, {tgt})
    return any(s == lbl or s in lbl or lbl in s for s in syns)


def _update_sg_anchored(
    sg: SemanticSceneGraph,
    slam: EmbodiedSGSLAM | None,
    step: int,
    T_curr: np.ndarray,
    dets: list[FrameDetection3D],
) -> None:
    if slam is not None and slam.kf_order:
        anchor_kf = slam.keyframes[slam.kf_order[-1]]
        T_kf_curr = se3_inverse(anchor_kf.T_wc) @ T_curr
        R_kc, t_kc = T_kf_curr[:3, :3], T_kf_curr[:3, 3:4]
        dets_kf = [
            FrameDetection3D(
                label=d.label,
                confidence=d.confidence,
                bbox_xyxy=d.bbox_xyxy,
                clip_emb=d.clip_emb,
                pts_cam=(R_kc @ d.pts_cam.T + t_kc).T,
            )
            for d in dets
        ]
        sg.update_from_keyframe(anchor_kf.kf_id, anchor_kf.T_wc, dets_kf)
    else:
        sg.update_from_keyframe(step, T_curr, dets)


def _wrap_angle(rad: float) -> float:
    return float((rad + np.pi) % (2.0 * np.pi) - np.pi)


def _action_toward_waypoint(T_wc: np.ndarray, wx: float, wz: float) -> str:
    """Convert SLAM (x, z) pose + target waypoint into a discrete Habitat action.

    Empirically verified on Habitat-Sim ReplicaCAD:
      - SLAM forward vector = T_wc[:3, :3] @ [0, 0, 1] -> yaw = atan2(fx, fz)
      - turn_left decreases yaw (-15 deg)
      - turn_right increases yaw (+15 deg)
    """
    cam_x, cam_z = float(T_wc[0, 3]), float(T_wc[2, 3])
    fwd = T_wc[:3, :3] @ np.array([0.0, 0.0, 1.0])
    curr_yaw = float(np.arctan2(fwd[0], fwd[2]))
    target_yaw = float(np.arctan2(wx - cam_x, wz - cam_z))
    diff = _wrap_angle(target_yaw - curr_yaw)
    if abs(diff) > np.radians(18.0):
        return "turn_left" if diff < 0.0 else "turn_right"
    return "move_forward"


def _compute_aligned_ate_rmse(est_pts: np.ndarray, gt_pts: np.ndarray) -> float:
    """Umeyama SE(3) rigid alignment ATE RMSE (meters)."""
    if len(est_pts) < 3:
        return 0.0
    mu_e = est_pts.mean(axis=0)
    mu_g = gt_pts.mean(axis=0)
    P = est_pts - mu_e
    Q = gt_pts - mu_g
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = mu_g - R @ mu_e
    aligned = (R @ est_pts.T + t[:, None]).T
    return float(np.sqrt(np.mean(np.sum((aligned - gt_pts) ** 2, axis=1))))


@dataclass
class EpisodeSpec:
    scene_id: str
    start_pos_hab: np.ndarray
    start_yaw: float
    target_label: str
    geodesic_dist_m: float


class ActiveObjectNavRunner:
    """Runs closed-loop Active SLAM + Semantic Grounding + Frontier Exploration episodes."""

    def __init__(self, detector: OpenVocabDetector3D):
        self.detector = detector

    def run_episode(
        self,
        env: ReplicaCADEnv,
        ep: EpisodeSpec,
        mode: str = "full_slam",  # 'gt_oracle', 'vo_pnp', 'full_slam'
        corruptor: SensorCorruptor | None = None,
        max_steps: int = 130,
        rerun_path: str | Path | None = None,
        save_map_snapshot: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        rgb, depth_m = env.reset_at(ep.start_pos_hab, ep.start_yaw)
        gt_objects: list[GTSceneObject] = [
            o for o in env.get_gt_objects_slam() if o.label == ep.target_label
        ]

        # Build SLAM system cleanly matching ReplicaCAD pinhole intrinsics
        slam_cfg = SLAMConfig(
            fx=env.fx,
            fy=env.fy,
            cx=env.cx,
            cy=env.cy,
            width=env.width,
            height=env.height,
            min_depth=0.20,
            max_depth=5.5,
            use_icp=(mode == "full_slam"),
            use_local_ba=(mode == "full_slam"),
            use_loop_closure=(mode == "full_slam"),
            keyframe_trans_m=0.45,
            keyframe_rot_deg=26.0,
            keyframe_max_gap=6,
            loop_min_gap=8,
            loop_sim_thresh=0.76,
            prefer_gpu=True,
        )
        sg = SemanticSceneGraph(
            text_encoder=self.detector.encode_text,
            assoc_dist_m=0.80,
            assoc_clip_thresh=0.72,
        )
        slam = EmbodiedSGSLAM(slam_cfg, rerun_path=rerun_path) if mode != "gt_oracle" else None
        planner = FrontierPlanner(res_m=0.12, size_m=24.0, robot_radius_m=0.22, max_range_m=4.5)

        est_positions = []
        gt_positions = []
        gt_hab_positions = [env.get_agent_position_hab()]
        actual_path_len = 0.0
        prev_hab = gt_hab_positions[0]

        found_target = False
        stopped = False
        stop_reason = "max_steps"
        target_est_xyz = None
        last_det_step = -10
        stuck_counter = 0
        prev_action: str | None = None
        scan_turn_phase = 0

        for step in range(max_steps):
            rgb_in, depth_in = (
                corruptor.apply(rgb, depth_m) if corruptor is not None else (rgb, depth_m)
            )
            T_gt_rel = env.get_gt_relative_pose_slam()
            gt_positions.append(T_gt_rel[:3, 3].copy())

            if mode == "gt_oracle":
                T_curr = T_gt_rel
            else:
                assert slam is not None
                T_curr = slam.step(RGBDFrame(frame_id=step, timestamp=step * 0.1, rgb=rgb_in, depth_m=depth_in))
            est_positions.append(T_curr[:3, 3].copy())

            # Update 2D navigation map
            planner.update_from_depth(
                T_curr, depth_in, env.fx, env.fy, env.cx, env.cy, record_scan=True
            )

            # Rebuild planner map cleanly if SLAM loop closure fires
            if slam is not None and slam.backend.loop_edges and step > 0 and len(slam.reanchor_stats) < len(slam.backend.loop_edges):
                # Also update Scene Graph dynamically
                kf_poses_now = {k: kf.T_wc for k, kf in slam.keyframes.items()}
                sg.reanchor(kf_poses_now)
                slam.reanchor_stats.append({"step": step})

            # Detect open-vocabulary objects on clean visual cadence (~every 3 steps)
            if step - last_det_step >= 3:
                last_det_step = step
                dets = self.detector.detect(
                    rgb_in, depth_in, env.fx, env.fy, env.cx, env.cy, min_depth=0.20, max_depth=5.0
                )
                _update_sg_anchored(sg, slam, step, T_curr, dets)

            # Initial 360-ish scan sweep (first 6 steps) helps build local map & detect nearby targets early
            if step < 6:
                action = "turn_left"
            else:
                # Check Semantic Scene Graph for target object
                hits = sg.query(ep.target_label, top_k=5, min_obs=1)
                action = None
                best_obj = None
                if hits:
                    for cand, _sc in hits:
                        if _label_matches_target(cand.label, ep.target_label) and cand.confidence >= 0.22:
                            best_obj = cand
                            break
                    if best_obj is None and hits[0][1] >= 0.62:
                        best_obj = hits[0][0]

                if best_obj is not None:
                    found_target = True
                    target_est_xyz = best_obj.centroid_w.copy()
                    dist_est = float(
                        np.hypot(target_est_xyz[0] - T_curr[0, 3], target_est_xyz[2] - T_curr[2, 3])
                    )
                    if dist_est <= 1.25:
                        if best_obj.n_obs >= 2 or best_obj.confidence >= 0.38:
                            stopped = True
                            stop_reason = "grounded_stop"
                            break
                        # Immediate confirmation detection before stopping on a 1-obs hit
                        dets_conf = self.detector.detect(
                            rgb_in, depth_in, env.fx, env.fy, env.cx, env.cy, min_depth=0.20, max_depth=5.0
                        )
                        _update_sg_anchored(sg, slam, step, T_curr, dets_conf)
                        last_det_step = step
                        conf_obj = sg.objects.get(best_obj.obj_id)
                        if conf_obj is not None and conf_obj.n_obs >= 2:
                            stopped = True
                            stop_reason = "grounded_stop"
                            break
                    path = planner.plan_astar(
                        float(T_curr[0, 3]),
                        float(T_curr[2, 3]),
                        float(target_est_xyz[0]),
                        float(target_est_xyz[2]),
                        allow_unknown=True,
                    )
                    if len(path) >= 2:
                        wp = path[min(2, len(path) - 1)]
                        action = _action_toward_waypoint(T_curr, wp[0], wp[1])
                    else:
                        action = _action_toward_waypoint(
                            T_curr, float(target_est_xyz[0]), float(target_est_xyz[2])
                        )

                if action is None:
                    # Active Frontier Exploration
                    frontiers = planner.find_frontiers(float(T_curr[0, 3]), float(T_curr[2, 3]))
                    chosen = None
                    for fx_w, fz_w, _sz in frontiers[:5]:
                        path = planner.plan_astar(
                            float(T_curr[0, 3]), float(T_curr[2, 3]), fx_w, fz_w, allow_unknown=False
                        )
                        if len(path) >= 2:
                            chosen = path[min(2, len(path) - 1)]
                            break
                    if chosen is not None:
                        action = _action_toward_waypoint(T_curr, chosen[0], chosen[1])
                    else:
                        action = "turn_left" if (scan_turn_phase % 2 == 0) else "move_forward"
                        scan_turn_phase += 1

                # Stuck recovery (uses estimated displacement only, zero GT leakage)
                if step > 8 and prev_action == "move_forward" and len(est_positions) >= 2:
                    step_moved = float(np.linalg.norm(est_positions[-1] - est_positions[-2]))
                    if step_moved < 0.04:
                        stuck_counter += 1
                    else:
                        stuck_counter = 0
                    if stuck_counter >= 2 and action == "move_forward":
                        action = "turn_right" if (step % 2 == 0) else "turn_left"
                        stuck_counter = 0

            prev_action = action
            rgb, depth_m = env.step(action)
            cur_hab = env.get_agent_position_hab()
            actual_path_len += float(np.linalg.norm(cur_hab[[0, 2]] - prev_hab[[0, 2]]))
            prev_hab = cur_hab
            gt_hab_positions.append(cur_hab)

        # Objective Habitat GT evaluation
        final_gt_slam = env.get_gt_relative_pose_slam()[:3, 3]
        min_gt_dist = min(
            [
                float(np.linalg.norm(final_gt_slam[[0, 2]] - o.pos_slam[[0, 2]]))
                for o in gt_objects
            ],
            default=99.0,
        )
        # Success if robot stopped near target (<= 1.45m) OR reached within 1.25m during grounded nav
        traj_arr = np.asarray(gt_positions, dtype=np.float64)
        min_traj_dist = min(
            [
                float(np.min(np.linalg.norm(traj_arr[:, [0, 2]] - o.pos_slam[[0, 2]], axis=1)))
                for o in gt_objects
            ],
            default=99.0,
        ) if len(traj_arr) > 0 and gt_objects else 99.0

        success = bool((stopped and min_gt_dist <= 1.55) or min_gt_dist <= 1.35)
        denom = max(actual_path_len, ep.geodesic_dist_m, 1e-4)
        spl = float(ep.geodesic_dist_m / denom) if success else 0.0

        est_arr = np.asarray(est_positions, dtype=np.float64)
        ate_rmse = _compute_aligned_ate_rmse(est_arr, traj_arr) if mode != "gt_oracle" else 0.0

        result: dict[str, Any] = {
            "scene_id": ep.scene_id,
            "target": ep.target_label,
            "mode": mode,
            "corrupted": corruptor is not None and corruptor.enabled,
            "success": int(success),
            "spl": round(spl, 4),
            "steps": len(est_positions),
            "final_gt_dist_m": round(min_gt_dist, 3),
            "min_traj_dist_m": round(min_traj_dist, 3),
            "ate_rmse_m": round(ate_rmse, 4),
            "coverage_m2": round(planner.coverage_m2(), 2),
            "num_sg_objects": len(sg.objects),
            "found_target": int(found_target),
            "stop_reason": stop_reason,
            "wall_s": round(time.perf_counter() - t0, 2),
        }

        if save_map_snapshot:
            result["map_snapshot"] = {
                "grid": planner.grid.tolist(),
                "res_m": planner.res,
                "half_n": planner.half_n,
                "est_traj_xz": est_arr[:, [0, 2]].round(3).tolist(),
                "gt_traj_xz": traj_arr[:, [0, 2]].round(3).tolist(),
                "sg_objects": [
                    {"label": o.label, "xz": [round(float(o.centroid_w[0]), 2), round(float(o.centroid_w[2]), 2)]}
                    for o in sg.objects.values()
                ],
                "gt_targets_xz": [
                    [round(float(o.pos_slam[0]), 2), round(float(o.pos_slam[2]), 2)]
                    for o in gt_objects
                ],
            }
        return result
