"""End-to-end Embodied-SG-SLAM system orchestrator with Rerun.io 3D visualization support."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from embodied_sg_slam.datasets.tum_rgbd import RGBDFrame, write_tum_trajectory
from embodied_sg_slam.geometry import se3_inverse
from embodied_sg_slam.slam.backend import SLAMBackend
from embodied_sg_slam.slam.config import SLAMConfig
from embodied_sg_slam.slam.frontend import Keyframe, MapLandmark, RGBDFrontend
from embodied_sg_slam.slam.loop_closure import VisualLoopDetector
from embodied_sg_slam.slam.tsdf_map import DenseTSDFMap


class EmbodiedSGSLAM:
    """Modular RGB-D SLAM system integrating ORB+ICP frontend, Ceres Local BA, DINOv2+GTSAM PGO,
    optional TSDF dense mapping, Rerun logging, and a hookable 3D Semantic Scene Graph."""

    def __init__(
        self,
        cfg: SLAMConfig,
        scene_graph: Any | None = None,
        detector: Any | None = None,
        rerun_path: str | Path | None = None,
    ):
        self.cfg = cfg
        self.frontend = RGBDFrontend(cfg)
        self.loop_detector = VisualLoopDetector(cfg, self.frontend)
        self.backend = SLAMBackend(cfg)
        self.tsdf = DenseTSDFMap(cfg) if cfg.enable_tsdf else None
        self.scene_graph = scene_graph
        self.detector = detector

        self.keyframes: dict[int, Keyframe] = {}
        self.kf_order: list[int] = []
        self.landmarks: dict[int, MapLandmark] = {}
        self.next_lm_id: int = 0
        self.ref_kf: Keyframe | None = None

        # Per-frame relative pose w.r.t. anchor keyframe for seamless PGO trajectory updates
        self.frame_records: list[tuple[int, float, int, np.ndarray]] = []  # (frame_id, ts, anchor_kf_id, T_kf_frame)
        self.current_T_wc: np.ndarray = np.eye(4, dtype=np.float64)
        self.frame_times_ms: list[float] = []
        self.reanchor_stats: list[dict] = []

        self.rr = None
        if rerun_path is not None:
            import rerun as rr

            out_rrd = Path(rerun_path)
            out_rrd.parent.mkdir(parents=True, exist_ok=True)
            rr.init("embodied_sg_slam", spawn=False)
            rr.save(str(out_rrd))
            self.rr = rr

    def step(self, frame: RGBDFrame) -> np.ndarray:
        t0 = time.perf_counter()

        if self.ref_kf is None:
            T_wc = np.eye(4, dtype=np.float64)
            kf = self.frontend.create_keyframe(
                kf_id=0,
                frame_id=frame.frame_id,
                timestamp=frame.timestamp,
                T_wc=T_wc,
                rgb=frame.rgb,
                depth_m=frame.depth_m,
            )
            self.keyframes[0] = kf
            self.kf_order.append(0)
            self.backend.add_keyframe_node(kf, prev_kf=None)
            self.loop_detector.add_and_detect(kf, self.keyframes)
            if self.tsdf is not None:
                self.tsdf.integrate_keyframe(kf)
            self._update_scene_graph(kf)
            self.ref_kf = kf
            self.current_T_wc = T_wc
            self.frame_records.append((frame.frame_id, frame.timestamp, 0, np.eye(4, dtype=np.float64)))
            self.frame_times_ms.append((time.perf_counter() - t0) * 1000.0)
            self._log_rerun(frame, T_wc, loop_event=None)
            return T_wc.copy()

        T_wc_curr, _tracked_ok, info = self.frontend.track_frame(
            self.ref_kf, self.current_T_wc, frame.rgb, frame.depth_m
        )
        T_ref_frame = se3_inverse(self.ref_kf.T_wc) @ T_wc_curr
        self.current_T_wc = T_wc_curr
        self.frame_records.append((frame.frame_id, frame.timestamp, self.ref_kf.kf_id, T_ref_frame))

        loop_event = None
        if self.frontend.should_insert_keyframe(self.ref_kf, T_wc_curr, frame.frame_id):
            new_kf_id = len(self.kf_order)
            prev_kf = self.ref_kf
            kf = self.frontend.create_keyframe(
                kf_id=new_kf_id,
                frame_id=frame.frame_id,
                timestamp=frame.timestamp,
                T_wc=T_wc_curr,
                rgb=frame.rgb,
                depth_m=frame.depth_m,
                precomputed=info,
            )
            self.keyframes[new_kf_id] = kf
            self.kf_order.append(new_kf_id)

            # Link landmarks and run Ceres Local BA on active window
            recent = [self.keyframes[k] for k in self.kf_order[max(0, len(self.kf_order) - self.cfg.ba_window_size) : -1]]
            self.next_lm_id = self.frontend.link_keyframe_landmarks(
                kf, recent, self.landmarks, self.next_lm_id
            )
            win_kfs = [self.keyframes[k] for k in self.kf_order[-self.cfg.ba_window_size :]]
            self.backend.run_local_ba(win_kfs, self.landmarks)
            self.backend.add_keyframe_node(kf, prev_kf=prev_kf)

            if self.tsdf is not None:
                self.tsdf.integrate_keyframe(kf)
            self._update_scene_graph(kf)

            # Visual loop detection + GTSAM PGO + dynamic Scene Graph re-anchoring
            loop_event = self.loop_detector.add_and_detect(kf, self.keyframes)
            if loop_event is not None:
                updated_kfs = self.backend.add_loop_and_optimize(loop_event, self.keyframes)
                if self.tsdf is not None:
                    self.tsdf.reintegrate_all([self.keyframes[k] for k in self.kf_order])
                if self.scene_graph is not None:
                    r_stats = self.scene_graph.reanchor(updated_kfs)
                    self.reanchor_stats.append(r_stats)

            # Refresh current pose after BA / PGO
            self.ref_kf = kf
            self.current_T_wc = kf.T_wc.copy()
            # Re-anchor the current frame's record onto the new keyframe at identity
            self.frame_records[-1] = (frame.frame_id, frame.timestamp, new_kf_id, np.eye(4, dtype=np.float64))

        self.frame_times_ms.append((time.perf_counter() - t0) * 1000.0)
        self._log_rerun(frame, self.current_T_wc, loop_event=loop_event)
        return self.current_T_wc.copy()

    def _update_scene_graph(self, kf: Keyframe) -> None:
        if self.scene_graph is not None and self.detector is not None:
            dets = self.detector.detect(kf.rgb, kf.depth_m, self.cfg.fx, self.cfg.fy, self.cfg.cx, self.cfg.cy)
            self.scene_graph.update_from_keyframe(kf.kf_id, kf.T_wc, dets)

    def _log_rerun(self, frame: RGBDFrame, T_wc: np.ndarray, loop_event=None) -> None:
        if self.rr is None:
            return
        rr = self.rr
        if hasattr(rr, "set_time_sequence"):
            rr.set_time_sequence("frame", frame.frame_id)
        else:
            rr.set_time("frame", sequence=frame.frame_id)
        if frame.frame_id % 5 == 0:
            rr.log("world/camera/rgb", rr.Image(frame.rgb))
            rr.log(
                "world/camera",
                rr.Transform3D(translation=T_wc[:3, 3], mat3x3=T_wc[:3, :3]),
            )
        traj = self.get_trajectory_positions()
        if len(traj) >= 2 and (frame.frame_id % 5 == 0 or loop_event is not None):
            rr.log("world/trajectory", rr.LineStrips3D([traj], colors=[[46, 204, 113]]))
        if loop_event is not None and self.tsdf is not None:
            pts, cols = self.tsdf.extract_point_cloud()
            if len(pts) > 0:
                step = max(1, len(pts) // 25000)
                rr.log("world/tsdf_points", rr.Points3D(pts[::step], colors=(cols[::step] * 255).astype(np.uint8)))

    def get_trajectory(self) -> list[tuple[float, np.ndarray]]:
        """Reconstruct full per-frame trajectory using latest PGO-corrected keyframe poses."""
        out: list[tuple[float, np.ndarray]] = []
        for _fid, ts, anchor_kf_id, T_kf_frame in self.frame_records:
            T_wc_anchor = self.keyframes[anchor_kf_id].T_wc
            out.append((ts, T_wc_anchor @ T_kf_frame))
        return out

    def get_trajectory_positions(self) -> np.ndarray:
        if not self.frame_records:
            return np.zeros((0, 3), dtype=np.float64)
        return np.array([T[:3, 3] for _, T in self.get_trajectory()], dtype=np.float64)

    def save_trajectory(self, out_path: str | Path) -> Path:
        p = Path(out_path)
        write_tum_trajectory(p, self.get_trajectory())
        return p

    def summary(self) -> dict[str, Any]:
        return {
            "num_frames": len(self.frame_records),
            "num_keyframes": len(self.kf_order),
            "num_landmarks": len(self.landmarks),
            "num_loops": len(self.backend.loop_edges),
            "loop_edges": self.backend.loop_edges,
            "mean_frame_ms": float(np.mean(self.frame_times_ms)) if self.frame_times_ms else 0.0,
            "mean_fps": float(1000.0 / max(np.mean(self.frame_times_ms), 1e-3)) if self.frame_times_ms else 0.0,
            "mean_local_ba_ms": float(np.mean(self.backend.ba_times_ms)) if self.backend.ba_times_ms else 0.0,
        }
