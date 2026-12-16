"""Headless Habitat-Sim ReplicaCAD wrapper with strict SLAM-only observation boundary."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass

import habitat_sim
import numpy as np
from scipy.spatial.transform import Rotation


HABITAT_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])

CANONICAL_CLASS_RULES = [
    ("chair", "chair"),
    ("sofa", "sofa"),
    ("table", "table"),
    ("tv_screen", "tv"),
    ("tv_object", "tv"),
    ("tvstand", "tv stand"),
    ("indoor_plant", "plant"),
    ("monitor", "monitor"),
    ("stool", "stool"),
    ("lamp", "lamp"),
    ("beanbag", "beanbag"),
    ("wall_cabinet", "cabinet"),
    ("bike", "bike"),
    ("basket", "basket"),
    ("rack", "rack"),
    ("cushion", "cushion"),
    ("book", "book"),
    ("vase", "vase"),
    ("clock", "clock"),
    ("shoe", "shoe"),
]


def select_best_egl_gpu() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        )
        best_gpu, best_free = 0, -1
        for line in out.strip().splitlines():
            gid_s, free_s = [p.strip() for p in line.split(",")]
            if int(free_s) > best_free:
                best_free = int(free_s)
                best_gpu = int(gid_s)
        return best_gpu
    except Exception:
        return 0


def normalize_template_to_label(template_handle: str) -> str | None:
    name = template_handle.split("/")[-1].lower()
    for substr, canonical in CANONICAL_CLASS_RULES:
        if substr in name:
            return canonical
    return None


@dataclass
class GTSceneObject:
    label: str
    raw_name: str
    pos_hab: np.ndarray   # (3,) Habitat world frame
    pos_slam: np.ndarray  # (3,) Relative to initial OpenCV SLAM frame


class ReplicaCADEnv:
    """Wrapper around ReplicaCAD apartments exposing RGB-D + eval-only GT pose & semantic targets."""

    def __init__(
        self,
        scene_id: str = "apt_0.scene_instance.json",
        dataset_cfg: str = "/home/xianchangdeng/workspace/embodied-ai/embodied-sg-slam/data/habitat_data/versioned_data/replica_cad_dataset/replicaCAD.scene_dataset_config.json",
        width: int = 640,
        height: int = 480,
        hfov: float = 90.0,
        sensor_height: float = 1.0,
        gpu_id: int | None = None,
    ):
        self.scene_id = scene_id
        self.width = width
        self.height = height
        self.hfov = hfov
        self.fx = float(width / (2.0 * np.tan(np.radians(hfov) / 2.0)))
        self.fy = self.fx
        self.cx = width / 2.0
        self.cy = height / 2.0

        if gpu_id is None:
            gpu_id = select_best_egl_gpu()
        # Set CUDA device visibility before Habitat initializes EGL if possible
        os.environ.setdefault("MAGNUM_LOG", "quiet")
        os.environ.setdefault("HABITAT_SIM_LOG", "quiet")

        backend_cfg = habitat_sim.SimulatorConfiguration()
        backend_cfg.scene_dataset_config_file = dataset_cfg
        backend_cfg.scene_id = scene_id
        backend_cfg.gpu_device_id = gpu_id

        rgb_spec = habitat_sim.CameraSensorSpec()
        rgb_spec.uuid = "rgb"
        rgb_spec.sensor_type = habitat_sim.SensorType.COLOR
        rgb_spec.resolution = [height, width]
        rgb_spec.hfov = hfov
        rgb_spec.position = [0.0, sensor_height, 0.0]

        depth_spec = habitat_sim.CameraSensorSpec()
        depth_spec.uuid = "depth"
        depth_spec.sensor_type = habitat_sim.SensorType.DEPTH
        depth_spec.resolution = [height, width]
        depth_spec.hfov = hfov
        depth_spec.position = [0.0, sensor_height, 0.0]

        agent_cfg = habitat_sim.agent.AgentConfiguration()
        agent_cfg.height = 1.5
        agent_cfg.radius = 0.20
        agent_cfg.sensor_specifications = [rgb_spec, depth_spec]
        agent_cfg.action_space = {
            "move_forward": habitat_sim.agent.ActionSpec(
                "move_forward", habitat_sim.agent.ActuationSpec(amount=0.25)
            ),
            "turn_left": habitat_sim.agent.ActionSpec(
                "turn_left", habitat_sim.agent.ActuationSpec(amount=15.0)
            ),
            "turn_right": habitat_sim.agent.ActionSpec(
                "turn_right", habitat_sim.agent.ActuationSpec(amount=15.0)
            ),
        }

        self.sim = habitat_sim.Simulator(habitat_sim.Configuration(backend_cfg, [agent_cfg]))
        ns = habitat_sim.NavMeshSettings()
        ns.set_defaults()
        ns.agent_height = 1.5
        ns.agent_radius = 0.22
        ns.include_static_objects = True
        self.sim.recompute_navmesh(self.sim.pathfinder, ns)

        self.T_w_cv0: np.ndarray = np.eye(4, dtype=np.float64)
        self.T_cv0_w: np.ndarray = np.eye(4, dtype=np.float64)

    def _raw_hab_cam_to_cv(self) -> np.ndarray:
        st = self.sim.get_agent(0).get_state().sensor_states["rgb"]
        q = st.rotation
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        T[:3, 3] = np.array(st.position, dtype=np.float64)
        return T @ HABITAT_TO_CV

    def get_gt_objects_hab(self) -> list[tuple[str, str, np.ndarray]]:
        import csv
        rom = self.sim.get_rigid_object_manager()
        lines = rom.get_objects_info()
        if len(lines) <= 1:
            return []
        headers = [h.strip() for h in next(csv.reader([lines[0]]))]
        objs = []
        for row in csv.reader(lines[1:]):
            if len(row) < 7:
                continue
            rec = {headers[i]: row[i] for i in range(min(len(headers), len(row)))}
            tpl = rec.get("Creation Attributes Name", "") or rec.get("Name", "")
            lbl = normalize_template_to_label(tpl)
            if lbl is None:
                continue
            xyz = [float(v) for v in rec["Translation XYZ"].split()]
            pos = np.array(xyz, dtype=np.float64)
            # Keep indoor ground-floor objects (exclude wall ceilings or high clutter > 2.2m)
            if -0.1 <= pos[1] <= 2.2:
                objs.append((lbl, tpl.split("/")[-1], pos))
        return objs

    def find_valid_floor_point(self, rng: np.random.Generator) -> np.ndarray:
        for _ in range(200):
            pt = np.array(self.sim.pathfinder.get_random_navigable_point(), dtype=np.float64)
            if 0.0 <= pt[1] <= 0.35:
                return pt
        return np.array(self.sim.pathfinder.get_random_navigable_point(), dtype=np.float64)

    def reset_at(self, position_hab: np.ndarray, yaw_rad: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        st = habitat_sim.AgentState()
        st.position = position_hab.astype(np.float32)
        rot = Rotation.from_euler("y", yaw_rad).as_quat()  # [x, y, z, w]
        st.rotation = rot.astype(np.float32)
        self.sim.get_agent(0).set_state(st)
        self.T_w_cv0 = self._raw_hab_cam_to_cv()
        self.T_cv0_w = np.linalg.inv(self.T_w_cv0)
        return self.get_observations()

    def get_observations(self) -> tuple[np.ndarray, np.ndarray]:
        obs = self.sim.get_sensor_observations()
        rgb = np.ascontiguousarray(obs["rgb"][..., :3], dtype=np.uint8)
        depth = np.ascontiguousarray(obs["depth"], dtype=np.float32)
        depth[(depth < 0.2) | (depth > 5.5) | (~np.isfinite(depth))] = 0.0
        return rgb, depth

    def step(self, action_name: str) -> tuple[np.ndarray, np.ndarray]:
        self.sim.step(action_name)
        return self.get_observations()

    def get_gt_relative_pose_slam(self) -> np.ndarray:
        """Eval-only ground-truth pose in SLAM's frame (T_cv0^{-1} @ T_w_cv)."""
        return self.T_cv0_w @ self._raw_hab_cam_to_cv()

    def get_agent_position_hab(self) -> np.ndarray:
        return np.array(self.sim.get_agent(0).get_state().position, dtype=np.float64)

    def get_gt_objects_slam(self) -> list[GTSceneObject]:
        raw = self.get_gt_objects_hab()
        R = self.T_cv0_w[:3, :3]
        t = self.T_cv0_w[:3, 3]
        return [
            GTSceneObject(label=lbl, raw_name=raw_n, pos_hab=p_hab, pos_slam=(R @ p_hab + t))
            for lbl, raw_n, p_hab in raw
        ]

    def geodesic_distance_to_point(self, start_hab: np.ndarray, target_hab: np.ndarray) -> float:
        snap = self.sim.pathfinder.snap_point(target_hab.astype(np.float32))
        if np.isnan(snap).any():
            return float(np.linalg.norm(start_hab[[0, 2]] - target_hab[[0, 2]]))
        path = habitat_sim.ShortestPath()
        path.requested_start = start_hab.astype(np.float32)
        path.requested_end = snap
        found = self.sim.pathfinder.find_path(path)
        if not found or not np.isfinite(path.geodesic_distance):
            return float(np.linalg.norm(start_hab[[0, 2]] - target_hab[[0, 2]]))
        return float(path.geodesic_distance)

    def close(self) -> None:
        self.sim.close()
