"""TUM RGB-D dataset loader, timestamp association, and TUM trajectory I/O."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float = 517.3
    fy: float = 516.5
    cx: float = 318.6
    cy: float = 255.3
    width: int = 640
    height: int = 480
    depth_scale: float = 5000.0
    min_depth: float = 0.25
    max_depth: float = 4.5

    def to_matrix(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )


FREIBURG1_INTRINSICS = CameraIntrinsics()


def _parse_file_list(txt_path: Path) -> list[tuple[float, str]]:
    entries: list[tuple[float, str]] = []
    with txt_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                entries.append((float(parts[0]), parts[1]))
    return sorted(entries, key=lambda x: x[0])


def associate_timestamps(
    first_list: list[tuple[float, str]],
    second_list: list[tuple[float, str]],
    max_diff: float = 0.02,
) -> list[tuple[float, str, float, str]]:
    """Associate two timestamped file lists using greedy closest-timestamp matching."""
    second_ts = np.array([t for t, _ in second_list], dtype=np.float64)
    matches: list[tuple[float, str, float, str]] = []
    used = set()
    for t1, p1 in first_list:
        idx = int(np.searchsorted(second_ts, t1))
        best_j = None
        best_err = max_diff
        for cand in (idx - 1, idx, idx + 1):
            if 0 <= cand < len(second_list) and cand not in used:
                err = abs(second_ts[cand] - t1)
                if err < best_err:
                    best_err = err
                    best_j = cand
        if best_j is not None:
            used.add(best_j)
            matches.append((t1, p1, second_list[best_j][0], second_list[best_j][1]))
    return matches


def load_tum_groundtruth(gt_path: Path) -> list[tuple[float, np.ndarray]]:
    """Load TUM groundtruth.txt -> list of (timestamp, 4x4 T_wc)."""
    poses: list[tuple[float, np.ndarray]] = []
    with gt_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            vals = [float(x) for x in line.split()]
            if len(vals) < 8:
                continue
            ts, tx, ty, tz, qx, qy, qz, qw = vals[:8]
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            T[:3, 3] = [tx, ty, tz]
            poses.append((ts, T))
    return poses


def write_tum_trajectory(out_path: Path, trajectory: list[tuple[float, np.ndarray]]) -> None:
    """Write trajectory [(timestamp, T_wc 4x4)] in official TUM format."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write("# timestamp tx ty tz qx qy qz qw\n")
        for ts, T_wc in trajectory:
            t = T_wc[:3, 3]
            q = Rotation.from_matrix(T_wc[:3, :3]).as_quat()  # x, y, z, w
            f.write(
                f"{ts:.6f} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} "
                f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n"
            )


@dataclass
class RGBDFrame:
    frame_id: int
    timestamp: float
    rgb: np.ndarray      # H x W x 3 uint8 (RGB)
    depth_m: np.ndarray  # H x W float32 (meters)


class TUMRGBDSequence:
    """Iterates associated RGB-D frames from a TUM RGB-D sequence directory."""

    def __init__(
        self,
        seq_dir: str | Path,
        intrinsics: CameraIntrinsics = FREIBURG1_INTRINSICS,
        max_diff: float = 0.02,
        stride: int = 1,
        max_frames: int | None = None,
    ):
        self.seq_dir = Path(seq_dir)
        self.intrinsics = intrinsics
        rgb_list = _parse_file_list(self.seq_dir / "rgb.txt")
        depth_list = _parse_file_list(self.seq_dir / "depth.txt")
        pairs = associate_timestamps(rgb_list, depth_list, max_diff=max_diff)[::stride]
        if max_frames is not None:
            pairs = pairs[:max_frames]
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __iter__(self) -> Iterator[RGBDFrame]:
        for idx, (ts_rgb, rgb_rel, _ts_d, depth_rel) in enumerate(self.pairs):
            bgr = cv2.imread(str(self.seq_dir / rgb_rel), cv2.IMREAD_COLOR)
            depth_raw = cv2.imread(str(self.seq_dir / depth_rel), cv2.IMREAD_UNCHANGED)
            if bgr is None or depth_raw is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            depth_m = depth_raw.astype(np.float32) / float(self.intrinsics.depth_scale)
            depth_m[(depth_m < self.intrinsics.min_depth) | (depth_m > self.intrinsics.max_depth)] = 0.0
            yield RGBDFrame(frame_id=idx, timestamp=ts_rgb, rgb=rgb, depth_m=depth_m)

    @property
    def groundtruth_path(self) -> Path:
        return self.seq_dir / "groundtruth.txt"
