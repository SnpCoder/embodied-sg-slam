"""Open3D ScalableTSDFVolume wrapper for dense 3D reconstruction and 2D navigation occupancy maps."""

from __future__ import annotations

import numpy as np
import open3d as o3d

from embodied_sg_slam.geometry import se3_inverse
from embodied_sg_slam.slam.config import SLAMConfig
from embodied_sg_slam.slam.frontend import Keyframe


class DenseTSDFMap:
    """Integrates RGB-D keyframes into Open3D ScalableTSDFVolume and extracts 2D occupancy."""

    def __init__(self, cfg: SLAMConfig):
        self.cfg = cfg
        self.intrinsic = o3d.camera.PinholeCameraIntrinsic(
            cfg.width, cfg.height, cfg.fx, cfg.fy, cfg.cx, cfg.cy
        )
        self.volume = self._make_volume()

    def _make_volume(self):
        return o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=self.cfg.tsdf_voxel_m,
            sdf_trunc=self.cfg.tsdf_trunc_m,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        )

    def integrate_keyframe(self, kf: Keyframe) -> None:
        rgb_o3d = o3d.geometry.Image(np.ascontiguousarray(kf.rgb))
        depth_mm = np.clip(kf.depth_m * 1000.0, 0.0, 65535.0).astype(np.uint16)
        depth_o3d = o3d.geometry.Image(np.ascontiguousarray(depth_mm))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            rgb_o3d,
            depth_o3d,
            depth_scale=1000.0,
            depth_trunc=self.cfg.max_depth,
            convert_rgb_to_intensity=False,
        )
        T_cw = se3_inverse(kf.T_wc)
        self.volume.integrate(rgbd, self.intrinsic, T_cw)

    def reintegrate_all(self, keyframes: list[Keyframe]) -> None:
        """Rebuild TSDF volume from scratch using loop-closure-corrected keyframe poses."""
        self.volume = self._make_volume()
        for kf in keyframes:
            self.integrate_keyframe(kf)

    def extract_point_cloud(self) -> tuple[np.ndarray, np.ndarray]:
        pcd = self.volume.extract_point_cloud()
        pts = np.asarray(pcd.points, dtype=np.float64)
        cols = np.asarray(pcd.colors, dtype=np.float64)
        return pts, cols
