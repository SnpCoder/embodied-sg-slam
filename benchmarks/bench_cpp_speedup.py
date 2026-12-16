#!/usr/bin/env python3
"""Apples-to-apples latency & accuracy benchmark: Pure Python (NumPy/SciPy) vs C++17 (Eigen/Ceres `_slam_cpp`)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import _slam_cpp as slam_cpp
from embodied_sg_slam.datasets.tum_rgbd import TUMRGBDSequence
from embodied_sg_slam.geometry import (
    backproject_depth_points,
    refine_pose_icp_python,
    se3_exp_np,
    se3_inverse,
    solve_local_ba_python,
)
from embodied_sg_slam.slam.config import SLAMConfig
from embodied_sg_slam.slam.system import EmbodiedSGSLAM


def main() -> None:
    seq_dir = Path("/home/xianchangdeng/workspace/embodied-ai/embodied-sg-slam/data/tum_rgbd/rgbd_dataset_freiburg1_desk")
    out_dir = Path("/home/xianchangdeng/workspace/embodied-ai/embodied-sg-slam/outputs/reports/cpp_speedup")
    out_dir.mkdir(parents=True, exist_ok=True)

    seq = TUMRGBDSequence(seq_dir, max_frames=120)
    frames = list(seq)
    cfg = SLAMConfig()

    # --- 1. Benchmark Point-to-Plane ICP (25 real RGB-D frame pairs) ---
    icp_pairs = []
    for i in range(0, min(50, len(frames) - 2), 2):
        f_dst = frames[i]
        f_src = frames[i + 2]
        nrm_hw3 = slam_cpp.estimate_normals_depth(
            f_dst.depth_m, cfg.fx, cfg.fy, cfg.cx, cfg.cy, cfg.min_depth, cfg.max_depth
        )
        pts_dst, nrms_dst = backproject_depth_points(
            f_dst.depth_m, cfg.fx, cfg.fy, cfg.cx, cfg.cy, stride=cfg.icp_stride, normals_hw3=nrm_hw3
        )
        pts_src, _ = backproject_depth_points(
            f_src.depth_m, cfg.fx, cfg.fy, cfg.cx, cfg.cy, stride=cfg.icp_stride
        )
        icp_pairs.append((pts_src, pts_dst, nrms_dst))

    py_icp_ms, cpp_icp_ms, icp_pose_diffs = [], [], []
    # Warmup C++
    _ = slam_cpp.refine_pose_icp(icp_pairs[0][0], icp_pairs[0][1], icp_pairs[0][2], np.eye(4), 20, 0.08, 0.02)

    for pts_src, pts_dst, nrms_dst in icp_pairs:
        T_py, _, _, ms_py = refine_pose_icp_python(pts_src, pts_dst, nrms_dst, np.eye(4), 20, 0.08, 0.02)
        t0 = time.perf_counter()
        T_cpp, _, _, ms_cpp_in = slam_cpp.refine_pose_icp(pts_src, pts_dst, nrms_dst, np.eye(4), 20, 0.08, 0.02)
        ms_cpp = (time.perf_counter() - t0) * 1000.0
        _ = ms_cpp_in
        py_icp_ms.append(ms_py)
        cpp_icp_ms.append(ms_cpp)
        icp_pose_diffs.append(float(np.linalg.norm(T_py[:3, 3] - T_cpp[:3, 3]) * 1000.0))

    # --- 2. Benchmark 8-Keyframe Local BA on real TUM multi-view landmarks ---
    cfg_ba = SLAMConfig(use_icp=True, use_local_ba=False, use_loop_closure=False)
    slam = EmbodiedSGSLAM(cfg_ba)
    for f in frames[:70]:
        slam.step(f)
        if len(slam.kf_order) >= 8:
            break

    win_kfs = [slam.keyframes[k] for k in slam.kf_order[:8]]
    kf_map = {kf.kf_id: idx for idx, kf in enumerate(win_kfs)}
    win_ids = set(kf_map.keys())
    lms, obs = [], []
    lm_map = {}
    for kf in win_kfs:
        for lid in kf.lm_ids:
            lid = int(lid)
            if lid < 0 or lid in lm_map:
                continue
            lm = slam.landmarks[lid]
            in_w = [k for k in lm.observations if k in win_ids]
            if len(in_w) >= 2:
                pid = len(lms)
                lm_map[lid] = pid
                lms.append(lm.pos_w.copy())
                for k in in_w:
                    u, v = lm.observations[k]
                    obs.append((kf_map[k], pid, float(u), float(v)))
                if len(lms) >= 75:
                    break
        if len(lms) >= 75:
            break

    rng = np.random.default_rng(123)
    poses_cw_noisy = [se3_inverse(win_kfs[0].T_wc)]
    for kf in win_kfs[1:]:
        dxi = np.concatenate([rng.normal(0.0, 0.015, 3), rng.normal(0.0, 0.015, 3)])
        poses_cw_noisy.append(se3_exp_np(dxi) @ se3_inverse(kf.T_wc))
    pts_noisy = np.asarray(lms, dtype=np.float64) + rng.normal(0.0, 0.015, (len(lms), 3))

    py_ba_ms, cpp_ba_ms = [], []
    py_final_rmse, cpp_final_rmse = 0.0, 0.0
    for r in range(3):
        _, _, _, r_py, ms_py = solve_local_ba_python(
            poses_cw_noisy, pts_noisy, obs, cfg.fx, cfg.fy, cfg.cx, cfg.cy, [0], 15, 2.0
        )
        t0 = time.perf_counter()
        _, _, _, r_cpp, _ = slam_cpp.solve_local_ba(
            poses_cw_noisy, pts_noisy, obs, cfg.fx, cfg.fy, cfg.cx, cfg.cy, [0], 15, 2.0
        )
        ms_cpp = (time.perf_counter() - t0) * 1000.0
        if r == 0:
            py_final_rmse, cpp_final_rmse = float(r_py), float(r_cpp)
        py_ba_ms.append(ms_py)
        cpp_ba_ms.append(ms_cpp)

    res = {
        "icp": {
            "num_pairs": len(icp_pairs),
            "pts_per_cloud": int(len(icp_pairs[0][0])),
            "python_mean_ms": round(float(np.mean(py_icp_ms)), 2),
            "cpp_mean_ms": round(float(np.mean(cpp_icp_ms)), 2),
            "speedup": round(float(np.mean(py_icp_ms) / max(np.mean(cpp_icp_ms), 1e-4)), 1),
            "mean_pose_diff_mm": round(float(np.mean(icp_pose_diffs)), 3),
        },
        "local_ba": {
            "num_keyframes": len(win_kfs),
            "num_landmarks": len(lms),
            "num_observations": len(obs),
            "python_mean_ms": round(float(np.mean(py_ba_ms)), 2),
            "cpp_mean_ms": round(float(np.mean(cpp_ba_ms)), 2),
            "speedup": round(float(np.mean(py_ba_ms) / max(np.mean(cpp_ba_ms), 1e-4)), 1),
            "python_final_rmse_px": round(py_final_rmse, 3),
            "cpp_final_rmse_px": round(cpp_final_rmse, 3),
        },
    }
    (out_dir / "speedup_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    md = [
        "# C++17 (Eigen / Ceres `SPARSE_SCHUR`) vs Pure Python Speedup Benchmark",
        "",
        "| Kernel | Problem Size | Python (NumPy/SciPy) | C++17 (Eigen/Ceres) | Speedup | Accuracy Check |",
        "|---|---|---:|---:|---:|---|",
        f"| **Point-to-Plane ICP** | {res['icp']['pts_per_cloud']} pts/frame (25 pairs) | "
        f"{res['icp']['python_mean_ms']:.2f} ms | **{res['icp']['cpp_mean_ms']:.2f} ms** | "
        f"**{res['icp']['speedup']:.1f}x** | Mean Δt = {res['icp']['mean_pose_diff_mm']:.3f} mm |",
        f"| **Sliding-Window Local BA** | {res['local_ba']['num_keyframes']} KFs, {res['local_ba']['num_landmarks']} pts, {res['local_ba']['num_observations']} obs | "
        f"{res['local_ba']['python_mean_ms']:.2f} ms | **{res['local_ba']['cpp_mean_ms']:.2f} ms** | "
        f"**{res['local_ba']['speedup']:.1f}x** | RMSE: Py {res['local_ba']['python_final_rmse_px']:.3f} px vs C++ {res['local_ba']['cpp_final_rmse_px']:.3f} px |",
    ]
    (out_dir / "speedup_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
