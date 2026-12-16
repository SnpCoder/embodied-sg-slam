"""Unit tests for C++17 SE(3) Lie algebra, analytic Jacobians, Point-to-Plane ICP, and Ceres Local BA."""

import numpy as np
import pytest

import _slam_cpp as slam_cpp


def _make_random_se3(rng: np.random.Generator, trans_std=0.4, rot_std=0.5) -> np.ndarray:
    xi = np.concatenate([rng.normal(0.0, trans_std, size=3), rng.normal(0.0, rot_std, size=3)])
    return slam_cpp.se3_exp(xi)


def test_se3_exp_log_roundtrip():
    rng = np.random.default_rng(7)
    for scale in [1e-9, 1e-4, 0.3, 1.4]:
        xi = rng.normal(0.0, scale, size=6)
        T = slam_cpp.se3_exp(xi)
        # Check SO(3) orthogonality & det=1
        R = T[:3, :3]
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-10)
        assert abs(np.linalg.det(R) - 1.0) < 1e-10
        xi_rec = slam_cpp.se3_log(T)
        T_rec = slam_cpp.se3_exp(xi_rec)
        assert np.allclose(T, T_rec, atol=1e-10)


def test_analytic_projection_jacobian_matches_fd():
    rng = np.random.default_rng(11)
    fx, fy, cx, cy = 517.3, 516.5, 318.6, 255.3
    eps = 1e-6
    for _ in range(10):
        p_cam = np.array([rng.uniform(-0.8, 0.8), rng.uniform(-0.6, 0.6), rng.uniform(1.2, 4.0)])
        J_ana = slam_cpp.project_jacobian_se3(p_cam, fx, fy)
        J_fd = np.zeros((2, 6), dtype=np.float64)
        for k in range(6):
            dp = np.zeros(6)
            dp[k] = eps
            dm = np.zeros(6)
            dm[k] = -eps
            Tp = slam_cpp.se3_exp(dp)
            Tm = slam_cpp.se3_exp(dm)
            pp = Tp[:3, :3] @ p_cam + Tp[:3, 3]
            pm = Tm[:3, :3] @ p_cam + Tm[:3, 3]
            uv_p = np.array([fx * pp[0] / pp[2] + cx, fy * pp[1] / pp[2] + cy])
            uv_m = np.array([fx * pm[0] / pm[2] + cx, fy * pm[1] / pm[2] + cy])
            J_fd[:, k] = (uv_p - uv_m) / (2.0 * eps)
        assert np.allclose(J_ana, J_fd, atol=1e-5, rtol=1e-5)


def test_icp_point_to_plane_recovery():
    rng = np.random.default_rng(23)
    # Create a 3D multi-plane corner scene so all 6 DoFs are constrained
    pts, norms = [], []
    n_per_face = 250
    for axis in range(3):
        uv = rng.uniform(-1.0, 1.0, size=(n_per_face, 2))
        p = np.zeros((n_per_face, 3))
        other = [i for i in range(3) if i != axis]
        p[:, other[0]] = uv[:, 0]
        p[:, other[1]] = uv[:, 1]
        p[:, axis] = 1.5
        n = np.zeros((n_per_face, 3))
        n[:, axis] = -1.0
        pts.append(p)
        norms.append(n)
    pts_dst = np.vstack(pts)
    normals_dst = np.vstack(norms)

    xi_true = np.array([0.035, -0.025, 0.02, 0.04, -0.03, 0.05])
    T_dst_src = slam_cpp.se3_exp(xi_true)
    T_src_dst = np.linalg.inv(T_dst_src)
    pts_src = (T_src_dst[:3, :3] @ pts_dst.T + T_src_dst[:3, 3:4]).T

    T_ref, inlier_ratio, rmse_m, elapsed_ms = slam_cpp.refine_pose_icp(
        pts_src, pts_dst, normals_dst, np.eye(4), max_iters=25, max_corr_dist=0.15, huber_delta=0.02
    )
    assert inlier_ratio > 0.9
    assert rmse_m < 1e-3
    err_xi = slam_cpp.se3_log(T_ref @ np.linalg.inv(T_dst_src))
    assert np.linalg.norm(err_xi[:3]) < 1e-3
    assert np.linalg.norm(err_xi[3:]) < 1e-3


def test_local_ba_ceres_reduces_error():
    rng = np.random.default_rng(99)
    fx, fy, cx, cy = 517.3, 516.5, 318.6, 255.3

    # 6 cameras looking at 60 3D points
    pts_gt = rng.uniform([-1.2, -0.8, 2.0], [1.2, 0.8, 4.5], size=(60, 3))
    poses_gt = []
    for k in range(6):
        T = np.eye(4)
        T[:3, :3] = slam_cpp.so3_exp(np.array([0.0, 0.08 * (k - 2.5), 0.02 * k]))
        T[:3, 3] = np.array([-0.15 * k, 0.05 * np.sin(k), 0.05 * k])
        poses_gt.append(T)

    obs = []
    for i, T in enumerate(poses_gt):
        for j, Pw in enumerate(pts_gt):
            pc = T[:3, :3] @ Pw + T[:3, 3]
            if pc[2] > 0.5:
                u = fx * pc[0] / pc[2] + cx + rng.normal(0.0, 0.15)
                v = fy * pc[1] / pc[2] + cy + rng.normal(0.0, 0.15)
                obs.append((i, j, float(u), float(v)))

    # Perturb non-fixed poses (1..5) and 3D points
    poses_noisy = [poses_gt[0].copy()]
    for k in range(1, 6):
        dT = _make_random_se3(rng, trans_std=0.04, rot_std=0.03)
        poses_noisy.append(dT @ poses_gt[k])
    pts_noisy = pts_gt + rng.normal(0.0, 0.04, size=pts_gt.shape)

    poses_opt, pts_opt, init_rmse, final_rmse, elapsed_ms = slam_cpp.solve_local_ba(
        poses_noisy, pts_noisy, obs, fx, fy, cx, cy, [0], max_iters=20, huber_px=2.0
    )
    assert init_rmse > 3.0
    assert final_rmse < 0.5
    # Verify pose 5 translation error shrunk dramatically
    t_err_before = np.linalg.norm(poses_noisy[-1][:3, 3] - poses_gt[-1][:3, 3])
    t_err_after = np.linalg.norm(poses_opt[-1][:3, 3] - poses_gt[-1][:3, 3])
    assert t_err_after < 0.2 * t_err_before
