"""Shared SE(3) utilities and pure-Python (NumPy/SciPy) reference ICP & Local BA for speedup benchmarking."""

from __future__ import annotations

import time
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def se3_exp_np(xi: np.ndarray) -> np.ndarray:
    """SE(3) exponential map: xi = [rho(3), phi(3)]."""
    rho = np.asarray(xi[:3], dtype=np.float64)
    phi = np.asarray(xi[3:], dtype=np.float64)
    theta = float(np.linalg.norm(phi))
    K = np.array(
        [
            [0.0, -phi[2], phi[1]],
            [phi[2], 0.0, -phi[0]],
            [-phi[1], phi[0], 0.0],
        ],
        dtype=np.float64,
    )
    if theta < 1e-7:
        R = np.eye(3) + K + 0.5 * (K @ K)
        J_l = np.eye(3) + 0.5 * K + (1.0 / 6.0) * (K @ K)
    else:
        inv_t = 1.0 / theta
        inv_t2 = inv_t * inv_t
        R = np.eye(3) + (np.sin(theta) * inv_t) * K + ((1.0 - np.cos(theta)) * inv_t2) * (K @ K)
        J_l = (
            np.eye(3)
            + ((1.0 - np.cos(theta)) / (theta * theta)) * K
            + ((theta - np.sin(theta)) / (theta ** 3)) * (K @ K)
        )
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = J_l @ rho
    return T


def se3_inverse(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def backproject_depth_points(
    depth_m: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    stride: int = 8,
    min_depth: float = 0.25,
    max_depth: float = 4.5,
    normals_hw3: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Backproject strided valid depth pixels to N x 3 camera-frame 3D points (and optional normals)."""
    h, w = depth_m.shape
    ys = np.arange(1, h - 1, stride)
    xs = np.arange(1, w - 1, stride)
    gx, gy = np.meshgrid(xs, ys)
    d = depth_m[gy, gx]
    valid = np.isfinite(d) & (d >= min_depth) & (d <= max_depth)

    if normals_hw3 is not None:
        n_sub = normals_hw3[gy, gx]
        n_norm = np.linalg.norm(n_sub, axis=-1)
        valid &= n_norm > 0.5
        normals = n_sub[valid].astype(np.float64)
    else:
        normals = None

    dv = d[valid].astype(np.float64)
    xv = (gx[valid].astype(np.float64) - cx) / fx * dv
    yv = (gy[valid].astype(np.float64) - cy) / fy * dv
    pts = np.stack([xv, yv, dv], axis=-1)
    return pts, normals


def refine_pose_icp_python(
    pts_src: np.ndarray,
    pts_dst: np.ndarray,
    normals_dst: np.ndarray,
    T_init: np.ndarray,
    max_iters: int = 20,
    max_corr_dist: float = 0.08,
    huber_delta: float = 0.02,
) -> tuple[np.ndarray, float, float, float]:
    """Pure-Python NumPy/SciPy Point-to-Plane ICP reference implementation."""
    t0 = time.perf_counter()
    if len(pts_src) < 15 or len(pts_dst) < 15:
        return T_init.copy(), 0.0, 0.0, 0.0

    valid_dst = np.linalg.norm(normals_dst, axis=-1) > 0.5
    dst_pts = pts_dst[valid_dst]
    dst_nrm = normals_dst[valid_dst]
    tree = cKDTree(dst_pts)

    T = T_init.copy()
    last_rmse = 0.0
    last_ratio = 0.0

    for _ in range(max_iters):
        p = (T[:3, :3] @ pts_src.T + T[:3, 3:4]).T
        dists, idxs = tree.query(p, distance_upper_bound=max_corr_dist)
        mask = np.isfinite(dists) & (idxs < len(dst_pts))
        if int(mask.sum()) < 15:
            break
        p_m = p[mask]
        q_m = dst_pts[idxs[mask]]
        n_m = dst_nrm[idxs[mask]]
        r = np.sum(n_m * (p_m - q_m), axis=-1)
        abs_r = np.abs(r)
        w = np.where(abs_r <= huber_delta, 1.0, huber_delta / np.maximum(abs_r, 1e-12))

        J = np.empty((len(p_m), 6), dtype=np.float64)
        J[:, :3] = n_m
        J[:, 3:] = np.cross(p_m, n_m)

        Jw = J * w[:, None]
        H = Jw.T @ J + 1e-4 * np.eye(6)
        b = -(Jw.T @ r)
        dxi = np.linalg.solve(H, b)
        T = se3_exp_np(dxi) @ T
        last_ratio = float(mask.mean())
        last_rmse = float(np.sqrt(np.mean(r * r)))
        if np.linalg.norm(dxi[:3]) < 1e-4 and np.linalg.norm(dxi[3:]) < 1e-4:
            break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return T, last_ratio, last_rmse, elapsed_ms


def solve_local_ba_python(
    poses_cw_init: list[np.ndarray],
    points_w_init: np.ndarray,
    observations: list[tuple[int, int, float, float]],
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    fixed_pose_indices: list[int],
    max_iters: int = 15,
    huber_px: float = 2.0,
) -> tuple[list[np.ndarray], np.ndarray, float, float, float]:
    """Pure-Python SciPy least_squares Local BA reference implementation."""
    t0 = time.perf_counter()
    if not observations or not poses_cw_init or len(points_w_init) == 0:
        return [p.copy() for p in poses_cw_init], points_w_init.copy(), 0.0, 0.0, 0.0

    fixed_set = set(fixed_pose_indices)
    free_pose_ids = [i for i in range(len(poses_cw_init)) if i not in fixed_set]
    pose_to_slot = {pid: idx for idx, pid in enumerate(free_pose_ids)}

    obs_arr = np.asarray(observations, dtype=np.float64)
    p_idx = obs_arr[:, 0].astype(int)
    pt_idx = obs_arr[:, 1].astype(int)
    uv_obs = obs_arr[:, 2:4]

    n_free = len(free_pose_ids)
    n_pts = len(points_w_init)
    x0 = np.concatenate([np.zeros(n_free * 6, dtype=np.float64), points_w_init.reshape(-1)])

    def residuals_fn(x: np.ndarray) -> np.ndarray:
        Ts = [p.copy() for p in poses_cw_init]
        for pid, slot in pose_to_slot.items():
            xi = x[slot * 6 : (slot + 1) * 6]
            Ts[pid] = se3_exp_np(xi) @ poses_cw_init[pid]
        pts = x[n_free * 6 :].reshape(n_pts, 3)

        R_stack = np.array([Ts[i][:3, :3] for i in p_idx])
        t_stack = np.array([Ts[i][:3, 3] for i in p_idx])
        pw = pts[pt_idx]
        pc = np.einsum("nij,nj->ni", R_stack, pw) + t_stack
        z = np.maximum(pc[:, 2], 1e-4)
        u_pred = fx * pc[:, 0] / z + cx
        v_pred = fy * pc[:, 1] / z + cy
        res = np.stack([u_pred - uv_obs[:, 0], v_pred - uv_obs[:, 1]], axis=-1)
        return res.reshape(-1)

    r0 = residuals_fn(x0)
    init_rmse = float(np.sqrt(np.mean(r0 * r0)))
    sol = least_squares(
        residuals_fn,
        x0,
        method="trf",
        loss="huber",
        f_scale=huber_px,
        max_nfev=max_iters,
    )
    final_rmse = float(np.sqrt(np.mean(sol.fun * sol.fun)))

    poses_out = [p.copy() for p in poses_cw_init]
    for pid, slot in pose_to_slot.items():
        xi = sol.x[slot * 6 : (slot + 1) * 6]
        poses_out[pid] = se3_exp_np(xi) @ poses_cw_init[pid]
    pts_out = sol.x[n_free * 6 :].reshape(n_pts, 3)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return poses_out, pts_out, init_rmse, final_rmse, elapsed_ms
