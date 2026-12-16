#!/usr/bin/env python3
"""Generate 4 publication-quality figures for Embodied-SG-SLAM into outputs/figures and docs/assets."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from embodied_sg_slam.datasets.tum_rgbd import load_tum_groundtruth


plt.rcParams["figure.dpi"] = 180
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


def _load_tum_est(path: Path) -> list[tuple[float, np.ndarray]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        vals = [float(x) for x in line.split()]
        rows.append((vals[0], np.array(vals[1:4], dtype=np.float64)))
    return rows


def _umeyama_align(est_pts: np.ndarray, gt_pts: np.ndarray) -> np.ndarray:
    mu_e, mu_g = est_pts.mean(axis=0), gt_pts.mean(axis=0)
    P, Q = est_pts - mu_e, gt_pts - mu_g
    U, _, Vt = np.linalg.svd(P.T @ Q)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = mu_g - R @ mu_e
    return (R @ est_pts.T + t[:, None]).T


def _aligned_xy_for_seq(seq_key: str, gt_path: Path, est_path: Path) -> tuple[np.ndarray, np.ndarray]:
    gt_raw = load_tum_groundtruth(gt_path)
    gt_ts = np.array([t for t, _ in gt_raw])
    gt_xyz = np.array([T[:3, 3] for _, T in gt_raw])
    est = _load_tum_est(est_path)

    e_pts, g_pts = [], []
    for ts, xyz in est:
        idx = int(np.argmin(np.abs(gt_ts - ts)))
        if abs(gt_ts[idx] - ts) <= 0.03:
            e_pts.append(xyz)
            g_pts.append(gt_xyz[idx])
    e_arr = np.asarray(e_pts)
    g_arr = np.asarray(g_pts)
    return _umeyama_align(e_arr, g_arr), g_arr


def plot_fig1(root: Path, out_dir: Path) -> None:
    rep_path = root / "outputs/reports/tum_ablation/tum_ablation.json"
    if not rep_path.exists():
        print("Skip fig1: missing", rep_path)
        return
    rows = json.loads(rep_path.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    data_root = root / "data/tum_rgbd"
    traj_dir = root / "outputs/trajectories"

    for ax, (seq_key, seq_folder, title) in zip(
        axes[:2],
        [
            ("fr1_desk", "rgbd_dataset_freiburg1_desk", "TUM fr1_desk Trajectory (SE(3) Aligned)"),
            ("fr1_room", "rgbd_dataset_freiburg1_room", "TUM fr1_room Loop-Closure Trajectory"),
        ],
    ):
        gt_p = data_root / seq_folder / "groundtruth.txt"
        vo_p = traj_dir / f"{seq_key}_vo_pnp.tum"
        full_p = traj_dir / f"{seq_key}_full_slam.tum"
        if vo_p.exists() and full_p.exists():
            vo_xy, gt_xy = _aligned_xy_for_seq(seq_key, gt_p, vo_p)
            full_xy, _ = _aligned_xy_for_seq(seq_key, gt_p, full_p)
            ax.plot(gt_xy[:, 0], gt_xy[:, 1], "k--", linewidth=1.8, alpha=0.85, label="Ground Truth")
            ax.plot(vo_xy[:, 0], vo_xy[:, 1], color="#e74c3c", linewidth=1.5, alpha=0.8, label="VO-PnP (No Loop)")
            ax.plot(full_xy[:, 0], full_xy[:, 1], color="#27ae60", linewidth=1.9, label="Full SLAM (+DINOv2 Loop PGO)")
            ax.set_xlabel("X (m)")
            ax.set_ylabel("Y (m)")
            ax.set_title(title, fontsize=10.5, fontweight="bold")
            ax.axis("equal")
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(fontsize=7.8, loc="best")

    # Right: 4-stage ATE RMSE bar chart
    ax = axes[2]
    seqs = ["fr1_xyz", "fr1_desk", "fr1_room"]
    cfgs = [
        ("vo_pnp", "VO-PnP", "#95a5a6"),
        ("vo_icp", "+ICP", "#3498db"),
        ("vo_icp_ba", "+Local BA", "#8e44ad"),
        ("full_slam", "+Loop PGO (Full)", "#27ae60"),
    ]
    x = np.arange(len(seqs))
    w = 0.2
    for idx, (ckey, clabel, col) in enumerate(cfgs):
        vals = [next(r["ate_rmse_m"] for r in rows if r["sequence"] == s and r["config_key"] == ckey) for s in seqs]
        bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=clabel)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels(seqs)
    ax.set_ylabel("ATE RMSE (m)")
    ax.set_title("4-Stage SLAM Ablation (Lower = Better)", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.8, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_tum_ablation_trajectories.png")
    plt.close(fig)
    print("Saved fig1_tum_ablation_trajectories.png")


def plot_fig2(root: Path, out_dir: Path) -> None:
    p = root / "outputs/reports/cpp_speedup/speedup_summary.json"
    if not p.exists():
        print("Skip fig2: missing", p)
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    kernels = ["Point-to-Plane ICP\n(3,971 pts/frame)", "Ceres Local BA\n(8 KFs, 75 pts, 182 obs)"]
    py_ms = [d["icp"]["python_mean_ms"], d["local_ba"]["python_mean_ms"]]
    cpp_ms = [d["icp"]["cpp_mean_ms"], d["local_ba"]["cpp_mean_ms"]]
    speedups = [d["icp"]["speedup"], d["local_ba"]["speedup"]]

    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    x = np.arange(len(kernels))
    w = 0.32
    b1 = ax.bar(x - w / 2, py_ms, width=w, color="#e67e22", label="Pure Python (NumPy / SciPy)")
    b2 = ax.bar(x + w / 2, cpp_ms, width=w, color="#2980b9", label="C++17 (Eigen3 / Ceres SPARSE_SCHUR)")
    ax.set_yscale("log")
    for idx in range(len(kernels)):
        ax.text(b1[idx].get_x() + b1[idx].get_width() / 2, py_ms[idx] * 1.15, f"{py_ms[idx]:.1f} ms", ha="center", va="bottom", fontsize=9)
        ax.text(
            b2[idx].get_x() + b2[idx].get_width() / 2,
            cpp_ms[idx] * 1.18,
            f"{cpp_ms[idx]:.2f} ms\n({speedups[idx]:.1f}x faster)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#1f618d",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(kernels, fontsize=9.5)
    ax.set_ylabel("Mean Execution Latency (ms, log scale)")
    ax.set_title("C++17 / Eigen / Ceres Speedup vs Pure Python Reference", fontsize=11, fontweight="bold")
    ax.set_ylim(1, max(py_ms) * 3.5)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_cpp_vs_python_speedup.png")
    plt.close(fig)
    print("Saved fig2_cpp_vs_python_speedup.png")


def plot_fig3(root: Path, out_dir: Path) -> None:
    p = root / "outputs/reports/semantic_reanchoring/reanchor_summary.json"
    if not p.exists():
        print("Skip fig3: missing", p)
        return
    rows = json.loads(p.read_text(encoding="utf-8"))
    seqs = [r["sequence"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    x = np.arange(len(seqs))
    w = 0.30

    ax = axes[0]
    n_no = [r["objects_no_loop"] for r in rows]
    n_re = [r["objects_with_reanchor"] for r in rows]
    merged = [r["merged_ghost_duplicates"] for r in rows]
    b1 = ax.bar(x - w / 2, n_no, width=w, color="#e74c3c", label="Before Re-Anchor (No Loop)")
    b2 = ax.bar(x + w / 2, n_re, width=w, color="#27ae60", label="After Loop Re-Anchor")
    for idx in range(len(seqs)):
        ax.text(b1[idx].get_x() + b1[idx].get_width() / 2, n_no[idx] + 0.4, f"{n_no[idx]}", ha="center", fontsize=9)
        ax.text(
            b2[idx].get_x() + b2[idx].get_width() / 2,
            n_re[idx] + 0.4,
            f"{n_re[idx]}\n(-{merged[idx]} ghost)",
            ha="center",
            fontsize=8.5,
            color="#1e8449",
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(seqs)
    ax.set_ylabel("Unique 3D Semantic Objects")
    ax.set_title("Ghost-Duplicate Reduction via Loop Re-Anchoring", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, max(n_no + n_re) * 1.3)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5)

    ax2 = axes[1]
    mean_s = [r["mean_centroid_shift_cm"] for r in rows]
    max_s = [r["max_centroid_shift_cm"] for r in rows]
    lats = [r["mean_reanchor_ms"] for r in rows]
    b3 = ax2.bar(x - w / 2, mean_s, width=w, color="#3498db", label="Mean Centroid Correction (cm)")
    b4 = ax2.bar(x + w / 2, max_s, width=w, color="#8e44ad", label="Max Centroid Correction (cm)")
    for idx in range(len(seqs)):
        ax2.text(b3[idx].get_x() + b3[idx].get_width() / 2, mean_s[idx] + 0.3, f"{mean_s[idx]:.1f} cm", ha="center", fontsize=8.5)
        ax2.text(
            b4[idx].get_x() + b4[idx].get_width() / 2,
            max_s[idx] + 0.3,
            f"{max_s[idx]:.1f} cm\n({lats[idx]:.1f} ms)",
            ha="center",
            fontsize=8.5,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(seqs)
    ax2.set_ylabel("3D Object Position Correction (cm)")
    ax2.set_title("Loop-Closure Semantic Geometry Refinement", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0, max(max_s + [5.0]) * 1.28)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_semantic_reanchoring.png")
    plt.close(fig)
    print("Saved fig3_semantic_reanchoring.png")


def plot_fig4(root: Path, out_dir: Path) -> None:
    p = root / "outputs/reports/habitat_objectnav/summary.json"
    if not p.exists():
        print("Skip fig4: missing", p)
        return
    agg = json.loads(p.read_text(encoding="utf-8"))
    snap_p = root / "outputs/reports/habitat_objectnav/sample_map_snapshot.json"

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))

    # Left: SR & SPL comparison
    ax = axes[0]
    labels = [a["condition_label"].replace(" (", "\n(") for a in agg]
    srs = [a["sr_pct"] for a in agg]
    spls = [a["spl"] * 100.0 for a in agg]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, srs, width=w, color="#27ae60", label="Success Rate (%)")
    b2 = ax.bar(x + w / 2, spls, width=w, color="#2980b9", label="SPL x 100")
    for idx in range(len(labels)):
        ax.text(b1[idx].get_x() + b1[idx].get_width() / 2, srs[idx] + 1.5, f"{srs[idx]:.1f}%", ha="center", fontsize=8, fontweight="bold")
        ax.text(b2[idx].get_x() + b2[idx].get_width() / 2, spls[idx] + 1.5, f"{spls[idx]/100:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Performance (%) / SPL x 100")
    ax.set_title("Habitat-Sim ReplicaCAD Active ObjectNav (15 Multi-Room Episodes)", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, loc="upper right")

    # Right: Top-down SLAM occupancy + trajectory + grounded 3D objects
    ax2 = axes[1]
    if snap_p.exists():
        snap = json.loads(snap_p.read_text(encoding="utf-8"))
        grid = np.asarray(snap["grid"])
        res = float(snap["res_m"])
        half_n = int(snap["half_n"])
        extent = [-half_n * res, (grid.shape[1] - half_n) * res, -half_n * res, (grid.shape[0] - half_n) * res]
        cmap_img = np.zeros((*grid.shape, 3), dtype=np.float32) + 0.90  # unknown = light gray
        cmap_img[grid == 0] = [1.0, 1.0, 1.0]    # free = white
        cmap_img[grid == 1] = [0.20, 0.25, 0.30] # occupied = dark slate
        ax2.imshow(cmap_img, origin="lower", extent=extent)

        gt_traj = np.asarray(snap["gt_traj_xz"])
        est_traj = np.asarray(snap["est_traj_xz"])
        if len(gt_traj) > 0:
            ax2.plot(gt_traj[:, 0], gt_traj[:, 1], "k--", linewidth=1.6, label="GT Agent Path")
        if len(est_traj) > 0:
            ax2.plot(est_traj[:, 0], est_traj[:, 1], color="#27ae60", linewidth=2.0, label="SLAM Path")
            ax2.scatter([est_traj[0, 0]], [est_traj[0, 1]], c="#2980b9", s=65, marker="o", zorder=5, label="Start")
        for obj in snap.get("sg_objects", [])[:12]:
            ox, oz = obj["xz"]
            ax2.scatter([ox], [oz], c="#e67e22", s=45, marker="^", zorder=5)
            ax2.annotate(obj["label"], (ox, oz), fontsize=7, xytext=(3, 3), textcoords="offset points")
        for gtx, gtz in snap.get("gt_targets_xz", []):
            ax2.scatter([gtx], [gtz], c="#e74c3c", s=95, marker="*", zorder=6)

        # Zoom to explored bounding box
        all_xz = np.vstack([est_traj, gt_traj]) if len(est_traj) and len(gt_traj) else est_traj
        if len(all_xz) > 0:
            pad = 2.0
            ax2.set_xlim(all_xz[:, 0].min() - pad, all_xz[:, 0].max() + pad)
            ax2.set_ylim(all_xz[:, 1].min() - pad, all_xz[:, 1].max() + pad)
        ax2.set_xlabel("SLAM X (m)")
        ax2.set_ylabel("SLAM Z (m)")
        ax2.set_title("Live SLAM Occupancy Map + Grounded Semantic Targets", fontsize=10.5, fontweight="bold")
        ax2.legend(fontsize=7.8, loc="best")

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_habitat_active_objectnav.png")
    plt.close(fig)
    print("Saved fig4_habitat_active_objectnav.png")


def main() -> None:
    root = Path("/home/xianchangdeng/workspace/embodied-ai/embodied-sg-slam")
    out_dir = root / "outputs/figures"
    assets_dir = root / "docs/assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    plot_fig1(root, out_dir)
    plot_fig2(root, out_dir)
    plot_fig3(root, out_dir)
    plot_fig4(root, out_dir)

    for png in out_dir.glob("*.png"):
        shutil.copy2(png, assets_dir / png.name)


if __name__ == "__main__":
    main()
