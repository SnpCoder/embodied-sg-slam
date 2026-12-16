#!/usr/bin/env python3
"""Run 4-stage TUM RGB-D ablation benchmark and evaluate trajectories with official `evo`."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from embodied_sg_slam.datasets.tum_rgbd import TUMRGBDSequence
from embodied_sg_slam.slam.config import SLAMConfig
from embodied_sg_slam.slam.system import EmbodiedSGSLAM


SEQUENCES = [
    ("fr1_xyz", "rgbd_dataset_freiburg1_xyz"),
    ("fr1_desk", "rgbd_dataset_freiburg1_desk"),
    ("fr1_room", "rgbd_dataset_freiburg1_room"),
]

ABLATIONS = [
    ("vo_pnp", "VO-PnP", dict(use_icp=False, use_local_ba=False, use_loop_closure=False)),
    ("vo_icp", "VO-PnP+ICP", dict(use_icp=True, use_local_ba=False, use_loop_closure=False)),
    ("vo_icp_ba", "VO-ICP+LocalBA", dict(use_icp=True, use_local_ba=True, use_loop_closure=False)),
    ("full_slam", "Full-SLAM (+DINOv2 Loop PGO)", dict(use_icp=True, use_local_ba=True, use_loop_closure=True)),
]


def run_evo_metric(cmd_name: str, gt_path: Path, est_path: Path) -> dict[str, float]:
    """Run official `evo_ape` or `evo_rpe` and parse stats.json from result archive."""
    with tempfile.TemporaryDirectory() as tmpd:
        res_zip = Path(tmpd) / "res.zip"
        cmd = [
            cmd_name,
            "tum",
            str(gt_path),
            str(est_path),
            "-a",
            "--t_max_diff",
            "0.03",
            "--save_results",
            str(res_zip),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        with zipfile.ZipFile(res_zip, "r") as zf:
            stats = json.loads(zf.read("stats.json"))
        return {
            "rmse": float(stats["rmse"]),
            "mean": float(stats["mean"]),
            "median": float(stats["median"]),
            "max": float(stats["max"]),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        default="/home/xianchangdeng/workspace/embodied-ai/embodied-sg-slam/data/tum_rgbd",
    )
    parser.add_argument(
        "--out-root",
        default="/home/xianchangdeng/workspace/embodied-ai/embodied-sg-slam/outputs",
    )
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--loop-descriptor", default="dinov2", choices=["dinov2", "orb_vlad"])
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_root = Path(args.out_root)
    traj_dir = out_root / "trajectories"
    rep_dir = out_root / "reports" / "tum_ablation"
    rrd_dir = out_root / "rerun"
    traj_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    rrd_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for seq_key, seq_folder in SEQUENCES:
        seq_dir = data_root / seq_folder
        seq = TUMRGBDSequence(seq_dir, stride=args.stride)
        frames = list(seq)
        print(f"\n=== Sequence: {seq_key} ({len(frames)} RGB-D frames) ===", flush=True)

        for cfg_key, cfg_label, flags in ABLATIONS:
            is_showcase = seq_key == "fr1_room" and cfg_key == "full_slam"
            cfg = SLAMConfig(
                name=cfg_key,
                loop_descriptor=args.loop_descriptor,
                enable_tsdf=is_showcase,
                prefer_gpu=True,
                **flags,
            )
            rrd_path = (rrd_dir / "fr1_room_slam.rrd") if is_showcase else None
            slam = EmbodiedSGSLAM(cfg, rerun_path=rrd_path)
            for f in frames:
                slam.step(f)

            est_path = traj_dir / f"{seq_key}_{cfg_key}.tum"
            slam.save_trajectory(est_path)
            summ = slam.summary()

            ape = run_evo_metric("evo_ape", seq.groundtruth_path, est_path)
            rpe = run_evo_metric("evo_rpe", seq.groundtruth_path, est_path)

            row = {
                "sequence": seq_key,
                "config_key": cfg_key,
                "config_label": cfg_label,
                "frames": summ["num_frames"],
                "keyframes": summ["num_keyframes"],
                "loops": summ["num_loops"],
                "ate_rmse_m": round(ape["rmse"], 4),
                "ate_mean_m": round(ape["mean"], 4),
                "ate_max_m": round(ape["max"], 4),
                "rpe_rmse_m": round(rpe["rmse"], 4),
                "fps": round(summ["mean_fps"], 1),
                "mean_frame_ms": round(summ["mean_frame_ms"], 2),
                "mean_ba_ms": round(summ["mean_local_ba_ms"], 2),
            }
            rows.append(row)
            print(
                f"  [{cfg_label:28s}] ATE_RMSE={row['ate_rmse_m']:.4f}m | RPE={row['rpe_rmse_m']:.4f}m | "
                f"KFs={row['keyframes']:3d} | Loops={row['loops']} | {row['fps']:5.1f} FPS",
                flush=True,
            )

    csv_path = rep_dir / "tum_ablation.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = rep_dir / "tum_ablation.json"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    md = [
        "# TUM RGB-D 4-Stage Ablation Benchmark (Official `evo` SE(3) Aligned)",
        "",
        "| Sequence | Method | ATE RMSE (m) | ATE Max (m) | RPE RMSE (m) | Keyframes | Loops | Mean FPS | Local BA (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| `{r['sequence']}` | {r['config_label']} | **{r['ate_rmse_m']:.4f}** | {r['ate_max_m']:.4f} | "
            f"{r['rpe_rmse_m']:.4f} | {r['keyframes']} | {r['loops']} | {r['fps']:.1f} | {r['mean_ba_ms']:.2f} |"
        )
    (rep_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved TUM ablation summary to {rep_dir}")


if __name__ == "__main__":
    main()
