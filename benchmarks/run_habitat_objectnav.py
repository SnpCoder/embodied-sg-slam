#!/usr/bin/env python3
"""Closed-loop Multi-Room Active SLAM + Open-Vocab ObjectNav Benchmark on Habitat-Sim ReplicaCAD."""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import cv2
import torch
torch.set_num_threads(1)
cv2.setNumThreads(0)

import csv
import json
from pathlib import Path

import numpy as np

from embodied_sg_slam.embodied.active_objectnav import ActiveObjectNavRunner, EpisodeSpec
from embodied_sg_slam.embodied.corruptions import SensorCorruptor
from embodied_sg_slam.embodied.habitat_env import ReplicaCADEnv
from embodied_sg_slam.semantic.detector import OpenVocabDetector3D


CANDIDATE_TARGETS = ["chair", "sofa", "table", "tv", "plant", "stool", "lamp", "cabinet", "monitor"]

CONDITIONS = [
    ("gt_oracle_clean", "GT-Oracle (Clean)", "gt_oracle", False),
    ("vo_pnp_clean", "VO-PnP (Clean)", "vo_pnp", False),
    ("full_slam_clean", "Embodied-SG-SLAM (Clean)", "full_slam", False),
    ("vo_pnp_corrupt", "VO-PnP (Corrupted)", "vo_pnp", True),
    ("full_slam_corrupt", "Embodied-SG-SLAM (Corrupted)", "full_slam", True),
]


def sample_episodes_for_scene(
    env: ReplicaCADEnv,
    scene_id: str,
    n_targets: int = 3,
    seed: int = 42,
) -> list[EpisodeSpec]:
    rng = np.random.default_rng(seed)
    gt_objs = env.get_gt_objects_hab()
    by_label: dict[str, list[np.ndarray]] = {}
    for lbl, _raw, pos in gt_objs:
        if lbl in CANDIDATE_TARGETS:
            by_label.setdefault(lbl, []).append(pos)

    available = [lbl for lbl in CANDIDATE_TARGETS if lbl in by_label]
    rng.shuffle(available)

    specs: list[EpisodeSpec] = []
    for lbl in available:
        if len(specs) >= n_targets:
            break
        targets_hab = by_label[lbl]
        best_pair = None
        for _ in range(40):
            start_pt = env.find_valid_floor_point(rng)
            dists = [env.geodesic_distance_to_point(start_pt, tp) for tp in targets_hab]
            min_d = float(min(dists))
            if 2.0 <= min_d <= 6.2:
                yaw = float(rng.uniform(-np.pi, np.pi))
                best_pair = (start_pt, yaw, min_d)
                break
        if best_pair is not None:
            specs.append(
                EpisodeSpec(
                    scene_id=scene_id,
                    start_pos_hab=best_pair[0],
                    start_yaw=best_pair[1],
                    target_label=lbl,
                    geodesic_dist_m=best_pair[2],
                )
            )
    return specs


def main() -> None:
    out_dir = Path("/home/xianchangdeng/workspace/embodied-ai/embodied-sg-slam/outputs/reports/habitat_objectnav")
    rrd_dir = Path("/home/xianchangdeng/workspace/embodied-ai/embodied-sg-slam/outputs/rerun")
    out_dir.mkdir(parents=True, exist_ok=True)
    rrd_dir.mkdir(parents=True, exist_ok=True)

    detector = OpenVocabDetector3D(
        vocab=[
            "chair", "sofa", "couch", "table", "desk", "tv", "television", "tv stand",
            "plant", "potted plant", "stool", "lamp", "cabinet", "monitor", "beanbag",
            "refrigerator", "shelf", "bed", "cushion",
        ],
        conf_thresh=0.20,
        prefer_gpu=True,
        min_free_vram_mb=14000,
    )
    runner = ActiveObjectNavRunner(detector)

    scenes = [f"apt_{i}.scene_instance.json" for i in range(5)]
    all_rows: list[dict] = []
    saved_snapshot = False

    for sc_idx, sc in enumerate(scenes):
        env = ReplicaCADEnv(scene_id=sc)
        eps = sample_episodes_for_scene(env, sc, n_targets=3, seed=100 + sc_idx)
        print(f"\n=== Scene {sc}: {len(eps)} episodes ({[e.target_label for e in eps]}) ===", flush=True)

        for ep_idx, ep in enumerate(eps):
            for cond_key, cond_label, mode, use_corrupt in CONDITIONS:
                corruptor = (
                    SensorCorruptor(enabled=True, seed=500 + sc_idx * 17 + ep_idx)
                    if use_corrupt
                    else None
                )
                is_demo = (sc_idx == 0 and ep_idx == 0 and cond_key == "full_slam_clean")
                rrd_p = (rrd_dir / "habitat_objectnav_demo.rrd") if is_demo else None
                need_snap = (not saved_snapshot) and (cond_key == "full_slam_clean")
                res = runner.run_episode(
                    env,
                    ep,
                    mode=mode,
                    corruptor=corruptor,
                    max_steps=120,
                    rerun_path=rrd_p,
                    save_map_snapshot=need_snap,
                )
                if "map_snapshot" in res and (res["success"] == 1 or not saved_snapshot):
                    (out_dir / "sample_map_snapshot.json").write_text(
                        json.dumps(res.pop("map_snapshot")), encoding="utf-8"
                    )
                    if res["success"] == 1:
                        saved_snapshot = True
                elif "map_snapshot" in res:
                    res.pop("map_snapshot")

                res["condition_key"] = cond_key
                res["condition_label"] = cond_label
                res["geodesic_dist_m"] = round(ep.geodesic_dist_m, 3)
                all_rows.append(res)
                print(
                    f"  [{sc} | {ep.target_label:8s} | {cond_label:28s}] "
                    f"succ={res['success']} spl={res['spl']:.3f} dist={res['final_gt_dist_m']:.2f}m "
                    f"ATE={res['ate_rmse_m']:.3f}m steps={res['steps']} ({res['wall_s']:.1f}s)",
                    flush=True,
                )
        env.close()

    # Save per-episode CSV
    csv_path = out_dir / "episodes.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    # Aggregate by condition
    agg = []
    for cond_key, cond_label, _mode, _corrupt in CONDITIONS:
        sub = [r for r in all_rows if r["condition_key"] == cond_key]
        if not sub:
            continue
        agg.append(
            {
                "condition_key": cond_key,
                "condition_label": cond_label,
                "episodes": len(sub),
                "sr_pct": round(100.0 * float(np.mean([r["success"] for r in sub])), 1),
                "spl": round(float(np.mean([r["spl"] for r in sub])), 3),
                "mean_ate_rmse_m": round(float(np.mean([r["ate_rmse_m"] for r in sub])), 4),
                "mean_coverage_m2": round(float(np.mean([r["coverage_m2"] for r in sub])), 2),
                "mean_steps": round(float(np.mean([r["steps"] for r in sub])), 1),
            }
        )

    (out_dir / "summary.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")

    md = [
        "# Closed-Loop Habitat-Sim ReplicaCAD Active ObjectNav Benchmark",
        "",
        "| Method & Sensor Condition | Episodes | Success Rate (SR) | SPL | Mean SLAM ATE (m) | Mean Coverage ($m^2$) | Mean Steps |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for a in agg:
        md.append(
            f"| {a['condition_label']} | {a['episodes']} | **{a['sr_pct']:.1f}%** | "
            f"**{a['spl']:.3f}** | {a['mean_ate_rmse_m']:.4f} | {a['mean_coverage_m2']:.2f} | {a['mean_steps']:.1f} |"
        )
    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))


if __name__ == "__main__":
    main()
