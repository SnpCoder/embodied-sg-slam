#!/usr/bin/env python3
"""Evaluate Loop-Closure Dynamic Re-Anchoring on TUM RGB-D (`fr1_desk`, `fr1_room`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from embodied_sg_slam.datasets.tum_rgbd import TUMRGBDSequence
from embodied_sg_slam.semantic.detector import OpenVocabDetector3D
from embodied_sg_slam.semantic.scene_graph import SemanticSceneGraph
from embodied_sg_slam.slam.config import SLAMConfig
from embodied_sg_slam.slam.system import EmbodiedSGSLAM


def main() -> None:
    data_root = Path("/home/xianchangdeng/workspace/embodied-ai/embodied-sg-slam/data/tum_rgbd")
    out_dir = Path("/home/xianchangdeng/workspace/embodied-ai/embodied-sg-slam/outputs/reports/semantic_reanchoring")
    out_dir.mkdir(parents=True, exist_ok=True)

    detector = OpenVocabDetector3D(conf_thresh=0.22, prefer_gpu=True, min_free_vram_mb=14000)
    results = []

    for seq_key, seq_folder in [
        ("fr1_desk", "rgbd_dataset_freiburg1_desk"),
        ("fr1_room", "rgbd_dataset_freiburg1_room"),
    ]:
        frames = list(TUMRGBDSequence(data_root / seq_folder))

        # Run 1: Without Loop Closure / Re-Anchoring (accumulates drift & ghost duplicates)
        sg_noloop = SemanticSceneGraph(text_encoder=detector.encode_text)
        cfg_noloop = SLAMConfig(use_icp=True, use_local_ba=True, use_loop_closure=False, prefer_gpu=True)
        slam_noloop = EmbodiedSGSLAM(cfg_noloop, scene_graph=sg_noloop, detector=detector)
        for f in frames:
            slam_noloop.step(f)

        # Run 2: Full SLAM with Loop-Closure Dynamic Re-Anchoring
        sg_loop = SemanticSceneGraph(text_encoder=detector.encode_text)
        cfg_loop = SLAMConfig(use_icp=True, use_local_ba=True, use_loop_closure=True, prefer_gpu=True)
        slam_loop = EmbodiedSGSLAM(cfg_loop, scene_graph=sg_loop, detector=detector)
        for f in frames:
            slam_loop.step(f)

        total_merged = sum(int(s["merged_duplicates"]) for s in slam_loop.reanchor_stats)
        mean_reanchor_ms = float(np.mean([s["reanchor_ms"] for s in slam_loop.reanchor_stats])) if slam_loop.reanchor_stats else 0.0
        mean_shift_cm = float(np.mean([s["mean_shift_cm"] for s in slam_loop.reanchor_stats])) if slam_loop.reanchor_stats else 0.0
        max_shift_cm = float(np.max([s["max_shift_cm"] for s in slam_loop.reanchor_stats])) if slam_loop.reanchor_stats else 0.0

        # Sample open-vocabulary grounding check
        sample_queries = {}
        for q in ("chair", "monitor", "keyboard"):
            hits = sg_loop.query(q, top_k=1)
            if hits:
                obj, score = hits[0]
                sample_queries[q] = {
                    "matched_label": obj.label,
                    "score": round(score, 3),
                    "centroid_w": [round(float(x), 3) for x in obj.centroid_w],
                    "n_obs": obj.n_obs,
                }

        row = {
            "sequence": seq_key,
            "objects_no_loop": len(sg_noloop.objects),
            "objects_with_reanchor": len(sg_loop.objects),
            "loop_events": len(slam_loop.reanchor_stats),
            "merged_ghost_duplicates": total_merged,
            "mean_reanchor_ms": round(mean_reanchor_ms, 2),
            "mean_centroid_shift_cm": round(mean_shift_cm, 2),
            "max_centroid_shift_cm": round(max_shift_cm, 2),
            "spatial_edges": len(sg_loop.edges),
            "sample_queries": sample_queries,
        }
        results.append(row)
        print(f"=== {seq_key} Re-Anchoring Result ===\n{json.dumps(row, indent=2)}")

    (out_dir / "reanchor_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    md = [
        "# Open-Vocabulary 3D Scene Graph & Loop-Closure Re-Anchoring Report",
        "",
        "| Sequence | Objects (No Loop) | Objects (Re-Anchored) | Loop Events | Merged Duplicates | Mean Re-Anchor Latency | Mean Shift | Max Shift | Spatial Edges |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        md.append(
            f"| `{r['sequence']}` | {r['objects_no_loop']} | {r['objects_with_reanchor']} | "
            f"{r['loop_events']} | **{r['merged_ghost_duplicates']}** | **{r['mean_reanchor_ms']:.2f} ms** | "
            f"{r['mean_centroid_shift_cm']:.2f} cm | {r['max_centroid_shift_cm']:.2f} cm | {r['spatial_edges']} |"
        )
    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved semantic re-anchoring report to {out_dir}")


if __name__ == "__main__":
    main()
