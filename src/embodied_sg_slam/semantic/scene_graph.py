"""Keyframe-anchored Open-Vocabulary 3D Semantic Scene Graph with Loop-Closure Re-Anchoring."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class SemanticObject3D:
    obj_id: int
    label: str
    confidence: float
    clip_emb: np.ndarray
    anchor_obs: list[tuple[int, np.ndarray]] = field(default_factory=list)  # [(kf_id, pts_cam_Nx3)]
    centroid_w: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    bbox_min: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    bbox_max: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    n_obs: int = 0

    def recompute_world_geometry(self, kf_poses: dict[int, np.ndarray]) -> None:
        world_chunks = []
        for kf_id, pts_cam in self.anchor_obs:
            T_wc = kf_poses.get(kf_id)
            if T_wc is None or len(pts_cam) == 0:
                continue
            pts_w = (T_wc[:3, :3] @ pts_cam.T + T_wc[:3, 3:4]).T
            world_chunks.append(pts_w)
        if not world_chunks:
            return
        all_w = np.vstack(world_chunks)
        self.centroid_w = np.median(all_w, axis=0)
        self.bbox_min = np.percentile(all_w, 5, axis=0)
        self.bbox_max = np.percentile(all_w, 95, axis=0)


def _aabb_iou(min_a: np.ndarray, max_a: np.ndarray, min_b: np.ndarray, max_b: np.ndarray) -> float:
    inter_min = np.maximum(min_a, min_b)
    inter_max = np.minimum(max_a, max_b)
    inter_dims = np.maximum(0.0, inter_max - inter_min)
    inter_vol = float(np.prod(inter_dims))
    if inter_vol <= 0.0:
        return 0.0
    vol_a = float(np.prod(np.maximum(1e-4, max_a - min_a)))
    vol_b = float(np.prod(np.maximum(1e-4, max_b - min_b)))
    return inter_vol / max(vol_a + vol_b - inter_vol, 1e-8)


class SemanticSceneGraph:
    """Maintains 3D object instances anchored to SLAM keyframes and supports spatial+CLIP NL queries."""

    def __init__(
        self,
        text_encoder: Callable[[str], np.ndarray] | None = None,
        assoc_dist_m: float = 0.70,
        assoc_clip_thresh: float = 0.72,
    ):
        self.text_encoder = text_encoder
        self.assoc_dist_m = assoc_dist_m
        self.assoc_clip_thresh = assoc_clip_thresh

        self.kf_poses: dict[int, np.ndarray] = {}
        self.objects: dict[int, SemanticObject3D] = {}
        self.next_obj_id: int = 0
        self.edges: list[tuple[int, str, int]] = []

    def update_from_keyframe(self, kf_id: int, T_wc: np.ndarray, detections: list) -> None:
        self.kf_poses[kf_id] = T_wc.copy()
        for det in detections:
            pts_w = (T_wc[:3, :3] @ det.pts_cam.T + T_wc[:3, 3:4]).T
            if len(pts_w) == 0:
                continue
            det_centroid = np.median(pts_w, axis=0)
            det_min = np.percentile(pts_w, 5, axis=0)
            det_max = np.percentile(pts_w, 95, axis=0)

            best_oid = None
            best_score = -1.0
            for oid, obj in self.objects.items():
                dist = float(np.linalg.norm(obj.centroid_w - det_centroid))
                iou = _aabb_iou(obj.bbox_min, obj.bbox_max, det_min, det_max)
                cos_sim = float(np.dot(obj.clip_emb, det.clip_emb))
                same_lbl = obj.label == det.label
                if (dist <= self.assoc_dist_m or iou > 0.12) and (
                    same_lbl or cos_sim >= self.assoc_clip_thresh
                ):
                    score = cos_sim + (0.25 if same_lbl else 0.0) - 0.3 * dist
                    if score > best_score:
                        best_score = score
                        best_oid = oid

            if best_oid is not None:
                obj = self.objects[best_oid]
                obj.anchor_obs.append((kf_id, det.pts_cam.copy()))
                # Keep memory bounded while keeping multi-view anchors
                if len(obj.anchor_obs) > 24:
                    obj.anchor_obs = obj.anchor_obs[-24:]
                n_prev = obj.n_obs
                new_emb = (obj.clip_emb * n_prev + det.clip_emb) / (n_prev + 1)
                obj.clip_emb = new_emb / max(float(np.linalg.norm(new_emb)), 1e-8)
                obj.n_obs += 1
                if det.confidence > obj.confidence:
                    obj.confidence = det.confidence
                    obj.label = det.label
                obj.recompute_world_geometry(self.kf_poses)
            else:
                oid = self.next_obj_id
                self.next_obj_id += 1
                emb = det.clip_emb / max(float(np.linalg.norm(det.clip_emb)), 1e-8)
                obj = SemanticObject3D(
                    obj_id=oid,
                    label=det.label,
                    confidence=det.confidence,
                    clip_emb=emb,
                    anchor_obs=[(kf_id, det.pts_cam.copy())],
                    centroid_w=det_centroid,
                    bbox_min=det_min,
                    bbox_max=det_max,
                    n_obs=1,
                )
                self.objects[oid] = obj

        self.rebuild_spatial_edges()

    def reanchor(self, updated_kf_poses: dict[int, np.ndarray]) -> dict[str, float | int]:
        """Re-project all keyframe-anchored 3D observations after PGO loop closure & merge duplicates."""
        t0 = time.perf_counter()
        old_centroids = {oid: obj.centroid_w.copy() for oid, obj in self.objects.items()}
        n_before = len(self.objects)

        for kf_id, T_wc in updated_kf_poses.items():
            self.kf_poses[kf_id] = T_wc.copy()

        shifts_cm = []
        for oid, obj in self.objects.items():
            obj.recompute_world_geometry(self.kf_poses)
            shifts_cm.append(float(np.linalg.norm(obj.centroid_w - old_centroids[oid]) * 100.0))

        # Merge ghost duplicates that now overlap after loop-closure alignment
        merged_count = 0
        oids = sorted(self.objects.keys())
        removed = set()
        for i in range(len(oids)):
            oi = oids[i]
            if oi in removed:
                continue
            obj_i = self.objects[oi]
            for j in range(i + 1, len(oids)):
                oj = oids[j]
                if oj in removed:
                    continue
                obj_j = self.objects[oj]
                dist = float(np.linalg.norm(obj_i.centroid_w - obj_j.centroid_w))
                iou = _aabb_iou(obj_i.bbox_min, obj_i.bbox_max, obj_j.bbox_min, obj_j.bbox_max)
                cos_sim = float(np.dot(obj_i.clip_emb, obj_j.clip_emb))
                same_lbl = obj_i.label == obj_j.label
                if (dist <= 0.65 or iou > 0.18) and (same_lbl or cos_sim >= 0.76):
                    # Absorb j into i
                    obj_i.anchor_obs.extend(obj_j.anchor_obs)
                    if len(obj_i.anchor_obs) > 24:
                        obj_i.anchor_obs = obj_i.anchor_obs[-24:]
                    tot = obj_i.n_obs + obj_j.n_obs
                    comb = (obj_i.clip_emb * obj_i.n_obs + obj_j.clip_emb * obj_j.n_obs) / max(tot, 1)
                    obj_i.clip_emb = comb / max(float(np.linalg.norm(comb)), 1e-8)
                    obj_i.n_obs = tot
                    obj_i.recompute_world_geometry(self.kf_poses)
                    removed.add(oj)
                    merged_count += 1

        for r in removed:
            del self.objects[r]

        self.rebuild_spatial_edges()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "reanchor_ms": round(elapsed_ms, 3),
            "mean_shift_cm": round(float(np.mean(shifts_cm)) if shifts_cm else 0.0, 2),
            "max_shift_cm": round(float(np.max(shifts_cm)) if shifts_cm else 0.0, 2),
            "objects_before": n_before,
            "objects_after": len(self.objects),
            "merged_duplicates": merged_count,
        }

    def rebuild_spatial_edges(self) -> None:
        self.edges.clear()
        oids = sorted(self.objects.keys())
        for i in range(len(oids)):
            a = self.objects[oids[i]]
            for j in range(i + 1, len(oids)):
                b = self.objects[oids[j]]
                dist = float(np.linalg.norm(a.centroid_w - b.centroid_w))
                if dist < 1.35:
                    self.edges.append((a.obj_id, "near", b.obj_id))
                    self.edges.append((b.obj_id, "near", a.obj_id))
                # Vertical support heuristic (works for both y-up and z-up world conventions)
                horiz = float(np.linalg.norm(a.centroid_w[[0, 1]] - b.centroid_w[[0, 1]]))
                if horiz < 0.45 and a.centroid_w[2] > b.centroid_w[2] + 0.15 and a.centroid_w[2] - b.centroid_w[2] < 1.0:
                    self.edges.append((a.obj_id, "above", b.obj_id))

    def query(
        self,
        text: str,
        top_k: int = 5,
        min_obs: int = 1,
    ) -> list[tuple[SemanticObject3D, float]]:
        """Rank 3D objects matching natural language query (supports `A near B` spatial parsing)."""
        cands = [o for o in self.objects.values() if o.n_obs >= min_obs]
        if not cands:
            return []

        q_lower = text.strip().lower()
        target_part = q_lower
        anchor_part = None
        if " near " in q_lower:
            parts = q_lower.split(" near ", 1)
            target_part, anchor_part = parts[0].strip(), parts[1].strip()
        elif " on " in q_lower:
            parts = q_lower.split(" on ", 1)
            target_part, anchor_part = parts[0].strip(), parts[1].strip()

        t_emb = self.text_encoder(target_part) if self.text_encoder is not None else None
        a_emb = (
            self.text_encoder(anchor_part)
            if (self.text_encoder is not None and anchor_part is not None)
            else None
        )

        # Find best anchor object ids if relational query
        anchor_ids = set()
        if anchor_part is not None:
            for o in cands:
                lex = 1.0 if (anchor_part in o.label.lower() or o.label.lower() in anchor_part) else 0.0
                sim = float(np.dot(o.clip_emb, a_emb)) if a_emb is not None else 0.0
                if lex > 0.5 or sim > 0.27:
                    anchor_ids.add(o.obj_id)

        scored: list[tuple[SemanticObject3D, float]] = []
        for o in cands:
            clip_sim = float(np.dot(o.clip_emb, t_emb)) if t_emb is not None else 0.0
            lbl = o.label.lower()
            lex_bonus = 0.35 if (lbl == target_part or target_part in lbl or lbl in target_part) else 0.0
            rel_bonus = 0.0
            if anchor_ids:
                for s_id, rel, d_id in self.edges:
                    if s_id == o.obj_id and d_id in anchor_ids and rel in ("near", "above"):
                        rel_bonus = 0.25
                        break
            score = clip_sim + lex_bonus + rel_bonus
            scored.append((o, score))

        scored.sort(key=lambda x: -x[1])
        return scored[:top_k]
