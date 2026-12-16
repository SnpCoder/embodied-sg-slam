"""Unit tests for Keyframe-Anchored 3D Semantic Scene Graph and Loop-Closure Re-Anchoring."""

from dataclasses import dataclass

import numpy as np

from embodied_sg_slam.semantic.scene_graph import SemanticSceneGraph


@dataclass
class DummyDet:
    label: str
    confidence: float
    clip_emb: np.ndarray
    pts_cam: np.ndarray


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_reanchor_removes_drift_and_merges_ghost_duplicate():
    rng = np.random.default_rng(42)
    sg = SemanticSceneGraph(assoc_dist_m=0.50)

    # True object position in world: (0, 0, 2.0)
    pt_obj_true = np.array([0.0, 0.0, 2.0]) + rng.normal(0.0, 0.02, size=(32, 3))
    mug_emb = _unit(np.array([1.0, 0.0, 0.0, 0.0]))
    chair_emb = _unit(np.array([0.0, 1.0, 0.0, 0.0]))

    # Keyframe 0 observes mug at identity pose
    T0 = np.eye(4)
    sg.update_from_keyframe(0, T0, [DummyDet("mug", 0.9, mug_emb, pt_obj_true)])

    # Keyframe 10 revisits same location, but odometry has drifted +0.85m along X!
    T10_drifted = np.eye(4)
    T10_drifted[0, 3] = 0.85
    # Because T10 drifted +0.85m, world projection appears at x=+0.85m -> creates ghost duplicate
    sg.update_from_keyframe(
        10,
        T10_drifted,
        [
            DummyDet("mug", 0.92, mug_emb, pt_obj_true),
            DummyDet("chair", 0.88, chair_emb, np.array([[0.3, 0.0, 2.5]])),
        ],
    )
    assert len(sg.objects) == 3  # 2 mugs (ghost duplicate) + 1 chair

    # Loop closure corrects Keyframe 10 back to identity
    stats = sg.reanchor({0: T0, 10: np.eye(4)})
    assert stats["reanchor_ms"] < 20.0
    assert stats["merged_duplicates"] == 1
    assert stats["objects_after"] == 2

    mugs = [o for o in sg.objects.values() if o.label == "mug"]
    assert len(mugs) == 1
    err = np.linalg.norm(mugs[0].centroid_w - np.array([0.0, 0.0, 2.0]))
    assert err < 0.02


def test_spatial_relation_query():
    sg = SemanticSceneGraph()
    T0 = np.eye(4)
    sg.update_from_keyframe(
        0,
        T0,
        [
            DummyDet("monitor", 0.9, _unit([1, 0, 0, 0]), np.array([[0.0, 0.0, 2.0]])),
            DummyDet("keyboard", 0.9, _unit([0, 1, 0, 0]), np.array([[0.1, 0.1, 2.2]])),
            DummyDet("monitor", 0.9, _unit([1, 0, 0, 0]), np.array([[4.0, 0.0, 2.0]])),
        ],
    )
    res = sg.query("monitor near keyboard", top_k=2)
    assert len(res) == 2
    assert np.linalg.norm(res[0][0].centroid_w - np.array([0.0, 0.0, 2.0])) < 0.1
