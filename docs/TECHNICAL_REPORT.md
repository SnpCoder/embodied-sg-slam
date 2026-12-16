# Embodied-SG-SLAM: Technical Report

## 1. System Design & Strict Observation Boundary

`Embodied-SG-SLAM` integrates a real-time geometric RGB-D SLAM pipeline with an open-vocabulary 3D semantic scene graph and frontier-based active navigation loop. During closed-loop episodes in Habitat-Sim ReplicaCAD (`src/embodied_sg_slam/embodied/habitat_env.py`), the agent receives **strictly egocentric observations** (`640×480` RGB + metric depth in meters, pinhole intrinsics `fx = fy = 320.0`, `cx = 320.0`, `cy = 240.0`) and discrete actions (`move_forward` 0.25 m, `turn_left` 15°, `turn_right` 15°). Simulator ground-truth poses (`get_gt_relative_pose_slam()`) and rigid-object annotations (`get_gt_objects_slam()`) are isolated exclusively to offline evaluation (`ATE RMSE`, `SR`, `SPL`).

---

## 2. C++17 / Eigen3 / Ceres Geometric Core (`_slam_cpp`)

### 2.1 Lie-Algebra $\mathfrak{se}(3)$ Left-Perturbation Parameterization
Camera poses are parameterized on the manifold $\text{SE}(3)$ using a 6D perturbation vector $\xi = [\rho^\top, \phi^\top]^\top \in \mathbb{R}^6$ (`cpp/include/se3_math.hpp`), where $\rho \in \mathbb{R}^3$ is the translation increment and $\phi \in \mathbb{R}^3$ is the axis-angle rotation increment. In `ReprojectionCostSE3` (`cpp/src/local_ba_solver.cpp`), pose updates relative to a base estimate $(R_0, t_0)$ follow:

$$R_{cw}(\phi) = \exp(\phi^\wedge) R_0, \qquad t_{cw}(\rho, \phi) = \exp(\phi^\wedge) t_0 + \rho$$

Thus for a 3D world landmark $P_w \in \mathbb{R}^3$, defining $p_0 = R_0 P_w + t_0$ and $\tilde{p} = \exp(\phi^\wedge) p_0$, the transformed point in the camera frame is $p_{\text{cam}} = \tilde{p} + \rho$, yielding **exact analytical Jacobians at arbitrary optimization iterates** $(\rho, \phi \neq 0)$:

$$\frac{\partial p_{\text{cam}}}{\partial \rho} = I_3, \qquad \frac{\partial p_{\text{cam}}}{\partial \phi} = -[\tilde{p}]_\times J_l(\phi), \qquad \frac{\partial p_{\text{cam}}}{\partial P_w} = \exp(\phi^\wedge) R_0$$

where $J_l(\phi)$ is the closed-form $\text{SO}(3)$ left Jacobian (`so3_left_jacobian` in `se3_math.hpp`). Chaining with the pinhole projection Jacobian $J_{\text{proj}}(p_{\text{cam}})$ eliminates finite-difference overhead inside Ceres.

### 2.2 `PosePriorCostSE3` Regularization for RGB-D Local BA
Pure 2D reprojection Bundle Adjustment suffers from scale drift along low-parallax segments (e.g., translational motion along optical axes on `fr1_xyz`). We attach an analytical 6-DOF prior cost `PosePriorCostSE3` (`weight = 45.0` in `slam/backend.py`, applied to `(rho, phi)` deviations from the PnP/ICP frame initialization) and filter reprojection outliers above `5 px` before optimization. This preserves metric depth scale while jointly refining keyframes and 3D landmarks using **Ceres `SPARSE_SCHUR`** + Huber loss (`2.0 px`).

### 2.3 OpenMP Spatial-Hash Point-to-Plane ICP
In `cpp/src/icp_solver.cpp`, depth normals are estimated via local finite-difference cross products (`estimate_normals_depth`), and Point-to-Plane ICP (`refine_pose_icp`) builds a voxel spatial hash for fast nearest-neighbor lookup across OpenMP threads, solving Huber-IRLS normal equations with proportional Levenberg–Marquardt damping.

### 2.4 C++17 vs. Pure Python Speedup (`docs/reports/cpp_speedup/speedup_summary.md`)

| Kernel | Problem Size | Python (NumPy/SciPy) | C++17 (Eigen/Ceres) | Speedup | Accuracy Check |
|---|---|---:|---:|---:|---|
| **Point-to-Plane ICP** | 3,971 pts/frame (25 pairs) | 30.97 ms | **6.10 ms** | **5.1×** | Mean Δt = 0.192 mm |
| **Sliding-Window Local BA** | 8 KFs, 75 pts, 182 obs | 790.32 ms | **5.28 ms** | **149.6×** | RMSE: Py 10.918 px vs C++ 2.661 px |

---

## 3. TUM RGB-D 4-Stage Ablation & Backend Optimization

We evaluate four progressive configurations on `rgbd_dataset_freiburg1_xyz` (798 frames), `rgbd_dataset_freiburg1_desk` (595 frames), and `rgbd_dataset_freiburg1_room` (1,360 frames) using official `evo` $\text{SE}(3)$ trajectory alignment (`docs/reports/tum_ablation/summary.md`):

| Sequence | Method | ATE RMSE (m) | ATE Max (m) | RPE RMSE (m) | Keyframes | Loops | Mean FPS | Local BA (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `fr1_xyz` | VO-PnP | 0.0450 | 0.0937 | 0.0080 | 96 | 0 | 82.2 | 0.00 |
| `fr1_xyz` | VO-PnP+ICP | 0.0529 | 0.1147 | 0.0091 | 97 | 0 | 55.9 | 0.00 |
| `fr1_xyz` | VO-ICP+LocalBA | 0.0278 | 0.0821 | 0.0093 | 97 | 0 | 32.1 | 52.83 |
| `fr1_xyz` | **Full-SLAM (+DINOv2 Loop PGO)** | **0.0255** | 0.0973 | 0.0099 | 97 | 20 | 22.5 | 31.59 |
| `fr1_desk` | VO-PnP | 0.0845 | 0.1823 | 0.0125 | 119 | 0 | 80.3 | 0.00 |
| `fr1_desk` | VO-PnP+ICP | 0.0908 | 0.1911 | 0.0128 | 120 | 0 | 53.5 | 0.00 |
| `fr1_desk` | VO-ICP+LocalBA | 0.0686 | 0.1333 | 0.0141 | 120 | 0 | 27.8 | 37.71 |
| `fr1_desk` | **Full-SLAM (+DINOv2 Loop PGO)** | **0.0593** | 0.1181 | 0.0141 | 120 | 10 | 16.9 | 29.51 |
| `fr1_room` | VO-PnP | 0.4275 | 0.7669 | 0.0166 | 287 | 0 | 88.2 | 0.00 |
| `fr1_room` | VO-PnP+ICP | 0.5355 | 0.8533 | 0.0171 | 292 | 0 | 59.2 | 0.00 |
| `fr1_room` | VO-ICP+LocalBA | 0.4416 | 0.7780 | 0.0168 | 292 | 0 | 29.0 | 39.69 |
| `fr1_room` | **Full-SLAM (+DINOv2 Loop PGO)** | **0.1084** | 0.2729 | 0.0164 | 292 | 15 | 15.8 | 35.00 |

### Key PGO Ordering & Noise-Tuning Finding
In early runs on `fr1_room`, `add_keyframe_node` inserted odometry edges **before** `run_local_ba` refined the current keyframe pose, and `base_loop_noise` sigmas (`[0.04, 0.04, 0.04, 0.03, 0.03, 0.03]`) were looser than cumulative odometry priors (`fr1_room` ATE RMSE `0.1393 m`). Re-ordering `add_keyframe_node` **after** Ceres Local BA, tightening `base_loop_noise` to `[0.015, 0.015, 0.015, 0.012, 0.012, 0.012]`, raising GTSAM LM `MaxIterations` to `100`, and setting `loop_cooldown_kfs=4`, `loop_sim_thresh=0.76` increased closed loops (`9 → 15`) and cut `fr1_room` ATE RMSE to **`0.1084 m`** (**74.6% error reduction** vs `VO-PnP`).

---

## 4. Keyframe-Anchored Open-Vocabulary 3D Scene Graph & Re-Anchoring

Each semantic node `SemanticObject3D` (`src/embodied_sg_slam/semantic/scene_graph.py`) fuses OpenCLIP `ViT-B-32` visual embeddings from `YOLOv8s-Worldv2` crops and stores bounded multi-view foreground point clouds **in anchor keyframe camera coordinates** (`anchor_obs: list[(kf_id, pts_cam)]`, up to 24 views). Whenever GTSAM PGO updates keyframe poses `{kf_id: T_wc}`:
1. All stored `pts_cam` are re-projected to the updated world frame in one vectorized pass.
2. Spatial proximity (`dist <= 0.65 m` or AABB IoU `> 0.18`) + semantic agreement (`same_label` or OpenCLIP cosine `>= 0.76`) triggers **ghost-duplicate merging**.
3. Spatial relation edges (`near`, `above`) are rebuilt for downstream relational queries (`"monitor near keyboard"`).

Verified results (`docs/reports/semantic_reanchoring/summary.md`):

| Sequence | Objects (No Loop) | Objects (Re-Anchored) | Loop Events | Merged Duplicates | Mean Re-Anchor Latency | Mean Shift | Max Shift | Spatial Edges |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fr1_desk` | 24 | 12 | 10 | **24** | **4.03 ms** | 4.18 cm | 14.66 cm | 47 |
| `fr1_room` | 56 | 31 | 15 | **41** | **10.65 ms** | 7.29 cm | 154.55 cm | 145 |

On `fr1_room`, dynamic re-anchoring merged **41** drift-induced duplicate instances and shifted drifted object centroids by up to **154.55 cm** in **`10.65 ms`** on CPU.

---

## 5. Closed-Loop Habitat-Sim ReplicaCAD Active ObjectNav & Systems Notes

We benchmark 5 conditions across 15 episodes (`apt_0`–`apt_4`, 3 targets/scene, `geodesic_dist_m` in `[2.0, 6.2] m`, `max_steps=120`) in `benchmarks/run_habitat_objectnav.py`. Corrupted runs inject reproducible motion blur (`p=0.55`, kernel size 7/11/15), gamma/exposure flicker (`p=0.50`, `γ ∈ [0.55, 1.85]`), distance-proportional depth Gaussian noise (`σ = 0.025·d`), and 8% random depth dropouts via `SensorCorruptor`.

| Method & Sensor Condition | Episodes | Success Rate (SR) | SPL | Mean SLAM ATE (m) | Mean Coverage ($m^2$) | Mean Steps |
|---|---:|---:|---:|---:|---:|---:|
| GT-Oracle (Clean) | 15 | **46.7%** | **0.456** | 0.0000 | 28.37 | 37.0 |
| VO-PnP (Clean) | 15 | **53.3%** | **0.452** | 0.1542 | 34.91 | 51.5 |
| Embodied-SG-SLAM (Clean) | 15 | **46.7%** | **0.456** | **0.0573** | 29.38 | 41.0 |
| VO-PnP (Corrupted) | 15 | **26.7%** | **0.195** | 0.4292 | 35.57 | 63.8 |
| **Embodied-SG-SLAM (Corrupted)** | 15 | **46.7%** | **0.375** | **0.3669** | 29.93 | 52.3 |

### Critical Engineering & Runtime Stability Findings
1. **Shared-Library Symbol Resolution (`libcublas.so.12`)**: PyTorch `2.6.0+cu124` bundles an older `libcublas.so.12` lacking `cublasSetEnvironmentMode` required by conda `libcusolver.so.11` / Ceres. Resolved permanently by importing `_slam_cpp` before `torch` in `src/embodied_sg_slam/__init__.py` and exporting `LD_PRELOAD=$CONDA_PREFIX/lib/libcublas.so.12` in `scripts/env.sh`.
2. **Habitat EGL + PyTorch CPU OpenMP Isolation**: Running Habitat-Sim headless EGL in the same process as multi-threaded CPU YOLO-World (`OMP_NUM_THREADS=16`) causes a segmentation fault inside `MaxSigmoidAttnBlock.forward`. Pinning `OMP/MKL/OPENBLAS_NUM_THREADS=1`, `torch.set_num_threads(1)`, and `cv2.setNumThreads(0)` prior to importing extension modules completely eliminates the crash while preserving fast throughput (`~2–15 s/episode` after tuning Habitat keyframe cadence to `keyframe_trans_m=0.45 m`, `keyframe_rot_deg=26.0°`).
3. **PnP Numerical Degeneracy Guard Under Severe Corruption**: Under strong motion blur and depth dropout, `cv2.solvePnPRansac` (`SOLVEPNP_EPNP`) can return non-finite or overflowing translations (`> 1e155`), bypassing naive `np.linalg.norm(...) > 1.2` comparisons (`NaN > 1.2 == False`). Enforcing `np.all(np.isfinite(...))` + entrywise bounds (`<= 2.0 m` relative, `<= 1e4 m` global) in `slam/frontend.py` prevents pose explosion across all 75 rollouts.
4. **ReplicaCAD `headless_nobullet` Object Metadata**: Because `habitat-sim` without Bullet physics returns `None` for `get_object_by_id` / `get_object_by_handle`, `ReplicaCADEnv.get_gt_objects_hab()` parses `RigidObjectManager.get_objects_info()` CSV metadata directly and accounts for Habitat-Sim camera coordinates (`T_w_cv = T_w_hab @ diag(1, -1, -1, 1)`).
