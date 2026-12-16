# Embodied-SG-SLAM

**C++17 / Eigen3 / Ceres-Accelerated RGB-D SLAM + Keyframe-Anchored Open-Vocabulary 3D Scene Graph + Closed-Loop Active ObjectNav**

`Embodied-SG-SLAM` is a modular, hardware-free geometric–semantic SLAM and embodied navigation stack that connects **real-time C++17 Lie-algebra pose optimization** with **open-vocabulary 3D scene grounding** and **closed-loop Active SLAM / ObjectNav** inside photorealistic multi-room apartments (**Habitat-Sim ReplicaCAD**).

Under clean sensing, the full SLAM stack matches `GT-Oracle` navigation efficiency while maintaining **`0.0573 m`** ATE RMSE (`2.7×` lower than `VO-PnP`). Under heavy RGB-D sensor corruption (motion blur, exposure flicker, depth noise and dropouts), it boosts closed-loop ObjectNav **Success Rate by +20.0 pp** (`26.7% → 46.7%`) and **SPL by +92.3%** (`0.195 → 0.375`).

---

## System Architecture

```mermaid
flowchart LR
    A["RGB-D Stream (TUM RGB-D / Habitat-Sim)"] --> B["ORB + EPnP Tracking + PnP Finite/Bounds Guard"]
    B --> C["C++17 OpenMP Point-to-Plane ICP (Spatial Hash + Huber IRLS)"]
    C --> D["C++17 Ceres SPARSE_SCHUR Local BA (Analytic SE(3) + PosePriorCostSE3)"]
    D --> E["DINOv2 Loop Closure + GTSAM Pose Graph Optimization"]
    E --> F["Keyframe-Anchored YOLO-World + OpenCLIP 3D Scene Graph"]
    E -->|Loop PGO Update| G["Dynamic Re-Anchoring (4.0-10.7 ms)"]
    G --> F
    F --> H["2D Occupancy + Frontier Exploration + A* Planner"]
    D --> H
    H -->|Discrete Action| A
```

---

## Key Engineering Highlights

1. **C++17 / Eigen3 / Ceres Geometric Core (`_slam_cpp` via `pybind11`)**
   - Hand-derived $\mathfrak{se}(3)$ Lie-algebra left-perturbation parameterization (`xi = [rho(3), phi(3)]`) and exact analytical Jacobians (`ReprojectionCostSE3`, `PosePriorCostSE3`) inside **Ceres `SPARSE_SCHUR`**.
   - **5.1× faster** Point-to-Plane ICP (`30.97 ms → 6.10 ms`) using spatial hashing + OpenMP + proportional LM damping, and **149.6× faster** Sliding-Window Local BA (`790.32 ms → 5.28 ms`) with lower reprojection RMSE (`10.918 px → 2.661 px`).
2. **Verified Multi-Stage TUM RGB-D Accuracy (`evo` $\text{SE}(3)$-Aligned)**
   - Achieves **`0.0255 m`** (`fr1_xyz`), **`0.0593 m`** (`fr1_desk`), and **`0.1084 m`** (`fr1_room`) ATE RMSE—cutting `fr1_room` drift by **74.6%** vs `VO-PnP` (`0.4275 m → 0.1084 m`).
3. **Keyframe-Anchored Open-Vocabulary 3D Scene Graph & Dynamic Re-Anchoring**
   - Stores object observations in their **anchor keyframe camera frame** (`(kf_id, pts_cam)`). When DINOv2 + GTSAM PGO fires, all 3D object centroids, bounding boxes, spatial edges, and ghost-duplicate merges update in **`4.03–10.65 ms`** (`41` ghost duplicates eliminated and up to `154.55 cm` centroid correction on `fr1_room`).
4. **Closed-Loop Active ObjectNav & Sensor Robustness in Habitat-Sim ReplicaCAD**
   - Zero ground-truth pose leakage: agent plans solely from live SLAM occupancy, frontiers, and open-vocabulary 3D scene graph queries (`A near B`, `A on B`, synonym matching, and 2-hit confirmation before grounded stop).
   - Recovers **`100%`** of `GT-Oracle` Success Rate (`46.7%`) even under severe synthetic motion blur, gamma flicker, and depth dropouts.

---

## Verified Benchmark Results

### 1. C++17 (Eigen3 / Ceres `SPARSE_SCHUR`) vs. Pure Python

| Kernel | Problem Size | Python (NumPy/SciPy) | C++17 (Eigen/Ceres) | Speedup | Accuracy Check |
|---|---|---:|---:|---:|---|
| **Point-to-Plane ICP** | 3971 pts/frame (25 pairs) | 30.97 ms | **6.10 ms** | **5.1x** | Mean Δt = 0.192 mm |
| **Sliding-Window Local BA** | 8 KFs, 75 pts, 182 obs | 790.32 ms | **5.28 ms** | **149.6x** | RMSE: Py 10.918 px vs C++ 2.661 px |

![C++17 vs Python Speedup](docs/assets/fig2_cpp_vs_python_speedup.png)

### 2. TUM RGB-D 4-Stage SLAM Ablation (Official `evo` $\text{SE}(3)$ Aligned)

| Sequence | VO-PnP ATE (m) | +ICP ATE (m) | +Local BA ATE (m) | **Full-SLAM (+DINOv2 Loop PGO) ATE (m)** | Loops | Mean FPS |
|---|---:|---:|---:|---:|---:|---:|
| `fr1_xyz` (798 frames) | 0.0450 | 0.0529 | 0.0278 | **0.0255** | 20 | 22.5 |
| `fr1_desk` (595 frames) | 0.0845 | 0.0908 | 0.0686 | **0.0593** | 10 | 16.9 |
| `fr1_room` (1360 frames) | 0.4275 | 0.5355 | 0.4416 | **0.1084** | 15 | 15.8 |

![TUM RGB-D 4-Stage Ablation](docs/assets/fig1_tum_ablation_trajectories.png)

### 3. Open-Vocabulary 3D Scene Graph Dynamic Re-Anchoring

| Sequence | Objects (No Loop) | Objects (Re-Anchored) | Loop Events | Merged Ghost Duplicates | Mean Re-Anchor Latency | Mean Shift | Max Shift | Spatial Edges |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fr1_desk` | 24 | 12 | 10 | **24** | **4.03 ms** | 4.18 cm | 14.66 cm | 47 |
| `fr1_room` | 56 | 31 | 15 | **41** | **10.65 ms** | 7.29 cm | 154.55 cm | 145 |

![3D Scene Graph Re-Anchoring](docs/assets/fig3_semantic_reanchoring.png)

### 4. Closed-Loop Habitat-Sim ReplicaCAD Active ObjectNav (5 Apartments × 3 Targets = 15 Episodes/Condition)

| Method & Sensor Condition | Episodes | Success Rate (SR) | SPL | Mean SLAM ATE (m) | Mean Coverage ($m^2$) | Mean Steps |
|---|---:|---:|---:|---:|---:|---:|
| GT-Oracle (Clean) | 15 | **46.7%** | **0.456** | 0.0000 | 28.37 | 37.0 |
| VO-PnP (Clean) | 15 | **53.3%** | **0.452** | 0.1542 | 34.91 | 51.5 |
| Embodied-SG-SLAM (Clean) | 15 | **46.7%** | **0.456** | **0.0573** | 29.38 | 41.0 |
| VO-PnP (Corrupted) | 15 | **26.7%** | **0.195** | 0.4292 | 35.57 | 63.8 |
| **Embodied-SG-SLAM (Corrupted)** | 15 | **46.7%** | **0.375** | **0.3669** | 29.93 | 52.3 |

*Analysis*: Under clean depth/RGB, `VO-PnP` happened to succeed on 1 additional `apt_4` rollout (53.3% vs 46.7%), yet exhibited nearly **2.7× higher trajectory error** (`0.1542 m` vs `0.0573 m` ATE) and explored more meandering steps (`51.5` vs `41.0`). When realistic motion blur, gamma flicker, and depth noise/dropouts are enabled, `VO-PnP (Corrupted)` collapses to **26.7% SR / 0.195 SPL**, whereas `Embodied-SG-SLAM (Corrupted)` maintains **46.7% SR (+20.0 pp)** and **0.375 SPL (+92.3%)**.

![Habitat Active ObjectNav](docs/assets/fig4_habitat_active_objectnav.png)

---

## Quickstart & Reproduction

### 1. Environment & C++17 Build
```bash
# Install isolated conda environment (embodied-slam, Python 3.11) & compile _slam_cpp
bash scripts/setup_env.sh
source scripts/env.sh

# Rebuild C++17 / Eigen3 / Ceres extension cleanly if needed
cmake -S cpp -B build -G Ninja
cmake --build build -j16
cmake --install build
```

### 2. Unit & Integration Tests
```bash
source scripts/env.sh
pytest -v tests/
```

### 3. Run Benchmarks
```bash
# Individual benchmarks
source scripts/env.sh
python benchmarks/bench_cpp_speedup.py
python benchmarks/run_tum_ablation.py
python benchmarks/eval_reanchoring.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/run_habitat_objectnav.py
python benchmarks/plot_figures.py

# Or run the full pipeline end-to-end
bash scripts/run_all_benchmarks.sh
```

### 4. Inspect Rerun 3D Visualizations
After running `run_tum_ablation.py` and `run_habitat_objectnav.py`, interactive `.rrd` logs are written to `outputs/rerun/`:
- `outputs/rerun/fr1_room_slam.rrd`
- `outputs/rerun/habitat_objectnav_demo.rrd`

---

## Repository Layout

```text
embodied-sg-slam/
├── cpp/                          # C++17 core: SE(3) math, OpenMP ICP, Ceres SPARSE_SCHUR BA, pybind11
├── src/embodied_sg_slam/
│   ├── datasets/                 # Synchronized TUM RGB-D loader
│   ├── slam/                     # Frontend (ORB+PnP+ICP), Backend (Ceres BA + GTSAM PGO), DINOv2 Loop Closure, TSDF
│   ├── semantic/                 # YOLO-World + OpenCLIP 3D detector, keyframe-anchored Scene Graph
│   └── embodied/                 # Habitat ReplicaCAD wrapper, SensorCorruptor, Frontier+A* Planner, ObjectNav runner
├── benchmarks/                   # C++ speedup, TUM ablation, Scene Graph re-anchoring, Habitat ObjectNav, plotting
├── scripts/                      # Environment setup, path/LD_PRELOAD config, full benchmark runner
├── tests/                        # SE(3)/C++ kernel, Scene Graph re-anchoring, and A*/Frontier tests
├── docs/
│   ├── TECHNICAL_REPORT.md       # Deep mathematical & systems engineering report
│   ├── assets/                   # Publication figures (fig1..fig4)
│   └── reports/                  # Archived CSV/JSON/Markdown benchmark results
└── pyproject.toml
```
