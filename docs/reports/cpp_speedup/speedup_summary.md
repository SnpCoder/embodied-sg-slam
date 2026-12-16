# C++17 (Eigen / Ceres `SPARSE_SCHUR`) vs Pure Python Speedup Benchmark

| Kernel | Problem Size | Python (NumPy/SciPy) | C++17 (Eigen/Ceres) | Speedup | Accuracy Check |
|---|---|---:|---:|---:|---|
| **Point-to-Plane ICP** | 3971 pts/frame (25 pairs) | 30.97 ms | **6.10 ms** | **5.1x** | Mean Δt = 0.192 mm |
| **Sliding-Window Local BA** | 8 KFs, 75 pts, 182 obs | 790.32 ms | **5.28 ms** | **149.6x** | RMSE: Py 10.918 px vs C++ 2.661 px |
