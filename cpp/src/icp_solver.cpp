#include "icp_solver.hpp"
#include "se3_math.hpp"

#include <Eigen/Cholesky>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace embodied_slam {

namespace {

struct VoxelKey {
    int64_t x, y, z;
    bool operator==(const VoxelKey& o) const {
        return x == o.x && y == o.y && z == o.z;
    }
};

struct VoxelHash {
    size_t operator()(const VoxelKey& k) const {
        uint64_t h = static_cast<uint64_t>(k.x) * 73856093ULL
                   ^ static_cast<uint64_t>(k.y) * 19349663ULL
                   ^ static_cast<uint64_t>(k.z) * 83492791ULL;
        return static_cast<size_t>(h);
    }
};

inline VoxelKey to_voxel(const Eigen::Vector3d& p, double inv_cell) {
    return {
        static_cast<int64_t>(std::floor(p.x() * inv_cell)),
        static_cast<int64_t>(std::floor(p.y() * inv_cell)),
        static_cast<int64_t>(std::floor(p.z() * inv_cell)),
    };
}

}  // namespace

void estimate_normals_depth(
    const float* depth_m,
    int height,
    int width,
    double fx,
    double fy,
    double cx,
    double cy,
    float min_depth,
    float max_depth,
    float* normals_out
) {
    std::fill(normals_out, normals_out + static_cast<size_t>(height) * width * 3, 0.0f);

    auto backproject = [&](int r, int c, Eigen::Vector3f& p) -> bool {
        const float d = depth_m[r * width + c];
        if (!std::isfinite(d) || d < min_depth || d > max_depth) {
            return false;
        }
        p.x() = static_cast<float>((c - cx) / fx) * d;
        p.y() = static_cast<float>((r - cy) / fy) * d;
        p.z() = d;
        return true;
    };

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int r = 1; r < height - 1; ++r) {
        for (int c = 1; c < width - 1; ++c) {
            Eigen::Vector3f p0, pr, pd;
            if (!backproject(r, c, p0) || !backproject(r, c + 1, pr) || !backproject(r + 1, c, pd)) {
                continue;
            }
            const Eigen::Vector3f dx = pr - p0;
            const Eigen::Vector3f dy = pd - p0;
            if (dx.norm() > 0.15f || dy.norm() > 0.15f) {
                continue;
            }
            Eigen::Vector3f n = dy.cross(dx);
            const float n_norm = n.norm();
            if (n_norm < 1e-6f) {
                continue;
            }
            n /= n_norm;
            // Orient normal toward camera origin (0, 0, 0)
            if (n.dot(-p0) < 0.0f) {
                n = -n;
            }
            const size_t idx = (static_cast<size_t>(r) * width + c) * 3;
            normals_out[idx + 0] = n.x();
            normals_out[idx + 1] = n.y();
            normals_out[idx + 2] = n.z();
        }
    }
}

ICPResult refine_pose_icp(
    const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& pts_src,
    const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& pts_dst,
    const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& normals_dst,
    const Eigen::Matrix4d& T_init,
    int max_iters,
    double max_corr_dist,
    double huber_delta
) {
    const auto t0 = std::chrono::steady_clock::now();
    const int n_src = static_cast<int>(pts_src.rows());
    const int n_dst = static_cast<int>(pts_dst.rows());

    if (n_src < 15 || n_dst < 15) {
        return {T_init, 0.0, 0.0, 0, 0.0};
    }

    // Build spatial hash grid on destination cloud for O(1) nearest neighbor lookup
    const double cell_size = std::max(max_corr_dist, 0.02);
    const double inv_cell = 1.0 / cell_size;
    const double max_dist2 = max_corr_dist * max_corr_dist;

    std::unordered_map<VoxelKey, std::vector<int>, VoxelHash> grid;
    grid.reserve(static_cast<size_t>(n_dst) * 2);
    for (int j = 0; j < n_dst; ++j) {
        if (normals_dst.row(j).squaredNorm() < 0.25) {
            continue;
        }
        grid[to_voxel(pts_dst.row(j).transpose(), inv_cell)].push_back(j);
    }

    Eigen::Matrix4d T = T_init;
    double last_rmse = 0.0;
    double last_inlier_ratio = 0.0;
    int iters_run = 0;

    for (int it = 0; it < max_iters; ++it) {
        iters_run = it + 1;
        const Eigen::Matrix3d R = T.block<3, 3>(0, 0);
        const Eigen::Vector3d t = T.block<3, 1>(0, 3);

        Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
        Eigen::Matrix<double, 6, 1> b = Eigen::Matrix<double, 6, 1>::Zero();
        double sum_sq = 0.0;
        int n_inliers = 0;

#ifdef _OPENMP
#pragma omp parallel
#endif
        {
            Eigen::Matrix<double, 6, 6> H_loc = Eigen::Matrix<double, 6, 6>::Zero();
            Eigen::Matrix<double, 6, 1> b_loc = Eigen::Matrix<double, 6, 1>::Zero();
            double sq_loc = 0.0;
            int cnt_loc = 0;

#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
            for (int i = 0; i < n_src; ++i) {
                const Eigen::Vector3d p = R * pts_src.row(i).transpose() + t;
                const VoxelKey base = to_voxel(p, inv_cell);

                int best_j = -1;
                double best_d2 = max_dist2;
                for (int dx = -1; dx <= 1; ++dx) {
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dz = -1; dz <= 1; ++dz) {
                            auto it_cell = grid.find({base.x + dx, base.y + dy, base.z + dz});
                            if (it_cell == grid.end()) continue;
                            for (int j : it_cell->second) {
                                const double d2 = (p - pts_dst.row(j).transpose()).squaredNorm();
                                if (d2 < best_d2) {
                                    best_d2 = d2;
                                    best_j = j;
                                }
                            }
                        }
                    }
                }
                if (best_j < 0) continue;

                const Eigen::Vector3d q = pts_dst.row(best_j).transpose();
                const Eigen::Vector3d n = normals_dst.row(best_j).transpose();
                const double r = n.dot(p - q);
                const double abs_r = std::abs(r);
                const double w = (abs_r <= huber_delta) ? 1.0 : (huber_delta / abs_r);

                // Left perturbation: p' = p + delta_rho - hat(p) * delta_phi
                // d(n^T (p' - q))/d(delta_xi) = [n^T, (p x n)^T]
                Eigen::Matrix<double, 6, 1> J;
                J.head<3>() = n;
                J.tail<3>() = p.cross(n);

                H_loc.noalias() += w * (J * J.transpose());
                b_loc.noalias() -= w * r * J;
                sq_loc += r * r;
                cnt_loc += 1;
            }

#ifdef _OPENMP
#pragma omp critical
#endif
            {
                H += H_loc;
                b += b_loc;
                sum_sq += sq_loc;
                n_inliers += cnt_loc;
            }
        }

        if (n_inliers < 15) {
            break;
        }
        last_inlier_ratio = static_cast<double>(n_inliers) / static_cast<double>(n_src);
        last_rmse = std::sqrt(sum_sq / static_cast<double>(n_inliers));

        // Levenberg-Marquardt proportional damping prevents degenerate planar sliding
        for (int d = 0; d < 6; ++d) {
            H(d, d) += 5e-3 * std::max(H(d, d), 1.0);
        }
        const Eigen::Matrix<double, 6, 1> dxi = H.ldlt().solve(b);
        if (!dxi.allFinite()) {
            break;
        }
        T = se3_exp(dxi) * T;
        if (dxi.head<3>().norm() < 1e-4 && dxi.tail<3>().norm() < 1e-4) {
            break;
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return {T, last_inlier_ratio, last_rmse, iters_run, elapsed_ms};
}

}  // namespace embodied_slam
