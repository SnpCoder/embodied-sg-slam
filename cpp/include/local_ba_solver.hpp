#pragma once

#include <Eigen/Core>
#include <vector>

namespace embodied_slam {

struct BAObservation {
    int pose_idx;
    int point_idx;
    double u;
    double v;
};

struct BAResult {
    std::vector<Eigen::Matrix4d> poses_cw;
    Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor> points_w;
    double init_rmse_px;
    double final_rmse_px;
    double elapsed_ms;
};

/**
 * Ceres SPARSE_SCHUR Local Bundle Adjustment with hand-derived analytic se(3) Jacobians.
 * Optimizes poses T_cw (camera-from-world) and 3D world landmarks P_w minimizing Huber-weighted
 * reprojection error.
 */
BAResult solve_local_ba(
    const std::vector<Eigen::Matrix4d>& poses_cw_init,
    const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& points_w_init,
    const std::vector<BAObservation>& observations,
    double fx,
    double fy,
    double cx,
    double cy,
    const std::vector<int>& fixed_pose_indices,
    int max_iters = 15,
    double huber_px = 2.0,
    double pose_prior_weight = 0.0
);

}  // namespace embodied_slam
