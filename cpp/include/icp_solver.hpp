#pragma once

#include <Eigen/Core>

namespace embodied_slam {

struct ICPResult {
    Eigen::Matrix4d T_refined;
    double inlier_ratio;
    double rmse_m;
    int iterations;
    double elapsed_ms;
};

/**
 * Estimate surface normals (H x W x 3, float32) from metric depth image (H x W, float32)
 * using cross products of local finite differences.
 */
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
);

/**
 * Point-to-Plane ICP with Huber IRLS and Lie-algebra se(3) left-perturbation Gauss-Newton.
 * Finds T_dst_src refining T_init such that T_refined * pts_src aligns with (pts_dst, normals_dst).
 */
ICPResult refine_pose_icp(
    const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& pts_src,
    const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& pts_dst,
    const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& normals_dst,
    const Eigen::Matrix4d& T_init,
    int max_iters = 20,
    double max_corr_dist = 0.08,
    double huber_delta = 0.02
);

}  // namespace embodied_slam
