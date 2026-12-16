#include "local_ba_solver.hpp"
#include "se3_math.hpp"

#include <ceres/ceres.h>
#include <chrono>
#include <cmath>
#include <unordered_set>

namespace embodied_slam {

namespace {

/**
 * Analytic Ceres cost function over 6D pose delta [rho(3), phi(3)] and 3D point P_w.
 * Parameterization:
 *   R_cw(phi) = so3_exp(phi) * R_0
 *   t_cw(rho, phi) = so3_exp(phi) * t_0 + rho
 * This makes analytic Jacobians exact at arbitrary optimization iterates (rho, phi != 0):
 *   p_cam = so3_exp(phi) * (R_0 * P_w + t_0) + rho = Exp(phi) * p_0 + rho
 *   d(p_cam)/d(rho) = I_3
 *   d(p_cam)/d(phi) = -hat(Exp(phi) * p_0) * J_l(phi)
 *   d(p_cam)/d(P_w) = Exp(phi) * R_0
 */
class ReprojectionCostSE3 : public ceres::SizedCostFunction<2, 6, 3> {
public:
    ReprojectionCostSE3(
        const Eigen::Matrix4d& T_cw_base,
        double u_obs,
        double v_obs,
        double fx,
        double fy,
        double cx,
        double cy
    )
        : R0_(T_cw_base.block<3, 3>(0, 0)),
          t0_(T_cw_base.block<3, 1>(0, 3)),
          u_obs_(u_obs),
          v_obs_(v_obs),
          fx_(fx),
          fy_(fy),
          cx_(cx),
          cy_(cy) {}

    bool Evaluate(
        double const* const* parameters,
        double* residuals,
        double** jacobians
    ) const override {
        const Eigen::Map<const Eigen::Vector3d> rho(parameters[0]);
        const Eigen::Map<const Eigen::Vector3d> phi(parameters[0] + 3);
        const Eigen::Map<const Eigen::Vector3d> P_w(parameters[1]);

        const Eigen::Matrix3d dR = so3_exp(phi);
        const Eigen::Vector3d p0 = R0_ * P_w + t0_;
        const Eigen::Vector3d rot_p0 = dR * p0;
        const Eigen::Vector3d p_cam = rot_p0 + rho;

        // Guard against behind-camera degeneracy
        const double z = (p_cam.z() > 1e-4) ? p_cam.z() : 1e-4;
        const double inv_z = 1.0 / z;
        const double u_pred = fx_ * p_cam.x() * inv_z + cx_;
        const double v_pred = fy_ * p_cam.y() * inv_z + cy_;

        residuals[0] = u_pred - u_obs_;
        residuals[1] = v_pred - v_obs_;

        if (jacobians != nullptr) {
            const Eigen::Matrix<double, 2, 3> J_proj = project_jacobian_point(
                Eigen::Vector3d(p_cam.x(), p_cam.y(), z), fx_, fy_
            );
            if (jacobians[0] != nullptr) {
                Eigen::Map<Eigen::Matrix<double, 2, 6, Eigen::RowMajor>> J_pose(jacobians[0]);
                const Eigen::Matrix3d Jl = so3_left_jacobian(phi);
                J_pose.block<2, 3>(0, 0) = J_proj;
                J_pose.block<2, 3>(0, 3) = J_proj * (-hat(rot_p0) * Jl);
            }
            if (jacobians[1] != nullptr) {
                Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> J_pt(jacobians[1]);
                J_pt = J_proj * (dR * R0_);
            }
        }
        return true;
    }

private:
    Eigen::Matrix3d R0_;
    Eigen::Vector3d t0_;
    double u_obs_, v_obs_, fx_, fy_, cx_, cy_;
};

/**
 * Analytic pose-prior regularizer on [rho(3), phi(3)] keeping metric scale anchored
 * to the RGB-D PnP/ICP estimate when 2D-only reprojection parallax is small.
 */
class PosePriorCostSE3 : public ceres::SizedCostFunction<6, 6> {
public:
    explicit PosePriorCostSE3(double weight) : weight_(weight) {}

    bool Evaluate(
        double const* const* parameters,
        double* residuals,
        double** jacobians
    ) const override {
        for (int i = 0; i < 6; ++i) {
            residuals[i] = weight_ * parameters[0][i];
        }
        if (jacobians != nullptr && jacobians[0] != nullptr) {
            Eigen::Map<Eigen::Matrix<double, 6, 6, Eigen::RowMajor>> J(jacobians[0]);
            J = weight_ * Eigen::Matrix<double, 6, 6>::Identity();
        }
        return true;
    }

private:
    double weight_;
};

double compute_rmse_px(
    const std::vector<Eigen::Matrix4d>& poses_cw,
    const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& points_w,
    const std::vector<BAObservation>& observations,
    double fx,
    double fy,
    double cx,
    double cy
) {
    if (observations.empty()) return 0.0;
    double sq_sum = 0.0;
    for (const auto& obs : observations) {
        const Eigen::Matrix4d& T = poses_cw[obs.pose_idx];
        const Eigen::Vector3d p_cam =
            T.block<3, 3>(0, 0) * points_w.row(obs.point_idx).transpose() + T.block<3, 1>(0, 3);
        const double z = std::max(p_cam.z(), 1e-4);
        const double du = (fx * p_cam.x() / z + cx) - obs.u;
        const double dv = (fy * p_cam.y() / z + cy) - obs.v;
        sq_sum += du * du + dv * dv;
    }
    return std::sqrt(sq_sum / static_cast<double>(observations.size()));
}

}  // namespace

BAResult solve_local_ba(
    const std::vector<Eigen::Matrix4d>& poses_cw_init,
    const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& points_w_init,
    const std::vector<BAObservation>& observations,
    double fx,
    double fy,
    double cx,
    double cy,
    const std::vector<int>& fixed_pose_indices,
    int max_iters,
    double huber_px,
    double pose_prior_weight
) {
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<Eigen::Matrix4d> poses = poses_cw_init;
    Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor> points = points_w_init;
    const double init_rmse = compute_rmse_px(poses, points, observations, fx, fy, cx, cy);

    if (observations.empty() || poses.empty() || points.rows() == 0) {
        return {poses, points, init_rmse, init_rmse, 0.0};
    }

    const int n_poses = static_cast<int>(poses.size());
    const int n_points = static_cast<int>(points.rows());
    std::vector<std::array<double, 6>> pose_deltas(n_poses, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
    std::vector<std::array<double, 3>> point_vars(n_points);
    for (int j = 0; j < n_points; ++j) {
        point_vars[j] = {points(j, 0), points(j, 1), points(j, 2)};
    }

    ceres::Problem problem;
    for (int i = 0; i < n_poses; ++i) {
        problem.AddParameterBlock(pose_deltas[i].data(), 6);
    }
    for (int idx : fixed_pose_indices) {
        if (idx >= 0 && idx < n_poses) {
            problem.SetParameterBlockConstant(pose_deltas[idx].data());
        }
    }
    if (pose_prior_weight > 0.0) {
        std::unordered_set<int> fixed_set(fixed_pose_indices.begin(), fixed_pose_indices.end());
        for (int i = 0; i < n_poses; ++i) {
            if (fixed_set.count(i) == 0) {
                problem.AddResidualBlock(new PosePriorCostSE3(pose_prior_weight), nullptr, pose_deltas[i].data());
            }
        }
    }

    std::unordered_set<int> used_points;
    used_points.reserve(observations.size());
    for (const auto& obs : observations) {
        if (obs.pose_idx < 0 || obs.pose_idx >= n_poses || obs.point_idx < 0 || obs.point_idx >= n_points) {
            continue;
        }
        auto* cost = new ReprojectionCostSE3(
            poses[obs.pose_idx], obs.u, obs.v, fx, fy, cx, cy
        );
        auto* loss = (huber_px > 0.0) ? new ceres::HuberLoss(huber_px) : nullptr;
        problem.AddResidualBlock(cost, loss, pose_deltas[obs.pose_idx].data(), point_vars[obs.point_idx].data());
        used_points.insert(obs.point_idx);
    }

    ceres::Solver::Options options;
    options.linear_solver_type = ceres::SPARSE_SCHUR;
    options.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
    options.max_num_iterations = max_iters;
    options.num_threads = 4;
    options.minimizer_progress_to_stdout = false;

    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);

    for (int i = 0; i < n_poses; ++i) {
        const Eigen::Vector3d rho(pose_deltas[i][0], pose_deltas[i][1], pose_deltas[i][2]);
        const Eigen::Vector3d phi(pose_deltas[i][3], pose_deltas[i][4], pose_deltas[i][5]);
        const Eigen::Matrix3d dR = so3_exp(phi);
        Eigen::Matrix4d T_new = Eigen::Matrix4d::Identity();
        T_new.block<3, 3>(0, 0) = dR * poses[i].block<3, 3>(0, 0);
        T_new.block<3, 1>(0, 3) = dR * poses[i].block<3, 1>(0, 3) + rho;
        poses[i] = T_new;
    }
    for (int j : used_points) {
        points(j, 0) = point_vars[j][0];
        points(j, 1) = point_vars[j][1];
        points(j, 2) = point_vars[j][2];
    }

    const double final_rmse = compute_rmse_px(poses, points, observations, fx, fy, cx, cy);
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return {poses, points, init_rmse, final_rmse, elapsed_ms};
}

}  // namespace embodied_slam
