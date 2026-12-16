#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>

namespace embodied_slam {

inline Eigen::Matrix3d hat(const Eigen::Vector3d& v) {
    Eigen::Matrix3d m;
    m << 0.0, -v.z(), v.y(),
         v.z(), 0.0, -v.x(),
        -v.y(), v.x(), 0.0;
    return m;
}

inline Eigen::Vector3d vee(const Eigen::Matrix3d& m) {
    return Eigen::Vector3d(m(2, 1), m(0, 2), m(1, 0));
}

inline Eigen::Matrix3d so3_exp(const Eigen::Vector3d& phi) {
    const double theta = phi.norm();
    const Eigen::Matrix3d K = hat(phi);
    if (theta < 1e-7) {
        return Eigen::Matrix3d::Identity() + K + 0.5 * K * K;
    }
    const double inv_t = 1.0 / theta;
    const double inv_t2 = inv_t * inv_t;
    return Eigen::Matrix3d::Identity()
         + (std::sin(theta) * inv_t) * K
         + ((1.0 - std::cos(theta)) * inv_t2) * (K * K);
}

inline Eigen::Matrix3d so3_left_jacobian(const Eigen::Vector3d& phi) {
    const double theta = phi.norm();
    const Eigen::Matrix3d K = hat(phi);
    if (theta < 1e-7) {
        return Eigen::Matrix3d::Identity() + 0.5 * K + (1.0 / 6.0) * K * K;
    }
    const double t2 = theta * theta;
    const double t3 = t2 * theta;
    return Eigen::Matrix3d::Identity()
         + ((1.0 - std::cos(theta)) / t2) * K
         + ((theta - std::sin(theta)) / t3) * (K * K);
}

inline Eigen::Matrix3d so3_left_jacobian_inv(const Eigen::Vector3d& phi) {
    const double theta = phi.norm();
    const Eigen::Matrix3d K = hat(phi);
    if (theta < 1e-7) {
        return Eigen::Matrix3d::Identity() - 0.5 * K + (1.0 / 12.0) * K * K;
    }
    const double half_t = 0.5 * theta;
    const double cot_half = std::cos(half_t) / std::sin(half_t);
    const double coeff = (1.0 - half_t * cot_half) / (theta * theta);
    return Eigen::Matrix3d::Identity() - 0.5 * K + coeff * (K * K);
}

inline Eigen::Vector3d so3_log(const Eigen::Matrix3d& R) {
    const double cos_theta = std::clamp(0.5 * (R.trace() - 1.0), -1.0, 1.0);
    const double theta = std::acos(cos_theta);
    if (theta < 1e-7) {
        return 0.5 * vee(R - R.transpose());
    }
    if (M_PI - theta < 1e-4) {
        Eigen::AngleAxisd aa(R);
        return aa.angle() * aa.axis();
    }
    return (theta / (2.0 * std::sin(theta))) * vee(R - R.transpose());
}

/**
 * SE(3) exponential map.
 * Tangent convention: xi = [rho(3), phi(3)]^T in R^6,
 * where R = Exp(phi) and t = J_l(phi) * rho.
 */
inline Eigen::Matrix4d se3_exp(const Eigen::Matrix<double, 6, 1>& xi) {
    const Eigen::Vector3d rho = xi.head<3>();
    const Eigen::Vector3d phi = xi.tail<3>();
    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
    T.block<3, 3>(0, 0) = so3_exp(phi);
    T.block<3, 1>(0, 3) = so3_left_jacobian(phi) * rho;
    return T;
}

inline Eigen::Matrix<double, 6, 1> se3_log(const Eigen::Matrix4d& T) {
    const Eigen::Matrix3d R = T.block<3, 3>(0, 0);
    const Eigen::Vector3d t = T.block<3, 1>(0, 3);
    const Eigen::Vector3d phi = so3_log(R);
    const Eigen::Vector3d rho = so3_left_jacobian_inv(phi) * t;
    Eigen::Matrix<double, 6, 1> xi;
    xi.head<3>() = rho;
    xi.tail<3>() = phi;
    return xi;
}

/**
 * Analytic 2x3 pinhole projection Jacobian d(u, v) / d(p_cam).
 */
inline Eigen::Matrix<double, 2, 3> project_jacobian_point(
    const Eigen::Vector3d& p_cam, double fx, double fy
) {
    const double z = std::max(p_cam.z(), 1e-6);
    const double inv_z = 1.0 / z;
    const double inv_z2 = inv_z * inv_z;
    Eigen::Matrix<double, 2, 3> J;
    J << fx * inv_z, 0.0, -fx * p_cam.x() * inv_z2,
         0.0, fy * inv_z, -fy * p_cam.y() * inv_z2;
    return J;
}

/**
 * Analytic 2x6 pinhole projection Jacobian d(u, v) / d(delta_xi)
 * w.r.t. left perturbation T' = se3_exp(delta_xi) * T, with delta_xi = [rho(3), phi(3)].
 */
inline Eigen::Matrix<double, 2, 6> project_jacobian_se3(
    const Eigen::Vector3d& p_cam, double fx, double fy
) {
    const double x = p_cam.x();
    const double y = p_cam.y();
    const double z = std::max(p_cam.z(), 1e-6);
    const double inv_z = 1.0 / z;
    const double inv_z2 = inv_z * inv_z;

    Eigen::Matrix<double, 2, 6> J;
    // d(pi)/d(rho)
    J(0, 0) = fx * inv_z;
    J(0, 1) = 0.0;
    J(0, 2) = -fx * x * inv_z2;
    J(1, 0) = 0.0;
    J(1, 1) = fy * inv_z;
    J(1, 2) = -fy * y * inv_z2;

    // d(pi)/d(phi) = d(pi)/d(p) * (-hat(p))
    J(0, 3) = -fx * x * y * inv_z2;
    J(0, 4) = fx * (1.0 + x * x * inv_z2);
    J(0, 5) = -fx * y * inv_z;
    J(1, 3) = -fy * (1.0 + y * y * inv_z2);
    J(1, 4) = fy * x * y * inv_z2;
    J(1, 5) = fy * x * inv_z;
    return J;
}

}  // namespace embodied_slam
