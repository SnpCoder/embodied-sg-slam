#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "icp_solver.hpp"
#include "local_ba_solver.hpp"
#include "se3_math.hpp"

namespace py = pybind11;
using namespace embodied_slam;

namespace {

py::array_t<float> py_estimate_normals_depth(
    py::array_t<float, py::array::c_style | py::array::forcecast> depth_m,
    double fx,
    double fy,
    double cx,
    double cy,
    float min_depth,
    float max_depth
) {
    auto buf = depth_m.request();
    if (buf.ndim != 2) {
        throw std::runtime_error("depth_m must be 2D (H, W)");
    }
    const int h = static_cast<int>(buf.shape[0]);
    const int w = static_cast<int>(buf.shape[1]);
    py::array_t<float> out({h, w, 3});
    auto out_buf = out.request();
    estimate_normals_depth(
        static_cast<const float*>(buf.ptr),
        h,
        w,
        fx,
        fy,
        cx,
        cy,
        min_depth,
        max_depth,
        static_cast<float*>(out_buf.ptr)
    );
    return out;
}

py::tuple py_refine_pose_icp(
    const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& pts_src,
    const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& pts_dst,
    const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& normals_dst,
    const Eigen::Matrix4d& T_init,
    int max_iters,
    double max_corr_dist,
    double huber_delta
) {
    ICPResult res = refine_pose_icp(pts_src, pts_dst, normals_dst, T_init, max_iters, max_corr_dist, huber_delta);
    return py::make_tuple(res.T_refined, res.inlier_ratio, res.rmse_m, res.elapsed_ms);
}

py::tuple py_solve_local_ba(
    const std::vector<Eigen::Matrix4d>& poses_cw,
    const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& points_w,
    const std::vector<std::tuple<int, int, double, double>>& obs_tuples,
    double fx,
    double fy,
    double cx,
    double cy,
    const std::vector<int>& fixed_pose_indices,
    int max_iters,
    double huber_px,
    double pose_prior_weight
) {
    std::vector<BAObservation> obs;
    obs.reserve(obs_tuples.size());
    for (const auto& t : obs_tuples) {
        obs.push_back({std::get<0>(t), std::get<1>(t), std::get<2>(t), std::get<3>(t)});
    }
    BAResult res = solve_local_ba(poses_cw, points_w, obs, fx, fy, cx, cy, fixed_pose_indices, max_iters, huber_px, pose_prior_weight);
    return py::make_tuple(res.poses_cw, res.points_w, res.init_rmse_px, res.final_rmse_px, res.elapsed_ms);
}

}  // namespace

PYBIND11_MODULE(_slam_cpp, m) {
    m.doc() = "C++17 / Eigen / Ceres accelerated geometric SLAM kernels";

    m.def("so3_exp", &so3_exp, py::arg("phi"));
    m.def("so3_log", &so3_log, py::arg("R"));
    m.def("se3_exp", &se3_exp, py::arg("xi"));
    m.def("se3_log", &se3_log, py::arg("T"));
    m.def("project_jacobian_se3", &project_jacobian_se3, py::arg("p_cam"), py::arg("fx"), py::arg("fy"));

    m.def(
        "estimate_normals_depth",
        &py_estimate_normals_depth,
        py::arg("depth_m"),
        py::arg("fx"),
        py::arg("fy"),
        py::arg("cx"),
        py::arg("cy"),
        py::arg("min_depth") = 0.25f,
        py::arg("max_depth") = 5.0f
    );

    m.def(
        "refine_pose_icp",
        &py_refine_pose_icp,
        py::arg("pts_src"),
        py::arg("pts_dst"),
        py::arg("normals_dst"),
        py::arg("T_init"),
        py::arg("max_iters") = 20,
        py::arg("max_corr_dist") = 0.08,
        py::arg("huber_delta") = 0.02
    );

    m.def(
        "solve_local_ba",
        &py_solve_local_ba,
        py::arg("poses_cw"),
        py::arg("points_w"),
        py::arg("observations"),
        py::arg("fx"),
        py::arg("fy"),
        py::arg("cx"),
        py::arg("cy"),
        py::arg("fixed_pose_indices"),
        py::arg("max_iters") = 15,
        py::arg("huber_px") = 2.0,
        py::arg("pose_prior_weight") = 0.0
    );
}
