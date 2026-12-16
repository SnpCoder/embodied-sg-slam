cmake_minimum_required(VERSION 3.16)
project(embodied_slam_cpp LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CONDA_PREFIX_DIR "$ENV{CONDA_PREFIX}")
if(NOT CONDA_PREFIX_DIR)
  set(CONDA_PREFIX_DIR "/home/xianchangdeng/anaconda3/envs/embodied-slam")
endif()

set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
set(CMAKE_INSTALL_RPATH "${CONDA_PREFIX_DIR}/lib")

find_package(Eigen3 REQUIRED HINTS "${CONDA_PREFIX_DIR}/share/eigen3/cmake" NO_DEFAULT_PATH)
find_package(pybind11 REQUIRED HINTS "${CONDA_PREFIX_DIR}")
find_package(OpenMP)

find_path(CERES_INCLUDE_DIR NAMES ceres/ceres.h HINTS "${CONDA_PREFIX_DIR}/include" NO_DEFAULT_PATH REQUIRED)
find_library(CERES_LIBRARY NAMES ceres HINTS "${CONDA_PREFIX_DIR}/lib" NO_DEFAULT_PATH REQUIRED)
find_library(GLOG_LIBRARY NAMES glog HINTS "${CONDA_PREFIX_DIR}/lib" NO_DEFAULT_PATH)

pybind11_add_module(_slam_cpp
  src/bindings.cpp
  src/icp_solver.cpp
  src/local_ba_solver.cpp
)

target_include_directories(_slam_cpp PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CERES_INCLUDE_DIR}
  "${CONDA_PREFIX_DIR}/include/eigen3"
)

target_link_libraries(_slam_cpp PRIVATE
  Eigen3::Eigen
  ${CERES_LIBRARY}
)

if(GLOG_LIBRARY)
  target_link_libraries(_slam_cpp PRIVATE ${GLOG_LIBRARY})
endif()

if(OpenMP_CXX_FOUND)
  target_link_libraries(_slam_cpp PRIVATE OpenMP::OpenMP_CXX)
endif()

target_compile_definitions(_slam_cpp PRIVATE GLOG_USE_GLOG_EXPORT GLOG_NO_ABBREVIATED_SEVERITIES)
target_compile_options(_slam_cpp PRIVATE -O3 -march=native -Wall -Wextra)
set_target_properties(_slam_cpp PROPERTIES
  BUILD_RPATH "${CONDA_PREFIX_DIR}/lib"
)
