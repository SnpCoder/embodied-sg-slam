#!/usr/bin/env bash
# Activate the isolated embodied-slam environment and configure paths.

PROJECT_ROOT="/home/xianchangdeng/workspace/embodied-ai/embodied-sg-slam"

if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
elif [[ -f "/home/xianchangdeng/anaconda3/etc/profile.d/conda.sh" ]]; then
  source "/home/xianchangdeng/anaconda3/etc/profile.d/conda.sh"
fi

conda activate embodied-slam

export PROJECT_ROOT
export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}/build:${PYTHONPATH:-}"
if [[ -f "${CONDA_PREFIX:-}/lib/libcublas.so.12" ]]; then
  export LD_PRELOAD="${CONDA_PREFIX}/lib/libcublas.so.12:${LD_PRELOAD:-}"
fi
export http_proxy="${http_proxy:-http://127.0.0.1:7890}"
export https_proxy="${https_proxy:-http://127.0.0.1:7890}"
export __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-16}"
export MAGNUM_LOG="quiet"
export HABITAT_SIM_LOG="quiet"
