#!/usr/bin/env bash
set -euo pipefail

export http_proxy="${http_proxy:-http://127.0.0.1:7890}"
export https_proxy="${https_proxy:-http://127.0.0.1:7890}"

if [[ -f "/home/xianchangdeng/anaconda3/etc/profile.d/conda.sh" ]]; then
  source "/home/xianchangdeng/anaconda3/etc/profile.d/conda.sh"
fi

if ! conda env list | awk '{print $1}' | grep -qx "embodied-slam"; then
  echo "=== [1/4] Creating conda env embodied-slam (Python 3.11) ==="
  conda create -y -n embodied-slam python=3.11
fi

if ! conda run -n embodied-slam python -c "import habitat_sim" >/dev/null 2>&1; then
  echo "=== [2/4] Installing Habitat-Sim + C++17 / Eigen / Ceres / pybind11 toolchain ==="
  conda install -y -n embodied-slam -c aihabitat-nightly -c conda-forge \
    habitat-sim withbullet headless \
    ceres-solver eigen pybind11 cmake ninja pkg-config git-lfs
  conda run -n embodied-slam git lfs install --skip-repo
else
  echo "=== [2/4] Conda C++17 + Habitat-Sim core already installed ==="
fi

echo "=== [3/4] Installing PyTorch CUDA + SLAM/3D/Visualization Python stack ==="
conda run -n embodied-slam pip install --upgrade pip
conda run -n embodied-slam pip install \
  torch torchvision --index-url https://download.pytorch.org/whl/cu124
conda run -n embodied-slam pip install \
  "numpy>=2.0,<2.4" scipy opencv-python-headless open3d gtsam evo rerun-sdk \
  matplotlib seaborn pytest tqdm pillow

echo "=== [4/4] Installing Open-Vocabulary VLM stack (Ultralytics, OpenCLIP, timm) ==="
conda run -n embodied-slam pip install \
  "numpy>=2.0,<2.4" ultralytics open-clip-torch timm

echo "=== Verifying unified embodied-slam environment ==="
conda run -n embodied-slam python -c "
import numpy, scipy, cv2, open3d, gtsam, rerun, torch, ultralytics, open_clip, timm, habitat_sim
print('numpy:', numpy.__version__, 'torch:', torch.__version__, 'habitat_sim:', habitat_sim.__version__)
print('ALL_IMPORTS_OK')
"
conda run -n embodied-slam evo_ape --help >/dev/null && echo "EVO_OK"
