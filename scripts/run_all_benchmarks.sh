#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/xianchangdeng/workspace/embodied-ai/embodied-sg-slam"
source "$PROJECT_ROOT/scripts/env.sh"

cd "$PROJECT_ROOT"
pytest -v tests/
python benchmarks/bench_cpp_speedup.py
python benchmarks/run_tum_ablation.py
python benchmarks/eval_reanchoring.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/run_habitat_objectnav.py
python benchmarks/plot_figures.py
