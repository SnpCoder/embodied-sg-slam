#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/xianchangdeng/workspace/embodied-ai/embodied-sg-slam"
source "$PROJECT_ROOT/scripts/env.sh"

DATA_DIR="$PROJECT_ROOT/data/habitat_data"
mkdir -p "$DATA_DIR"

echo "=== Downloading ReplicaCAD + Habitat test scenes into $DATA_DIR ==="
python -m habitat_sim.utils.datasets_download \
  --uids replica_cad_dataset habitat_test_scenes \
  --data-path "$DATA_DIR"

echo "=== Verifying downloaded scene configs ==="
find "$DATA_DIR" -maxdepth 4 -name "*.scene_dataset_config.json" | sort
