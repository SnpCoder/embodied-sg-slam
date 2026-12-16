#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/xianchangdeng/workspace/embodied-ai/embodied-sg-slam"
DATA_DIR="$PROJECT_ROOT/data/tum_rgbd"
mkdir -p "$DATA_DIR"

export http_proxy="${http_proxy:-http://127.0.0.1:7890}"
export https_proxy="${https_proxy:-http://127.0.0.1:7890}"

SEQS=(
  "rgbd_dataset_freiburg1_xyz"
  "rgbd_dataset_freiburg1_desk"
  "rgbd_dataset_freiburg1_room"
)

for seq in "${SEQS[@]}"; do
  if [[ -f "$DATA_DIR/$seq/rgb.txt" && -f "$DATA_DIR/$seq/depth.txt" && -f "$DATA_DIR/$seq/groundtruth.txt" ]]; then
    echo "[SKIP] $seq already present at $DATA_DIR/$seq"
    continue
  fi
  URL="https://cvg.cit.tum.de/rgbd/dataset/freiburg1/${seq}.tgz"
  TGZ="$DATA_DIR/${seq}.tgz"
  echo "=== Downloading $seq ==="
  curl -L --retry 3 -C - -o "$TGZ" "$URL"
  echo "=== Extracting $seq ==="
  tar -xzf "$TGZ" -C "$DATA_DIR"
  rm -f "$TGZ"
done

echo "=== Verifying TUM RGB-D sequences ==="
for seq in "${SEQS[@]}"; do
  d="$DATA_DIR/$seq"
  for req in rgb.txt depth.txt groundtruth.txt; do
    if [[ ! -f "$d/$req" ]]; then
      echo "ERROR: Missing $d/$req" >&2
      exit 1
    fi
  done
  n_rgb=$(ls -1 "$d/rgb" | wc -l)
  n_depth=$(ls -1 "$d/depth" | wc -l)
  echo "Verified $seq: rgb=$n_rgb frames, depth=$n_depth frames"
done
