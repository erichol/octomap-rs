#!/usr/bin/env bash
# One-time preparation script for running clean ETH ASL / RSL / Newer College / ROS 2 MCAP benchmarks.
# Does NOT run the benchmark — run `bench_mcap.py` afterward when your machine is idle.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

echo "[1/3] Building native Rust bench_mcap_rs (--release)..."
cargo build --release --example bench_mcap_rs

echo "[2/3] Building native C++ OctoMap 1.10 bench_mcap_cpp (-O3)..."
OCTOMAP_CPP_DIR="${OCTOMAP_CPP_DIR:-/tmp/octomap-cpp}"
if [ ! -d "$OCTOMAP_CPP_DIR/octomap" ]; then
    echo "Cloning upstream OctoMap v1.10.0 into $OCTOMAP_CPP_DIR..."
    git clone --depth 1 --branch v1.10.0 https://github.com/OctoMap/octomap.git "$OCTOMAP_CPP_DIR"
fi
cmake -S verification/golden-master -B verification/golden-master/build \
    -DOCTOMAP_CPP_DIR="$OCTOMAP_CPP_DIR"
cmake --build verification/golden-master/build --target bench_mcap_cpp -j

echo "[3/3] Checking Python mcap reader..."
PY="${ROOT}/.venv/bin/python"
if [ ! -x "$PY" ]; then
    PY="python3"
fi
if ! "$PY" -c "import mcap" 2>/dev/null; then
    echo "Installing lightweight `mcap` package..."
    if command -v uv >/dev/null 2>&1 && [ -x "${ROOT}/.venv/bin/python" ]; then
        uv pip install --python "${ROOT}/.venv/bin/python" mcap
    else
        "$PY" -m pip install mcap
    fi
fi

cat <<'EOF'

Ready! When your machine is idle, run on any ETH ASL / RSL / Newer College / ROS 2 dataset:

  # Option A: ROS 2 .mcap recording (e.g. ETH RSL ANYmal / GrandTour / Hilti / Newer College MCAP)
  .venv/bin/python benchmarks/python/bench_mcap.py \
      --mcap /path/to/sequence.mcap \
      --res 0.05 --max-range 30.0 --frames 200 \
      --md-out /tmp/eth_mcap_table.md

  # Option B: ETH / Oxford Newer College .pcd scans + gt_poses.csv
  .venv/bin/python benchmarks/python/bench_mcap.py \
      --pcd-dir /path/to/newer_college/scans \
      --poses /path/to/newer_college/gt_poses.csv \
      --res 0.05 --max-range 30.0 --frames 200 \
      --md-out /tmp/newer_college_table.md

Public dataset links:
  - ETH RSL GrandTour / ANYmal (MCAP / ROS 2): https://grand-tour.leggedrobotics.com
  - Newer College 2020/2021 (Ouster OS1-64 / OS0-128, .pcd + gt_poses.csv): https://ori-drs.github.io/newer-college-dataset/
  - ETH ASL Datasets (ROS bags / point clouds): https://projects.asl.ethz.ch/datasets/
EOF
