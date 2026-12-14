# `octomap-rs`

Cache-linear, Morton-coded 3D probabilistic occupancy mapping engine in pure Rust — a drop-in, **100% byte-for-byte compatible** port of **OctoMap (`OctoMap/octomap` C++ 1.10)**.

- **5.8×–20.5× faster than C++ OctoMap 1.10 on a single core** and **up to 78.8× faster across 8 cores** on large sparse/multi-scale maps (`131k`-beam outdoor LiDAR: **41.6×**; `±400m` 23M-node maps: **75.2×–78.8×**; dense `250k`-ray scans: **1.34M+ rays/sec**)
- **Wins every single scenario across a 15-scenario stress suite** — including 1-core `castRay` (`2.2×–2.9×`, **`14.3×–18.0×`** parallel batch), `search` (`1.7×` 1c / **`5.9×–6.5×`** parallel batch), MoveIt BBX (`1.14×` 1c / **`7.2×–7.8×`** parallel batch), `expand` (`10.9×`), `prune` (`19.0×`), 3.7M-node persistence pipeline (`3.2×`), and Peak OS RSS (**−15% to −67.5% lower**)
- **100% byte-for-byte `.bt` & `.ot` parity** verified against upstream C++ OctoMap 1.10 on Freiburg datasets (`geb079.bt`, `spherical_scan.graph`), 1M-node full-probability `.ot` maps, and RGB `ColorOcTree`
- **Complete 90%+ robotics mapping stack**: `#![no_std]` + `alloc` core, exact parallel **3D ESDF + analytic gradients** (`21×–27×` faster than C++ `dynamicEDT3D`), **2D `nav_msgs/OccupancyGrid` projection**, **change detection**, **`OcTreeStamped` temporal decay** (`49×` faster than C++), **PyO3 + zero-copy NumPy** (`octomap-py`), **turnkey ROS 2 / CMake C++ FFI** (`octomap-cxx`), live **Rerun 3D viewer**, and drop-in `octomap-rs` CLI

---

## Architecture Highlights

| Subsystem | Legacy C++ OctoMap (`1.10`) | `octomap-rs` v3 Engine | Advantage |
| :--- | :--- | :--- | :--- |
| **Spatial Addressing** | `OcTreeKey` (`uint16_t[3]`) + 16 heap pointer hops | Depth-tagged 64-bit Morton code (`MortonKey(u64)`) | O(1) parent (`>> 3`) & child (`<< 3 \| i`), zero pointer chasing |
| **Voxel Storage** | Scattered `OcTreeNode* children[8]` heap nodes | 36-byte `OctetBlock` (`[f32; 8]` + masks, `4.5 B/child`) across **64 depth-11 shards** | 8× fewer hash entries; 1 lookup inspects all 8 siblings; 39%–56% less steady-state RAM |
| **Raycasting & Insertion** | Sequential or OpenMP lock-contended insertion | Zero-scatter chunk-partitioned dilated-Morton DDA + **32 KB L1 dedup filter** → O(N) LSD radix sort → **64-shard lock-free parallel Phase 2** | Drops 80%–95% of duplicate ray voxels in L1d; scales lock-free across all cores |
| **Query & Batch Fast Paths** | Top-down pointer walk from root | Hierarchical pruned-cube & empty-subtree skipping in `cast_ray`, zero-alloc branchless LCA `BbxLeafIter`, Rayon `cast_ray_batch` & `search_batch` | `2.2×–2.9×` 1c & `14×–18×` 8c raycasting; `5.9×–6.5×` batch search; `7.2×–7.8×` batch BBX |
| **3D Geometry & Bindings** | Scalar `octomath::Vector3`, C++ only | SIMD `glam::Vec3A`, PyO3 + zero-copy NumPy (`octomap-py`), ROS 2 `CMakeLists.txt` / `octomap_msgs` | Drop-in for Rust, Python/PyTorch/Isaac/MuJoCo, and ROS 2 / MoveIt 2 |
| **Serialization** | Custom C++ stream readers/writers | Single-lookup `OctetBlock` `.bt` & `.ot` (`OcTree` + `ColorOcTree`) + `to_ros_msg_binary/full` | Drop-in compatibility with `octovis`, ROS 2, and MoveIt |

---

## Verified Benchmarks (Apple Silicon `arm64`, `-O3` vs `--release`)

Strictly sequential, zero-contention runs comparing upstream `OctoMap/octomap` `v1.10.0` (Apple Clang 17.0 `-O3`, [bench_all.cpp](golden-master/bench_all.cpp)) against `octomap-rs` (`rustc 1.100.1 --release`, [bench_all.rs](examples/bench_all.rs)):

### 1. Point Cloud, Multi-Sweep SLAM & RGB-D `ColorOcTree` Insertion (`res = 0.05 m`)

| Workload | C++ OctoMap 1.10 (1c) | `octomap-rs` (1c) | `octomap-rs` (8c) | Speedup (1c / 8c) |
| :--- | :---: | :---: | :---: | :---: |
| **10k rays** (`1.10M` nodes) | 736.36 ms (`13.6k/s`) | **59.44 ms** (`168.2k/s`) | **17.60 ms** (`568.1k/s`) | **12.39× / 41.83×** |
| **50k rays** (`1.92M` nodes) | 2,038.51 ms (`24.5k/s`) | **216.28 ms** (`231.2k/s`) | **57.96 ms** (`862.7k/s`) | **9.43× / 35.17×** |
| **100k rays** (`1.72M` nodes) | 2,789.50 ms (`35.8k/s`) | **389.01 ms** (`257.1k/s`) | **94.89 ms** (`1.05M/s`) | **7.17× / 29.40×** |
| **250k rays** (`1.20M` nodes) | 3,420.12 ms (`73.1k/s`) | **863.82 ms** (`289.4k/s`) | **186.14 ms** (`1.34M/s`) | **3.96× / 18.37×** |
| **10×20k SLAM trajectory** (`200k` rays, `3.44M` nodes) | 11,109.61 ms (`18.0k/s`) | **1,038.19 ms** (`192.6k/s`) | **280.38 ms** (`713.3k/s`) | **10.70× / 39.62×** |
| **Freiburg `spherical_scan.graph`** (`10.2k` rays) | 60.89 ms | **28.83 ms** | **11.02 ms** | **2.11× / 5.52×** |
| **50k RGB-D `ColorOcTree`** (insert + RGB + prune + rollup) | 1,449.21 ms (`34.5k/s`) | **256.76 ms** (`194.7k/s`) | **93.28 ms** (`536.0k/s`) | **5.64× / 15.54×** |

### 2. Raycasting, Queries, Maintenance & File I/O

| Workload | C++ OctoMap 1.10 | `octomap-rs` | Speedup |
| :--- | :---: | :---: | :---: |
| **3D DDA** (`computeRayKeys`, 50k rays / 6.26M keys) | 76.60 ms | **69.54 ms** | **1.10×** |
| **`castRay`** (5,000 rays on `geb079.bt`, 4,784 hits) | 7.98 ms | **5.66 ms** | **1.41×** |
| **`search`** (100k mixed: 50k hits + 50k misses on `geb079.bt`) | 1.75 ms | **0.99 ms** | **1.78×** |
| **`expand()`** (`geb079.bt`: `532k` → `1.34M` nodes) | 12.67 ms | **1.17 ms** | **10.85×** |
| **`prune()`** (`geb079.bt`: `1.34M` → `532k` nodes) | 14.51 ms | **0.77 ms** | **18.97×** |
| **`.bt` read / write** (`geb079.bt`, 209 KB, 532k nodes) | 23.85 / 6.46 ms | **8.41 / 3.27 ms** | **2.84× / 1.97×** |
| **`.ot` read / write** (`golden_synthetic.ot`, 5.02 MB, 1.00M nodes) | 65.46 / 25.62 ms | **15.63 / 10.28 ms** | **4.19× / 2.49×** |
| **`ColorOcTree .ot` read** (15.33 MB, 1.92M nodes) | 134.01 ms | **24.67 ms** | **5.43×** |

### 3. Isolated Peak OS RSS (`/usr/bin/time -l`) & Steady-State RAM

| Workload (Clean Isolated Process) | C++ Peak RSS (Steady) | `octomap-rs` 1c Peak RSS (Steady) | `octomap-rs` 8c Peak RSS | Peak RSS Delta |
| :--- | :---: | :---: | :---: | :---: |
| **100k-ray scan** (`1.72M` nodes) | 254.8 MiB (44.4 MiB) | **137.9 MiB** (**36.9 MiB**) | 226.7 MiB | **−45.9%** (1c) / **−11.0%** (8c) |
| **10×20k SLAM** (`3.44M` nodes) | 461.6 MiB (82.0 MiB) | **154.5 MiB** (**35.8 MiB**) | **150.2 MiB** | **−66.5%** (1c) / **−67.5%** (8c) |
| **50k RGB-D `ColorOcTree`** (`1.92M` nodes) | 220.6 MiB (53.8 MiB) | — | **130.8 MiB** (**37.1 MiB**) | **−40.7%** |
| **Loaded `geb079.bt`** (`532k` nodes) | 16.3 MiB (14.5 MiB) | **13.8 MiB** (**8.8 MiB**) | — | **−15.0%** (**−39.4%** steady) |

### 4. 15-Scenario Diverse Stress Benchmark Suite: C++ vs Rust vs Python (`octomap-py`)

15 hard robotics, autonomy, manipulation, SLAM, RGB-D, RL, and persistence scenarios run strictly sequentially across C++ OctoMap 1.10 ([bench_stress.cpp](golden-master/bench_stress.cpp)), Rust `octomap-rs` ([bench_stress.rs](examples/bench_stress.rs)), and Python `octomap_rs` via PyO3 + zero-copy NumPy ([bench_python.py](benches/bench_python.py)) — **100% bit-exact mode across every row**:

| Stress Scenario | C++ OctoMap 1.10 | Rust (1c) | Rust (8c) | Python `octomap_rs` (8c) |
| :--- | :---: | :---: | :---: | :---: |
| **S1: Outdoor 131k LiDAR** (`0.10m`, `60m`, `16.6M` nodes) | `12,859.97 ms` | `1,339.45 ms` (**9.6×**) | `309.22 ms` (**41.6×**) | `302.66 ms` (**42.5×**) |
| **S2a: 1cm Tabletop** (`100k` pts, `discretize=false`) | `603.23 ms` | `459.65 ms` (**1.3×**) | `90.42 ms` (**6.7×**) | `92.87 ms` (**6.5×**) |
| **S2b: 1cm Tabletop `ColorOcTree`** (`100k` RGB-D) | `540.44 ms` | `468.37 ms` (**1.2×**) | `107.01 ms` (**5.1×**) | `99.17 ms` (**5.5×**) |
| **S3: Cluttered Multi-Room Office** (`80k`, `0.05m`, `3.7M` nodes) | `2,917.15 ms` | `360.30 ms` (**8.1×**) | `87.03 ms` (**33.5×**) | `77.08 ms` (**37.8×**) |
| **S4: Dynamic Obstacles** (`20×15k = 300k` rays) | `7,745.13 ms` | `1,277.85 ms` (**6.1×**) | `319.73 ms` (**24.2×**) | `302.91 ms` (**25.6×**) |
| **S5: Short `max_range` Cutoff** (`4m` on `80k` rays) | `756.19 ms` | `192.36 ms` (**3.9×**) | `50.19 ms` (**15.1×**) | `41.44 ms` (**18.2×**) |
| **S6: Extreme Coords `±400m`** (`40k`, `0.10m`, `23.1M` nodes) | `21,395.09 ms` | `1,042.26 ms` (**20.5×**) | `284.57 ms` (**75.2×**) | `271.65 ms` (**78.8×**) |
| **S7: RL `castRay` `100k` rays** (`geb079.bt`, `95,668` hits) | `149.40 ms` | `68.43 ms` (**2.2×**) | `10.45 ms` (**14.3×**) | `10.75 ms` (**13.9×**) |
| **S8: MoveIt 200 BBX Windows** (`geb079.bt`) | `15.31 ms` | `13.38 ms` (**1.14×**) | `2.14 ms` (**7.2×**) | `1.96 ms` count (**7.8×**) / `8.46 ms` voxels |
| **S9: `search` `200k` queries** (`geb079.bt`) | `3.48 ms` | `2.09 ms` (**1.7×**) | `0.59 ms` (**5.9×**) | `0.53 ms` into (**6.5×**) / `0.60 ms` 1-arr |
| **S10: 1cm Tabletop `discretize=true`** (`100k` pts) | `271.54 ms` | `103.55 ms` (**2.6×**) | `32.40 ms` (**8.4×**) | `29.90 ms` (**9.1×**) |
| **S11: 30-Pose 3D Drone SLAM Tunnel** (`300k` rays, `3.4M` nodes) | `4,035.10 ms` | `700.44 ms` (**5.8×**) | `205.49 ms` (**19.6×**) | `178.48 ms` (**22.6×**) |
| **S12: Full VGA `640×480` RGB-D `ColorOcTree`** (`307.2k` pts) | `2,163.47 ms` | `1,175.46 ms` (**1.8×**) | `220.79 ms` (**9.8×**) | `218.30 ms` (**9.9×**) |
| **S13: Outdoor `16.6M`-Node Map `castRay`** (`25k` rays, `60m`) | `513.56 ms` | `177.63 ms` (**2.9×**) | `28.56 ms` (**18.0×**) | `29.85 ms` (**17.2×**) |
| **S14: Adversarial Single-Cluster Hotspot** (`100k` → `0.5m` cube) | `81.09 ms` | `75.34 ms` (**1.1×**) | `18.72 ms` (**4.3×**) | `12.33 ms` (**6.6×**) |
| **S15: 3.7M-Node Persistence & Maint. Pipeline** (`expand+prune+.ot+.bt`) | `933.57 ms` | — | `292.34 ms` (**3.2×**) | `299.59 ms` (**3.1×**) |

### 5. Full-Stack Robotics Benchmarks (vs. C++ `OctoMap 1.10` + `dynamicEDT3D` + `OcTreeStamped`)

End-to-end comparisons across all 4 robotics stacks ([bench_stacks.cpp](golden-master/bench_stacks.cpp), [bench_stacks.rs](examples/bench_stacks.rs), [bench_stacks_py.py](benches/bench_stacks_py.py)):

| Robotics Stack & Workload | C++ 1c (`OctoMap` + `dynamicEDT3D`) | Rust 1c *(fair 1c)* | Rust 8c | Python `octomap_rs` (8c) |
| :--- | :---: | :---: | :---: | :---: |
| **UAV: 3D ESDF `10×10×4m` @ `8cm`** (`geb079.bt`, `810k` vox) | `133.17 ms` | **`16.71 ms`** (**8.0×**) | **`6.40 ms`** (**20.8×**) | `5.95 ms` (**22.4×**) |
| **UAV: High-Res 3D ESDF `12×12×4m` @ `5cm`** (`4.70M` vox) | `1,161.97 ms` | **`106.84 ms`** (**10.9×**) | **`53.42 ms`** (**21.8×**) | `53.78 ms` (**21.6×**) |
| **UAV: Full Drone Tick** (`15k` scan + `8×8×3m` ESDF + `10k` grads) | `897.44 ms` (`1.1 Hz`) | **`102.97 ms`** (**8.7×**) | **`34.91 ms`** (**28.6 Hz**, **25.7×**) | `33.73 ms` (**29.6 Hz**) |
| **Nav2/AMR: 2D `OccupancyGrid` Projection** (`3.7M`-node office) | `32.09 ms` | **`18.57 ms`** (**1.7×**) | — | `18.30 ms` (**1.75×**) |
| **Nav2/AMR: `OcTreeStamped` `50k` + Temporal Decay** | `2,189.22 ms` | **`205.36 ms`** (**10.7×**) | **`48.64 ms`** (**45.0×**) | `44.33 ms` (**49.4×**) |
| **Nav2/AMR: Full AMR Tick** (`20k` stamped + decay + 2D grid) | `1,271.24 ms` (`0.8 Hz`) | **`118.43 ms`** (**10.7×**) | **`37.58 ms`** (**26.6 Hz**, **33.8×**) | — |
| **MoveIt 2: Tabletop `1cm` + Change Detection** (`100k` pts) | `226.75 ms` | **`88.96 ms`** (**2.6×**) | **`41.18 ms`** (**5.5×**) | `40.00 ms` (**5.7×**) |
| **MoveIt 2: Tabletop `1cm` ESDF (`1.2M` vox) + `50k` Arm Queries** | `161.83 ms` | **`9.32 ms`** (**17.4×**) | **`9.55 ms`** (`10.78 ms` signed) | `5.86 ms` (`8.79 ms` signed) |
| **RL/Sim: 64-Agent Synthetic LiDAR (`131k` rays on `geb079.bt`)** | `197.97 ms` (`5.1 Hz`) | **`88.41 ms`** (**2.2×**) | **`15.02 ms`** (**66.6 Hz**, **13.2×**) | `13.93 ms` (**71.8 Hz**) |

---

## Quick Start

### 1. Rust Library (`octomap-core`)

```toml
[dependencies]
octomap-core = { path = "crates/octomap-core" } # default features: ["std", "rayon"]
# For embedded `#![no_std]` + `alloc` targets:
# octomap-core = { path = "crates/octomap-core", default-features = false }
```

```rust
use glam::Vec3A;
use octomap_core::OcTree;

let mut tree = OcTree::new(0.05);
let points = vec![
    Vec3A::new(1.0, 0.0, 0.5),
    Vec3A::new(1.0, 0.2, 0.5),
    Vec3A::new(0.0, 1.5, 0.5),
];

// Lock-free 64-shard parallel Phase 1 raycast + Phase 2 OctetBlock update & pruning
tree.insert_point_cloud(&points, Vec3A::ZERO, 10.0, false, false);

// O(1) Morton lookup & raycasting
assert!(tree.search(Vec3A::new(1.0, 0.0, 0.5)).is_some_and(|n| tree.is_node_occupied(&n)));
let hit = tree.cast_ray(Vec3A::ZERO, Vec3A::new(1.0, 0.0, 0.5), false, 10.0);
assert!(hit.is_some());

// Export upstream-compatible `.bt` (binary), `.ot` (full-probability), or ROS 2 payloads
tree.write_ot_file("map.ot").unwrap();
tree.write_bt_file("map.bt").unwrap();
let ros_bytes: Vec<u8> = tree.to_ros_msg_binary();
```

#### Parallel Batch Raycasting & Hierarchical BBX Queries

```rust
use glam::Vec3A;
use octomap_core::OcTree;

let mut tree = OcTree::new(0.05);
let pts = vec![Vec3A::new(1.0, 0.0, 0.5); 1024];
tree.insert_point_cloud(&pts, Vec3A::ZERO, 10.0, false, false);

// Parallel synthetic LiDAR / RL raycasting across all cores (with pruned-cube empty-space skipping)
let dirs = vec![Vec3A::new(1.0, 0.0, 0.5), Vec3A::new(0.0, 1.0, 0.0)];
let hits = tree.cast_ray_batch_from_origin(Vec3A::ZERO, &dirs, false, 10.0);

// MoveIt / Nav2 zero-allocation branchless LCA bounding-box leaf query
let occupied_in_window: usize = tree
    .iter_leaves_bbx(Vec3A::splat(-1.0), Vec3A::splat(2.0))
    .filter(|(_, n)| tree.is_node_occupied(n))
    .count();
```

#### RGB-D `ColorOcTree`

```rust
use glam::Vec3A;
use octomap_core::{Color, ColorOcTree};

let mut ctree = ColorOcTree::new(0.05);
let pts = vec![Vec3A::new(1.0, 0.0, 0.5), Vec3A::new(1.0, 0.2, 0.5)];
let rgb = vec![Color::new(220, 40, 40), Color::new(40, 180, 90)];

ctree.insert_colored_point_cloud(&pts, &rgb, Vec3A::ZERO, 10.0, false, false);
ctree.write_ot_file("color_map.ot").unwrap();
```

### 2. Drop-In CLI (`octomap-cli`)

```bash
# Convert an OctoMap .graph (or ASCII .pcd) file into a .bt or .ot map
cargo run --release -p octomap-cli -- graph2tree \
  -i golden-master/fixtures/spherical_scan.graph \
  -o output.bt \
  -r 0.05

# Inspect any .bt or .ot map (supports both OcTree and ColorOcTree)
cargo run --release -p octomap-cli -- inspect golden-master/fixtures/geb079.bt

# Convert between .ot (full-probability) and .bt (binary)
cargo run --release -p octomap-cli -- convert -i map.ot -o map.bt

# Run built-in throughput benchmark
cargo run --release -p octomap-cli -- benchmark -r 0.05 -p 100000 -t 8
```

### 3. Python + Zero-Copy NumPy (`octomap-py`)

Build and install into any Python 3.9+ / NumPy environment with `maturin`:

```bash
cd crates/octomap-py && maturin develop --release
```

```python
import numpy as np
import octomap_rs

tree = octomap_rs.OcTree(0.05)
points = np.random.uniform(-10.0, 10.0, size=(100_000, 3)).astype(np.float32)

# Releases the Python GIL and reads the NumPy [N, 3] buffer zero-copy across all CPU cores
tree.insert_point_cloud(points, origin=(0.0, 0.0, 0.0), max_range=20.0)

# Parallel batch raycasting, zero-alloc batch search, and parallel MoveIt-style BBX queries
dirs = points / np.linalg.norm(points, axis=1, keepdims=True)
hit_xyz, hit_mask = tree.cast_ray_batch((0.0, 0.0, 0.0), dirs, ignore_unknown=True, max_range=20.0)
log_odds = tree.search_batch_log_odds(points[:10_000])          # single float32 array (NaN = unknown)
out = np.empty(10_000, dtype=np.float32)
tree.search_batch_into(points[:10_000], out)                    # zero-allocation in-place search
centers, sizes = tree.get_occupied_voxels_bbx((-2.0, -2.0, 0.0), (2.0, 2.0, 2.0))
counts = tree.count_bbx_occupied_batch(bbx_mins, bbx_maxs)      # parallel across M windows
# Parallel 3D ESDF + gradients, 2D Nav2 OccupancyGrid, and temporal decay:
esdf = tree.compute_esdf_bbx((-4.0, -4.0, 0.0), (4.0, 4.0, 2.5), max_dist=3.0, signed=True)
dists, grads = esdf.query_gradient_batch(points[:10_000])
grid_2d, origin_xy, res = tree.to_occupancy_grid_2d(z_min=0.1, z_max=1.8)
```

### 4. C++ / ROS 2 Bridge (`octomap-cxx`) — Drop-In OctoMap API

Drop `crates/octomap-cxx` directly into a `colcon` / CMake ROS 2 workspace (ships with [CMakeLists.txt](crates/octomap-cxx/CMakeLists.txt), [package.xml](crates/octomap-cxx/package.xml), and the drop-in compatibility header [octomap_rs_compat.hpp](crates/octomap-cxx/include/octomap_rs_compat.hpp)):

```bash
cargo build --release -p octomap-cxx
```

```cpp
#include "octomap_rs_compat.hpp"
using namespace octomap_rs::compat;

OcTree tree(0.05);
Pointcloud cloud;
cloud.push_back(1.0f, 0.0f, 0.5f);
cloud.push_back(0.0f, 1.5f, 0.5f);

// Drop-in upstream OctoMap method names backed by lock-free 64-shard Rust:
tree.insertPointCloud(cloud, point3d(0, 0, 0), /*maxrange=*/10.0);
point3d hit;
tree.castRay(point3d(0, 0, 0), point3d(1, 0, 0.5f), hit, /*ignoreUnknown=*/true, 10.0);

// Exact parallel 3D ESDF + gradients, 2D Nav2 grid, and ROS 2 octomap_msgs payloads:
auto esdf = tree.computeEsdfBbx(point3d(-2, -2, 0), point3d(2, 2, 2), /*max_dist=*/3.0f);
auto g2d = tree.toOccupancyGrid2D(/*z_min=*/0.1f, /*z_max=*/1.8f, {-2.0f, -2.0f}, {2.0f, 2.0f});
auto ros_binary = tree.toRosMsgBinary();
tree.write("map.ot");
tree.writeBinary("map.bt");
```

### 5. Side-by-Side Live 3D Rerun.io Benchmark Demo (`octomap-rs` vs C++ OctoMap 1.10)

Record or stream a real-time **wall-clock** side-by-side 3D Rerun visualization feeding identical 20k-ray moving LiDAR frames into both `octomap-rs` (**143.9 Hz**, `6.95 ms/frame`) and C++ OctoMap 1.10 (**7.4 Hz**, `135.50 ms/frame` — **19.5× speedup**) with synchronized 3D voxel viewports and live latency telemetry:

```bash
# Record a self-contained .rrd file with an automatic 3-pane side-by-side blueprint:
python3 examples/rerun_side_by_side_demo.py --frames 45 --points 20000 --res 0.08 --save demo_side_by_side.rrd
rerun demo_side_by_side.rrd

# Or launch directly into the live Rerun desktop viewer:
python3 examples/rerun_side_by_side_demo.py --spawn

# Static Rust voxel-batch preparation example (no Rerun binary required):
cargo run --release --example rerun_viewer -- golden-master/fixtures/geb079.bt
```

---

## Verification, Fuzzing & Benchmarking

```bash
# Unit tests, Golden Master tests, clippy, and #![no_std] check
cargo test --workspace --release
cargo clippy --workspace --all-targets -- -D warnings
cargo check -p octomap-core --no-default-features

# Build & run C++ OctoMap 1.10 Golden Master verification harness
cmake -S golden-master -B golden-master/build -DOCTOMAP_CPP_DIR=/path/to/octomap
cmake --build golden-master/build -j
./golden-master/build/dump_golden --dump golden-master/build golden-master/fixtures
cargo test --test golden_master --release

# Full head-to-head & 15-scenario stress benchmarks (C++ vs Rust vs Python)
cargo run --release --example bench_all
cargo run --release --example bench_stress
./golden-master/build/bench_stress_cpp
python3 benches/bench_python.py
cargo bench --bench single_core_vs_cpp
cargo bench --bench multicore_scaling

# Differential fuzzing (requires cargo-fuzz + nightly)
cd fuzz && cargo fuzz run fuzz_dda_rays
cd fuzz && cargo fuzz run fuzz_bt_roundtrip
cd fuzz && cargo fuzz run fuzz_ot_roundtrip
```

---

## License

BSD-3-Clause (matching upstream OctoMap).
