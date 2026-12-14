# `octomap-rs`

**A drop-in, 100% compatible replacement for C++ OctoMap (`1.10`) and `dynamicEDT3D` — written in cache-linear Rust with Python/NumPy and C++/ROS 2 bindings.**

![octomap-rs vs C++ OctoMap 1.10 side-by-side benchmark](assets/demo_side_by_side.gif)

> Same 45 × 20,000-ray moving LiDAR stream (`0.08 m`). `octomap-rs` finishes in **0.30 s (149 Hz)** vs **5.03 s (9.0 Hz)** for C++ OctoMap 1.10 (`-O3`). Replay in interactive 3D with [examples/rerun_side_by_side_demo.py](examples/rerun_side_by_side_demo.py).

---

## Why use `octomap-rs`?

- **10×–60× faster, no rewrite:** **8×–20×** faster than C++ OctoMap 1.10 + `dynamicEDT3D` on **1 core** (fair 1c vs 1c), and **20×–78×** faster across 8 cores.
- **40%–67% less RAM:** Cache-linear 36-byte `OctetBlock`s indexed by 64-bit Morton codes eliminate pointer-chasing and cut Peak OS RSS by up to **67.5%**.
- **100% plug-and-play compatible:** Byte-for-byte identical `.bt` / `.ot` files, `octomap_msgs` payloads, and drop-in C++ / ROS 2 headers (`octomap_rs_compat.hpp`, `octomap_rs_server`).
- **One engine, full stack:** `OcTree`, `ColorOcTree`, `OcTreeStamped` (temporal decay), parallel exact **3D ESDF + gradients**, **2D Nav2 `OccupancyGrid`**, change detection, and `#![no_std]` core.

![octomap-rs vs C++ OctoMap 1.10 + dynamicEDT3D speedup overview](assets/benchmarks_overview.png)

> Full 1-core, 8-core, Python, Bonxai, and Peak RSS tables in **[BENCHMARKS.md](BENCHMARKS.md)**.

![3D Octree, Exact 3D ESDF, and 2D Nav2 OccupancyGrid on Freiburg geb079.bt](assets/esdf_and_grid2d.gif)

> Single `.bt` map (`geb079.bt`) driving a pruned 3D octree, exact signed 3D ESDF with gradients (`21×` faster than `dynamicEDT3D`), and a 2D Nav2 `OccupancyGrid`.

---

## How to use

Keep your existing language — **Rust runs compiled underneath** (no Rust required for C++, ROS 2, or Python).

![Keep your language: 2-line C++ drop-in swap, Python/NumPy, or pure Rust](assets/drop_in_comparison.png)

### Python (Zero-Copy NumPy)

```bash
pip install octomap-rs   # or: cd crates/octomap-py && maturin develop --release
```

```python
import octomap_rs

tree = octomap_rs.OcTree(0.05)
tree.insert_point_cloud(points_nx3, origin=(0.0, 0.0, 0.0), max_range=20.0)
hits, mask = tree.cast_ray_batch((0.0, 0.0, 0.0), dirs_nx3, ignore_unknown=True)
esdf = tree.compute_esdf_bbx((-4, -4, 0), (4, 4, 2.5), max_dist=3.0, signed=True)
dists, grads = esdf.query_gradient_batch(traj_points_nx3)
grid_2d, origin_xy, res = tree.to_occupancy_grid_2d(z_min=0.1, z_max=1.8)
```

### Rust (`#![no_std]` + `alloc` capable)

```bash
cargo add octomap-core   # embedded: cargo add octomap-core --no-default-features
```

```rust
use glam::Vec3A;
use octomap_core::OcTree;

let mut tree = OcTree::new(0.05);
tree.insert_point_cloud(&points, Vec3A::ZERO, 20.0, false, false);
let esdf = tree.compute_esdf_signed_bbx(Vec3A::splat(-4.0), Vec3A::splat(4.0), 3.0, false);
let (dist, grad) = esdf.distance_and_gradient(Vec3A::new(1.0, 0.0, 0.5)).unwrap();
tree.write_bt_file("map.bt")?;
```

### C++ / ROS 2 (Drop-In Header & `octomap_rs_server`)

Drop [crates/octomap-cxx](crates/octomap-cxx) into any CMake or ROS 2 `colcon` workspace (includes [octomap_rs_compat.hpp](crates/octomap-cxx/include/octomap_rs_compat.hpp) and the drop-in ROS 2 node [octomap_rs_server_node.cpp](crates/octomap-cxx/src/octomap_rs_server_node.cpp)):

```cpp
#include "octomap_rs_compat.hpp"
using namespace octomap_rs::compat;

OcTree tree(0.05);
tree.insertPointCloud(cloud, point3d(0, 0, 0), /*maxrange=*/20.0);
auto esdf = tree.computeEsdfBbx(point3d(-4, -4, 0), point3d(4, 4, 2.5), 3.0f);
auto g2d  = tree.toOccupancyGrid2D(0.1f, 1.8f, {-10.0f, -10.0f}, {10.0f, 10.0f});
tree.writeBinary("map.bt");
```

### CLI

```bash
cargo run --release -p octomap-cli -- graph2tree -i scan.graph -o map.bt -r 0.05
cargo run --release -p octomap-cli -- inspect map.bt
```

---

**More:** [Benchmarks & Verification](BENCHMARKS.md) · [Interactive Rerun Demo](examples/rerun_side_by_side_demo.py) · [Changelog](CHANGELOG.md) · [BSD-3-Clause License](LICENSE)
