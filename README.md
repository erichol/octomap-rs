# `octomap-rs`

**Drop-in, 100% compatible replacement for C++ OctoMap (`1.10`) and `dynamicEDT3D` — compiled Rust underneath, callable from C++/ROS 2, Python, or Rust.**

![octomap-rs vs C++ OctoMap 1.10 side-by-side benchmark](assets/demo_side_by_side.gif)

> Same 45 × 20k-ray LiDAR stream (`0.08 m`): **0.30 s (149 Hz)** vs **5.03 s (9.0 Hz)** for C++ OctoMap 1.10.

---

## Why `octomap-rs`?

- **8×–20× faster on 1 core** (fair 1c vs 1c), **20×–78× faster across 8 cores**, and **40%–67% less RAM**
- **100% drop-in compatible:** byte-for-byte `.bt`/`.ot` files, ROS 2 `octomap_msgs`, C++ `octomap_rs_compat.hpp`, and `octomap_rs_server`
- **All-in-one stack:** `OcTree`, `ColorOcTree`, `OcTreeStamped`, parallel **3D ESDF + gradients**, **2D Nav2 `OccupancyGrid`**, and `#![no_std]` core

![octomap-rs vs C++ OctoMap 1.10 + dynamicEDT3D speedup overview](assets/benchmarks_overview.png)

![3D Octree, Exact 3D ESDF, and 2D Nav2 OccupancyGrid on Freiburg geb079.bt](assets/esdf_and_grid2d.gif)

> Full 1-core, 8-core, Python, Bonxai, and Peak RSS tables in **[BENCHMARKS.md](BENCHMARKS.md)**.

---

## How to use

Keep your existing language — **Rust runs compiled underneath** (no Rust required for C++, ROS 2, or Python).

![Keep your language: 2-line C++ drop-in swap, Python/NumPy, or pure Rust](assets/drop_in_comparison.png)

```bash
# Python (Zero-Copy NumPy)
pip install octomap-rs

# Rust (#![no_std] capable: --no-default-features)
cargo add octomap-core

# C++ / ROS 2: drop crates/octomap-cxx into CMake or colcon (includes octomap_rs_compat.hpp & octomap_rs_server)
# Limit CPU threads in any language: RAYON_NUM_THREADS=4  (or set_num_threads(4))
```

<details>
<summary>Copy-paste examples (Python, Rust, C++, CLI)</summary>

**Python**
```python
import octomap_rs

tree = octomap_rs.OcTree(0.05)
tree.insert_point_cloud(points_nx3, origin=(0.0, 0.0, 0.0), max_range=20.0)
esdf = tree.compute_esdf_bbx((-4, -4, 0), (4, 4, 2.5), max_dist=3.0, signed=True)
grid_2d, origin_xy, res = tree.to_occupancy_grid_2d(z_min=0.1, z_max=1.8)
```

**Rust**
```rust
use glam::Vec3A;
use octomap_core::OcTree;

let mut tree = OcTree::new(0.05);
tree.insert_point_cloud(&points, Vec3A::ZERO, 20.0, false, false);
let esdf = tree.compute_esdf_signed_bbx(Vec3A::splat(-4.0), Vec3A::splat(4.0), 3.0, false);
tree.write_bt_file("map.bt")?;
```

**C++ / ROS 2** ([crates/octomap-cxx](crates/octomap-cxx))
```cpp
#include "octomap_rs_compat.hpp"
using namespace octomap_rs::compat;

OcTree tree(0.05);
tree.insertPointCloud(cloud, point3d(0, 0, 0), 20.0);
auto esdf = tree.computeEsdfBbx(point3d(-4, -4, 0), point3d(4, 4, 2.5), 3.0f);
tree.writeBinary("map.bt");
```

**CLI**
```bash
cargo run --release -p octomap-cli -- graph2tree -i scan.graph -o map.bt -r 0.05
```

</details>

---

[Benchmarks & Verification](BENCHMARKS.md) · [Interactive Rerun Demo](examples/rerun_side_by_side_demo.py) · [Changelog](CHANGELOG.md) · [BSD-3-Clause License](LICENSE)
