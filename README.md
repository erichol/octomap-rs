# `octomap-rs`

**Drop-in replacement for C++ OctoMap (`1.10`) and `dynamicEDT3D` — Rust engine underneath, callable from C++/ROS 2, Python, or Rust.**

![octomap-rs vs C++ OctoMap](assets/demo_side_by_side.gif)

---

## Why

- **8×–20× faster on 1 core**, **20×–60× faster on 8 cores**, and **up to 67% less RAM**
- **100% compatible:** byte-for-byte `.bt`/`.ot` files, ROS 2 `octomap_msgs`, and `octomap_rs_server`
- **All-in-one:** `OcTree`, `ColorOcTree`, `OcTreeStamped`, 3D ESDF + gradients, 2D Nav2 grid, `#![no_std]` core

![Speedup vs C++ OctoMap 1.10](assets/benchmarks_overview.png)

![3D Octree, 3D ESDF, and 2D OccupancyGrid](assets/esdf_and_grid2d.gif)

---

## Usage

**C++ / ROS 2** — stay 100% in C++, swap 2 lines ([crates/octomap-cxx](crates/octomap-cxx)):

```diff
- #include <octomap/OcTree.h>
- using namespace octomap;
+ #include "octomap_rs_compat.hpp"
+ using namespace octomap_rs::compat;
```

**Python** — `pip install octomap-rs` (zero-copy NumPy):

```python
import octomap_rs

tree = octomap_rs.OcTree(0.05)
tree.insert_point_cloud(points_nx3, origin=(0, 0, 0), max_range=20.0)
esdf = tree.compute_esdf_bbx((-4, -4, 0), (4, 4, 2.5), max_dist=3.0, signed=True)
```

**Rust** — `cargo add octomap-core`:

```rust
let mut tree = octomap_core::OcTree::new(0.05);
tree.insert_point_cloud(&points, glam::Vec3A::ZERO, 20.0, false, false);
tree.write_bt_file("map.bt")?;
```

Limit CPU threads in any language with `RAYON_NUM_THREADS=4` or `set_num_threads(4)`.

---

[Benchmarks](BENCHMARKS.md) · [Rerun Demo](examples/rerun_side_by_side_demo.py) · [Changelog](CHANGELOG.md) · [BSD-3-Clause](LICENSE)
