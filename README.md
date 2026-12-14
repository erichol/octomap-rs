# `octomap-rs`

**Drop-in replacement for C++ OctoMap (`1.10`) and `dynamicEDT3D` — compiled Rust underneath, usable from C++/ROS 2, Python, or Rust.**

![octomap-rs vs C++ OctoMap](assets/demo_side_by_side.gif)

> Replay interactively in 3D with [examples/rerun_side_by_side_demo.py](examples/rerun_side_by_side_demo.py).

---

## Advantages

- **8×–20× faster on 1 core**, **20×–60× faster on 8 cores**
- **40%–67% lower RAM** via cache-linear Morton `OctetBlock` storage
- **100% compatible:** byte-for-byte `.bt`/`.ot` files, ROS 2 `octomap_msgs`, and `octomap_rs_server`
- **Full mapping stack:** `OcTree`, `ColorOcTree`, `OcTreeStamped`, 3D ESDF + gradients, 2D Nav2 grid, `#![no_std]` core

![Speedup vs C++ OctoMap 1.10](assets/benchmarks_overview.png)

![Memory Usage vs C++ OctoMap 1.10](assets/ram_overview.png)

![3D Octree, 3D ESDF, and 2D OccupancyGrid](assets/esdf_and_grid2d.gif)

> One map, three outputs: 3D occupancy, 3D obstacle-distance field (ESDF) for drones/arms, and 2D floorplan for Nav2.

[Full benchmarks, Bonxai comparison & architecture →](BENCHMARKS.md)

---

## Usage

**C++ / ROS 2** — stay 100% in C++, swap 2 lines:

```diff
- #include <octomap/OcTree.h>
- using namespace octomap;
+ #include "octomap_rs_compat.hpp"
+ using namespace octomap_rs::compat;
```

**Python** — `pip install octomap-rs`:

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

[Full usage guide (C++/ROS 2, Python, Rust, CLI & thread control) →](USAGE.md)

---

[Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [BSD-3-Clause License](LICENSE)
