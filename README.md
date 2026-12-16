# `octomap-rs`

**Drop-in replacement for C++ OctoMap (`1.10`) and `dynamicEDT3D` — compiled Rust underneath, usable from C++/ROS 2, Python, or Rust.**

![octomap-rs vs C++ OctoMap](docs/assets/demo_side_by_side.gif)

> 45-frame moving LiDAR corridor (`20k` rays/frame @ `8cm`), Apple Silicon arm64 (`-O3` vs `--release`). Replay in 3D with [benchmarks/python/rerun_side_by_side_demo.py](benchmarks/python/rerun_side_by_side_demo.py).

---

## Advantages

- **3×–15× faster on 1 core**, **14×–60× faster on 8 cores** (scales with ray length & resolution)
- **Zero dropped LiDAR scans at 10–20 Hz** where C++ OctoMap falls behind and drops **50%–80%**
- **40%–67% lower RAM** via cache-linear Morton `OctetBlock` storage
- **100% compatible:** byte-for-byte `.bt`/`.ot` files, ROS 2 `octomap_msgs`, `octomap_rs_server`, plus built-in 3D ESDF & 2D Nav2 grid

**Real-sensor-rate replay** (`5cm`, real Freiburg Building 079 geometry, ROS 2 `BestEffort` queue-size-1 drop model):

| LiDAR Stream | C++ OctoMap 1.10 (1c) | `octomap-rs` (1c) | `octomap-rs` (8c) |
| :--- | :---: | :---: | :---: |
| **32-beam @ 10 / 20 Hz** (`32k` rays) | `135 ms` · **50% / 68% dropped** | `46 ms` · **0% / 0% dropped** | `8.4 ms` · **0% / 0% dropped** |
| **64-beam @ 10 / 20 Hz** (`65k` rays) | `236 ms` · **63% / 80% dropped** | `85 ms` · **0% / 50% dropped** | `15.2 ms` · **0% / 0% dropped** |

![Speedup vs C++ OctoMap 1.10](docs/assets/benchmarks_overview.png)

![Memory Usage vs C++ OctoMap 1.10](docs/assets/ram_overview.png)

> Setup: Apple Silicon arm64, strictly sequential runs, upstream C++ OctoMap 1.10 (`-O3`, 1c) vs `octomap-rs` (`--release`, 1c & 8c) on real Freiburg datasets (`scan.dat`, `geb079.bt`) and standard robotics workloads.

![3D Octree, 3D ESDF, and 2D OccupancyGrid](docs/assets/esdf_and_grid2d.gif)

> One map, three outputs: 3D occupancy, 3D obstacle-distance field (ESDF) for drones/arms, and 2D floorplan for Nav2.

[Full benchmarks, Bonxai comparison & architecture →](docs/BENCHMARKS.md)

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

[Full usage guide (C++/ROS 2, Python, Rust, CLI & thread control) →](docs/USAGE.md)

---

[Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [BSD-3-Clause License](LICENSE)
