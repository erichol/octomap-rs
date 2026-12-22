# `octomap-rs`

**Drop-in replacement for C++ OctoMap (`1.10`) and `dynamicEDT3D` — compiled Rust underneath, usable from C++/ROS 2, Python, or Rust.**

![octomap-rs vs C++ OctoMap on ETH Zurich RSL GrandTour ANYmal D](docs/assets/demo_side_by_side.gif)

> **Real ETH Zurich RSL GrandTour (ANYmal D, 200 × 10 Hz Livox Mid-360 scans @ `5 cm`, `32.9M` nodes):** `octomap-rs` finishes in **2.1 s (96 Hz)** vs **57.8 s (3.5 Hz)** for C++ OctoMap 1.10 (`-O3`), using **64% less RAM**. Replay interactively with [benchmarks/python/rerun_side_by_side_demo.py](benchmarks/python/rerun_side_by_side_demo.py).

| ETH RSL GrandTour ANYmal D (`200` real 10 Hz scans, `max_range=25m`) | Mean / p95 | Speedup | Dropped @ 10 Hz | Peak OS RAM |
| :--- | :---: | :---: | :---: | :---: |
| **`5 cm` (`32.9M` nodes)** — C++ OctoMap 1.10 (`-O3`, 1c) | `289.2` / `447.9 ms` | `1.0×` | `133/200` (**66.5%**) | `1,852.7 MiB` |
| **`5 cm` (`32.9M` nodes)** — **`octomap-rs` (1-core fair)** | **`52.1` / `67.7 ms`** | **5.5×** | **`0/200` (0.0%)** | **`713.1 MiB`** (**−62%**) |
| **`5 cm` (`32.9M` nodes)** — **`octomap-rs` (8-core)** | **`10.4` / `14.1 ms`** | **27.8×** | **`0/200` (0.0%)** | **`667.4 MiB`** (**−64%**) |
| **`10 cm` (`6.15M` nodes)** — C++ OctoMap 1.10 (`-O3`, 1c) | `68.5` / `105.1 ms` | `1.0×` | `15/200` (**7.5%**) | `212.9 MiB` |
| **`10 cm` (`6.15M` nodes)** — **`octomap-rs` (1-core fair)** | **`18.3` / `24.6 ms`** | **3.7×** | **`0/200` (0.0%)** | **`159.2 MiB`** (**−25%**) |
| **`10 cm` (`6.15M` nodes)** — **`octomap-rs` (8-core)** | **`3.9` / `5.4 ms`** | **17.5×** | **`0/200` (0.0%)** | **`145.7 MiB`** (**−32%**) |

> Final node counts match C++ to within 5 out of 32.9M; on the CI golden-master and fuzz scenes the maps are byte-identical.
>
> Setup: Apple Silicon arm64, strictly sequential isolated native processes (`bench_mcap_cpp` `-O3` vs `bench_mcap_rs` `--release`), OS Peak RSS via `/usr/bin/time -l`, ROS 2 `BestEffort` (`queue_size=1`) drop model on public ETH RSL GrandTour mission `2024-10-01-11-29-55` (frames `1000..1200`, avg `10,321` pts/scan).

---

## Advantages

- **3×–15× faster on 1 core**, **14×–60× faster on 8 cores** (scales with ray length & resolution)
- **Zero dropped LiDAR scans** at real 10–20 Hz sensor rates where C++ OctoMap falls behind
- **32%–67% lower Peak RAM** via cache-linear Morton `OctetBlock` storage
- **Compatible & verified:** byte-for-byte `.bt`/`.ot` files (checked against C++ OctoMap in CI), ROS 2 `octomap_msgs`, `octomap_rs_server`, built-in 3D ESDF & 2D Nav2 grid, `#![forbid(unsafe_code)]`, 5,000-episode differential fuzzing & exhaustive proofs

![Speedup vs C++ OctoMap 1.10](docs/assets/benchmarks_overview.png)

![Memory Usage vs C++ OctoMap 1.10](docs/assets/ram_overview.png)

![3D Octree, 3D ESDF, and 2D OccupancyGrid](docs/assets/esdf_and_grid2d.gif)

> One map, three outputs: 3D occupancy, 3D obstacle-distance field (ESDF) for drones/arms, and 2D floorplan for Nav2.

[Full benchmarks, Bonxai comparison, formal proofs & architecture →](docs/BENCHMARKS.md)

---

## Usage

**C++ / ROS 2** — stay 100% in C++, swap 2 lines:

```diff
- #include <octomap/OcTree.h>
- using namespace octomap;
+ #include "octomap_rs_compat.hpp"
+ using namespace octomap_rs::compat;
```

**Python** — `pip install "git+https://github.com/erichol/octomap-rs#subdirectory=crates/octomap-py"`:

```python
import octomap_rs

tree = octomap_rs.OcTree(0.05)
tree.insert_point_cloud(points_nx3, origin=(0, 0, 0), max_range=20.0)
esdf = tree.compute_esdf_bbx((-4, -4, 0), (4, 4, 2.5), max_dist=3.0, signed=True)
```

**Rust** — `cargo add octomap-core --git https://github.com/erichol/octomap-rs`:

```rust
let mut tree = octomap_core::OcTree::new(0.05);
tree.insert_point_cloud(&points, glam::Vec3A::ZERO, 20.0, false, false);
tree.write_bt_file("map.bt")?;
```

[Full usage guide (C++/ROS 2, Python, Rust, CLI & thread control) →](docs/USAGE.md)

---

[Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [BSD-3-Clause License](LICENSE)
