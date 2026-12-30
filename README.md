# octomap-rs

**A faster [OctoMap](https://github.com/OctoMap/octomap), written in Rust. It builds the same maps, 4–6× faster on one core and 18–29× on eight, on real robot data.** The C++ baseline is single-threaded, which is upstream's default. Measured on one Apple M1 Pro; the ROS server on an AMD x86 machine.

- **You run `octomap_server` in ROS 2:** change the package name in your launch file and keep your parameters and topics. The whole server, including publishing, is [about 5–6× faster on one core and 10–16× on four](docs/BENCHMARKS.md#8-whole-ros-2-server).
- **You use OctoMap in C++:** change the include and the namespace. The everyday functions are the same. Libraries that need a real `octomap::OcTree`, such as MoveIt, need a [conversion](docs/USAGE.md#converting-to-and-from-octomapoctree).
- **You use Python or Rust:** `pip install octomap-rs` or `cargo add octomap-core`.

CI compares all of this with upstream on every commit: maps, `.bt`/`.ot` files and `octomap_msgs` data are byte-identical.

![Race on one core each: octomap-rs builds the map from 200 robot scans in 10.5 s, C++ OctoMap in 63.2 s](docs/assets/demo_side_by_side.gif)

*Fair race, one core each: the same 200 real robot scans take `octomap-rs` 10.5 s and C++ OctoMap 63.2 s. Replayed 11× faster than real time.*

**Real robot data** (ETH Zurich RSL GrandTour, ANYmal D, 200 Livox scans at 10 Hz, 5 cm): C++ OctoMap needs **316 ms per scan** and `octomap-rs` takes **53 ms on one core** and **11 ms on eight**, with **61–64% less RAM**. In a simulated 10 Hz subscriber with a one-scan queue, based on these insertion times, C++ drops **68%** of scans at 5 cm and `octomap-rs` drops none. The 68% applies only at 5 cm: at 10 cm, C++ drops 15%. Both build the same map: 32,875,848 nodes.

**Whole ROS 2 server**, from receiving a scan to having sent all maps, with default settings (simulated scans, AMD x86, ROS 2 Jazzy):

| Scene | `octomap_server` | `octomap_rs_server`, 1 core | `octomap_rs_server`, 4 cores |
| :--- | ---: | ---: | ---: |
| Indoor, 5 cm | 475 ms | **81 ms** (5.9×) | **32 ms** (14.8×) |
| Outdoor, 10 cm | 2,427 ms | **427 ms** (5.7×) | **211 ms** (11.5×) |

![Speedup vs C++ OctoMap 1.10](docs/assets/speedup.svg)

![Peak memory vs C++ OctoMap 1.10](docs/assets/memory.svg)

## Why use it

- **Faster.** On real robot data, 4–6× faster than single-threaded C++ OctoMap on one core, thanks to cache-friendly Morton-coded storage, and 18–29× on eight cores. Across the synthetic and robotics scenarios the single-core range is 0.7–17×: small, dense scenes gain little, and flattening a small map to a 2D grid is slower than in C++.
- **Leaner.** 22–64% lower peak memory when building maps from real LiDAR scans, and less than half of C++'s memory for the 3D ESDF. Ray casting on an already-loaded map uses about the same memory as C++.
- **Compatible.** The same occupancy math, `.bt`/`.ot` files and ROS 2 `octomap_msgs`, the everyday `octomap::OcTree` functions in C++, and lossless conversion to and from the original type.
- **More built in.** A 3D distance field (ESDF) for planners, 2D occupancy grids for Nav2, timestamped trees with decay, and batch ray casting.
- **Verified.** Byte-for-byte golden-master tests and differential fuzzing against C++ OctoMap, `#![forbid(unsafe_code)]`, and hardened file parsers.

All benchmarks, the method, the comparison with Bonxai, and how to reproduce everything: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

## Usage

**ROS 2**: clone this repository into your workspace, build `octomap_rs_server`, and change the package:

```diff
- <node pkg="octomap_server" exec="octomap_server_node" name="octomap_server">
+ <node pkg="octomap_rs_server" exec="octomap_server_node" name="octomap_server">
```

Same parameters, topics and services as `octomap_server` 2.3.1; CI runs both servers side by side on ROS 2 Humble and Jazzy and compares every message. The color, multilayer and tracking servers are not included. [Setup and the few differences](docs/USAGE.md#ros-2-replacing-octomap_server).

**C++**: build `crates/octomap-cxx` (CMake/colcon package) and change the include and namespace:

```diff
- #include <octomap/OcTree.h>
- using namespace octomap;
+ #include "octomap_rs_compat.hpp"
+ using namespace octomap_rs::compat;
```

This covers inserting scans, reading and updating voxels, keys, rays, leaf iterators, change detection, files and streams, for `OcTree`, `ColorOcTree` and `OcTreeStamped`. CI compiles [the same test code](crates/octomap-cxx/tests/api_parity_test.cpp) against OctoMap and `octomap-rs` and compares millions of returned values bit for bit.

It is made for code that *uses* a map, not for code built on OctoMap's internals:

- `search()` and `updateNode()` return a value, not a pointer. `auto n = tree.search(p); if (n) n->getOccupancy();` works; `OcTreeNode* n = …` needs `auto`, and changing a returned node does not change the map.
- There is no access to inner nodes (`getRoot()`, `getNodeChild()`, `begin_tree()`), and you can't add your own node types.
- The types are not `octomap::OcTree`. For libraries that need the original type, such as MoveIt, convert the map:

```cpp
#include "octomap_rs_convert.hpp"  // also needs upstream OctoMap

std::unique_ptr<octomap::OcTree> original = toOctomap(tree);
OcTree fast = fromOctomap(*original);
```

Each conversion copies the whole map (1.9 s for the 33-million-node robot map above), so convert when a library needs it rather than after every scan. The speedups on this page don't include conversion.

**Python**: `pip install octomap-rs`

```python
import octomap_rs

tree = octomap_rs.OcTree(0.05)
tree.insert_point_cloud(points_nx3, origin=(0, 0, 0), max_range=20.0)  # zero-copy NumPy
esdf = tree.compute_esdf_bbx((-4, -4, 0), (4, 4, 2.5), max_dist=3.0, signed=True)
tree.write_bt("map.bt")
```

**Rust**: `cargo add octomap-core`

```rust
let mut tree = octomap_core::OcTree::new(0.05);
tree.insert_point_cloud(&points, glam::Vec3A::ZERO, 20.0, false, false);
tree.write_bt_file("map.bt")?;
```

**[API reference](docs/API.md)**: every function with its arguments and C++ OctoMap equivalent. Guides for ROS 2, the CLI and threads: [docs/USAGE.md](docs/USAGE.md).

## Links

| | |
| :--- | :--- |
| Rust crate | [crates.io/crates/octomap-core](https://crates.io/crates/octomap-core) |
| Rust API docs | [docs.rs/octomap-core](https://docs.rs/octomap-core) |
| Command-line tool | [crates.io/crates/octomap-cli](https://crates.io/crates/octomap-cli), or prebuilt binaries on the [releases page](https://github.com/erichol/octomap-rs/releases) |
| Python package | [pypi.org/project/octomap-rs](https://pypi.org/project/octomap-rs/) |
| API reference | [docs/API.md](docs/API.md) |
| Usage guide (C++/ROS 2, Python, Rust, CLI) | [docs/USAGE.md](docs/USAGE.md) |
| Benchmarks and method | [docs/BENCHMARKS.md](docs/BENCHMARKS.md) |
| Issues and questions | [github.com/erichol/octomap-rs/issues](https://github.com/erichol/octomap-rs/issues) |
| Upstream C++ OctoMap | [github.com/OctoMap/octomap](https://github.com/OctoMap/octomap) |

## Acknowledgements

Built by [@erichol](https://github.com/erichol) with AI coding assistants: Google Antigravity (Gemini) and Claude Code (Claude). Commits note the assistant involved with a `Co-Authored-By` line.

## License

BSD-3-Clause, the same as OctoMap. [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)
