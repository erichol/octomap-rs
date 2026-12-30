# octomap-rs

**A faster [OctoMap](https://github.com/OctoMap/octomap), written in Rust. It builds the same maps 4–6× faster on one core and 18–29× faster on eight, on real robot data.**

![Race on one core each: octomap-rs builds the map from 200 robot scans in 10.5 s, C++ OctoMap in 63.2 s](docs/assets/demo_side_by_side.gif)

*One core each, the same 200 real robot scans: 10.5 s with `octomap-rs`, 63.2 s with C++ OctoMap. Replayed 11× faster than real time.*

| You use | What you change |
| :--- | :--- |
| [**ROS 2** `octomap_server`](#ros-2) | the package name in your launch file |
| [**C++** OctoMap](#c) | the include and the namespace |
| [**Python** or **Rust**](#python) | `pip install octomap-rs` or `cargo add octomap-core` |

## Speed

Time per scan; speedups are relative to C++ OctoMap, which uses one core.

| | C++ OctoMap | octomap-rs, 1 core | octomap-rs, multi-core |
| :--- | ---: | ---: | ---: |
| **Library**, real robot scans, 5 cm | 316 ms | **53 ms** (6.0×) | **11 ms** (29.4×, 8 cores) |
| **Library**, real robot scans, 10 cm | 76 ms | **19 ms** (4.0×) | **4 ms** (18.0×, 8 cores) |
| **Whole ROS 2 server**, simulated indoor scans, 5 cm | 475 ms | **81 ms** (5.9×) | **32 ms** (14.8×, 4 cores) |
| **Whole ROS 2 server**, simulated outdoor scans, 10 cm | 2,427 ms | **427 ms** (5.7×) | **211 ms** (11.5×, 4 cores) |

Building the maps from real robot scans also takes 22–64% less memory. Not everything gains this much: small, dense scenes gain little, and flattening a small map to a 2D grid is slower than in C++.

The library was measured on an Apple M1 Pro, the server on AMD x86 with ROS 2 Jazzy. All results, the method and a comparison with Bonxai: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

## Usage

### ROS 2

Clone this repository into your workspace, build `octomap_rs_server` (needs [Rust](https://rustup.rs)), and change the package:

```diff
- <node pkg="octomap_server" exec="octomap_server_node" name="octomap_server">
+ <node pkg="octomap_rs_server" exec="octomap_server_node" name="octomap_server">
```

Parameters, topics and services stay the same. Tested on Humble and Jazzy. The color, multilayer and tracking servers are not included. [Setup and small differences](docs/USAGE.md#ros-2-replacing-octomap_server)

### C++

Build `crates/octomap-cxx` (CMake or colcon) and change the include and namespace:

```diff
- #include <octomap/OcTree.h>
- using namespace octomap;
+ #include "octomap_rs_compat.hpp"
+ using namespace octomap_rs::compat;
```

This works for code that *uses* a map: inserting scans, reading and updating voxels, casting rays, iterating, and files. It does not work for code that needs node pointers, inner nodes or its own node types. [What is different](docs/USAGE.md#using-it-in-existing-c-code)

Libraries that need a real `octomap::OcTree`, such as MoveIt, need a [conversion](docs/USAGE.md#converting-to-and-from-octomapoctree), which copies the whole map.

### Python

```python
import octomap_rs

tree = octomap_rs.OcTree(0.05)
tree.insert_point_cloud(points_nx3, origin=(0, 0, 0), max_range=20.0)
tree.write_bt("map.bt")
```

### Rust

```rust
let mut tree = octomap_core::OcTree::new(0.05);
tree.insert_point_cloud(&points, glam::Vec3A::ZERO, 20.0, false, false);
tree.write_bt_file("map.bt")?;
```

## Same results as OctoMap

CI runs OctoMap and `octomap-rs` side by side: map files are byte-identical, millions of C++ return values are bit-identical, and the ROS servers send the same maps. The core library uses `#![forbid(unsafe_code)]`.

Also built in: a multi-threaded 3D distance field (ESDF) for planners, 2D grids for Nav2, and batch ray casting.

## More

- [Usage guide](docs/USAGE.md) and [API reference](docs/API.md) with the C++ equivalents
- Packages: [Python](https://pypi.org/project/octomap-rs/), [Rust](https://crates.io/crates/octomap-core) ([docs](https://docs.rs/octomap-core)), [command line](https://crates.io/crates/octomap-cli) ([binaries](https://github.com/erichol/octomap-rs/releases))
- [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Issues and questions](https://github.com/erichol/octomap-rs/issues)

Built by [@erichol](https://github.com/erichol) with AI coding assistants: Google Antigravity (Gemini) and Claude Code (Claude). Commits note the assistant involved with a `Co-Authored-By` line.

License: BSD-3-Clause, the same as OctoMap.
