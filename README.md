# octomap-rs

**OctoMap, rewritten in Rust. On real LiDAR scans it is 4–11× faster on one core and 17–51× faster on eight, and it builds the same maps.**

A drop-in replacement for C++ [OctoMap 1.10](https://github.com/OctoMap/octomap) and `dynamicEDT3D`, usable from C++/ROS 2, Python and Rust. It reads and writes byte-identical `.bt`/`.ot` files, and CI checks this against upstream C++ on every commit.

![octomap-rs vs C++ OctoMap on ETH Zurich RSL GrandTour ANYmal D](docs/assets/demo_side_by_side.gif)

**Real robot data** (ETH Zurich RSL GrandTour, ANYmal D, 200 Livox scans at 10 Hz, 5 cm): C++ OctoMap needs **288 ms per scan** and would drop **66%** of scans at 10 Hz. `octomap-rs` takes **51 ms on one core** and **10 ms on eight**, drops none, and uses **71% less RAM**. Both build the same map: 32,875,848 nodes.

![Speedup vs C++ OctoMap 1.10](docs/assets/speedup.svg)

![Peak memory vs C++ OctoMap 1.10](docs/assets/memory.svg)

## Why use it

- **Faster.** 4–11× faster than C++ OctoMap on real LiDAR scans on a single core, thanks to cache-friendly Morton-coded storage, and 17–51× with all cores. Across the synthetic and robotics scenarios the single-core range is 0.9–17×; small, dense scenes gain the least.
- **Leaner.** 22–71% lower peak memory when building maps from real LiDAR scans, and about a third of C++'s memory for the 3D ESDF. Ray casting on an already-loaded map uses about the same memory as C++.
- **Compatible.** The same occupancy math, `.bt`/`.ot` files and ROS 2 `octomap_msgs`, plus a C++ header that mirrors the `octomap::OcTree` API.
- **More built in.** A 3D distance field (ESDF) for planners, 2D occupancy grids for Nav2, timestamped trees with decay, and batch ray casting.
- **Verified.** Byte-for-byte golden-master tests and differential fuzzing against C++ OctoMap, `#![forbid(unsafe_code)]`, and hardened file parsers.

All benchmarks, the method, the comparison with Bonxai, and how to reproduce everything: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

## Usage

**C++ / ROS 2**: build `crates/octomap-cxx` (CMake/colcon package) and swap two lines:

```diff
- #include <octomap/OcTree.h>
- using namespace octomap;
+ #include "octomap_rs_compat.hpp"
+ using namespace octomap_rs::compat;
```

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

## Ask an LLM about your robot recordings

[`octomap-mcp`](crates/octomap-mcp) is an MCP server for Claude, Cursor and other LLM clients. Point it at a ROS 2 `.mcap` file and ask *"at 4 s the drone aborted: was there a real obstacle in its braking corridor, or a sensor glitch?"*. It builds an OctoMap of just that time window and answers with ray casts, region queries and per-voxel hit counts that separate solid obstacles from blind spots and one-frame ghosts. No ROS installation needed.

```bash
cargo install --path crates/octomap-mcp --features rerun
claude mcp add octomap -- octomap-mcp
```

## Links

| | |
| :--- | :--- |
| Rust crate | [crates.io/crates/octomap-core](https://crates.io/crates/octomap-core) |
| Rust API docs | [docs.rs/octomap-core](https://docs.rs/octomap-core) |
| Command-line tool | [crates.io/crates/octomap-cli](https://crates.io/crates/octomap-cli), or prebuilt binaries on the [releases page](https://github.com/erichol/octomap-rs/releases) |
| Python package | [pypi.org/project/octomap-rs](https://pypi.org/project/octomap-rs/) |
| MCP server for LLM clients | [crates/octomap-mcp](crates/octomap-mcp) |
| API reference | [docs/API.md](docs/API.md) |
| Usage guide (C++/ROS 2, Python, Rust, CLI) | [docs/USAGE.md](docs/USAGE.md) |
| Benchmarks and method | [docs/BENCHMARKS.md](docs/BENCHMARKS.md) |
| Issues and questions | [github.com/erichol/octomap-rs/issues](https://github.com/erichol/octomap-rs/issues) |
| Upstream C++ OctoMap | [github.com/OctoMap/octomap](https://github.com/OctoMap/octomap) |

## Acknowledgements

Built by [@erichol](https://github.com/erichol) with AI coding assistants: Google Antigravity (Gemini) and Claude Code (Claude). Commits note the assistant involved with a `Co-Authored-By` line.

## License

BSD-3-Clause, the same as OctoMap. [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)
