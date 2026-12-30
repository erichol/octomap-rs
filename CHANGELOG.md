# Changelog

All notable changes to `octomap-rs` are documented in this file.

## [0.1.4] - 2026-12-30

### Added
- `octomap_rs_server` is also tested on ROS 2 Humble, with the same comparison as on Jazzy.

### Fixed
- C++ header: GCC 11 (Humble) and 12 can skip a rounding to `float` when optimizing, so `keyToCoord` was off by less than a micrometer in our tests and the origin of `projected_map` differed from upstream in the last digits.

### Changed
- Shorter README; the details are in `docs/`.

## [0.1.3] - 2026-12-30

### Added
- C++: the everyday OctoMap API for `OcTree`, `ColorOcTree` and `OcTreeStamped`: key-based functions (`coordToKey`, `keyToCoord`, `computeRayKeys`, `KeySet`, …), iterators with keys and a maximum depth, `point3d`/`Quaternion`/`pose6d` math, inserting with a sensor pose, `getRayIntersection`, copies, streams, and `OcTree(filename)`. CI runs the same test code against C++ OctoMap and compares every result.
- **ROS 2 package `octomap_rs_server`**, a drop-in for `octomap_server` with the same node name, parameters, topics and services, built from upstream's source. CI runs both side by side and compares every message.
- `insert_scan` / `insertScan`: scan insertion with the rules of the ROS `octomap_server`.
- `OcTree::map_layers` (occupied voxels, free voxels and 2D map in one parallel pass), `leaves_at_depth`, `set_leaf_values_bbx`, `metric_bounds_f64`, `copy_sensor_model`, and `octree_mut()` on color and stamped trees.

### Fixed
- **ROS 2 node:** publishing the binary map rounded the probabilities of the live map to free/occupied. `to_ros_msg_binary` no longer changes the map.
- The `colcon` build of `octomap_rs_cxx` failed on ROS 2 Jazzy.
- Searching at a depth below 16 missed coarse voxels that reach past the edge of the known map.

### Changed
- `.bt`/`.ot` files and ROS messages are written in parallel, with the same bytes.
- The old `octomap_rs_server` node in `octomap_rs_cxx` is replaced by the new package.
- C++: `updateNode()` and `setNodeValue()` return the updated voxel instead of `bool`, file functions return `false` for unreadable files, and `insertPointCloudRays` ignores `maxrange`, all as in OctoMap.

## [0.1.2] - 2026-12-30

### Added
- `octomap-core`: read-only `OcTree::cast_ray_detailed` (reports occupied hit, first unknown voxel and `RayStatus`) and `OcTree::bbx_occupancy_counts` (finest-resolution occupied/free/unknown counts in a box).
- C++ compat header: `changedKeysBegin()` / `changedKeysEnd()`, `isChangeDetectionEnabled()`, `OcTreeKey`, `KeyBoolMap::const_iterator`, `keyToCoord(key)` and `search(key)`.
- `octomap_rs_convert.hpp`: lossless in-memory conversion to and from the original `octomap::OcTree` (`toOctomap`, `fromOctomap`).
- Conversion benchmark, a script that renders the demo GIF from measured times, and raw benchmark output in `benchmarks/results`.

### Fixed
- Change detection now records the same voxels as C++ OctoMap: only newly created voxels and voxels that switch between free and occupied, and a voxel that switches back is removed again. Before, every touched voxel was recorded. The differential fuzzer now compares this list with C++.

### Changed
- **Behavior change:** the `bool` in Rust `OcTree::changed_keys()` is now upstream's "newly created" flag, not the occupancy state (use `search_key` for that). Python `changed_keys_coords()` still returns the current occupancy.
- Docs now limit "drop-in" to map files and ROS messages, and list how the C++ API differs from OctoMap.
- All benchmarks re-measured, with clearer names and descriptions.
- `OcTree::clear()` keeps recorded changes until `reset_change_detection()`, as in C++.

## [0.1.1] - 2026-12-23

### Fixed
- Python: prebuilt macOS wheel (Apple Silicon + Intel), and source installs from PyPI now link on macOS.
- Release: macOS command-line binary is one universal file for Apple Silicon + Intel.
- Docs: install with `pip install octomap-rs` and `cargo add octomap-core`.

## [0.1.0] - 2026-12-14

### Added
- **Core Octree Engine (`octomap-core`, `#![no_std]` + `alloc`):**
  - 64-bit depth-tagged Morton addressing (`MortonKey`) + 36-byte cache-linear `OctetBlock` storage across 64 lock-free depth-11 shards.
  - Zero-scatter chunk-partitioned Phase 1 dilated-Morton 3D DDA with per-thread 32 KB L1 direct-mapped deduplication filter + O(N) LSD radix sort + lock-free 64-shard Phase 2 updates and pruning.
  - **100% byte-for-byte `.bt` & `.ot` parity** with upstream C++ OctoMap 1.10 (`OcTree`, `ColorOcTree`, `OcTreeStamped`) plus ROS 2 `octomap_msgs/msg/Octomap` binary/full payload codecs.
  - Hierarchical empty-space skipping + block-cached `cast_ray` and Rayon-parallel `cast_ray_batch` / `search_batch`.
  - Zero-allocation branchless LCA `iter_leaves_bbx` for MoveIt 2 / Nav2 local-window queries.
  - Exact parallel 3D Euclidean Distance Field (`EsdfGrid`, unsigned & signed, smooth trilinear gradients — `17×–23×` faster than C++ `dynamicEDT3D` on 8 cores).
  - 2D projected `OccupancyGrid2D` (`nav_msgs/OccupancyGrid` compatible) and incremental change detection (`enable_change_detection`).
  - `OcTreeStamped` with sparse timestamp side-table and fast temporal ghost-obstacle decay (`degrade_outdated_nodes`).
- **C++ / ROS 2 FFI (`octomap-cxx`):**
  - Turnkey `CMakeLists.txt` / `package.xml`, raw `octomap_rs.h`, and header-only drop-in compatibility layer `octomap_rs_compat.hpp` mirroring upstream `octomap::OcTree`, `ColorOcTree`, `OcTreeStamped`, and `EsdfGrid`.
  - Verified with AddressSanitizer + UndefinedBehaviorSanitizer (`-fsanitize=address,undefined`).
- **Python + Zero-Copy NumPy Bindings (`octomap-py`):**
  - GIL-released PyO3 bindings (`OcTree`, `ColorOcTree`, `OcTreeStamped`, `EsdfGrid`) with zero-copy contiguous NumPy array support, zero-allocation `search_batch_into`, parallel multi-window BBX APIs, and `.pyi` type stubs.
- **CLI & Visualization:**
  - `octomap-cli` (`graph2tree`, `inspect`, `convert`, `benchmark`) and `benchmarks/python/rerun_side_by_side_demo.py`.
- **Hardening & Verification:**
  - Untrusted-header OOM-DoS guards on all `.bt` and `.ot` decoders, NaN/Inf/OOB resilience, 250k+ iteration randomized soak fuzzer, and 7 Golden Master differential tests against C++ OctoMap 1.10.
