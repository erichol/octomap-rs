# Usage Guide

`octomap-rs` runs compiled Rust underneath and exposes native bindings for **C++ / ROS 2**, **Python / NumPy**, **Rust**, and a **CLI**.

---

## 1. C++ & ROS 2 (`octomap-cxx`)

Drop [crates/octomap-cxx](../crates/octomap-cxx) into any CMake or ROS 2 `colcon` workspace (ships with [CMakeLists.txt](../crates/octomap-cxx/CMakeLists.txt), [package.xml](../crates/octomap-cxx/package.xml), and [octomap_rs_compat.hpp](../crates/octomap-cxx/include/octomap_rs_compat.hpp)).

### Using it in existing C++ code

Change the include and the namespace; the everyday functions have the same names, arguments and results as in OctoMap 1.10. What differs:

| | OctoMap | `octomap-rs` |
| :--- | :--- | :--- |
| `search()`, `updateNode()`, `setNodeValue()`, `setNodeColor()` | node pointer or `NULL` | a value that is empty if there is no voxel. Use `auto n = …`; `if (n)`, `n == nullptr`, `*n` and `n->getOccupancy()` work |
| Changing a node (`n->setLogOdds()`) | changes the map | not available; use `updateNode()` or `setNodeValue()` |
| Leaf iterators | depth-first, over the live map | same leaves in another order, over a snapshot |
| `getRoot()`, `getNodeChild()`, `begin_tree()`, own node types | yes | no |
| `deleteNode()` returns | an internal value, nearly always `false` | whether a voxel was deleted |
| `size()` after deleting a whole block | too high | correct |
| `OcTree::read(path)` | in `AbstractOcTree`, returns a raw pointer | `std::unique_ptr<OcTree>` |
| `octomap::OcTree` type | yes | convert, see below |

```cpp
#include "octomap_rs_compat.hpp"
using namespace octomap_rs::compat;

OcTree tree(0.05);
tree.setProbHit(0.7);
tree.setProbMiss(0.4);

Pointcloud cloud;
cloud.push_back(1.0f, 0.0f, 0.5f);
tree.insertPointCloud(cloud, point3d(0, 0, 0), /*maxrange=*/20.0);

// Queries, raycasting & leaf iteration (same method names as OctoMap 1.10)
if (auto n = tree.search(1.0f, 0.0f, 0.5f)) {
    bool occ = tree.isNodeOccupied(*n);
}
point3d hit;
tree.castRay(point3d(0, 0, 0), point3d(1, 0, 0.5f), hit, /*ignoreUnknown=*/true, 20.0);

for (auto it = tree.begin_leafs_bbx(point3d(-2, -2, 0), point3d(2, 2, 2)),
          end = tree.end_leafs_bbx(); it != end; ++it) {
    if (tree.isNodeOccupied(*it)) { auto c = it.getCoordinate(); }
}

// 3D ESDF (replaces DynamicEDTOctomap) & 2D Nav2 OccupancyGrid
auto esdf = tree.computeEsdfBbx(point3d(-4, -4, 0), point3d(4, 4, 2.5), 3.0f, false, /*signed=*/true);
float dist = 0.0f;
point3d grad;
esdf.getDistanceAndGradient(point3d(0.5f, 0.0f, 0.5f), dist, grad);

auto g2d = tree.toOccupancyGrid2D(0.1f, 1.8f, {-10.0f, -10.0f}, {10.0f, 10.0f});

// .bt / .ot files & ROS 2 octomap_msgs payloads
tree.writeBinary("map.bt");
auto ros_bytes = tree.toRosMsgBinary();
```

### Converting to and from `octomap::OcTree`

Libraries built on OctoMap, such as MoveIt, need the original type. `octomap_rs_convert.hpp` converts in memory and also needs upstream OctoMap (headers and `liboctomap`):

```cpp
#include "octomap_rs_convert.hpp"

std::unique_ptr<octomap::OcTree> original = toOctomap(tree);
toOctomap(tree, existing_tree);        // or fill an existing octomap::OcTree or derived class
OcTree fast = fromOctomap(*original);
```

All nodes, exact log-odds, resolution and sensor-model parameters are copied. Bounding-box limits and change-detection records are not. Each call copies the whole map (1.9 s for a map with 33 million nodes), so convert when a library needs it rather than after every scan. `ColorOcTree` and `OcTreeStamped` have no in-memory converter; use `.ot` files.

### ROS 2: replacing `octomap_server`

[`octomap_rs_server`](../ros2/octomap_rs_server) is upstream's `octomap_server` 2.3.1 with the map swapped for `octomap-rs`. Build it in your workspace (needs [Rust](https://rustup.rs)):

```bash
cd ~/ros2_ws/src && git clone https://github.com/erichol/octomap-rs.git
cd .. && rosdep install --from-paths src/octomap-rs/ros2 src/octomap-rs/crates/octomap-cxx --ignore-src -y
colcon build --packages-up-to octomap_rs_server
```

Then change the package name in your launch file. Everything else stays:

```diff
- <node pkg="octomap_server" exec="octomap_server_node" name="octomap_server">
+ <node pkg="octomap_rs_server" exec="octomap_server_node" name="octomap_server">
```

As a composable node, use package `octomap_rs_server` and plugin `octomap_rs_server::OctomapServer`.

It has the same node name, parameters, topics and services. A [test](../ros2/octomap_rs_server/test/compare_with_upstream.py) runs both servers side by side in CI and compares every message. Known differences:

- Voxels in `occupied_cells_vis_array`, `free_cells_vis_array` and `octomap_point_cloud_centers` come in another order.
- `incremental_2D_projection` is accepted, but the 2D map is always projected completely. In upstream 2.3.1 that option leaves updated areas unknown.
- `projected_map` with `max_depth` below 16 fills large voxels completely; upstream leaves parts of them out.
- `color_free.a` sets the transparency of free cells; upstream writes it into the red channel.
- `ground_filter.*` parameters can be changed while running; upstream ignores such changes.
- With `filter_ground_plane`, a scan without a transform to `base_frame_id` is skipped; upstream inserts it in the wrong place.
- `filter_speckles` has no effect, as in upstream.

Not included: the color, multilayer, tracking and static servers and `octomap_saver`. Upstream's `octomap_saver` works with this server.

The server uses all cores. To limit it, set `RAYON_NUM_THREADS`, for example `RAYON_NUM_THREADS=2 ros2 launch …`.

---

## 2. Python & Zero-Copy NumPy (`octomap-py`)

```bash
pip install octomap-rs
# Or from a checkout:
cd crates/octomap-py && maturin develop --release
```

```python
import numpy as np
import octomap_rs

tree = octomap_rs.OcTree(0.05)
tree.insert_point_cloud(points_nx3, origin=(0.0, 0.0, 0.0), max_range=20.0)

# Parallel vectorized queries (GIL-released, zero-copy NumPy input)
hits, hit_mask = tree.cast_ray_batch((0.0, 0.0, 0.0), dirs_nx3, ignore_unknown=True, max_range=20.0)
log_odds, known, occupied = tree.search_batch(query_points_nx3)

# Parallel exact 3D ESDF + gradients
esdf = tree.compute_esdf_bbx((-4, -4, 0), (4, 4, 2.5), max_dist=3.0, signed=True)
dists, grads = esdf.query_gradient_batch(traj_points_nx3)
volume_zyx = esdf.to_numpy()

# 2D Nav2 OccupancyGrid (-1 unknown, 0 free, 100 occupied)
grid_2d, origin_xy, res = tree.to_occupancy_grid_2d(z_min=0.1, z_max=1.8)

# Frontier exploration, normals, RGB & temporal decay
unknown_centers = tree.get_unknown_leaf_centers((-2, -2, 0), (2, 2, 2))
normals = tree.get_normals((1.0, 0.0, 0.5))

st = octomap_rs.OcTreeStamped(0.05)
st.insert_point_cloud_stamped(points_nx3, timestamp=100, origin=(0, 0, 0), max_range=20.0)
st.degrade_outdated_nodes_at(current_time=200, time_thres=30)
```

Full type stubs live in [crates/octomap-py/octomap_rs.pyi](../crates/octomap-py/octomap_rs.pyi).

---

## 3. Rust (`octomap-core`)

```bash
cargo add octomap-core
# Embedded / #![no_std] + alloc (no OS threads):
cargo add octomap-core --no-default-features
```

```rust
use glam::Vec3A;
use octomap_core::{Color, ColorOcTree, OcTree, OcTreeStamped};

let mut tree = OcTree::new(0.05);
tree.insert_point_cloud(&points, Vec3A::ZERO, 20.0, false, false);

let esdf = tree.compute_esdf_signed_bbx(Vec3A::splat(-4.0), Vec3A::splat(4.0), 3.0, false);
let (dist, grad) = esdf.distance_and_gradient(Vec3A::new(1.0, 0.0, 0.5)).unwrap();

let grid = tree.to_occupancy_grid_2d_auto(0.1, 1.8);
tree.write_bt_file("map.bt")?;
```

---

## 4. Controlling Parallelism / CPU Threads

By default, parallel operations use all CPU cores via Rayon. To cap threads or run strictly single-threaded:

- **Environment variable (C++, ROS 2, Python, Rust):**
  ```bash
  RAYON_NUM_THREADS=1 ./my_node
  RAYON_NUM_THREADS=4 python3 script.py
  ```
- **Runtime API (call once before the first parallel call):**
  - C++: `octomap_rs::compat::setNumThreads(4);`
  - Python: `octomap_rs.set_num_threads(4)`
- **Rust compile-time (no thread pool):**
  ```toml
  octomap-core = { version = "0.1", default-features = false, features = ["std"] }
  ```

---

## 5. CLI (`octomap-cli`)

```bash
cargo run --release -p octomap-cli -- graph2tree -i verification/golden-master/fixtures/spherical_scan.graph -o map.bt -r 0.05
cargo run --release -p octomap-cli -- inspect map.bt
cargo run --release -p octomap-cli -- convert -i map.ot -o map.bt
cargo run --release -p octomap-cli -- benchmark -r 0.05 -p 100000 -t 8
```
