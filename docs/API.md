# API reference

The Python and Rust APIs use the same function names. The C++ compat header (`octomap_rs_compat.hpp`) keeps OctoMap's own names (`insertPointCloud`, `castRay`, …); [USAGE.md](USAGE.md#using-it-in-existing-c-code) lists the few differences.

**Conventions**
- Points are `N×3` `float32` NumPy arrays in Python and `&[Vec3A]` (from [`glam`](https://docs.rs/glam)) in Rust. Single points are `(x, y, z)` tuples in Python and `Vec3A` in Rust.
- Units are meters. A `max_range` of `-1` means unlimited.
- Occupancy values are log-odds, as in OctoMap.
- In Rust, single-node edits by coordinate end in `_coord` (`update_node_coord`); the versions without the suffix take an `OcTreeKey`.

```python
import numpy as np, octomap_rs

tree = octomap_rs.OcTree(0.05)                                   # 5 cm voxels
tree.insert_point_cloud(points, origin=(0, 0, 1), max_range=20.0)
hit = tree.cast_ray((0, 0, 1), (1, 0, 0), ignore_unknown=True)  # first occupied voxel or None
tree.write_bt("map.bt")                                          # opens in octovis / ROS
```

## Create, load, save

| Python / Rust | What it does | C++ OctoMap |
| :--- | :--- | :--- |
| `OcTree(resolution)` / `OcTree::new(resolution)` | Empty map with the given voxel size (m) | `OcTree(res)` |
| `OcTree.read_bt(path)` / `OcTree::read_bt_file(path)` | Load a binary `.bt` map (occupied/free only) | `readBinary(path)` |
| `OcTree.read_ot(path)` / `OcTree::read_ot_file(path)` | Load a full `.ot` map (with probabilities) | `AbstractOcTree::read(path)` |
| `write_bt(path)` / `write_bt_file(path)` | Save as `.bt` | `writeBinary(path)` |
| `write_ot(path)` / `write_ot_file(path)` | Save as `.ot` | `write(path)` |
| `copy()` / `clone()` | Deep copy | `OcTree(const OcTree&)` |
| — / `to_bt_bytes()`, `from_bt_bytes(bytes)` | `.bt` to and from memory | `writeBinary(ostream)` |
| — / `to_ros_msg_binary()` | Payload for ROS `octomap_msgs/Octomap` | `octomap_msgs::binaryMapToMsg` |

## Build the map

| Python / Rust | What it does | C++ OctoMap |
| :--- | :--- | :--- |
| `insert_point_cloud(points, origin, max_range=-1, lazy_eval=False, discretize=False)` | Insert a scan: free space along every ray, occupied at every endpoint. Uses all cores | `insertPointCloud(pc, origin, maxrange, lazy, discretize)` |
| — / `insert_point_cloud_single_thread(...)` | Same, on one thread | `insertPointCloud` |
| — / `insert_point_cloud_with_transform(points, sensor_origin, frame_transform, ...)` | Same, transforming sensor-frame points with a `Mat4` pose first | `insertPointCloud(pc, origin, pose, ...)` |
| `insert_point_cloud_rays(points, origin, max_range=-1, lazy_eval=False)` | Ray by ray without merging duplicates (old OctoMap behavior) | `insertPointCloudRays` |
| — / `insert_ray(origin, end, max_range, lazy_eval)` | Insert a single ray | `insertRay` |
| `update_node(x, y, z, occupied, lazy_eval=False)` / `update_node_coord(coord, occupied, lazy_eval)` | Mark one voxel as hit or miss | `updateNode(point, occupied)` |
| `update_node_log_odds(x, y, z, delta, lazy_eval=False)` | Add a log-odds update to one voxel | `updateNode(point, float log_odds_update)` |
| `set_node_value(x, y, z, log_odds, lazy_eval=False)` | Set a voxel's log-odds directly | `setNodeValue` |
| `delete_node(x, y, z)` / `delete_node_coord(coord)` | Remove a voxel (it becomes unknown) | `deleteNode` |
| — / `insert_scan(ground, points, origin, max_range)` | Insert a scan like the ROS `octomap_server`: rays to `ground` points only clear space, and rays cut at `max_range` also clear their last voxel. C++: `insertScan` | `OctomapServer::insertScan` |
| `clear()` | Empty the map | `clear()` |

## Query

| Python / Rust | What it does | C++ OctoMap |
| :--- | :--- | :--- |
| `search(x, y, z)` / `search(coord)` | Log-odds at a point, or `None` if unknown | `search(point)` |
| `is_occupied(x, y, z)` | `True` if known and above the occupancy threshold | `isNodeOccupied(search(p))` |
| `search_batch(points)` | Many points at once (parallel). Python returns `(log_odds, known, occupied)` arrays | loop over `search` |
| `search_batch_into(points, out)` | Same, writing into a preallocated array (no allocation) | — |
| `cast_ray(origin, direction, ignore_unknown=False, max_range=-1)` | First occupied voxel along a ray, or `None` | `castRay(origin, dir, end, ignoreUnknown, maxRange)` |
| — / `cast_ray_detailed(origin, direction, max_range)` | Why a ray stopped: first occupied voxel (distance, center, log-odds), first unknown voxel, and `RayStatus::{Occupied, Unknown, Clear}` | — |
| `cast_ray_batch(origin, directions, ...)` | Many rays from one origin (parallel). Python returns `(end_points, hit_mask)` | loop over `castRay` |
| `compute_ray(origin, end)` | Centers of all voxels a ray passes through | `computeRay` / `computeRayKeys` |
| — / `leaves_at_depth(max_depth, bounds)` | All voxels of the map cut off at a depth, optionally in a key box | `begin_leafs(max_depth)`, `begin_leafs_bbx(min, max, max_depth)` |
| `get_occupied_voxels_bbx(min, max)` / `iter_leaves_bbx(min, max)` | Occupied voxels in a box. Python returns `(centers, sizes)` | `begin_leafs_bbx(min, max)` |
| — / `bbx_occupancy_counts(min, max)` | Occupied, free and unknown voxel counts in a box at the finest resolution (pruned leaves counted by volume) | — |
| `count_bbx_occupied_batch(mins, maxs)` | Number of occupied voxels in many boxes (parallel) | — |
| `get_unknown_leaf_centers(min, max, depth=0)` | Unknown space in a box, for frontier exploration | `getUnknownLeafCenters` |
| `get_normals(point, unknown_status=True)` | Surface normals of the voxel at a point | `getNormals` |
| `get_metric_bounds()` | Bounding box of the known map | `getMetricMin` / `getMetricMax` |
| `len(tree)` / `len()`, `num_leaf_nodes()`, `memory_usage()` | Size statistics | `size()`, `getNumLeafNodes()`, `memoryUsage()` |

## Planning outputs (not in OctoMap)

| Python / Rust | What it does | Replaces |
| :--- | :--- | :--- |
| `compute_esdf_bbx(min, max, max_dist=5.0, unknown_as_occupied=False, signed=False)` (Rust: `compute_esdf_bbx` / `compute_esdf_signed_bbx`) | Exact 3D distance-to-nearest-obstacle field in a box. Returns an `EsdfGrid` | `dynamicEDT3D` `DynamicEDTOctomap` |
| `EsdfGrid.distance(p)`, `distance_and_gradient(p)` | Distance (and its gradient) at a point | `getDistance`, `getDistanceAndClosestObstacle` |
| `EsdfGrid.query_batch(points)`, `query_gradient_batch(points)` | The same for many points | — |
| `EsdfGrid.to_numpy()` | The whole field as a `Z×Y×X` array | — |
| `to_occupancy_grid_2d(z_min, z_max, min_xy=None, max_xy=None)` | 2D map for Nav2: `-1` unknown, `0` free, `100` occupied. Python returns `(grid, origin_xy, resolution)` | the `octomap_server` projection |
| `enable_change_detection(True)`, `changed_keys_coords()`, `reset_change_detection()` | Voxels created or switched between free and occupied since the last reset, with their current state. Rust `changed_keys()` returns the C++ `newly created` flag instead | `enableChangeDetection`, `changedKeysBegin` |

## Maintenance and parameters

| Python / Rust | What it does | C++ OctoMap |
| :--- | :--- | :--- |
| `prune()` / `expand()` | Merge identical children / split them again | `prune()` / `expand()` |
| `update_inner_occupancy()` | Recompute parent values after `lazy_eval=True` inserts | `updateInnerOccupancy()` |
| `to_max_likelihood()` | Snap every voxel to fully occupied or free | `toMaxLikelihood()` |
| `shrink_to_fit()` | Return unused memory | — |
| `prob_hit`, `prob_miss`, `occupancy_thres`, `clamping_thres_min`, `clamping_thres_max` (Python properties; `set_prob_hit(p)` etc. in Rust) | Sensor model and thresholds, as probabilities | `setProbHit` etc. |
| `use_bbx_limit(True)`, `set_bbx_bounds(min, max)`, `in_bbx(...)` | Only update inside a bounding box | `useBBXLimit`, `setBBXMin/Max`, `inBBX` |
| `octomap_rs.set_num_threads(n)` / `RAYON_NUM_THREADS=n` | Cap the number of threads | — (OctoMap is single-threaded) |

## Other map types

| Python / Rust | What it adds | C++ OctoMap |
| :--- | :--- | :--- |
| `ColorOcTree(res)` + `insert_colored_point_cloud(points, rgb, origin, ...)` | RGB per voxel (`rgb` is an `N×3` `uint8` array) | `ColorOcTree` + `integrateNodeColor` |
| `OcTreeStamped(res)` + `insert_point_cloud_stamped(points, timestamp, origin, ...)` | Last-update time per voxel | `OcTreeStamped` |
| `degrade_outdated_nodes_at(now, time_thres)` / `degrade_outdated_nodes(time_thres)` | Fade out obstacles not seen for `time_thres` seconds (removes ghosts) | `degradeOutdatedNodes` |

## Command line

```bash
octomap-rs graph2tree -i scans.graph -o map.bt -r 0.05   # like OctoMap's graph2tree
octomap-rs inspect map.bt                                 # size, resolution, bounds
octomap-rs convert -i map.ot -o map.bt
```

More detail, ROS 2 setup and complete examples: [USAGE.md](USAGE.md). Full Rust signatures: [docs.rs/octomap-core](https://docs.rs/octomap-core). Full Python signatures: [`octomap_rs.pyi`](../crates/octomap-py/octomap_rs.pyi).
