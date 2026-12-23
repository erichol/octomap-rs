# octomap-rs (Python)

Python bindings for [`octomap-rs`](https://github.com/erichol/octomap-rs): a fast Rust re-implementation of
OctoMap 1.10 with byte-compatible `.bt`/`.ot` files, a built-in 3D ESDF and 2D occupancy grids.
NumPy arrays are passed zero-copy and the GIL is released during heavy work.

```python
import octomap_rs

tree = octomap_rs.OcTree(0.05)
tree.insert_point_cloud(points_nx3, origin=(0, 0, 0), max_range=20.0)
esdf = tree.compute_esdf_bbx((-4, -4, 0), (4, 4, 2.5), max_dist=3.0, signed=True)
tree.write_bt("map.bt")
```

See the [main README](https://github.com/erichol/octomap-rs) for benchmarks and the full API.
