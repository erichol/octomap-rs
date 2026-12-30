//! Zero-copy PyO3 + NumPy Python bindings for `octomap-rs` (`OcTree` & `ColorOcTree`).
//!
//! Releases the Python GIL (`py.allow_threads`) during all parallel Rust operations so
//! Rayon scales across all cores directly from Python / PyTorch / Isaac / Rerun scripts.

use glam::Vec3A;
use numpy::ndarray::{Array1, Array2, Array3};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray2, PyReadwriteArray1};
use octomap_core::{
    Color, ColorOcTree as CoreColorOcTree, EsdfGrid as CoreEsdfGrid, OcTree as CoreOcTree,
    OcTreeStamped as CoreOcTreeStamped,
};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;

fn extract_points_nx3(arr: &PyReadonlyArray2<'_, f32>) -> PyResult<Vec<Vec3A>> {
    let view = arr.as_array();
    if view.ncols() != 3 {
        return Err(PyValueError::new_err(format!(
            "expected shape (N, 3), got ({}, {})",
            view.nrows(),
            view.ncols()
        )));
    }
    let n = view.nrows();
    let mut pts = Vec::with_capacity(n);
    if let Some(slice) = view.as_slice() {
        let (chunks, _) = slice.as_chunks::<3>();
        for &[x, y, z] in chunks {
            pts.push(Vec3A::new(x, y, z));
        }
    } else {
        for row in view.rows() {
            pts.push(Vec3A::new(row[0], row[1], row[2]));
        }
    }
    Ok(pts)
}

fn extract_colors_nx3(arr: &PyReadonlyArray2<'_, u8>) -> PyResult<Vec<Color>> {
    let view = arr.as_array();
    if view.ncols() != 3 {
        return Err(PyValueError::new_err(format!(
            "expected RGB shape (N, 3), got ({}, {})",
            view.nrows(),
            view.ncols()
        )));
    }
    let n = view.nrows();
    let mut colors = Vec::with_capacity(n);
    if let Some(slice) = view.as_slice() {
        let (chunks, _) = slice.as_chunks::<3>();
        for &[r, g, b] in chunks {
            colors.push(Color::new(r, g, b));
        }
    } else {
        for row in view.rows() {
            colors.push(Color::new(row[0], row[1], row[2]));
        }
    }
    Ok(colors)
}

/// High-performance 3D probabilistic occupancy octree backed by cache-linear Morton `OctetBlock`s.
#[pyclass(name = "OcTree")]
pub struct PyOcTree {
    inner: CoreOcTree,
}

#[pymethods]
impl PyOcTree {
    #[new]
    #[pyo3(signature = (resolution = 0.05))]
    fn new(resolution: f64) -> PyResult<Self> {
        if resolution <= 0.0 || !resolution.is_finite() {
            return Err(PyValueError::new_err(
                "resolution must be positive and finite",
            ));
        }
        Ok(Self {
            inner: CoreOcTree::new(resolution),
        })
    }

    #[staticmethod]
    fn read_bt(py: Python<'_>, path: &str) -> PyResult<Self> {
        let path_owned = path.to_owned();
        let inner = py
            .allow_threads(move || CoreOcTree::read_bt_file(&path_owned))
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn read_ot(py: Python<'_>, path: &str) -> PyResult<Self> {
        let path_owned = path.to_owned();
        let inner = py
            .allow_threads(move || CoreOcTree::read_ot_file(&path_owned))
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    fn write_bt(&mut self, py: Python<'_>, path: &str) -> PyResult<()> {
        let path_owned = path.to_owned();
        py.allow_threads(|| self.inner.write_bt_file(&path_owned))
            .map_err(|e| PyIOError::new_err(e.to_string()))
    }

    fn write_ot(&self, py: Python<'_>, path: &str) -> PyResult<()> {
        let path_owned = path.to_owned();
        py.allow_threads(|| self.inner.write_ot_file(&path_owned))
            .map_err(|e| PyIOError::new_err(e.to_string()))
    }

    /// Inserts an `(N, 3)` `float32` NumPy point cloud with bit-exact C++ OctoMap 1.10 parity.
    #[pyo3(signature = (points, origin=(0.0, 0.0, 0.0), max_range=-1.0, lazy_eval=false, discretize=false))]
    fn insert_point_cloud(
        &mut self,
        py: Python<'_>,
        points: PyReadonlyArray2<'_, f32>,
        origin: (f32, f32, f32),
        max_range: f64,
        lazy_eval: bool,
        discretize: bool,
    ) -> PyResult<()> {
        let pts = extract_points_nx3(&points)?;
        let sensor_origin = Vec3A::new(origin.0, origin.1, origin.2);
        py.allow_threads(|| {
            self.inner
                .insert_point_cloud(&pts, sensor_origin, max_range, lazy_eval, discretize);
        });
        Ok(())
    }

    /// Casts a single ray from `origin` along `direction`, returning `(x, y, z)` or `None`.
    #[pyo3(signature = (origin, direction, ignore_unknown=false, max_range=-1.0))]
    fn cast_ray(
        &self,
        origin: (f32, f32, f32),
        direction: (f32, f32, f32),
        ignore_unknown: bool,
        max_range: f64,
    ) -> Option<(f32, f32, f32)> {
        self.inner
            .cast_ray(
                Vec3A::new(origin.0, origin.1, origin.2),
                Vec3A::new(direction.0, direction.1, direction.2),
                ignore_unknown,
                max_range,
            )
            .map(|h| (h.x, h.y, h.z))
    }

    /// Casts `(N, 3)` ray directions from a shared `origin` in parallel via Rayon (zero-copy input).
    /// Returns `(hits_nx3: np.ndarray[float32], hit_mask: np.ndarray[bool])`.
    #[pyo3(signature = (origin, directions, ignore_unknown=false, max_range=-1.0))]
    fn cast_ray_batch<'py>(
        &self,
        py: Python<'py>,
        origin: (f32, f32, f32),
        directions: PyReadonlyArray2<'py, f32>,
        ignore_unknown: bool,
        max_range: f64,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<bool>>)> {
        let view = directions.as_array();
        if view.ncols() != 3 {
            return Err(PyValueError::new_err(format!(
                "expected shape (N, 3), got ({}, {})",
                view.nrows(),
                view.ncols()
            )));
        }
        let n = view.nrows();
        let o = Vec3A::new(origin.0, origin.1, origin.2);

        let (hits_flat, mask_vec) = if let Some(slice) = view.as_slice() {
            let (chunks, _) = slice.as_chunks::<3>();
            py.allow_threads(|| {
                let mut hits_flat = vec![0.0f32; n * 3];
                let mut mask_vec = vec![false; n];
                hits_flat
                    .par_chunks_exact_mut(3)
                    .zip(mask_vec.par_iter_mut())
                    .zip(chunks.par_iter())
                    .for_each(|((h_out, m_out), &[dx, dy, dz])| {
                        if let Some(p) = self.inner.cast_ray(
                            o,
                            Vec3A::new(dx, dy, dz),
                            ignore_unknown,
                            max_range,
                        ) {
                            h_out[0] = p.x;
                            h_out[1] = p.y;
                            h_out[2] = p.z;
                            *m_out = true;
                        }
                    });
                (hits_flat, mask_vec)
            })
        } else {
            let dirs = extract_points_nx3(&directions)?;
            py.allow_threads(|| {
                let results =
                    self.inner
                        .cast_ray_batch_from_origin(o, &dirs, ignore_unknown, max_range);
                let mut hits_flat = vec![0.0f32; n * 3];
                let mut mask_vec = vec![false; n];
                for (i, h) in results.into_iter().enumerate() {
                    if let Some(p) = h {
                        hits_flat[i * 3] = p.x;
                        hits_flat[i * 3 + 1] = p.y;
                        hits_flat[i * 3 + 2] = p.z;
                        mask_vec[i] = true;
                    }
                }
                (hits_flat, mask_vec)
            })
        };

        let hits = Array2::from_shape_vec((n, 3), hits_flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((hits.into_pyarray(py), PyArray1::from_vec(py, mask_vec)))
    }

    /// Queries `(N, 3)` points in parallel (zero-copy input), returning `(log_odds, known_mask, occupied_mask)`.
    fn search_batch<'py>(
        &self,
        py: Python<'py>,
        points: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<(
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray1<bool>>,
    )> {
        let view = points.as_array();
        if view.ncols() != 3 {
            return Err(PyValueError::new_err(format!(
                "expected shape (N, 3), got ({}, {})",
                view.nrows(),
                view.ncols()
            )));
        }
        let n = view.nrows();
        let (lo, known, occ) = if let Some(slice) = view.as_slice() {
            let (chunks, _) = slice.as_chunks::<3>();
            py.allow_threads(|| {
                let mut lo = vec![0.0f32; n];
                let mut known = vec![false; n];
                let mut occ = vec![false; n];
                lo.par_iter_mut()
                    .zip(known.par_iter_mut())
                    .zip(occ.par_iter_mut())
                    .zip(chunks.par_iter())
                    .for_each(|(((l, k), o), &[x, y, z])| {
                        if let Some(node) = self.inner.search(Vec3A::new(x, y, z)) {
                            *l = node.log_odds;
                            *k = true;
                            *o = self.inner.is_node_occupied(&node);
                        }
                    });
                (lo, known, occ)
            })
        } else {
            let pts = extract_points_nx3(&points)?;
            py.allow_threads(|| {
                let res = self.inner.search_batch(&pts);
                let mut lo = vec![0.0f32; n];
                let mut known = vec![false; n];
                let mut occ = vec![false; n];
                for (i, node_opt) in res.into_iter().enumerate() {
                    if let Some(node) = node_opt {
                        lo[i] = node.log_odds;
                        known[i] = true;
                        occ[i] = self.inner.is_node_occupied(&node);
                    }
                }
                (lo, known, occ)
            })
        };
        Ok((
            PyArray1::from_vec(py, lo),
            PyArray1::from_vec(py, known),
            PyArray1::from_vec(py, occ),
        ))
    }

    /// Queries `(N, 3)` points in parallel (zero-copy input), returning a single `float32[N]`
    /// array of log-odds (`NaN` for unknown voxels) to minimize Python/NumPy allocation overhead.
    fn search_batch_log_odds<'py>(
        &self,
        py: Python<'py>,
        points: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let view = points.as_array();
        if view.ncols() != 3 {
            return Err(PyValueError::new_err(format!(
                "expected shape (N, 3), got ({}, {})",
                view.nrows(),
                view.ncols()
            )));
        }
        let n = view.nrows();
        let out = if let Some(slice) = view.as_slice() {
            let (chunks, _) = slice.as_chunks::<3>();
            py.allow_threads(|| {
                chunks
                    .par_iter()
                    .map(|&[x, y, z]| {
                        self.inner
                            .search(Vec3A::new(x, y, z))
                            .map_or(f32::NAN, |node| node.log_odds)
                    })
                    .collect::<Vec<f32>>()
            })
        } else {
            let pts = extract_points_nx3(&points)?;
            py.allow_threads(|| {
                let mut out = vec![f32::NAN; n];
                out.par_iter_mut()
                    .zip(pts.par_iter())
                    .for_each(|(slot, &p)| {
                        if let Some(node) = self.inner.search(p) {
                            *slot = node.log_odds;
                        }
                    });
                out
            })
        };
        Ok(PyArray1::from_vec(py, out))
    }

    /// Zero-allocation in-place parallel batch search: reads contiguous `(N, 3)` `points`
    /// zero-copy and writes log-odds (`NaN` = unknown) directly into caller-provided `out_log_odds[N]`.
    fn search_batch_into(
        &self,
        py: Python<'_>,
        points: PyReadonlyArray2<'_, f32>,
        mut out_log_odds: PyReadwriteArray1<'_, f32>,
    ) -> PyResult<()> {
        let p_view = points.as_array();
        if p_view.ncols() != 3 {
            return Err(PyValueError::new_err(format!(
                "expected points shape (N, 3), got ({}, {})",
                p_view.nrows(),
                p_view.ncols()
            )));
        }
        let n = p_view.nrows();
        let o_slice = out_log_odds
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("out_log_odds must be C-contiguous"))?;
        if o_slice.len() != n {
            return Err(PyValueError::new_err(format!(
                "out_log_odds length {} does not match points rows {}",
                o_slice.len(),
                n
            )));
        }

        if let Some(p_slice) = p_view.as_slice() {
            let (chunks, _) = p_slice.as_chunks::<3>();
            py.allow_threads(|| {
                o_slice
                    .par_iter_mut()
                    .zip(chunks.par_iter())
                    .for_each(|(slot, &[x, y, z])| {
                        *slot = self
                            .inner
                            .search(Vec3A::new(x, y, z))
                            .map_or(f32::NAN, |node| node.log_odds);
                    });
            });
        } else {
            let pts = extract_points_nx3(&points)?;
            py.allow_threads(|| {
                o_slice
                    .par_iter_mut()
                    .zip(pts.par_iter())
                    .for_each(|(slot, &p)| {
                        *slot = self.inner.search(p).map_or(f32::NAN, |node| node.log_odds);
                    });
            });
        }
        Ok(())
    }

    /// Extracts all occupied leaf voxels overlapping `[min_xyz, max_xyz]` via hierarchical BBX pruning.
    /// Returns `(centers_mx3: np.ndarray[float32], sizes_m: np.ndarray[float32])`.
    fn get_occupied_voxels_bbx<'py>(
        &self,
        py: Python<'py>,
        min_xyz: (f32, f32, f32),
        max_xyz: (f32, f32, f32),
    ) -> (Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<f32>>) {
        let min_v = Vec3A::new(min_xyz.0, min_xyz.1, min_xyz.2);
        let max_v = Vec3A::new(max_xyz.0, max_xyz.1, max_xyz.2);
        let items: Vec<(Vec3A, f32)> = py.allow_threads(|| {
            self.inner
                .iter_leaves_bbx(min_v, max_v)
                .filter_map(|(mk, n)| {
                    if self.inner.is_node_occupied(&n) {
                        let d = mk.depth();
                        Some((
                            self.inner.key_to_coord_at_depth(mk.to_key(), d),
                            self.inner.grid().node_size(d) as f32,
                        ))
                    } else {
                        None
                    }
                })
                .collect()
        });

        let m = items.len();
        let mut centers = Array2::<f32>::zeros((m, 3));
        let mut sizes = Array1::<f32>::zeros(m);
        for (i, (c, sz)) in items.into_iter().enumerate() {
            centers[[i, 0]] = c.x;
            centers[[i, 1]] = c.y;
            centers[[i, 2]] = c.z;
            sizes[i] = sz;
        }
        (centers.into_pyarray(py), sizes.into_pyarray(py))
    }

    /// Evaluates `M` bounding-box windows `(mins[M, 3], maxs[M, 3])` in parallel via Rayon in a
    /// single GIL-released call, returning `uint64[M]` occupied leaf counts (ideal for MoveIt/Nav2
    /// collision checks across candidate trajectory poses).
    fn count_bbx_occupied_batch<'py>(
        &self,
        py: Python<'py>,
        mins: PyReadonlyArray2<'py, f32>,
        maxs: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray1<u64>>> {
        let min_pts = extract_points_nx3(&mins)?;
        let max_pts = extract_points_nx3(&maxs)?;
        if min_pts.len() != max_pts.len() {
            return Err(PyValueError::new_err(
                "mins and maxs must have the same number of rows",
            ));
        }
        let counts: Vec<u64> = py.allow_threads(|| {
            min_pts
                .par_iter()
                .zip(max_pts.par_iter())
                .map(|(&lo, &hi)| {
                    self.inner
                        .iter_leaves_bbx(lo, hi)
                        .filter(|(_, n)| self.inner.is_node_occupied(n))
                        .count() as u64
                })
                .collect()
        });
        Ok(PyArray1::from_vec(py, counts))
    }

    /// Extracts all occupied leaf voxels across `M` bounding-box windows in parallel via Rayon in a
    /// single GIL-released call. Returns `(offsets[M+1], centers[K, 3], sizes[K])`.
    fn get_occupied_voxels_bbx_batch<'py>(
        &self,
        py: Python<'py>,
        mins: PyReadonlyArray2<'py, f32>,
        maxs: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<(
        Bound<'py, PyArray1<u64>>,
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray1<f32>>,
    )> {
        let min_pts = extract_points_nx3(&mins)?;
        let max_pts = extract_points_nx3(&maxs)?;
        if min_pts.len() != max_pts.len() {
            return Err(PyValueError::new_err(
                "mins and maxs must have the same number of rows",
            ));
        }
        let (offsets, centers_flat, sizes) = py.allow_threads(|| {
            let per_win: Vec<Vec<(Vec3A, f32)>> = min_pts
                .par_iter()
                .zip(max_pts.par_iter())
                .map(|(&lo, &hi)| {
                    self.inner
                        .iter_leaves_bbx(lo, hi)
                        .filter_map(|(mk, n)| {
                            if self.inner.is_node_occupied(&n) {
                                let d = mk.depth();
                                Some((
                                    self.inner.key_to_coord_at_depth(mk.to_key(), d),
                                    self.inner.grid().node_size(d) as f32,
                                ))
                            } else {
                                None
                            }
                        })
                        .collect()
                })
                .collect();

            let mut offsets = Vec::with_capacity(per_win.len() + 1);
            offsets.push(0u64);
            let mut total = 0usize;
            for w in &per_win {
                total += w.len();
                offsets.push(total as u64);
            }
            let mut centers_flat = Vec::with_capacity(total * 3);
            let mut sizes = Vec::with_capacity(total);
            for w in per_win {
                for (c, sz) in w {
                    centers_flat.push(c.x);
                    centers_flat.push(c.y);
                    centers_flat.push(c.z);
                    sizes.push(sz);
                }
            }
            (offsets, centers_flat, sizes)
        });

        let total = sizes.len();
        let centers = Array2::from_shape_vec((total, 3), centers_flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((
            PyArray1::from_vec(py, offsets),
            centers.into_pyarray(py),
            PyArray1::from_vec(py, sizes),
        ))
    }

    fn prune(&mut self, py: Python<'_>) {
        py.allow_threads(|| self.inner.prune());
    }

    fn expand(&mut self, py: Python<'_>) {
        py.allow_threads(|| self.inner.expand());
    }

    fn update_inner_occupancy(&mut self, py: Python<'_>) {
        py.allow_threads(|| self.inner.update_inner_occupancy());
    }

    fn shrink_to_fit(&mut self) {
        self.inner.shrink_to_fit();
    }

    fn clear(&mut self) {
        self.inner.clear();
    }

    fn copy(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }

    #[getter]
    fn resolution(&self) -> f64 {
        self.inner.resolution()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn num_leaf_nodes(&self) -> usize {
        self.inner.num_leaf_nodes()
    }

    fn memory_usage(&self) -> usize {
        self.inner.memory_usage()
    }

    /// Enables or disables incremental change detection (zero overhead when disabled).
    fn enable_change_detection(&mut self, enable: bool) {
        self.inner.enable_change_detection(enable);
    }

    fn is_change_detection_enabled(&self) -> bool {
        self.inner.is_change_detection_enabled()
    }

    fn num_changed_keys(&self) -> usize {
        self.inner.num_changed_keys()
    }

    fn reset_change_detection(&mut self) {
        self.inner.reset_change_detection();
    }

    /// Returns `(centers[K, 3]: float32, occupied[K]: bool)` for all voxels that were created or
    /// switched between free and occupied since reset. `occupied` is the current state.
    fn changed_keys_coords<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<bool>>)> {
        let n = self.inner.num_changed_keys();
        let mut coords = Vec::with_capacity(n * 3);
        let mut occ = Vec::with_capacity(n);
        for &k in self.inner.changed_keys().keys() {
            let c = self.inner.key_to_coord(k);
            coords.push(c.x);
            coords.push(c.y);
            coords.push(c.z);
            let node = self.inner.search_key(k, 16);
            occ.push(node.is_some_and(|n| self.inner.is_node_occupied(&n)));
        }
        let arr = Array2::from_shape_vec((n, 3), coords)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((arr.into_pyarray(py), PyArray1::from_vec(py, occ)))
    }

    /// Computes a parallel exact 3D Euclidean Distance Field (unsigned or signed) over `[min_xyz, max_xyz]`.
    #[pyo3(signature = (min_xyz, max_xyz, max_dist=5.0, unknown_as_occupied=false, signed=false))]
    fn compute_esdf_bbx(
        &self,
        py: Python<'_>,
        min_xyz: (f32, f32, f32),
        max_xyz: (f32, f32, f32),
        max_dist: f32,
        unknown_as_occupied: bool,
        signed: bool,
    ) -> PyEsdfGrid {
        let min_v = Vec3A::new(min_xyz.0, min_xyz.1, min_xyz.2);
        let max_v = Vec3A::new(max_xyz.0, max_xyz.1, max_xyz.2);
        let inner = py.allow_threads(|| {
            if signed {
                self.inner
                    .compute_esdf_signed_bbx(min_v, max_v, max_dist, unknown_as_occupied)
            } else {
                self.inner
                    .compute_esdf_bbx(min_v, max_v, max_dist, unknown_as_occupied)
            }
        });
        PyEsdfGrid { inner }
    }

    /// Projects height slice `[z_min, z_max]` into a 2D ROS 2 `nav_msgs/OccupancyGrid`-compatible
    /// `int8[height, width]` NumPy array (`-1` unknown, `0` free, `100` occupied), plus `(origin_x, origin_y)` and `resolution`.
    #[pyo3(signature = (z_min, z_max, min_xy=None, max_xy=None))]
    fn to_occupancy_grid_2d<'py>(
        &self,
        py: Python<'py>,
        z_min: f32,
        z_max: f32,
        min_xy: Option<(f32, f32)>,
        max_xy: Option<(f32, f32)>,
    ) -> PyResult<(Bound<'py, PyArray2<i8>>, (f64, f64), f64)> {
        let g = py.allow_threads(|| match (min_xy, max_xy) {
            (Some(lo), Some(hi)) => {
                self.inner
                    .to_occupancy_grid_2d(z_min, z_max, [lo.0, lo.1], [hi.0, hi.1])
            }
            _ => self.inner.to_occupancy_grid_2d_auto(z_min, z_max),
        });
        let arr = Array2::from_shape_vec((g.height, g.width), g.data)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((arr.into_pyarray(py), (g.origin_x, g.origin_y), g.resolution))
    }

    // ---- Sensor Model Parameters ----

    #[getter]
    fn occupancy_thres(&self) -> f64 {
        self.inner.occupancy_thres()
    }
    #[setter]
    fn set_occupancy_thres(&mut self, prob: f64) {
        self.inner.set_occupancy_thres(prob);
    }

    #[getter]
    fn prob_hit(&self) -> f64 {
        self.inner.prob_hit()
    }
    #[setter]
    fn set_prob_hit(&mut self, prob: f64) {
        self.inner.set_prob_hit(prob);
    }

    #[getter]
    fn prob_miss(&self) -> f64 {
        self.inner.prob_miss()
    }
    #[setter]
    fn set_prob_miss(&mut self, prob: f64) {
        self.inner.set_prob_miss(prob);
    }

    #[getter]
    fn clamping_thres_min(&self) -> f64 {
        self.inner.clamping_thres_min()
    }
    #[setter]
    fn set_clamping_thres_min(&mut self, prob: f64) {
        self.inner.set_clamping_thres_min(prob);
    }

    #[getter]
    fn clamping_thres_max(&self) -> f64 {
        self.inner.clamping_thres_max()
    }
    #[setter]
    fn set_clamping_thres_max(&mut self, prob: f64) {
        self.inner.set_clamping_thres_max(prob);
    }

    // ---- Workspace BBX Limits ----

    fn use_bbx_limit(&mut self, enable: bool) {
        self.inner.use_bbx_limit(enable);
    }

    fn bbx_set(&self) -> bool {
        self.inner.bbx_set()
    }

    fn set_bbx_min(&mut self, min_xyz: (f32, f32, f32)) -> bool {
        self.inner
            .set_bbx_min(Vec3A::new(min_xyz.0, min_xyz.1, min_xyz.2))
    }

    fn set_bbx_max(&mut self, max_xyz: (f32, f32, f32)) -> bool {
        self.inner
            .set_bbx_max(Vec3A::new(max_xyz.0, max_xyz.1, max_xyz.2))
    }

    fn set_bbx_bounds(&mut self, min_xyz: (f32, f32, f32), max_xyz: (f32, f32, f32)) -> bool {
        self.inner.set_bbx_bounds(
            Vec3A::new(min_xyz.0, min_xyz.1, min_xyz.2),
            Vec3A::new(max_xyz.0, max_xyz.1, max_xyz.2),
        )
    }

    fn in_bbx(&self, x: f32, y: f32, z: f32) -> bool {
        self.inner.in_bbx(Vec3A::new(x, y, z))
    }

    // ---- Metric Bounds, Custom Updates & Delete ----

    fn get_metric_bounds(&self) -> Option<((f32, f32, f32), (f32, f32, f32))> {
        self.inner
            .get_metric_bounds()
            .map(|(lo, hi)| ((lo.x, lo.y, lo.z), (hi.x, hi.y, hi.z)))
    }

    #[pyo3(signature = (x, y, z, occupied, lazy_eval=false))]
    fn update_node(&mut self, x: f32, y: f32, z: f32, occupied: bool, lazy_eval: bool) -> bool {
        self.inner
            .update_node_coord(Vec3A::new(x, y, z), occupied, lazy_eval)
            .is_some()
    }

    fn is_occupied(&self, x: f32, y: f32, z: f32) -> bool {
        self.inner
            .search(Vec3A::new(x, y, z))
            .is_some_and(|n| self.inner.is_node_occupied(&n))
    }

    fn search(&self, x: f32, y: f32, z: f32) -> Option<f32> {
        self.inner.search(Vec3A::new(x, y, z)).map(|n| n.log_odds)
    }

    #[pyo3(signature = (x, y, z, log_odds_update, lazy_eval=false))]
    fn update_node_log_odds(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        log_odds_update: f32,
        lazy_eval: bool,
    ) -> bool {
        self.inner
            .update_node_log_odds_coord(Vec3A::new(x, y, z), log_odds_update, lazy_eval)
            .is_some()
    }

    #[pyo3(signature = (x, y, z, log_odds_value, lazy_eval=false))]
    fn set_node_value(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        log_odds_value: f32,
        lazy_eval: bool,
    ) -> bool {
        self.inner
            .set_node_value_coord(Vec3A::new(x, y, z), log_odds_value, lazy_eval)
            .is_some()
    }

    fn delete_node(&mut self, x: f32, y: f32, z: f32) -> bool {
        self.inner.delete_node_coord(Vec3A::new(x, y, z))
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_max_likelihood(&mut self, py: Python<'_>) {
        py.allow_threads(|| self.inner.to_max_likelihood());
    }

    // ---- Rays, Frontier Unknown Centers & Normals ----

    #[pyo3(signature = (points, origin=(0.0, 0.0, 0.0), max_range=-1.0, lazy_eval=false))]
    fn insert_point_cloud_rays(
        &mut self,
        py: Python<'_>,
        points: PyReadonlyArray2<'_, f32>,
        origin: (f32, f32, f32),
        max_range: f64,
        lazy_eval: bool,
    ) -> PyResult<()> {
        let pts = extract_points_nx3(&points)?;
        let o = Vec3A::new(origin.0, origin.1, origin.2);
        py.allow_threads(|| {
            self.inner
                .insert_point_cloud_rays(&pts, o, max_range, lazy_eval);
        });
        Ok(())
    }

    fn compute_ray<'py>(
        &self,
        py: Python<'py>,
        origin: (f32, f32, f32),
        end: (f32, f32, f32),
    ) -> PyResult<Option<Bound<'py, PyArray2<f32>>>> {
        let o = Vec3A::new(origin.0, origin.1, origin.2);
        let e = Vec3A::new(end.0, end.1, end.2);
        match self.inner.compute_ray(o, e) {
            Some(pts) => {
                let n = pts.len();
                let mut flat = Vec::with_capacity(n * 3);
                for p in pts {
                    flat.push(p.x);
                    flat.push(p.y);
                    flat.push(p.z);
                }
                let arr = Array2::from_shape_vec((n, 3), flat)
                    .map_err(|err| PyValueError::new_err(err.to_string()))?;
                Ok(Some(arr.into_pyarray(py)))
            }
            None => Ok(None),
        }
    }

    #[pyo3(signature = (min_xyz, max_xyz, depth=0))]
    fn get_unknown_leaf_centers<'py>(
        &self,
        py: Python<'py>,
        min_xyz: (f32, f32, f32),
        max_xyz: (f32, f32, f32),
        depth: u8,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let lo = Vec3A::new(min_xyz.0, min_xyz.1, min_xyz.2);
        let hi = Vec3A::new(max_xyz.0, max_xyz.1, max_xyz.2);
        let pts = py.allow_threads(|| self.inner.get_unknown_leaf_centers(lo, hi, depth));
        let n = pts.len();
        let mut flat = Vec::with_capacity(n * 3);
        for p in pts {
            flat.push(p.x);
            flat.push(p.y);
            flat.push(p.z);
        }
        let arr = Array2::from_shape_vec((n, 3), flat)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        Ok(arr.into_pyarray(py))
    }

    #[pyo3(signature = (point, unknown_status=true))]
    fn get_normals<'py>(
        &self,
        py: Python<'py>,
        point: (f32, f32, f32),
        unknown_status: bool,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let norms = self
            .inner
            .get_normals(Vec3A::new(point.0, point.1, point.2), unknown_status);
        let n = norms.len();
        let mut flat = Vec::with_capacity(n * 3);
        for v in norms {
            flat.push(v.x);
            flat.push(v.y);
            flat.push(v.z);
        }
        let arr = Array2::from_shape_vec((n, 3), flat)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        Ok(arr.into_pyarray(py))
    }
}

/// Dense exact 3D Euclidean Distance Field (`EsdfGrid`) for motion planning, gradients, and RL rewards.
#[pyclass(name = "EsdfGrid")]
pub struct PyEsdfGrid {
    inner: CoreEsdfGrid,
}

#[pymethods]
impl PyEsdfGrid {
    fn distance(&self, coord: (f32, f32, f32)) -> Option<f32> {
        self.inner.distance(Vec3A::new(coord.0, coord.1, coord.2))
    }

    fn distance_and_gradient(&self, coord: (f32, f32, f32)) -> Option<(f32, (f32, f32, f32))> {
        self.inner
            .distance_and_gradient(Vec3A::new(coord.0, coord.1, coord.2))
            .map(|(d, g)| (d, (g.x, g.y, g.z)))
    }

    /// Parallel zero-copy batch ESDF distance query (`NaN` outside grid bounds).
    fn query_batch<'py>(
        &self,
        py: Python<'py>,
        points: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let view = points.as_array();
        if view.ncols() != 3 {
            return Err(PyValueError::new_err(format!(
                "expected shape (N, 3), got ({}, {})",
                view.nrows(),
                view.ncols()
            )));
        }
        let out = if let Some(slice) = view.as_slice() {
            let (chunks, _) = slice.as_chunks::<3>();
            py.allow_threads(|| {
                chunks
                    .par_iter()
                    .map(|&[x, y, z]| self.inner.distance(Vec3A::new(x, y, z)).unwrap_or(f32::NAN))
                    .collect::<Vec<f32>>()
            })
        } else {
            let pts = extract_points_nx3(&points)?;
            py.allow_threads(|| self.inner.query_batch(&pts))
        };
        Ok(PyArray1::from_vec(py, out))
    }

    /// Parallel zero-copy batch trilinear ESDF distance & gradient query `(dists[N], grads[N, 3])`.
    fn query_gradient_batch<'py>(
        &self,
        py: Python<'py>,
        points: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<(Bound<'py, PyArray1<f32>>, Bound<'py, PyArray2<f32>>)> {
        let view = points.as_array();
        if view.ncols() != 3 {
            return Err(PyValueError::new_err(format!(
                "expected shape (N, 3), got ({}, {})",
                view.nrows(),
                view.ncols()
            )));
        }
        let n = view.nrows();
        let (dists, grads_flat) = if let Some(slice) = view.as_slice() {
            let (chunks, _) = slice.as_chunks::<3>();
            py.allow_threads(|| {
                let mut dists = vec![f32::NAN; n];
                let mut grads_flat = vec![0.0f32; n * 3];
                dists
                    .par_iter_mut()
                    .zip(grads_flat.par_chunks_exact_mut(3))
                    .zip(chunks.par_iter())
                    .for_each(|((d_out, g_out), &[x, y, z])| {
                        if let Some((d, g)) = self.inner.distance_and_gradient(Vec3A::new(x, y, z))
                        {
                            *d_out = d;
                            g_out[0] = g.x;
                            g_out[1] = g.y;
                            g_out[2] = g.z;
                        }
                    });
                (dists, grads_flat)
            })
        } else {
            let pts = extract_points_nx3(&points)?;
            py.allow_threads(|| {
                let (d, g) = self.inner.query_gradient_batch(&pts);
                let mut gf = Vec::with_capacity(n * 3);
                for v in g {
                    gf.push(v.x);
                    gf.push(v.y);
                    gf.push(v.z);
                }
                (d, gf)
            })
        };
        let grads = Array2::from_shape_vec((n, 3), grads_flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((PyArray1::from_vec(py, dists), grads.into_pyarray(py)))
    }

    /// Returns the full 3D ESDF volume as a `float32[nz, ny, nx]` NumPy array.
    fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let [nx, ny, nz] = self.inner.dims();
        let arr = Array3::from_shape_vec((nz, ny, nx), self.inner.raw_distances().to_vec())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py))
    }

    #[getter]
    fn dims(&self) -> (usize, usize, usize) {
        let [nx, ny, nz] = self.inner.dims();
        (nx, ny, nz)
    }

    #[getter]
    fn origin(&self) -> (f32, f32, f32) {
        let o = self.inner.origin();
        (o.x, o.y, o.z)
    }

    #[getter]
    fn resolution(&self) -> f64 {
        self.inner.resolution()
    }

    #[getter]
    fn max_dist(&self) -> f32 {
        self.inner.max_dist()
    }

    #[getter]
    fn is_signed(&self) -> bool {
        self.inner.is_signed()
    }
}

/// Timestamped probabilistic occupancy octree (`OcTreeStamped`) with fast temporal obstacle decay.
#[pyclass(name = "OcTreeStamped")]
pub struct PyOcTreeStamped {
    inner: CoreOcTreeStamped,
}

#[pymethods]
impl PyOcTreeStamped {
    #[new]
    #[pyo3(signature = (resolution = 0.05))]
    fn new(resolution: f64) -> PyResult<Self> {
        if resolution <= 0.0 || !resolution.is_finite() {
            return Err(PyValueError::new_err(
                "resolution must be positive and finite",
            ));
        }
        Ok(Self {
            inner: CoreOcTreeStamped::new(resolution),
        })
    }

    #[staticmethod]
    fn read_ot(py: Python<'_>, path: &str) -> PyResult<Self> {
        let path_owned = path.to_owned();
        let inner = py
            .allow_threads(move || CoreOcTreeStamped::read_ot_file(&path_owned))
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    fn write_ot(&self, py: Python<'_>, path: &str) -> PyResult<()> {
        let path_owned = path.to_owned();
        py.allow_threads(|| self.inner.write_ot_file(&path_owned))
            .map_err(|e| PyIOError::new_err(e.to_string()))
    }

    fn write_bt(&mut self, py: Python<'_>, path: &str) -> PyResult<()> {
        let path_owned = path.to_owned();
        py.allow_threads(|| self.inner.write_bt_file(&path_owned))
            .map_err(|e| PyIOError::new_err(e.to_string()))
    }

    #[pyo3(signature = (points, timestamp, origin=(0.0, 0.0, 0.0), max_range=-1.0, lazy_eval=false, discretize=false))]
    fn insert_point_cloud_stamped(
        &mut self,
        py: Python<'_>,
        points: PyReadonlyArray2<'_, f32>,
        timestamp: u32,
        origin: (f32, f32, f32),
        max_range: f64,
        lazy_eval: bool,
        discretize: bool,
    ) -> PyResult<()> {
        let pts = extract_points_nx3(&points)?;
        let o = Vec3A::new(origin.0, origin.1, origin.2);
        py.allow_threads(|| {
            self.inner
                .insert_point_cloud_stamped(&pts, o, timestamp, max_range, lazy_eval, discretize);
        });
        Ok(())
    }

    fn degrade_outdated_nodes_at(
        &mut self,
        py: Python<'_>,
        current_time: u32,
        time_thres: u32,
    ) -> usize {
        py.allow_threads(|| {
            self.inner
                .degrade_outdated_nodes_at(current_time, time_thres)
        })
    }

    fn degrade_outdated_nodes(&mut self, py: Python<'_>, time_thres: u32) -> usize {
        py.allow_threads(|| self.inner.degrade_outdated_nodes(time_thres))
    }

    fn prune(&mut self, py: Python<'_>) {
        py.allow_threads(|| self.inner.prune());
    }

    #[getter]
    fn last_update_time(&self) -> u32 {
        self.inner.get_last_update_time()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn num_leaf_nodes(&self) -> usize {
        self.inner.num_leaf_nodes()
    }

    fn num_stamped_nodes(&self) -> usize {
        self.inner.num_stamped_nodes()
    }

    fn memory_usage(&self) -> usize {
        self.inner.memory_usage()
    }
}

/// RGB-colored 3D probabilistic occupancy octree (`ColorOcTree`) with zero-copy NumPy input.
#[pyclass(name = "ColorOcTree")]
pub struct PyColorOcTree {
    inner: CoreColorOcTree,
}

#[pymethods]
impl PyColorOcTree {
    #[new]
    #[pyo3(signature = (resolution = 0.05))]
    fn new(resolution: f64) -> PyResult<Self> {
        if resolution <= 0.0 || !resolution.is_finite() {
            return Err(PyValueError::new_err(
                "resolution must be positive and finite",
            ));
        }
        Ok(Self {
            inner: CoreColorOcTree::new(resolution),
        })
    }

    #[staticmethod]
    fn read_ot(py: Python<'_>, path: &str) -> PyResult<Self> {
        let path_owned = path.to_owned();
        let inner = py
            .allow_threads(move || CoreColorOcTree::read_ot_file(&path_owned))
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    fn write_ot(&self, py: Python<'_>, path: &str) -> PyResult<()> {
        let path_owned = path.to_owned();
        py.allow_threads(|| self.inner.write_ot_file(&path_owned))
            .map_err(|e| PyIOError::new_err(e.to_string()))
    }

    fn write_bt(&mut self, py: Python<'_>, path: &str) -> PyResult<()> {
        let path_owned = path.to_owned();
        py.allow_threads(|| self.inner.write_bt_file(&path_owned))
            .map_err(|e| PyIOError::new_err(e.to_string()))
    }

    #[pyo3(signature = (points, rgb, origin=(0.0, 0.0, 0.0), max_range=-1.0, lazy_eval=false, discretize=false))]
    fn insert_colored_point_cloud(
        &mut self,
        py: Python<'_>,
        points: PyReadonlyArray2<'_, f32>,
        rgb: PyReadonlyArray2<'_, u8>,
        origin: (f32, f32, f32),
        max_range: f64,
        lazy_eval: bool,
        discretize: bool,
    ) -> PyResult<()> {
        let pts = extract_points_nx3(&points)?;
        let cols = extract_colors_nx3(&rgb)?;
        if pts.len() != cols.len() {
            return Err(PyValueError::new_err(
                "points and rgb must have the same number of rows",
            ));
        }
        let o = Vec3A::new(origin.0, origin.1, origin.2);
        py.allow_threads(|| {
            self.inner
                .insert_colored_point_cloud(&pts, &cols, o, max_range, lazy_eval, discretize);
        });
        Ok(())
    }

    fn prune(&mut self, py: Python<'_>) {
        py.allow_threads(|| self.inner.prune());
    }

    fn update_inner_occupancy(&mut self, py: Python<'_>) {
        py.allow_threads(|| self.inner.update_inner_occupancy());
    }

    #[getter]
    fn resolution(&self) -> f64 {
        self.inner.resolution()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn num_leaf_nodes(&self) -> usize {
        self.inner.num_leaf_nodes()
    }

    fn num_colored_nodes(&self) -> usize {
        self.inner.num_colored_nodes()
    }

    fn memory_usage(&self) -> usize {
        self.inner.memory_usage()
    }
}

/// Configures the global Rayon worker thread count (call once before the first parallel operation).
/// Returns `True` if applied, `False` if the thread pool was already initialized or `num_threads == 0`.
#[pyfunction]
fn set_num_threads(num_threads: usize) -> bool {
    if num_threads == 0 {
        return false;
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build_global()
        .is_ok()
}

/// Returns the active number of Rayon worker threads.
#[pyfunction]
fn current_num_threads() -> usize {
    rayon::current_num_threads()
}

#[pymodule]
fn octomap_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(set_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(current_num_threads, m)?)?;
    m.add_class::<PyOcTree>()?;
    m.add_class::<PyColorOcTree>()?;
    m.add_class::<PyEsdfGrid>()?;
    m.add_class::<PyOcTreeStamped>()?;
    Ok(())
}
