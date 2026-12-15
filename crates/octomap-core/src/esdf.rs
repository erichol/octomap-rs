//! Fast parallel exact 3D Euclidean Signed/Unsigned Distance Field (`EsdfGrid`)
//! computed directly from an [`OcTree`] bounding box via the $O(N)$ separable
//! Felzenszwalb–Huttenlocher (2012) squared Euclidean distance transform.
//!
//! Designed for modern motion planners (UAV EGO-Planner / Fast-Planner, MoveIt 2
//! CHOMP / STOMP / TrajOpt, MPPI, quadruped collision avoidance, and RL reward shaping)
//! as a drop-in, multi-core replacement for upstream C++ `dynamicEDT3D`.

use alloc::vec;
use alloc::vec::Vec;
use glam::Vec3A;

#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::key::{OcTreeKey, TREE_DEPTH, TREE_KEY_LIMIT, TREE_MAX_VAL};
use crate::octree::OcTree;

const EDT_INF: f32 = 1e20;
const EDT_INF_THRESHOLD: f32 = 1e19;

/// Exact 1D Felzenszwalb–Huttenlocher squared Euclidean distance transform.
///
/// Computes `out[x] = min_q ((x - q)^2 + f[q])` in $O(n)$ time with zero `NaN`s even on all-`INF` lines.
#[inline]
fn edt_1d_fh(f: &[f32], out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    if n == 0 {
        return;
    }

    // Find first finite element
    let mut first = 0usize;
    while first < n && f[first] >= EDT_INF_THRESHOLD {
        first += 1;
    }
    if first == n {
        out.fill(EDT_INF);
        return;
    }

    let mut k = 0usize;
    v[0] = first;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;

    for q in (first + 1)..n {
        let fq = f[q];
        if fq >= EDT_INF_THRESHOLD {
            continue;
        }
        let qf = q as f32;
        let fq_qq = fq + qf * qf;
        loop {
            let vk_idx = v[k];
            let vk = vk_idx as f32;
            let s = (fq_qq - (f[vk_idx] + vk * vk)) / (2.0 * (qf - vk));
            if s <= z[k] {
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }

    let mut idx = 0usize;
    for (q, dst) in out.iter_mut().enumerate() {
        let qf = q as f32;
        while z[idx + 1] < qf {
            idx += 1;
        }
        let best = v[idx];
        let d = qf - best as f32;
        *dst = d * d + f[best];
    }
}

/// Runs the 3-pass separable 3D squared Euclidean distance transform in-place on `grid`
/// (layout `z * (nx * ny) + y * nx + x`, values `0.0` at obstacles and `EDT_INF` elsewhere).
fn compute_squared_edt_3d(grid: &mut [f32], nx: usize, ny: usize, nz: usize) {
    let stride_z = nx * ny;
    if nx == 0 || ny == 0 || nz == 0 {
        return;
    }

    // Pass 1: Along X (contiguous stride-1 rows!)
    #[cfg(feature = "rayon")]
    if ny * nz >= 64 && rayon::current_num_threads() > 1 {
        grid.par_chunks_exact_mut(nx).for_each_init(
            || (vec![0.0f32; nx], vec![0usize; nx], vec![0.0f32; nx + 1]),
            |(row_in, v, z), row| {
                row_in.copy_from_slice(row);
                edt_1d_fh(row_in, row, v, z);
            },
        );
    } else {
        let mut row_in = vec![0.0f32; nx];
        let mut v = vec![0usize; nx];
        let mut z = vec![0.0f32; nx + 1];
        for row in grid.chunks_exact_mut(nx) {
            row_in.copy_from_slice(row);
            edt_1d_fh(&row_in, row, &mut v, &mut z);
        }
    }

    #[cfg(not(feature = "rayon"))]
    {
        let mut row_in = vec![0.0f32; nx];
        let mut v = vec![0usize; nx];
        let mut z = vec![0.0f32; nx + 1];
        for row in grid.chunks_exact_mut(nx) {
            row_in.copy_from_slice(row);
            edt_1d_fh(&row_in, row, &mut v, &mut z);
        }
    }

    // Pass 2: Along Y (parallel over Z-slices, zero aliasing!)
    #[cfg(feature = "rayon")]
    if nz >= 4 && rayon::current_num_threads() > 1 {
        grid.par_chunks_exact_mut(stride_z).for_each_init(
            || {
                (
                    vec![0.0f32; ny],
                    vec![0.0f32; ny],
                    vec![0usize; ny],
                    vec![0.0f32; ny + 1],
                )
            },
            |(col_in, col_out, v, z), slice| {
                for x in 0..nx {
                    for y in 0..ny {
                        col_in[y] = slice[y * nx + x];
                    }
                    edt_1d_fh(col_in, col_out, v, z);
                    for y in 0..ny {
                        slice[y * nx + x] = col_out[y];
                    }
                }
            },
        );
    } else {
        let mut col_in = vec![0.0f32; ny];
        let mut col_out = vec![0.0f32; ny];
        let mut v = vec![0usize; ny];
        let mut z = vec![0.0f32; ny + 1];
        for slice in grid.chunks_exact_mut(stride_z) {
            for x in 0..nx {
                for y in 0..ny {
                    col_in[y] = slice[y * nx + x];
                }
                edt_1d_fh(&col_in, &mut col_out, &mut v, &mut z);
                for y in 0..ny {
                    slice[y * nx + x] = col_out[y];
                }
            }
        }
    }

    #[cfg(not(feature = "rayon"))]
    {
        let mut col_in = vec![0.0f32; ny];
        let mut col_out = vec![0.0f32; ny];
        let mut v = vec![0usize; ny];
        let mut z = vec![0.0f32; ny + 1];
        for slice in grid.chunks_exact_mut(stride_z) {
            for x in 0..nx {
                for y in 0..ny {
                    col_in[y] = slice[y * nx + x];
                }
                edt_1d_fh(&col_in, &mut col_out, &mut v, &mut z);
                for y in 0..ny {
                    slice[y * nx + x] = col_out[y];
                }
            }
        }
    }

    // Pass 3: Along Z (parallel over XY columns by writing into a transposed/tiled output buffer
    // or directly across disjoint `(y, x)` strips!).
    // Using an output buffer `z_out` of the same size avoids unsafe aliasing while staying fast,
    // or even better: transpose `(z, y, x)` -> process `y` rows in parallel via a flat `Vec<f32>`
    // written slice-by-slice. Here we compute per-`y` strips in parallel and write back.
    #[cfg(feature = "rayon")]
    if ny >= 4 && rayon::current_num_threads() > 1 {
        let src: &[f32] = grid;
        let per_y: Vec<Vec<f32>> = (0..ny)
            .into_par_iter()
            .map_init(
                || {
                    (
                        vec![0.0f32; nz],
                        vec![0.0f32; nz],
                        vec![0usize; nz],
                        vec![0.0f32; nz + 1],
                    )
                },
                |(col_in, col_out, v, z_buf), y| {
                    let mut strip = vec![0.0f32; nz * nx];
                    let row_off = y * nx;
                    for x in 0..nx {
                        for zi in 0..nz {
                            col_in[zi] = src[zi * stride_z + row_off + x];
                        }
                        edt_1d_fh(col_in, col_out, v, z_buf);
                        for zi in 0..nz {
                            strip[zi * nx + x] = col_out[zi];
                        }
                    }
                    strip
                },
            )
            .collect();

        grid.par_chunks_exact_mut(stride_z)
            .enumerate()
            .for_each(|(zi, slice)| {
                let z_off = zi * nx;
                for (y, strip) in per_y.iter().enumerate() {
                    slice[y * nx..(y + 1) * nx].copy_from_slice(&strip[z_off..z_off + nx]);
                }
            });
    } else {
        let mut col_in = vec![0.0f32; nz];
        let mut col_out = vec![0.0f32; nz];
        let mut v = vec![0usize; nz];
        let mut z_buf = vec![0.0f32; nz + 1];
        for y in 0..ny {
            let row_off = y * nx;
            for x in 0..nx {
                for zi in 0..nz {
                    col_in[zi] = grid[zi * stride_z + row_off + x];
                }
                edt_1d_fh(&col_in, &mut col_out, &mut v, &mut z_buf);
                for zi in 0..nz {
                    grid[zi * stride_z + row_off + x] = col_out[zi];
                }
            }
        }
    }

    #[cfg(not(feature = "rayon"))]
    {
        let mut col_in = vec![0.0f32; nz];
        let mut col_out = vec![0.0f32; nz];
        let mut v = vec![0usize; nz];
        let mut z_buf = vec![0.0f32; nz + 1];
        for y in 0..ny {
            let row_off = y * nx;
            for x in 0..nx {
                for zi in 0..nz {
                    col_in[zi] = grid[zi * stride_z + row_off + x];
                }
                edt_1d_fh(&col_in, &mut col_out, &mut v, &mut z_buf);
                for zi in 0..nz {
                    grid[zi * stride_z + row_off + x] = col_out[zi];
                }
            }
        }
    }
}

/// Dense 3D Euclidean Distance Field (unsigned or signed) over an axis-aligned octree bounding box.
///
/// Layout is `[z * (nx * ny) + y * nx + x]` in meters, clamped to `[-max_dist, max_dist]` (signed)
/// or `[0.0, max_dist]` (unsigned).
#[derive(Clone, Debug)]
pub struct EsdfGrid {
    dims: [usize; 3],
    min_key: OcTreeKey,
    origin: Vec3A,
    resolution: f64,
    inv_resolution: f32,
    max_dist: f32,
    signed: bool,
    distances: Vec<f32>,
}

impl EsdfGrid {
    /// Grid dimensions `[nx, ny, nz]`.
    #[inline]
    pub const fn dims(&self) -> [usize; 3] {
        self.dims
    }

    /// Lower corner of cell `(0, 0, 0)` in world metric coordinates (meters).
    #[inline]
    pub const fn origin(&self) -> Vec3A {
        self.origin
    }

    /// Minimum discrete [`OcTreeKey`] covered by this ESDF grid.
    #[inline]
    pub const fn min_key(&self) -> OcTreeKey {
        self.min_key
    }

    /// Voxel resolution in meters.
    #[inline]
    pub const fn resolution(&self) -> f64 {
        self.resolution
    }

    /// Maximum clamped distance in meters.
    #[inline]
    pub const fn max_dist(&self) -> f32 {
        self.max_dist
    }

    /// Whether interior obstacle voxels have negative signed distances.
    #[inline]
    pub const fn is_signed(&self) -> bool {
        self.signed
    }

    /// Flat slice of voxel distances (`z * nx * ny + y * nx + x`), length `nx * ny * nz`.
    #[inline]
    pub fn raw_distances(&self) -> &[f32] {
        &self.distances
    }

    /// Returns `true` if the grid has zero cells.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.distances.is_empty()
    }

    /// Direct grid-index lookup `get(x, y, z)`.
    #[inline]
    pub fn get(&self, x: usize, y: usize, z: usize) -> Option<f32> {
        let [nx, ny, nz] = self.dims;
        if x < nx && y < ny && z < nz {
            Some(self.distances[z * (nx * ny) + y * nx + x])
        } else {
            None
        }
    }

    #[inline(always)]
    fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        z * (self.dims[0] * self.dims[1]) + y * self.dims[0] + x
    }

    /// Nearest-voxel metric distance at world coordinate `coord`, or `None` if outside the ESDF box.
    #[inline]
    pub fn distance(&self, coord: Vec3A) -> Option<f32> {
        if self.is_empty() || coord.is_nan() {
            return None;
        }
        let fx = (coord.x - self.origin.x) * self.inv_resolution;
        let fy = (coord.y - self.origin.y) * self.inv_resolution;
        let fz = (coord.z - self.origin.z) * self.inv_resolution;
        if fx < 0.0 || fy < 0.0 || fz < 0.0 {
            return None;
        }
        let x = fx as usize;
        let y = fy as usize;
        let z = fz as usize;
        self.get(x, y, z)
    }

    /// Trilinearly interpolated distance and analytic gradient `(distance, ∇distance)` at `coord`,
    /// returning `None` if `coord` lies outside the ESDF bounding box.
    #[inline]
    pub fn distance_and_gradient(&self, coord: Vec3A) -> Option<(f32, Vec3A)> {
        if self.is_empty() || coord.is_nan() {
            return None;
        }
        let [nx, ny, nz] = self.dims;
        let gx = (coord.x - self.origin.x) * self.inv_resolution;
        let gy = (coord.y - self.origin.y) * self.inv_resolution;
        let gz = (coord.z - self.origin.z) * self.inv_resolution;
        if gx < 0.0 || gy < 0.0 || gz < 0.0 || gx >= nx as f32 || gy >= ny as f32 || gz >= nz as f32
        {
            return None;
        }

        // Shift by -0.5 so integer indices align with voxel centers.
        let fx = (gx - 0.5).clamp(0.0, (nx - 1) as f32);
        let fy = (gy - 0.5).clamp(0.0, (ny - 1) as f32);
        let fz = (gz - 0.5).clamp(0.0, (nz - 1) as f32);

        let x0 = (fx as usize).min(nx.saturating_sub(2));
        let y0 = (fy as usize).min(ny.saturating_sub(2));
        let z0 = (fz as usize).min(nz.saturating_sub(2));
        let x1 = (x0 + 1).min(nx - 1);
        let y1 = (y0 + 1).min(ny - 1);
        let z1 = (z0 + 1).min(nz - 1);

        let tx = if x1 > x0 {
            (fx - x0 as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let ty = if y1 > y0 {
            (fy - y0 as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let tz = if z1 > z0 {
            (fz - z0 as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let c000 = self.distances[self.idx(x0, y0, z0)];
        let c100 = self.distances[self.idx(x1, y0, z0)];
        let c010 = self.distances[self.idx(x0, y1, z0)];
        let c110 = self.distances[self.idx(x1, y1, z0)];
        let c001 = self.distances[self.idx(x0, y0, z1)];
        let c101 = self.distances[self.idx(x1, y0, z1)];
        let c011 = self.distances[self.idx(x0, y1, z1)];
        let c111 = self.distances[self.idx(x1, y1, z1)];

        let c00 = c000 + (c100 - c000) * tx;
        let c10 = c010 + (c110 - c010) * tx;
        let c01 = c001 + (c101 - c001) * tx;
        let c11 = c011 + (c111 - c011) * tx;

        let c0 = c00 + (c10 - c00) * ty;
        let c1 = c01 + (c11 - c01) * ty;
        let dist = c0 + (c1 - c0) * tz;

        let inv = self.inv_resolution;
        let dx = (((c100 - c000) * (1.0 - ty) + (c110 - c010) * ty) * (1.0 - tz)
            + ((c101 - c001) * (1.0 - ty) + (c111 - c011) * ty) * tz)
            * inv;
        let dy = ((c10 - c00) * (1.0 - tz) + (c11 - c01) * tz) * inv;
        let dz = (c1 - c0) * inv;

        Some((dist, Vec3A::new(dx, dy, dz)))
    }

    /// Parallel batch nearest-voxel distance lookup (`f32::NAN` for out-of-bounds queries).
    pub fn query_batch(&self, points: &[Vec3A]) -> Vec<f32> {
        #[cfg(feature = "rayon")]
        if points.len() >= 1024 && rayon::current_num_threads() > 1 {
            return points
                .par_iter()
                .map(|&p| self.distance(p).unwrap_or(f32::NAN))
                .collect();
        }
        points
            .iter()
            .map(|&p| self.distance(p).unwrap_or(f32::NAN))
            .collect()
    }

    /// Parallel batch trilinear distance & gradient lookup (`(f32::NAN, Vec3A::ZERO)` outside box).
    pub fn query_gradient_batch(&self, points: &[Vec3A]) -> (Vec<f32>, Vec<Vec3A>) {
        #[cfg(feature = "rayon")]
        if points.len() >= 1024 && rayon::current_num_threads() > 1 {
            let pairs: Vec<(f32, Vec3A)> = points
                .par_iter()
                .map(|&p| {
                    self.distance_and_gradient(p)
                        .unwrap_or((f32::NAN, Vec3A::ZERO))
                })
                .collect();
            let mut dists = Vec::with_capacity(pairs.len());
            let mut grads = Vec::with_capacity(pairs.len());
            for (d, g) in pairs {
                dists.push(d);
                grads.push(g);
            }
            return (dists, grads);
        }
        let mut dists = Vec::with_capacity(points.len());
        let mut grads = Vec::with_capacity(points.len());
        for &p in points {
            let (d, g) = self
                .distance_and_gradient(p)
                .unwrap_or((f32::NAN, Vec3A::ZERO));
            dists.push(d);
            grads.push(g);
        }
        (dists, grads)
    }
}

impl OcTree {
    /// Computes an exact unsigned 3D Euclidean Distance Field over `[min, max]` in parallel.
    ///
    /// - Occupied voxels have distance `0.0`.
    /// - Free voxels have their exact Euclidean distance (in meters) to the nearest obstacle,
    ///   clamped to `max_dist`.
    /// - Unknown voxels are treated as obstacles if `unknown_as_occupied` is `true`, else free.
    pub fn compute_esdf_bbx(
        &self,
        min: Vec3A,
        max: Vec3A,
        max_dist: f32,
        unknown_as_occupied: bool,
    ) -> EsdfGrid {
        self.compute_esdf_inner(min, max, max_dist, unknown_as_occupied, false)
    }

    /// Computes an exact **signed** 3D Euclidean Distance Field over `[min, max]` in parallel
    /// (positive in free space, negative inside obstacles — ideal for TrajOpt / CHOMP / MPPI).
    pub fn compute_esdf_signed_bbx(
        &self,
        min: Vec3A,
        max: Vec3A,
        max_dist: f32,
        unknown_as_occupied: bool,
    ) -> EsdfGrid {
        self.compute_esdf_inner(min, max, max_dist, unknown_as_occupied, true)
    }

    fn compute_esdf_inner(
        &self,
        min: Vec3A,
        max: Vec3A,
        max_dist: f32,
        unknown_as_occupied: bool,
        signed: bool,
    ) -> EsdfGrid {
        let res = self.resolution();
        let max_dist = if max_dist > 0.0 && max_dist.is_finite() {
            max_dist
        } else {
            f32::MAX
        };
        let empty = EsdfGrid {
            dims: [0, 0, 0],
            min_key: OcTreeKey::default(),
            origin: Vec3A::ZERO,
            resolution: res,
            inv_resolution: (1.0 / res) as f32,
            max_dist,
            signed,
            distances: Vec::new(),
        };

        if min.is_nan() || max.is_nan() || min.x > max.x || min.y > max.y || min.z > max.z {
            return empty;
        }

        let world_min = -(TREE_MAX_VAL as f64) * res;
        let world_max = (TREE_MAX_VAL as f64) * res;
        if (max.x as f64) < world_min
            || (max.y as f64) < world_min
            || (max.z as f64) < world_min
            || (min.x as f64) >= world_max
            || (min.y as f64) >= world_max
            || (min.z as f64) >= world_max
        {
            return empty;
        }

        let clamp_axis = |c: f64| -> u16 {
            if c <= world_min {
                return 0;
            }
            if c >= world_max {
                return (TREE_KEY_LIMIT - 1) as u16;
            }
            let floored = libm::floor(self.grid().resolution_factor * c);
            let scaled = (floored as i64) + (TREE_MAX_VAL as i64);
            scaled.clamp(0, (TREE_KEY_LIMIT - 1) as i64) as u16
        };

        let min_key = OcTreeKey::new(
            clamp_axis(min.x as f64),
            clamp_axis(min.y as f64),
            clamp_axis(min.z as f64),
        );
        let max_key = OcTreeKey::new(
            clamp_axis(max.x as f64),
            clamp_axis(max.y as f64),
            clamp_axis(max.z as f64),
        );

        let nx = (max_key.0[0] as usize) - (min_key.0[0] as usize) + 1;
        let ny = (max_key.0[1] as usize) - (min_key.0[1] as usize) + 1;
        let nz = (max_key.0[2] as usize) - (min_key.0[2] as usize) + 1;
        // OOM-DoS & overflow guard: cap ESDF volume at 64M voxels (256 MiB f32 grid).
        const MAX_ESDF_CELLS: usize = 64_000_000;
        let Some(stride_z) = nx.checked_mul(ny) else {
            return empty;
        };
        let Some(total) = stride_z.checked_mul(nz) else {
            return empty;
        };
        if total > MAX_ESDF_CELLS {
            return empty;
        }

        // Rasterize octree leaves overlapping [min_key, max_key] into flat grid.
        let init_val = if unknown_as_occupied { 0.0f32 } else { EDT_INF };
        let mut dist_sq = Vec::new();
        if dist_sq.try_reserve_exact(total).is_err() {
            return empty;
        }
        dist_sq.resize(total, init_val);

        for (mk, node) in self.iter_leaves_bbx_keys(min_key, max_key) {
            let val = if self.is_node_occupied(&node) {
                0.0f32
            } else {
                EDT_INF
            };
            let d = mk.depth();
            if d == TREE_DEPTH {
                let k = mk.to_key();
                let x = (k.0[0] - min_key.0[0]) as usize;
                let y = (k.0[1] - min_key.0[1]) as usize;
                let z = (k.0[2] - min_key.0[2]) as usize;
                dist_sq[z * stride_z + y * nx + x] = val;
            } else {
                let span = (1u32 << (TREE_DEPTH - d)) as u16;
                let mask = if d == 0 { 0u16 } else { !(span - 1) };
                let k = mk.to_key();
                let lx = (k.0[0] & mask).max(min_key.0[0]);
                let ly = (k.0[1] & mask).max(min_key.0[1]);
                let lz = (k.0[2] & mask).max(min_key.0[2]);
                let hx = ((k.0[0] & mask) | (span - 1)).min(max_key.0[0]);
                let hy = ((k.0[1] & mask) | (span - 1)).min(max_key.0[1]);
                let hz = ((k.0[2] & mask) | (span - 1)).min(max_key.0[2]);

                let x0 = (lx - min_key.0[0]) as usize;
                let x1 = (hx - min_key.0[0]) as usize;
                let y0 = (ly - min_key.0[1]) as usize;
                let y1 = (hy - min_key.0[1]) as usize;
                let z0 = (lz - min_key.0[2]) as usize;
                let z1 = (hz - min_key.0[2]) as usize;

                for z in z0..=z1 {
                    let z_off = z * stride_z;
                    for y in y0..=y1 {
                        let row = z_off + y * nx;
                        dist_sq[row + x0..=row + x1].fill(val);
                    }
                }
            }
        }

        // If signed ESDF requested, prepare inverted occupancy field before mutating `dist_sq`.
        let mut neg_sq = if signed {
            let mut inv = vec![0.0f32; total];
            for (dst, &src) in inv.iter_mut().zip(dist_sq.iter()) {
                *dst = if src == 0.0 { EDT_INF } else { 0.0 };
            }
            Some(inv)
        } else {
            None
        };

        compute_squared_edt_3d(&mut dist_sq, nx, ny, nz);

        let res_f32 = res as f32;
        if let Some(ref mut neg) = neg_sq {
            compute_squared_edt_3d(neg, nx, ny, nz);
            for (d, &nd) in dist_sq.iter_mut().zip(neg.iter()) {
                if *d == 0.0 {
                    // Inside obstacle: negative distance to nearest free cell
                    let inside = if nd >= EDT_INF_THRESHOLD {
                        max_dist
                    } else {
                        (libm::sqrtf(nd) * res_f32).min(max_dist)
                    };
                    *d = -inside;
                } else if *d >= EDT_INF_THRESHOLD {
                    *d = max_dist;
                } else {
                    *d = (libm::sqrtf(*d) * res_f32).min(max_dist);
                }
            }
        } else {
            for d in dist_sq.iter_mut() {
                *d = if *d >= EDT_INF_THRESHOLD {
                    max_dist
                } else {
                    (libm::sqrtf(*d) * res_f32).min(max_dist)
                };
            }
        }

        // Lower corner of voxel `min_key` (center - 0.5 * res)
        let origin = Vec3A::new(
            ((min_key.0[0] as i32 - TREE_MAX_VAL as i32) as f64 * res) as f32,
            ((min_key.0[1] as i32 - TREE_MAX_VAL as i32) as f64 * res) as f32,
            ((min_key.0[2] as i32 - TREE_MAX_VAL as i32) as f64 * res) as f32,
        );

        EsdfGrid {
            dims: [nx, ny, nz],
            min_key,
            origin,
            resolution: res,
            inv_resolution: (1.0 / res) as f32,
            max_dist,
            signed,
            distances: dist_sq,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_esdf_exact_against_bruteforce_oracle() {
        let mut tree = OcTree::new(0.1);
        let obs = [
            Vec3A::new(0.05, 0.05, 0.05),
            Vec3A::new(0.45, 0.25, 0.15),
            Vec3A::new(-0.25, -0.15, 0.35),
        ];
        for &p in &obs {
            tree.update_node_coord(p, true, false);
        }

        let bmin = Vec3A::new(-0.4, -0.4, -0.2);
        let bmax = Vec3A::new(0.6, 0.5, 0.5);
        let esdf = tree.compute_esdf_bbx(bmin, bmax, 5.0, false);
        let [nx, ny, nz] = esdf.dims();
        assert!(nx > 0 && ny > 0 && nz > 0);

        // Verify every single voxel matches brute-force Euclidean distance to exact float precision!
        let obs_keys: Vec<OcTreeKey> = obs
            .iter()
            .map(|&p| tree.coord_to_key_checked(p).unwrap())
            .collect();
        let mk0 = esdf.min_key();
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let gx = mk0.0[0] as i32 + x as i32;
                    let gy = mk0.0[1] as i32 + y as i32;
                    let gz = mk0.0[2] as i32 + z as i32;
                    let mut min_d2 = i32::MAX;
                    for ok in &obs_keys {
                        let dx = gx - ok.0[0] as i32;
                        let dy = gy - ok.0[1] as i32;
                        let dz = gz - ok.0[2] as i32;
                        min_d2 = min_d2.min(dx * dx + dy * dy + dz * dz);
                    }
                    let expected = (min_d2 as f32).sqrt() * 0.1;
                    let actual = esdf.get(x, y, z).unwrap();
                    assert!(
                        (actual - expected).abs() < 1e-5,
                        "ESDF mismatch at ({x},{y},{z}): got {actual}, expected {expected}"
                    );
                }
            }
        }

        // Gradient at (0.15, 0.05, 0.05) — between obs[0] at (0.05) and (0.25) where obs[0] is uniquely closest
        let (d, g) = esdf
            .distance_and_gradient(Vec3A::new(0.15, 0.05, 0.05))
            .unwrap();
        assert!((d - 0.1).abs() < 1e-4);
        assert!(
            g.x > 0.99,
            "gradient should point away from obstacle along +X, got {g:?}"
        );

        // Signed ESDF is strictly negative inside obstacles and positive outside
        let signed = tree.compute_esdf_signed_bbx(bmin, bmax, 5.0, false);
        assert!(signed.distance(Vec3A::new(0.05, 0.05, 0.05)).unwrap() < 0.0);
        assert!(signed.distance(Vec3A::new(0.25, 0.05, 0.05)).unwrap() > 0.0);
    }
}
