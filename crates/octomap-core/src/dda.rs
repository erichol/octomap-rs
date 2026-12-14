//! 3D Digital Differential Analyzer (Amanatides & Woo) ray traversal with
//! dilated-integer incremental Morton stepping.
//!
//! Bit-accurate port of upstream OctoMap 1.10 `OcTreeBaseImpl::computeRayKeys`.

use alloc::vec::Vec;
use glam::Vec3A;

use crate::key::{GridParams, OcTreeKey, TREE_DEPTH, TREE_KEY_LIMIT};
use crate::morton::{split_by_3, MortonKey, DEPTH_SHIFT};

/// Maximum number of voxels emitted for a single ray (matching upstream `KeyRay::maxSize`).
pub const MAX_RAY_KEYS: usize = 100_000;

/// Dilated-integer axis masks for 48-bit Z-order Morton codes:
/// - `X_MASK`: bits `0, 3, 6, ..., 45`
/// - `Y_MASK`: bits `1, 4, 7, ..., 46`
/// - `Z_MASK`: bits `2, 5, 8, ..., 47`
const X_MASK: u64 = 0x1249_2492_4924_9249;
const Y_MASK: u64 = X_MASK << 1;
const Z_MASK: u64 = X_MASK << 2;
pub(crate) const AXIS_MASKS: [u64; 3] = [X_MASK, Y_MASK, Z_MASK];
pub(crate) const LEAF_DEPTH_TAG: u64 = (TREE_DEPTH as u64) << DEPTH_SHIFT;

/// Advances a dilated-integer Morton coordinate `m` along `mask` by `+1` or `-1` in 2–3 ALU ops
/// (exact replacement for re-interleaving `(x, y, z)` on every DDA voxel step).
#[inline(always)]
pub(crate) const fn step_dilated(m: u64, step: i32, mask: u64) -> u64 {
    if step > 0 {
        (m | !mask).wrapping_add(1) & mask
    } else {
        m.wrapping_sub(1) & mask
    }
}

/// Traces a ray from `origin` to `end` (excluding `end`), appending traversed [`OcTreeKey`]s
/// into `out`.
///
/// Mirrors upstream `OcTreeBaseImpl::computeRayKeys(origin, end, ray)` bit-for-bit.
#[inline]
pub fn compute_ray_keys(
    grid: &GridParams,
    origin: Vec3A,
    end: Vec3A,
    out: &mut Vec<OcTreeKey>,
) -> bool {
    out.clear();

    let (Some(key_origin), Some(key_end)) = (
        grid.coord_to_key_checked(origin),
        grid.coord_to_key_checked(end),
    ) else {
        return false;
    };

    if key_origin == key_end {
        return true;
    }

    out.push(key_origin);

    trace_dda_core(grid, origin, end, key_origin, key_end, |k| {
        out.push(k);
        out.len() < MAX_RAY_KEYS - 1
    });

    true
}

/// Traces a ray from `origin` to `end` (excluding `end`), invoking `emit(MortonKey)` for each
/// traversed free-space voxel using O(1) dilated-integer incremental Morton stepping.
///
/// Returns `false` if either `origin` or `end` is out of octree bounds.
#[inline]
pub fn trace_ray_morton_with<F>(grid: &GridParams, origin: Vec3A, end: Vec3A, mut emit: F) -> bool
where
    F: FnMut(MortonKey),
{
    let (Some(key_origin), Some(key_end)) = (
        grid.coord_to_key_checked(origin),
        grid.coord_to_key_checked(end),
    ) else {
        return false;
    };

    if key_origin == key_end {
        return true;
    }

    // Match C++ `Vector3::norm()` = `sqrt((double)(dx*dx + dy*dy + dz*dz))`
    let dx = end.x - origin.x;
    let dy = end.y - origin.y;
    let dz = end.z - origin.z;
    let norm_sq = (dx * dx + dy * dy + dz * dz) as f64;
    let length: f32 = libm::sqrt(norm_sq) as f32;
    if length == 0.0 || !length.is_finite() {
        return true;
    }

    let dir = [dx / length, dy / length, dz / length];
    let orig = [origin.x, origin.y, origin.z];

    let mut step = [0i32; 3];
    let mut t_max = [f64::MAX; 3];
    let mut t_delta = [f64::MAX; 3];

    let mut current_key = key_origin;

    for i in 0..3 {
        let d = dir[i] as f64;
        if d > 0.0 {
            step[i] = 1;
        } else if d < 0.0 {
            step[i] = -1;
        } else {
            step[i] = 0;
        }

        if step[i] != 0 {
            let mut voxel_border = grid.key_to_coord_axis(current_key.0[i]);
            voxel_border += ((step[i] as f64) * grid.resolution * 0.5) as f32 as f64;
            t_max[i] = (voxel_border - orig[i] as f64) / d;
            t_delta[i] = grid.resolution / libm::fabs(d);
        }
    }

    // Dilate origin coordinates ONCE; each step updates a single axis in 2–3 ALU ops!
    let mut m_axes = [
        split_by_3(current_key.0[0]),
        split_by_3(current_key.0[1]) << 1,
        split_by_3(current_key.0[2]) << 2,
    ];
    let end_morton_48 = split_by_3(key_end.0[0])
        | (split_by_3(key_end.0[1]) << 1)
        | (split_by_3(key_end.0[2]) << 2);

    emit(MortonKey(
        m_axes[0] | m_axes[1] | m_axes[2] | LEAF_DEPTH_TAG,
    ));

    let length_f64 = length as f64;
    let mut count = 1usize;

    loop {
        let dim = if t_max[0] < t_max[1] {
            if t_max[0] < t_max[2] {
                0
            } else {
                2
            }
        } else if t_max[1] < t_max[2] {
            1
        } else {
            2
        };

        let next_axis = current_key.0[dim] as i32 + step[dim];
        if next_axis < 0 || (next_axis as u32) >= TREE_KEY_LIMIT {
            break;
        }
        current_key.0[dim] = next_axis as u16;
        m_axes[dim] = step_dilated(m_axes[dim], step[dim], AXIS_MASKS[dim]);
        t_max[dim] += t_delta[dim];

        let cur_m48 = m_axes[0] | m_axes[1] | m_axes[2];
        if cur_m48 == end_morton_48 {
            break;
        }

        let dist_from_origin = t_max[0].min(t_max[1]).min(t_max[2]);
        if dist_from_origin > length_f64 {
            break;
        }

        emit(MortonKey(cur_m48 | LEAF_DEPTH_TAG));
        count += 1;
        if count >= MAX_RAY_KEYS - 1 {
            break;
        }
    }

    true
}

/// Traces a ray from `origin` to `end` (excluding `end`), appending traversed depth-16
/// [`MortonKey`]s directly into `out`.
#[inline]
pub fn compute_ray_morton_append(
    grid: &GridParams,
    origin: Vec3A,
    end: Vec3A,
    out: &mut Vec<MortonKey>,
) -> bool {
    trace_ray_morton_with(grid, origin, end, |mk| out.push(mk))
}

/// Traces a ray and invokes `emit(MortonKey)` while each voxel stays inside `[bbx_min, bbx_max]`.
#[inline]
pub fn trace_ray_morton_bbx_with<F>(
    grid: &GridParams,
    origin: Vec3A,
    end: Vec3A,
    bbx_min: OcTreeKey,
    bbx_max: OcTreeKey,
    mut emit: F,
) -> bool
where
    F: FnMut(MortonKey),
{
    let (Some(key_origin), Some(key_end)) = (
        grid.coord_to_key_checked(origin),
        grid.coord_to_key_checked(end),
    ) else {
        return false;
    };

    if key_origin == key_end {
        return true;
    }

    if !in_bbx_key(key_origin, bbx_min, bbx_max) {
        return true;
    }
    emit(MortonKey::from_key(key_origin));

    let mut count = 1usize;
    trace_dda_core(grid, origin, end, key_origin, key_end, |k| {
        if !in_bbx_key(k, bbx_min, bbx_max) {
            return false;
        }
        emit(MortonKey::from_key(k));
        count += 1;
        count < MAX_RAY_KEYS - 1
    });

    true
}

/// Traces a ray and appends depth-16 [`MortonKey`]s while each voxel stays inside `[bbx_min, bbx_max]`.
#[inline]
pub fn compute_ray_morton_append_bbx(
    grid: &GridParams,
    origin: Vec3A,
    end: Vec3A,
    bbx_min: OcTreeKey,
    bbx_max: OcTreeKey,
    out: &mut Vec<MortonKey>,
) -> bool {
    trace_ray_morton_bbx_with(grid, origin, end, bbx_min, bbx_max, |mk| out.push(mk))
}

#[inline(always)]
const fn in_bbx_key(k: OcTreeKey, min: OcTreeKey, max: OcTreeKey) -> bool {
    k.0[0] >= min.0[0]
        && k.0[1] >= min.0[1]
        && k.0[2] >= min.0[2]
        && k.0[0] <= max.0[0]
        && k.0[1] <= max.0[1]
        && k.0[2] <= max.0[2]
}

/// Core Amanatides & Woo 3D DDA loop matching upstream OctoMap 1.10 arithmetic exactly.
#[inline(always)]
fn trace_dda_core<F>(
    grid: &GridParams,
    origin: Vec3A,
    end: Vec3A,
    key_origin: OcTreeKey,
    key_end: OcTreeKey,
    mut emit: F,
) where
    F: FnMut(OcTreeKey) -> bool,
{
    let dx = end.x - origin.x;
    let dy = end.y - origin.y;
    let dz = end.z - origin.z;
    let norm_sq = (dx * dx + dy * dy + dz * dz) as f64;
    let length: f32 = libm::sqrt(norm_sq) as f32;
    if length == 0.0 || !length.is_finite() {
        return;
    }

    let dir = [dx / length, dy / length, dz / length];
    let orig = [origin.x, origin.y, origin.z];

    let mut step = [0i32; 3];
    let mut t_max = [f64::MAX; 3];
    let mut t_delta = [f64::MAX; 3];

    let mut current_key = key_origin;

    for i in 0..3 {
        let d = dir[i] as f64;
        if d > 0.0 {
            step[i] = 1;
        } else if d < 0.0 {
            step[i] = -1;
        } else {
            step[i] = 0;
        }

        if step[i] != 0 {
            let mut voxel_border = grid.key_to_coord_axis(current_key.0[i]);
            voxel_border += ((step[i] as f64) * grid.resolution * 0.5) as f32 as f64;
            t_max[i] = (voxel_border - orig[i] as f64) / d;
            t_delta[i] = grid.resolution / libm::fabs(d);
        }
    }

    let length_f64 = length as f64;

    loop {
        let dim = if t_max[0] < t_max[1] {
            if t_max[0] < t_max[2] {
                0
            } else {
                2
            }
        } else if t_max[1] < t_max[2] {
            1
        } else {
            2
        };

        let next_axis = current_key.0[dim] as i32 + step[dim];
        if next_axis < 0 || (next_axis as u32) >= TREE_KEY_LIMIT {
            break;
        }
        current_key.0[dim] = next_axis as u16;
        t_max[dim] += t_delta[dim];

        if current_key == key_end {
            break;
        }

        let dist_from_origin = t_max[0].min(t_max[1]).min(t_max[2]);
        if dist_from_origin > length_f64 {
            break;
        }

        if !emit(current_key) {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dilated_step_matches_from_key() {
        let grid = GridParams::new(0.05);
        let origin = Vec3A::new(-1.23, 0.45, -0.67);
        let end = Vec3A::new(2.34, -3.56, 1.89);
        let mut keys = Vec::new();
        let mut mortons = Vec::new();
        assert!(compute_ray_keys(&grid, origin, end, &mut keys));
        assert!(compute_ray_morton_append(&grid, origin, end, &mut mortons));
        assert_eq!(keys.len(), mortons.len());
        for (k, m) in keys.iter().zip(mortons.iter()) {
            assert_eq!(MortonKey::from_key(*k), *m);
        }
    }

    #[test]
    fn test_axis_aligned_ray() {
        let grid = GridParams::new(0.1);
        let mut keys = Vec::new();
        let ok = compute_ray_keys(
            &grid,
            Vec3A::new(0.05, 0.05, 0.05),
            Vec3A::new(0.55, 0.05, 0.05),
            &mut keys,
        );
        assert!(ok);
        assert_eq!(keys.len(), 5);
        for (i, k) in keys.iter().enumerate() {
            assert_eq!(*k, OcTreeKey::new(32768 + i as u16, 32768, 32768));
        }
    }

    #[test]
    fn test_same_cell_ray() {
        let grid = GridParams::new(0.1);
        let mut keys = Vec::new();
        assert!(compute_ray_keys(
            &grid,
            Vec3A::new(0.01, 0.02, 0.03),
            Vec3A::new(0.08, 0.07, 0.06),
            &mut keys,
        ));
        assert!(keys.is_empty());
    }

    #[test]
    fn test_diagonal_ray_excludes_endpoint() {
        let grid = GridParams::new(0.1);
        let origin = Vec3A::new(0.05, 0.05, 0.05);
        let end = Vec3A::new(1.05, 1.05, 1.05);
        let end_key = grid.coord_to_key_checked(end).unwrap();
        let mut keys = Vec::new();
        assert!(compute_ray_keys(&grid, origin, end, &mut keys));
        assert!(!keys.is_empty());
        assert!(!keys.contains(&end_key));
        assert_eq!(keys[0], grid.coord_to_key_checked(origin).unwrap());
    }
}
