//! Quantized 3D coordinate addressing (`OcTreeKey`) compatible with OctoMap 1.10.

use bytemuck::{Pod, Zeroable};
use glam::Vec3A;

/// Fixed maximum octree depth matching upstream OctoMap 1.10 (`tree_depth = 16`).
pub const TREE_DEPTH: u8 = 16;

/// Center coordinate key offset matching upstream OctoMap 1.10 (`tree_max_val = 32768`).
pub const TREE_MAX_VAL: u16 = 32768;

/// Exclusive upper bound for a single key axis (`2 * TREE_MAX_VAL = 65536`).
pub const TREE_KEY_LIMIT: u32 = 65536;

/// Discrete 3D voxel address (`uint16_t[3]`) centered at `(32768, 32768, 32768)`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Ord, PartialOrd, Pod, Zeroable)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OcTreeKey(pub [u16; 3]);

impl OcTreeKey {
    /// Creates a new `OcTreeKey` from discrete `(x, y, z)` voxel indices.
    #[inline(always)]
    pub const fn new(x: u16, y: u16, z: u16) -> Self {
        Self([x, y, z])
    }

    /// Returns the X key component.
    #[inline(always)]
    pub const fn x(self) -> u16 {
        self.0[0]
    }

    /// Returns the Y key component.
    #[inline(always)]
    pub const fn y(self) -> u16 {
        self.0[1]
    }

    /// Returns the Z key component.
    #[inline(always)]
    pub const fn z(self) -> u16 {
        self.0[2]
    }

    /// Computes child octant index (`0..8`) at `depth_from_bottom` (`0..16`).
    ///
    /// Mirrors upstream `octomap::computeChildIdx(const OcTreeKey& key, int depth)`.
    #[inline(always)]
    pub const fn compute_child_idx(self, depth_from_bottom: u8) -> u8 {
        let mask = 1u16 << depth_from_bottom;
        let mut pos = 0u8;
        if (self.0[0] & mask) != 0 {
            pos |= 1;
        }
        if (self.0[1] & mask) != 0 {
            pos |= 2;
        }
        if (self.0[2] & mask) != 0 {
            pos |= 4;
        }
        pos
    }

    /// Computes child key from parent key and `center_offset_key`.
    ///
    /// Mirrors upstream `octomap::computeChildKey`.
    #[inline(always)]
    pub const fn compute_child_key(pos: u8, center_offset_key: u16, parent: Self) -> Self {
        let neg_extra = if center_offset_key == 0 { 1 } else { 0 };
        let cx = if (pos & 1) != 0 {
            parent.0[0].wrapping_add(center_offset_key)
        } else {
            parent.0[0]
                .wrapping_sub(center_offset_key)
                .wrapping_sub(neg_extra)
        };
        let cy = if (pos & 2) != 0 {
            parent.0[1].wrapping_add(center_offset_key)
        } else {
            parent.0[1]
                .wrapping_sub(center_offset_key)
                .wrapping_sub(neg_extra)
        };
        let cz = if (pos & 4) != 0 {
            parent.0[2].wrapping_add(center_offset_key)
        } else {
            parent.0[2]
                .wrapping_sub(center_offset_key)
                .wrapping_sub(neg_extra)
        };
        Self([cx, cy, cz])
    }

    /// Adjusts a single axis key from depth 16 to `depth` (`0..=16`).
    ///
    /// Mirrors upstream `OcTreeBaseImpl::adjustKeyAtDepth(key_type, unsigned int)`.
    #[inline(always)]
    pub const fn adjust_axis_at_depth(key: u16, depth: u8) -> u16 {
        let diff = (TREE_DEPTH - depth) as u32;
        if diff == 0 {
            key
        } else {
            let shifted = ((key as i32 - TREE_MAX_VAL as i32) >> diff) << diff;
            (shifted + (1i32 << (diff - 1)) + TREE_MAX_VAL as i32) as u16
        }
    }

    /// Adjusts a 3D leaf key to represent the canonical center key at `depth`.
    #[inline(always)]
    pub const fn adjust_at_depth(self, depth: u8) -> Self {
        if depth == TREE_DEPTH {
            self
        } else {
            Self([
                Self::adjust_axis_at_depth(self.0[0], depth),
                Self::adjust_axis_at_depth(self.0[1], depth),
                Self::adjust_axis_at_depth(self.0[2], depth),
            ])
        }
    }
}

impl core::ops::Index<usize> for OcTreeKey {
    type Output = u16;

    #[inline(always)]
    fn index(&self, index: usize) -> &Self::Output {
        &self.0[index]
    }
}

impl core::ops::IndexMut<usize> for OcTreeKey {
    #[inline(always)]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.0[index]
    }
}

/// Resolution and coordinate quantization parameters matching `OcTreeBaseImpl`.
#[derive(Copy, Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GridParams {
    /// Side length of a depth-16 leaf voxel in meters.
    pub resolution: f64,
    /// Precomputed `1.0 / resolution`.
    pub resolution_factor: f64,
    /// Precomputed voxel edge length at each tree depth `0..=16`.
    pub size_lookup_table: [f64; (TREE_DEPTH as usize) + 1],
}

impl GridParams {
    /// Constructs grid parameters for the given voxel `resolution` (meters).
    ///
    /// # Panics
    /// Panics if `resolution <= 0.0` or is non-finite.
    pub fn new(resolution: f64) -> Self {
        assert!(
            resolution > 0.0 && resolution.is_finite(),
            "resolution must be finite and strictly positive"
        );
        let resolution_factor = 1.0 / resolution;
        let mut size_lookup_table = [0.0f64; (TREE_DEPTH as usize) + 1];
        let mut i = 0usize;
        while i <= TREE_DEPTH as usize {
            size_lookup_table[i] = resolution * ((1u32 << (TREE_DEPTH as usize - i)) as f64);
            i += 1;
        }
        Self {
            resolution,
            resolution_factor,
            size_lookup_table,
        }
    }

    /// Returns the metric voxel side length at `depth` (`0..=16`).
    #[inline(always)]
    pub const fn node_size(&self, depth: u8) -> f64 {
        self.size_lookup_table[depth as usize]
    }

    /// Quantizes a single metric coordinate into a discrete `u16` key (unchecked).
    #[inline(always)]
    pub fn coord_to_key_axis(&self, coord: f64) -> u16 {
        ((libm::floor(self.resolution_factor * coord) as i32) + TREE_MAX_VAL as i32) as u16
    }

    /// Quantizes a single metric coordinate into a discrete `u16` key with bounds checking.
    ///
    /// Returns `None` if the coordinate falls outside `[-32768 * res, +32768 * res)`.
    #[inline(always)]
    pub fn coord_to_key_checked_axis(&self, coord: f64) -> Option<u16> {
        if !coord.is_finite() {
            return None;
        }
        let floored = libm::floor(self.resolution_factor * coord);
        // Guard float-to-int cast against UB/saturation on extreme values
        if floored < -(TREE_MAX_VAL as f64) || floored >= (TREE_MAX_VAL as f64) {
            return None;
        }
        let scaled = (floored as i32) + (TREE_MAX_VAL as i32);
        if scaled >= 0 && (scaled as u32) < TREE_KEY_LIMIT {
            Some(scaled as u16)
        } else {
            None
        }
    }

    /// Quantizes a 3D `Vec3A` coordinate into an `OcTreeKey` with bounds checking.
    #[inline(always)]
    pub fn coord_to_key_checked(&self, coord: Vec3A) -> Option<OcTreeKey> {
        Some(OcTreeKey::new(
            self.coord_to_key_checked_axis(coord.x as f64)?,
            self.coord_to_key_checked_axis(coord.y as f64)?,
            self.coord_to_key_checked_axis(coord.z as f64)?,
        ))
    }

    /// Quantizes a 3D `(f64, f64, f64)` coordinate into an `OcTreeKey` with bounds checking.
    #[inline(always)]
    pub fn coord_to_key_checked_f64(&self, x: f64, y: f64, z: f64) -> Option<OcTreeKey> {
        Some(OcTreeKey::new(
            self.coord_to_key_checked_axis(x)?,
            self.coord_to_key_checked_axis(y)?,
            self.coord_to_key_checked_axis(z)?,
        ))
    }

    /// Quantizes a 3D coordinate at a given tree `depth` (`0..=16`) with bounds checking.
    #[inline(always)]
    pub fn coord_to_key_checked_at_depth(&self, coord: Vec3A, depth: u8) -> Option<OcTreeKey> {
        let key = self.coord_to_key_checked(coord)?;
        Some(key.adjust_at_depth(depth))
    }

    /// Quantizes a 3D coordinate unchecked.
    #[inline(always)]
    pub fn coord_to_key(&self, coord: Vec3A) -> OcTreeKey {
        OcTreeKey::new(
            self.coord_to_key_axis(coord.x as f64),
            self.coord_to_key_axis(coord.y as f64),
            self.coord_to_key_axis(coord.z as f64),
        )
    }

    /// Converts a depth-16 single-axis key to its metric voxel center coordinate.
    ///
    /// Mirrors upstream `OcTreeBaseImpl::keyToCoord(key_type)`.
    #[inline(always)]
    pub fn key_to_coord_axis(&self, key: u16) -> f64 {
        ((key as i32 - TREE_MAX_VAL as i32) as f64 + 0.5) * self.resolution
    }

    /// Converts a single-axis key at `depth` (`0..=16`) to its metric voxel center coordinate.
    ///
    /// Mirrors upstream `OcTreeBaseImpl::keyToCoord(key_type, unsigned depth)`.
    #[inline(always)]
    pub fn key_to_coord_axis_at_depth(&self, key: u16, depth: u8) -> f64 {
        debug_assert!(depth <= TREE_DEPTH);
        if depth == 0 {
            0.0
        } else if depth == TREE_DEPTH {
            self.key_to_coord_axis(key)
        } else {
            let denom = (1u32 << (TREE_DEPTH - depth)) as f64;
            (libm::floor((key as f64 - TREE_MAX_VAL as f64) / denom) + 0.5) * self.node_size(depth)
        }
    }

    /// Converts a depth-16 `OcTreeKey` to its 3D metric voxel center (`Vec3A`).
    #[inline(always)]
    pub fn key_to_coord(&self, key: OcTreeKey) -> Vec3A {
        Vec3A::new(
            self.key_to_coord_axis(key.0[0]) as f32,
            self.key_to_coord_axis(key.0[1]) as f32,
            self.key_to_coord_axis(key.0[2]) as f32,
        )
    }

    /// Converts an `OcTreeKey` at `depth` to its 3D metric voxel center (`Vec3A`).
    #[inline(always)]
    pub fn key_to_coord_at_depth(&self, key: OcTreeKey, depth: u8) -> Vec3A {
        Vec3A::new(
            self.key_to_coord_axis_at_depth(key.0[0], depth) as f32,
            self.key_to_coord_axis_at_depth(key.0[1], depth) as f32,
            self.key_to_coord_axis_at_depth(key.0[2], depth) as f32,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_coord_key_roundtrip() {
        let grid = GridParams::new(0.1);
        let p = Vec3A::new(0.05, -0.05, 1.25);
        let k = grid.coord_to_key_checked(p).unwrap();
        assert_eq!(k, OcTreeKey::new(32768, 32767, 32780));
        let c = grid.key_to_coord(k);
        assert!((c.x - 0.05).abs() < 1e-6);
        assert!((c.y - (-0.05)).abs() < 1e-6);
        assert!((c.z - 1.25).abs() < 1e-5);
    }

    #[test]
    fn test_out_of_bounds() {
        let grid = GridParams::new(0.1);
        assert!(grid.coord_to_key_checked_axis(3276.8).is_none());
        assert!(grid.coord_to_key_checked_axis(-3276.8).is_some());
        assert!(grid.coord_to_key_checked_axis(-3276.81).is_none());
        assert!(grid.coord_to_key_checked_axis(f64::NAN).is_none());
        assert!(grid.coord_to_key_checked_axis(f64::INFINITY).is_none());
    }
}
