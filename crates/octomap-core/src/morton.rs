//! 64-bit Z-order (Morton) spatial keys with embedded tree depth.
//!
//! # Bit Layout (`u64`)
//! - Bits `0..48` (48 bits): Interleaved `x`, `y`, `z` bits (`z0 y0 x0 ...`), right-aligned
//!   so a node at depth `d` uses its lowest `3 * d` bits.
//! - Bits `48..53` (5 bits): Tree depth `d ∈ [0, 16]` (`0` = root, `16` = finest leaf voxel).
//!
//! This representation gives:
//! - **O(1) parent lookup:** `(payload >> 3) | ((d - 1) << 48)`
//! - **O(1) child addressing:** `((payload << 3) | child_idx) | ((d + 1) << 48)`
//! - **O(1) octant index:** `(payload & 0b111)` (exact match to OctoMap's `computeChildIdx`)
//! - **Spatial cache locality:** Adjacent 3D siblings occupy 8 consecutive integer keys.

use bytemuck::{Pod, Zeroable};

use crate::key::{OcTreeKey, TREE_DEPTH};

/// Bitmask covering the 48-bit interleaved Morton payload.
pub const PAYLOAD_MASK: u64 = 0x0000_FFFF_FFFF_FFFF;

/// Bit shift of the 5-bit depth tag inside [`MortonKey`].
pub const DEPTH_SHIFT: u32 = 48;

/// Depth-tagged 64-bit Morton code uniquely addressing any node at depth `0..=16`.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Ord, PartialOrd, Pod, Zeroable)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MortonKey(pub u64);

/// Spreads the 16 bits of `v` into every 3rd bit of a 48-bit `u64` (bits `0, 3, 6, ..., 45`).
#[inline(always)]
pub const fn split_by_3(v: u16) -> u64 {
    let mut x = v as u64;
    x = (x | (x << 32)) & 0x001F_0000_0000_FFFF;
    x = (x | (x << 16)) & 0x001F_0000_FF00_00FF;
    x = (x | (x << 8)) & 0x100F_00F0_0F00_F00F;
    x = (x | (x << 4)) & 0x10C3_0C30_C30C_30C3;
    x = (x | (x << 2)) & 0x1249_2492_4924_9249;
    x
}

/// Compacts every 3rd bit of a 48-bit `u64` (bits `0, 3, 6, ..., 45`) back into a `u16`.
#[inline(always)]
pub const fn compact_by_3(mut x: u64) -> u16 {
    x &= 0x1249_2492_4924_9249;
    x = (x ^ (x >> 2)) & 0x10C3_0C30_C30C_30C3;
    x = (x ^ (x >> 4)) & 0x100F_00F0_0F00_F00F;
    x = (x ^ (x >> 8)) & 0x001F_0000_FF00_00FF;
    x = (x ^ (x >> 16)) & 0x001F_0000_0000_FFFF;
    (x ^ (x >> 32)) as u16
}

/// Interleaves 16-bit `(x, y, z)` coordinates into a 48-bit Z-order Morton payload.
///
/// Bit `3*i + 0` = `x[i]`, bit `3*i + 1` = `y[i]`, bit `3*i + 2` = `z[i]`.
#[inline(always)]
pub const fn encode_morton_48(x: u16, y: u16, z: u16) -> u64 {
    split_by_3(x) | (split_by_3(y) << 1) | (split_by_3(z) << 2)
}

/// Decodes a 48-bit Z-order Morton payload into `(x, y, z)` coordinates.
#[inline(always)]
pub const fn decode_morton_48(code: u64) -> (u16, u16, u16) {
    (
        compact_by_3(code),
        compact_by_3(code >> 1),
        compact_by_3(code >> 2),
    )
}

impl MortonKey {
    /// Canonical key for the octree root node (depth `0`, payload `0`).
    pub const ROOT: Self = Self(0);

    /// Constructs a `MortonKey` from raw `payload` and `depth` (`0..=16`).
    #[inline(always)]
    pub const fn from_parts(payload: u64, depth: u8) -> Self {
        debug_assert!(depth <= TREE_DEPTH);
        Self((payload & PAYLOAD_MASK) | ((depth as u64) << DEPTH_SHIFT))
    }

    /// Encodes a depth-16 leaf `OcTreeKey` into a `MortonKey`.
    #[inline(always)]
    pub const fn from_key(key: OcTreeKey) -> Self {
        let code = encode_morton_48(key.0[0], key.0[1], key.0[2]);
        Self(code | ((TREE_DEPTH as u64) << DEPTH_SHIFT))
    }

    /// Encodes an `OcTreeKey` at a specific tree `depth` (`0..=16`).
    #[inline(always)]
    pub const fn from_key_at_depth(key: OcTreeKey, depth: u8) -> Self {
        debug_assert!(depth <= TREE_DEPTH);
        if depth == 0 {
            return Self::ROOT;
        }
        let code = encode_morton_48(key.0[0], key.0[1], key.0[2]);
        let shift = 3u32 * (TREE_DEPTH - depth) as u32;
        Self((code >> shift) | ((depth as u64) << DEPTH_SHIFT))
    }

    /// Returns the tree depth `d ∈ [0, 16]` encoded in bits `48..53`.
    #[inline(always)]
    pub const fn depth(self) -> u8 {
        (self.0 >> DEPTH_SHIFT) as u8
    }

    /// Returns the raw 48-bit Morton payload (right-aligned for this node's depth).
    #[inline(always)]
    pub const fn payload(self) -> u64 {
        self.0 & PAYLOAD_MASK
    }

    /// Returns `true` if this key represents the root node (depth `0`).
    #[inline(always)]
    pub const fn is_root(self) -> bool {
        self.depth() == 0
    }

    /// Returns `true` if this key is at maximum leaf depth (`16`).
    #[inline(always)]
    pub const fn is_max_depth(self) -> bool {
        self.depth() == TREE_DEPTH
    }

    /// Returns the parent node at depth `d - 1`, or `None` if this is the root.
    #[inline(always)]
    pub const fn parent(self) -> Option<Self> {
        let d = self.depth();
        if d == 0 {
            None
        } else {
            Some(Self(
                ((self.0 & PAYLOAD_MASK) >> 3) | (((d - 1) as u64) << DEPTH_SHIFT),
            ))
        }
    }

    /// Returns the parent node at depth `d - 1` without checking `d > 0`.
    #[inline(always)]
    pub const fn parent_unchecked(self) -> Self {
        let d = self.depth();
        debug_assert!(d > 0);
        Self(((self.0 & PAYLOAD_MASK) >> 3) | (((d - 1) as u64) << DEPTH_SHIFT))
    }

    /// Returns the ancestor of this node at `target_depth <= self.depth()`.
    #[inline(always)]
    pub const fn ancestor_at_depth(self, target_depth: u8) -> Self {
        let d = self.depth();
        debug_assert!(target_depth <= d);
        if target_depth == 0 {
            return Self::ROOT;
        }
        let shift = 3u32 * (d - target_depth) as u32;
        Self(((self.0 & PAYLOAD_MASK) >> shift) | ((target_depth as u64) << DEPTH_SHIFT))
    }

    /// Returns the child key at depth `d + 1` for octant `child_idx ∈ [0, 7]`.
    #[inline(always)]
    pub const fn child(self, child_idx: u8) -> Self {
        let d = self.depth();
        debug_assert!(d < TREE_DEPTH && child_idx < 8);
        let payload = ((self.0 & PAYLOAD_MASK) << 3) | ((child_idx & 7) as u64);
        Self(payload | (((d + 1) as u64) << DEPTH_SHIFT))
    }

    /// Returns this node's octant index (`0..8`) within its parent.
    #[inline(always)]
    pub const fn child_index(self) -> u8 {
        (self.0 & 7) as u8
    }

    /// Decodes this `MortonKey` back into its canonical [`OcTreeKey`].
    ///
    /// For depth `16`, returns the exact leaf key. For depth `< 16`, returns the
    /// canonical center key matching `OcTreeBaseImpl::adjustKeyAtDepth`.
    #[inline(always)]
    pub const fn to_key(self) -> OcTreeKey {
        let d = self.depth();
        if d == TREE_DEPTH {
            let (x, y, z) = decode_morton_48(self.0 & PAYLOAD_MASK);
            OcTreeKey::new(x, y, z)
        } else if d == 0 {
            OcTreeKey::new(32768, 32768, 32768)
        } else {
            let shift = 3u32 * (TREE_DEPTH - d) as u32;
            let leaf_min_code = (self.0 & PAYLOAD_MASK) << shift;
            let (x, y, z) = decode_morton_48(leaf_min_code);
            OcTreeKey::new(x, y, z).adjust_at_depth(d)
        }
    }

    /// Returns the raw underlying `u64` representation.
    #[inline(always)]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_morton_roundtrip_extremes() {
        let samples = [
            OcTreeKey::new(0, 0, 0),
            OcTreeKey::new(65535, 65535, 65535),
            OcTreeKey::new(32768, 32768, 32768),
            OcTreeKey::new(12345, 54321, 31415),
            OcTreeKey::new(1, 0, 0),
            OcTreeKey::new(0, 1, 0),
            OcTreeKey::new(0, 0, 1),
        ];
        for key in samples {
            let m = MortonKey::from_key(key);
            assert_eq!(m.depth(), 16);
            assert_eq!(m.to_key(), key);
        }
    }

    #[test]
    fn test_parent_child_matches_compute_child_idx() {
        let key = OcTreeKey::new(32769, 32766, 40123);
        let leaf = MortonKey::from_key(key);

        // Walk top-down from root using OctoMap's computeChildIdx
        let mut cur = MortonKey::ROOT;
        for depth in 0..TREE_DEPTH {
            let idx = key.compute_child_idx(TREE_DEPTH - 1 - depth);
            cur = cur.child(idx);
            assert_eq!(cur.depth(), depth + 1);
            assert_eq!(cur.child_index(), idx);
            assert_eq!(cur, leaf.ancestor_at_depth(depth + 1));
        }
        assert_eq!(cur, leaf);

        // Walk bottom-up using parent()
        let mut up = leaf;
        for d in (1..=TREE_DEPTH).rev() {
            assert_eq!(up.depth(), d);
            up = up.parent().unwrap();
        }
        assert_eq!(up, MortonKey::ROOT);
        assert!(up.parent().is_none());
    }
}
