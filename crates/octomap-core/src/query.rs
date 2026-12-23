//! Read-only spatial queries on top of [`OcTree`]: a ray cast that reports *why* it stopped
//! (occupied, unknown, or clear) and finest-resolution occupancy counts for a bounding box.
//!
//! These never modify the tree and add nothing to its file formats.

use glam::Vec3A;

use crate::key::{OcTreeKey, TREE_DEPTH};
use crate::octree::OcTree;

/// What a ray ran into first.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RayStatus {
    /// An occupied voxel lies on the ray within the range.
    Occupied,
    /// No occupied voxel; the first non-free voxel on the ray was never observed.
    Unknown,
    /// Every voxel within range is known and free.
    Clear,
}

/// Detailed result of [`OcTree::cast_ray_detailed`].
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RayCastDetail {
    /// [`RayStatus::Occupied`] if an occupied voxel was hit; else [`RayStatus::Unknown`] if an
    /// unknown voxel was crossed; else [`RayStatus::Clear`].
    pub status: RayStatus,
    /// Distance along the ray to where it enters the first occupied voxel.
    pub occupied_distance: Option<f64>,
    /// Center of the first occupied voxel.
    pub occupied_center: Option<Vec3A>,
    /// Log-odds of the first occupied voxel.
    pub occupied_log_odds: Option<f32>,
    /// Distance along the ray to where it enters the first unknown voxel (may be past the
    /// occupied hit; compare with `occupied_distance`).
    pub unknown_distance: Option<f64>,
    /// Number of voxels visited.
    pub voxels_traversed: usize,
}

impl RayCastDetail {
    /// `true` if the ray crossed unobserved space before reaching the occupied hit
    /// (or crossed unknown space at all, when nothing was hit).
    pub fn unknown_before_hit(&self) -> bool {
        match (self.unknown_distance, self.occupied_distance) {
            (Some(u), Some(o)) => u < o,
            (Some(_), None) => true,
            _ => false,
        }
    }
}

/// Finest-resolution voxel counts inside a bounding box, from [`OcTree::bbx_occupancy_counts`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BbxCounts {
    pub occupied: u64,
    pub free: u64,
    pub unknown: u64,
}

impl BbxCounts {
    /// Total number of finest-resolution voxels in the box.
    pub fn total(&self) -> u64 {
        self.occupied + self.free + self.unknown
    }
}

/// Inclusive finest-level key range `[lo, hi]` covered by a node at `depth` containing `key`.
#[inline]
pub(crate) fn leaf_key_range(key: OcTreeKey, depth: u8) -> ([u32; 3], [u32; 3]) {
    let shift = (TREE_DEPTH - depth) as u32;
    let mut lo = [0u32; 3];
    let mut hi = [0u32; 3];
    for i in 0..3 {
        let base = ((key.0[i] as u32) >> shift) << shift;
        lo[i] = base;
        hi[i] = base + (1u32 << shift) - 1;
    }
    (lo, hi)
}

/// Ray parameter where a ray enters the axis-aligned cube `[lo, hi]` (clamped to `>= 0`).
#[inline]
fn ray_enter_t(origin: Vec3A, dir: Vec3A, lo: Vec3A, hi: Vec3A) -> f64 {
    let mut t_enter = 0.0f64;
    for i in 0..3 {
        let d = dir[i] as f64;
        if d.abs() < 1e-12 {
            continue;
        }
        let t0 = (lo[i] as f64 - origin[i] as f64) / d;
        let t1 = (hi[i] as f64 - origin[i] as f64) / d;
        let near = if t0 < t1 { t0 } else { t1 };
        if near > t_enter {
            t_enter = near;
        }
    }
    t_enter
}

impl OcTree {
    /// Casts a ray from `origin` along `direction` up to `max_range` metres and reports the first
    /// occupied voxel, the first unknown voxel and the resulting [`RayStatus`].
    ///
    /// Unlike [`OcTree::cast_ray`], which returns `None` both for "nothing hit" and "ran into
    /// unknown space", this keeps walking through unknown voxels so the caller can tell a real
    /// obstacle from a blind spot. Returns `None` if `direction` is zero or not finite, if
    /// `max_range <= 0`, or if `origin` is outside the tree's key range.
    pub fn cast_ray_detailed(
        &self,
        origin: Vec3A,
        direction: Vec3A,
        max_range: f64,
    ) -> Option<RayCastDetail> {
        let len = direction.length();
        if !(len.is_finite() && len > 0.0) || !(max_range.is_finite() && max_range > 0.0) {
            return None;
        }
        let dir = direction / len;
        let end = origin + dir * max_range as f32;
        let mut keys = alloc::vec::Vec::new();
        if !self.compute_ray_keys(origin, end, &mut keys) {
            return None;
        }
        if let Some(k) = self.grid().coord_to_key_checked(end) {
            if keys.last() != Some(&k) {
                keys.push(k);
            }
        }
        if keys.is_empty() {
            keys.push(self.grid().coord_to_key_checked(origin)?);
        }

        let half = (self.resolution() * 0.5) as f32;
        let mut out = RayCastDetail {
            status: RayStatus::Clear,
            occupied_distance: None,
            occupied_center: None,
            occupied_log_odds: None,
            unknown_distance: None,
            voxels_traversed: 0,
        };
        for key in keys {
            out.voxels_traversed += 1;
            let center = self.key_to_coord(key);
            let t = ray_enter_t(
                origin,
                dir,
                center - Vec3A::splat(half),
                center + Vec3A::splat(half),
            );
            if t > max_range {
                break;
            }
            match self.search_key(key, TREE_DEPTH) {
                None => {
                    if out.unknown_distance.is_none() {
                        out.unknown_distance = Some(t);
                    }
                }
                Some(node) if self.is_node_occupied(&node) => {
                    out.occupied_distance = Some(t);
                    out.occupied_center = Some(center);
                    out.occupied_log_odds = Some(node.log_odds);
                    break;
                }
                Some(_) => {}
            }
        }
        out.status = if out.occupied_distance.is_some() {
            RayStatus::Occupied
        } else if out.unknown_distance.is_some() {
            RayStatus::Unknown
        } else {
            RayStatus::Clear
        };
        Some(out)
    }

    /// Counts occupied, free and unknown voxels at the finest resolution inside the metric box
    /// `[min, max]` (pruned leaves are counted by how many finest voxels of them lie in the box).
    pub fn bbx_occupancy_counts(&self, min: Vec3A, max: Vec3A) -> BbxCounts {
        let mut counts = BbxCounts::default();
        if min.is_nan() || max.is_nan() || min.x > max.x || min.y > max.y || min.z > max.z {
            return counts;
        }
        let (Some(kmin), Some(kmax)) = (
            self.grid().coord_to_key_checked(min),
            self.grid().coord_to_key_checked(max),
        ) else {
            return counts;
        };
        let total: u64 = (0..3)
            .map(|i| (kmax.0[i] as u64) - (kmin.0[i] as u64) + 1)
            .product();
        for (mk, node) in self.iter_leaves_bbx_keys(kmin, kmax) {
            let (lo, hi) = leaf_key_range(mk.to_key(), mk.depth());
            let mut n = 1u64;
            for i in 0..3 {
                let a = lo[i].max(kmin.0[i] as u32);
                let b = hi[i].min(kmax.0[i] as u32);
                if b < a {
                    n = 0;
                    break;
                }
                n *= (b - a + 1) as u64;
            }
            if self.is_node_occupied(&node) {
                counts.occupied += n;
            } else {
                counts.free += n;
            }
        }
        counts.unknown = total.saturating_sub(counts.occupied + counts.free);
        counts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wall_tree() -> OcTree {
        // Sensor at the origin scanning a wall at x = 3.0 (y, z in [-0.5, 0.5]).
        let mut tree = OcTree::new(0.05);
        let mut pts = alloc::vec::Vec::new();
        for iy in -10..=10 {
            for iz in -10..=10 {
                pts.push(Vec3A::new(3.01, iy as f32 * 0.05, iz as f32 * 0.05));
            }
        }
        tree.insert_point_cloud(&pts, Vec3A::ZERO, 10.0, false, false);
        tree
    }

    #[test]
    fn detailed_ray_hits_wall() {
        let tree = wall_tree();
        let r = tree.cast_ray_detailed(Vec3A::ZERO, Vec3A::X, 8.0).unwrap();
        assert_eq!(r.status, RayStatus::Occupied);
        let d = r.occupied_distance.unwrap();
        assert!((d - 3.0).abs() <= 0.05, "distance {d}");
        assert!(!r.unknown_before_hit());
        assert!(r.occupied_log_odds.unwrap() > 0.0);
    }

    #[test]
    fn detailed_ray_reports_unknown_and_clear() {
        let tree = wall_tree();
        // Behind the sensor nothing was observed.
        let r = tree.cast_ray_detailed(Vec3A::ZERO, -Vec3A::X, 2.0).unwrap();
        assert_eq!(r.status, RayStatus::Unknown);
        assert!(r.unknown_before_hit());
        // A short ray in the observed free space before the wall.
        let r = tree.cast_ray_detailed(Vec3A::ZERO, Vec3A::X, 1.0).unwrap();
        assert_eq!(r.status, RayStatus::Clear);
        assert!(r.occupied_distance.is_none() && r.unknown_distance.is_none());
    }

    #[test]
    fn detailed_ray_rejects_bad_input() {
        let tree = wall_tree();
        assert!(tree
            .cast_ray_detailed(Vec3A::ZERO, Vec3A::ZERO, 1.0)
            .is_none());
        assert!(tree.cast_ray_detailed(Vec3A::ZERO, Vec3A::X, 0.0).is_none());
        assert!(tree
            .cast_ray_detailed(Vec3A::ZERO, Vec3A::splat(f32::NAN), 1.0)
            .is_none());
    }

    #[test]
    fn bbx_counts_add_up() {
        let tree = wall_tree();
        let min = Vec3A::new(2.9, -0.2, -0.2);
        let max = Vec3A::new(3.1, 0.2, 0.2);
        let c = tree.bbx_occupancy_counts(min, max);
        // 2.9..3.1 spans keys for 2.9, 2.95, 3.0, 3.05 (4), y and z 8 or 9 each.
        assert!(c.occupied >= 64, "{c:?}");
        assert!(c.free > 0, "{c:?}");
        assert!(c.unknown > 0, "{c:?}");
        let kmin = tree.coord_to_key(min);
        let kmax = tree.coord_to_key(max);
        let expected: u64 = (0..3).map(|i| (kmax.0[i] - kmin.0[i] + 1) as u64).product();
        assert_eq!(c.total(), expected);
        assert_eq!(tree.bbx_occupancy_counts(max, min), BbxCounts::default());
    }

    #[test]
    fn bbx_counts_pruned_leaves() {
        let mut tree = OcTree::new(0.1);
        // Mark a full 8x8x8 aligned cube occupied so it prunes into one coarse leaf.
        for x in 0..8u16 {
            for y in 0..8u16 {
                for z in 0..8u16 {
                    let k = OcTreeKey::new(32768 + x, 32768 + y, 32768 + z);
                    tree.set_node_value(k, 2.0, false);
                }
            }
        }
        tree.prune();
        assert!(tree.num_leaf_nodes() < 512);
        let c =
            tree.bbx_occupancy_counts(Vec3A::new(0.01, 0.01, 0.01), Vec3A::new(0.39, 0.79, 0.79));
        assert_eq!(c.occupied, 4 * 8 * 8);
        assert_eq!(c.free + c.unknown, 0);
    }
}
