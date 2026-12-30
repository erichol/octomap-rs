//! One pass over the map for everything a ROS `octomap_server` publishes besides the octree itself:
//! occupied and free voxels in a height range, and their 2D projection.

use alloc::vec::Vec;
use core::sync::atomic::{AtomicI8, Ordering};

use crate::key::{OcTreeKey, TREE_DEPTH};
use crate::morton::MortonKey;
use crate::octree::OcTree;
use crate::storage::{MortonMap, OctetBlock};

#[cfg(feature = "rayon")]
use rayon::prelude::*;

/// Which part of the map [`OcTree::map_layers`] returns.
#[derive(Debug, Clone, Copy)]
pub struct LayerRequest {
    /// Cuts the tree off at this depth (`1..=16`). A coarser voxel has the value of its most
    /// occupied child.
    pub max_depth: u8,
    /// Voxels must overlap the open height range `(min_z, max_z)`.
    pub min_z: f64,
    pub max_z: f64,
    pub occupied: bool,
    pub free: bool,
    /// Key of any voxel in the first cell of the 2D map. A cell is one voxel at `max_depth`.
    pub grid_min: [u16; 2],
    /// Size of the 2D map in cells; `0` for no 2D map.
    pub grid_width: usize,
    pub grid_height: usize,
}

/// Result of [`OcTree::map_layers`]. Voxels are `(center key, depth)`, in no particular order.
#[derive(Debug, Clone, Default)]
pub struct MapLayers {
    pub occupied: Vec<(OcTreeKey, u8)>,
    pub free: Vec<(OcTreeKey, u8)>,
    /// Row-major `nav_msgs/OccupancyGrid` cells: `100` occupied, `0` free, `-1` unknown.
    pub grid: Vec<i8>,
}

/// Calls `f(lowest key, center key, depth, log-odds)` for every node of these blocks that is a leaf
/// or lies at `max_depth`.
#[inline]
pub(crate) fn visit_blocks(
    blocks: &MortonMap<OctetBlock>,
    max_depth: u8,
    f: &mut impl FnMut([u16; 3], OcTreeKey, u8, f32),
) {
    for (&parent, blk) in blocks {
        let depth = parent.depth() + 1;
        if depth > max_depth {
            continue;
        }
        let mut mask = if depth == max_depth {
            blk.child_mask
        } else {
            blk.child_mask & !blk.internal_mask
        };
        let size = 1u32 << (TREE_DEPTH - depth);
        let corner = parent.to_key().0.map(|v| u32::from(v) & !(2 * size - 1));
        while mask != 0 {
            let i = mask.trailing_zeros();
            mask &= mask - 1;
            let low = [0, 1, 2].map(|a| corner[a] + (i >> a & 1) * size);
            f(
                low.map(|v| v as u16),
                OcTreeKey(low.map(|v| (v + size / 2) as u16)),
                depth,
                blk.log_odds[i as usize],
            );
        }
    }
}

impl OcTree {
    /// Collects occupied and free voxels in a height range together with their 2D projection.
    /// Runs in parallel over the shards of the map.
    pub fn map_layers(&self, request: &LayerRequest) -> MapLayers {
        let max_depth = request.max_depth.clamp(1, TREE_DEPTH);
        let cell_shift = TREE_DEPTH - max_depth;
        let (width, height) = (request.grid_width, request.grid_height);
        let grid_min = request.grid_min.map(|v| i64::from(v >> cell_shift));
        let grid: Vec<AtomicI8> = (0..width * height).map(|_| AtomicI8::new(-1)).collect();
        let node_size: [f64; TREE_DEPTH as usize + 1] =
            core::array::from_fn(|d| self.grid().node_size(d as u8));

        let visit =
            |out: &mut MapLayers, low: [u16; 3], key: OcTreeKey, depth: u8, log_odds: f32| {
                let z = self.grid().key_to_coord_axis_at_depth(key.0[2], depth);
                let half_size = node_size[depth as usize] / 2.0;
                if !(z + half_size > request.min_z && z - half_size < request.max_z) {
                    return;
                }
                let occupied = log_odds >= self.occupancy_thres_log();
                if occupied && request.occupied {
                    out.occupied.push((key, depth));
                } else if !occupied && request.free {
                    out.free.push((key, depth));
                }
                if grid.is_empty() {
                    return;
                }
                // Occupied (100) beats free (0), which beats unknown (-1)
                let value = if occupied { 100 } else { 0 };
                let cells = 1i64 << (max_depth - depth);
                let first = |axis: usize| i64::from(low[axis] >> cell_shift) - grid_min[axis];
                let clip = |start: i64, len: usize| {
                    start.clamp(0, len as i64) as usize
                        ..(start + cells).clamp(0, len as i64) as usize
                };
                let columns = clip(first(0), width);
                for row in clip(first(1), height) {
                    for cell in &grid[row * width..][columns.clone()] {
                        if cell.load(Ordering::Relaxed) < value {
                            cell.fetch_max(value, Ordering::Relaxed);
                        }
                    }
                }
            };
        let collect = |blocks: &MortonMap<OctetBlock>| {
            let mut out = MapLayers::default();
            visit_blocks(blocks, max_depth, &mut |low, key, depth, lo| {
                visit(&mut out, low, key, depth, lo);
            });
            out
        };

        let storage = self.storage();
        let mut out = collect(&storage.top_blocks);
        if storage.root_exists && !storage.top_blocks.contains_key(&MortonKey::ROOT) {
            visit(
                &mut out,
                [0; 3],
                MortonKey::ROOT.to_key(),
                0,
                storage.root_log_odds,
            );
        }
        #[cfg(feature = "rayon")]
        let parts: Vec<MapLayers> = storage
            .shards
            .par_iter()
            .map(|s| collect(&s.blocks))
            .collect();
        #[cfg(not(feature = "rayon"))]
        let parts: Vec<MapLayers> = storage.shards.iter().map(|s| collect(&s.blocks)).collect();
        out.occupied
            .reserve_exact(parts.iter().map(|p| p.occupied.len()).sum());
        out.free
            .reserve_exact(parts.iter().map(|p| p.free.len()).sum());
        for part in parts {
            out.occupied.extend(part.occupied);
            out.free.extend(part.free);
        }
        out.grid = grid.into_iter().map(AtomicI8::into_inner).collect();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3A;

    fn sample() -> OcTree {
        let mut tree = OcTree::new(0.1);
        let points: Vec<Vec3A> = (0..4000)
            .map(|i| {
                let a = i as f32 * 0.37;
                let r = 1.0 + (i % 23) as f32 * 0.2;
                Vec3A::new(
                    r * libm::cosf(a),
                    r * libm::sinf(a),
                    libm::sinf(i as f32 * 0.011),
                )
            })
            .collect();
        tree.insert_scan(&[], &points, Vec3A::new(0.02, 0.0, 0.3), -1.0);
        tree
    }

    #[test]
    fn layers_match_leaves_at_every_depth() {
        let tree = sample();
        let (lo, hi) = tree.storage().bbox_keys().unwrap();
        for max_depth in [16, 15, 13, 9, 1] {
            for (min_z, max_z) in [(-100.0, 100.0), (0.05, 0.4)] {
                let shift = 16 - max_depth;
                let cells = |a: usize| usize::from((hi.0[a] >> shift) - (lo.0[a] >> shift)) + 1;
                let (width, height) = (cells(0), cells(1));
                let layers = tree.map_layers(&LayerRequest {
                    max_depth,
                    min_z,
                    max_z,
                    occupied: true,
                    free: true,
                    grid_min: [lo.0[0], lo.0[1]],
                    grid_width: width,
                    grid_height: height,
                });
                let (mut occupied, mut free) = (Vec::new(), Vec::new());
                let mut grid = vec![-1i8; width * height];
                for (key, depth, node) in tree.leaves_at_depth(max_depth, None) {
                    let z = tree.grid().key_to_coord_axis_at_depth(key.0[2], depth);
                    let half = tree.grid().node_size(depth) / 2.0;
                    if z + half <= min_z || z - half >= max_z {
                        continue;
                    }
                    let occ = tree.is_node_occupied(&node);
                    if occ { &mut occupied } else { &mut free }.push((key, depth));
                    let size = 1u32 << (16 - depth);
                    let low = key.0.map(|v| u32::from(v) & !(size - 1));
                    for x in (low[0]..low[0] + size).step_by(1 << shift) {
                        for y in (low[1]..low[1] + size).step_by(1 << shift) {
                            let cx = (x >> shift) as i64 - i64::from(lo.0[0] >> shift);
                            let cy = (y >> shift) as i64 - i64::from(lo.0[1] >> shift);
                            if (0..width as i64).contains(&cx) && (0..height as i64).contains(&cy) {
                                let cell = &mut grid[cy as usize * width + cx as usize];
                                *cell = (*cell).max(if occ { 100 } else { 0 });
                            }
                        }
                    }
                }
                let sorted = |mut v: Vec<(OcTreeKey, u8)>| {
                    v.sort_by_key(|n| (n.0 .0, n.1));
                    v
                };
                assert!(!occupied.is_empty());
                assert_eq!(sorted(layers.occupied), sorted(occupied));
                assert_eq!(sorted(layers.free), sorted(free));
                assert_eq!(layers.grid, grid);
            }
        }
    }

    #[test]
    fn set_leaves_bbx_keeps_the_structure() {
        let mut tree = sample();
        let (lo, hi) = (
            OcTreeKey::new(32760, 32760, 32765),
            OcTreeKey::new(32780, 32775, 32775),
        );
        let nodes = tree.len();
        tree.set_leaf_values_bbx(lo, hi, -2.0);
        tree.update_inner_occupancy();
        assert_eq!(tree.len(), nodes);
        let inside = tree.leaves_at_depth(0, Some((lo, hi)));
        assert!(inside.len() > 100 && inside.iter().all(|n| n.2.log_odds == -2.0));
    }
}
