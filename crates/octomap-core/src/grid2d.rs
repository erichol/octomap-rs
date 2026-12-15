//! 2D Projected Occupancy Grid (`OccupancyGrid2D`) directly compatible with ROS 2
//! `nav_msgs/msg/OccupancyGrid` for Nav2, wheeled AMRs, and quadruped local/global costmaps.

use alloc::vec::Vec;
use glam::Vec3A;

use crate::key::{OcTreeKey, TREE_DEPTH, TREE_KEY_LIMIT, TREE_MAX_VAL};
use crate::octree::OcTree;

/// ROS 2 `nav_msgs/msg/OccupancyGrid` cell constants.
pub const GRID_UNKNOWN: i8 = -1;
pub const GRID_FREE: i8 = 0;
pub const GRID_OCCUPIED: i8 = 100;

/// 2D row-major projected occupancy grid (`data[y * width + x]`) matching ROS 2 `nav_msgs/OccupancyGrid`.
#[derive(Clone, Debug, PartialEq)]
pub struct OccupancyGrid2D {
    pub width: usize,
    pub height: usize,
    pub resolution: f64,
    pub origin_x: f64,
    pub origin_y: f64,
    /// Row-major (`y * width + x`) cell values: `-1` unknown, `0` free, `100` occupied.
    pub data: Vec<i8>,
}

impl OccupancyGrid2D {
    /// Returns the cell value at `(x, y)` or `None` if out of bounds.
    #[inline]
    pub fn get(&self, x: usize, y: usize) -> Option<i8> {
        if x < self.width && y < self.height {
            Some(self.data[y * self.width + x])
        } else {
            None
        }
    }

    /// Converts world metric `(x, y)` to grid cell `(gx, gy)`.
    #[inline]
    pub fn world_to_grid(&self, x: f64, y: f64) -> Option<(usize, usize)> {
        if !x.is_finite() || !y.is_finite() || self.width == 0 || self.height == 0 {
            return None;
        }
        let gx = libm::floor((x - self.origin_x) / self.resolution) as isize;
        let gy = libm::floor((y - self.origin_y) / self.resolution) as isize;
        if gx >= 0 && gy >= 0 && (gx as usize) < self.width && (gy as usize) < self.height {
            Some((gx as usize, gy as usize))
        } else {
            None
        }
    }

    /// Returns the cell value at world coordinate `(x, y)`, or `None` if outside grid bounds.
    #[inline]
    pub fn get_world(&self, x: f64, y: f64) -> Option<i8> {
        let (gx, gy) = self.world_to_grid(x, y)?;
        self.get(gx, gy)
    }

    /// Counts occupied (`100`) cells in the 2D projection.
    pub fn occupied_count(&self) -> usize {
        self.data.iter().filter(|&&v| v == GRID_OCCUPIED).count()
    }

    /// Counts free (`0`) cells in the 2D projection.
    pub fn free_count(&self) -> usize {
        self.data.iter().filter(|&&v| v == GRID_FREE).count()
    }

    /// Counts unknown (`-1`) cells in the 2D projection.
    pub fn unknown_count(&self) -> usize {
        self.data.iter().filter(|&&v| v == GRID_UNKNOWN).count()
    }
}

impl OcTree {
    /// Projects all octree leaves overlapping height slice `[z_min, z_max]` and XY box
    /// `[min_xy, max_xy]` into a 2D ROS 2 `nav_msgs/OccupancyGrid`-compatible map.
    ///
    /// Occupied voxels (`100`) take precedence over free voxels (`0`) in the same vertical column;
    /// columns with no observed voxels remain unknown (`-1`).
    pub fn to_occupancy_grid_2d(
        &self,
        z_min: f32,
        z_max: f32,
        min_xy: [f32; 2],
        max_xy: [f32; 2],
    ) -> OccupancyGrid2D {
        let res = self.resolution();
        let empty = OccupancyGrid2D {
            width: 0,
            height: 0,
            resolution: res,
            origin_x: 0.0,
            origin_y: 0.0,
            data: Vec::new(),
        };
        if z_min.is_nan()
            || z_max.is_nan()
            || min_xy[0].is_nan()
            || min_xy[1].is_nan()
            || max_xy[0].is_nan()
            || max_xy[1].is_nan()
            || z_min > z_max
            || min_xy[0] > max_xy[0]
            || min_xy[1] > max_xy[1]
        {
            return empty;
        }

        let world_min = -(TREE_MAX_VAL as f64) * res;
        let world_max = (TREE_MAX_VAL as f64) * res;
        if (max_xy[0] as f64) < world_min
            || (max_xy[1] as f64) < world_min
            || (z_max as f64) < world_min
            || (min_xy[0] as f64) >= world_max
            || (min_xy[1] as f64) >= world_max
            || (z_min as f64) >= world_max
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
            clamp_axis(min_xy[0] as f64),
            clamp_axis(min_xy[1] as f64),
            clamp_axis(z_min as f64),
        );
        let max_key = OcTreeKey::new(
            clamp_axis(max_xy[0] as f64),
            clamp_axis(max_xy[1] as f64),
            clamp_axis(z_max as f64),
        );

        self.project_keys_to_grid_2d(min_key, max_key)
    }

    /// Projects the entire observed XY footprint of the map within height slice `[z_min, z_max]`
    /// into a 2D `OccupancyGrid2D` automatically sized to the map's XY bounding box.
    pub fn to_occupancy_grid_2d_auto(&self, z_min: f32, z_max: f32) -> OccupancyGrid2D {
        let res = self.resolution();
        let empty = OccupancyGrid2D {
            width: 0,
            height: 0,
            resolution: res,
            origin_x: 0.0,
            origin_y: 0.0,
            data: Vec::new(),
        };
        if z_min.is_nan() || z_max.is_nan() || z_min > z_max {
            return empty;
        }
        let Some((bmin, bmax)) = self.storage().bbox_keys() else {
            return empty;
        };
        let world_min = -(TREE_MAX_VAL as f64) * res;
        let world_max = (TREE_MAX_VAL as f64) * res;
        if (z_max as f64) < world_min || (z_min as f64) >= world_max {
            return empty;
        }
        let clamp_z = |c: f64| -> u16 {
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

        let min_key = OcTreeKey::new(bmin.0[0], bmin.0[1], clamp_z(z_min as f64));
        let max_key = OcTreeKey::new(bmax.0[0], bmax.0[1], clamp_z(z_max as f64));
        self.project_keys_to_grid_2d(min_key, max_key)
    }

    fn project_keys_to_grid_2d(&self, min_key: OcTreeKey, max_key: OcTreeKey) -> OccupancyGrid2D {
        let res = self.resolution();
        if min_key.0[0] > max_key.0[0] || min_key.0[1] > max_key.0[1] || min_key.0[2] > max_key.0[2]
        {
            return OccupancyGrid2D {
                width: 0,
                height: 0,
                resolution: res,
                origin_x: 0.0,
                origin_y: 0.0,
                data: Vec::new(),
            };
        }

        let width = (max_key.0[0] as usize) - (min_key.0[0] as usize) + 1;
        let height = (max_key.0[1] as usize) - (min_key.0[1] as usize) + 1;
        // OOM-DoS & overflow guard: cap 2D grid at 64M cells (64 MiB).
        const MAX_GRID2D_CELLS: usize = 64_000_000;
        let Some(total) = width.checked_mul(height) else {
            return OccupancyGrid2D {
                width: 0,
                height: 0,
                resolution: res,
                origin_x: 0.0,
                origin_y: 0.0,
                data: Vec::new(),
            };
        };
        if total > MAX_GRID2D_CELLS {
            return OccupancyGrid2D {
                width: 0,
                height: 0,
                resolution: res,
                origin_x: 0.0,
                origin_y: 0.0,
                data: Vec::new(),
            };
        }
        let mut data = Vec::new();
        if data.try_reserve_exact(total).is_err() {
            return OccupancyGrid2D {
                width: 0,
                height: 0,
                resolution: res,
                origin_x: 0.0,
                origin_y: 0.0,
                data: Vec::new(),
            };
        }
        data.resize(total, GRID_UNKNOWN);

        for (mk, node) in self.iter_leaves_bbx_keys(min_key, max_key) {
            let occ = self.is_node_occupied(&node);
            let d = mk.depth();
            if d == TREE_DEPTH {
                let k = mk.to_key();
                let x = (k.0[0] - min_key.0[0]) as usize;
                let y = (k.0[1] - min_key.0[1]) as usize;
                let cell = &mut data[y * width + x];
                if occ {
                    *cell = GRID_OCCUPIED;
                } else if *cell == GRID_UNKNOWN {
                    *cell = GRID_FREE;
                }
            } else {
                let span = (1u32 << (TREE_DEPTH - d)) as u16;
                let mask = if d == 0 { 0u16 } else { !(span - 1) };
                let k = mk.to_key();
                let lx = (k.0[0] & mask).max(min_key.0[0]);
                let ly = (k.0[1] & mask).max(min_key.0[1]);
                let hx = ((k.0[0] & mask) | (span - 1)).min(max_key.0[0]);
                let hy = ((k.0[1] & mask) | (span - 1)).min(max_key.0[1]);

                let x0 = (lx - min_key.0[0]) as usize;
                let x1 = (hx - min_key.0[0]) as usize;
                let y0 = (ly - min_key.0[1]) as usize;
                let y1 = (hy - min_key.0[1]) as usize;

                if occ {
                    for y in y0..=y1 {
                        let row = y * width;
                        data[row + x0..=row + x1].fill(GRID_OCCUPIED);
                    }
                } else {
                    for y in y0..=y1 {
                        let row = y * width;
                        for cell in &mut data[row + x0..=row + x1] {
                            if *cell == GRID_UNKNOWN {
                                *cell = GRID_FREE;
                            }
                        }
                    }
                }
            }
        }

        let origin_x = (min_key.0[0] as i32 - TREE_MAX_VAL as i32) as f64 * res;
        let origin_y = (min_key.0[1] as i32 - TREE_MAX_VAL as i32) as f64 * res;

        OccupancyGrid2D {
            width,
            height,
            resolution: res,
            origin_x,
            origin_y,
            data,
        }
    }

    /// Convenience helper checking whether a metric 3D point falls inside an occupied 2D column.
    #[inline]
    pub fn is_column_occupied(&self, xy: [f32; 2], z_min: f32, z_max: f32) -> bool {
        let lo = Vec3A::new(xy[0], xy[1], z_min);
        let hi = Vec3A::new(xy[0], xy[1], z_max);
        self.iter_leaves_bbx(lo, hi)
            .any(|(_, n)| self.is_node_occupied(&n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_occupancy_grid_2d_overhang_rejection_and_precedence() {
        let mut tree = OcTree::new(0.1);
        // Free floor at z = 0.25, occupied pillar at (0.55, 0.25, 0.55), high ceiling overhang at z = 2.55
        tree.update_node_coord(Vec3A::new(0.25, 0.25, 0.25), false, false);
        tree.update_node_coord(Vec3A::new(0.55, 0.25, 0.25), false, false);
        tree.update_node_coord(Vec3A::new(0.55, 0.25, 0.55), true, false);
        tree.update_node_coord(Vec3A::new(0.25, 0.25, 2.55), true, false); // above robot height!

        // Project robot-height slice [0.05, 1.8]
        let g = tree.to_occupancy_grid_2d(0.05, 1.8, [0.0, 0.0], [1.0, 1.0]);
        // (0.25, 0.25): ceiling overhang at 2.55m is ignored -> FREE (0)
        assert_eq!(g.get_world(0.25, 0.25), Some(GRID_FREE));
        // (0.55, 0.25): occupied pillar overrides free voxel in same column -> OCCUPIED (100)
        assert_eq!(g.get_world(0.55, 0.25), Some(GRID_OCCUPIED));
        // (0.85, 0.85): never observed -> UNKNOWN (-1)
        assert_eq!(g.get_world(0.85, 0.85), Some(GRID_UNKNOWN));
    }
}
