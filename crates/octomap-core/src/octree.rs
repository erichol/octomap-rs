//! Probabilistic 3D occupancy octree with two-phase lock-free parallel point-cloud insertion.

use alloc::vec::Vec;
use glam::{Mat4, Vec3A};
use hashbrown::{HashMap, HashSet};
use rustc_hash::FxBuildHasher;

#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::dda::{
    compute_ray_keys, step_dilated, trace_ray_morton_bbx_with, trace_ray_morton_with, AXIS_MASKS,
    LEAF_DEPTH_TAG,
};
use crate::key::{GridParams, OcTreeKey, TREE_DEPTH, TREE_KEY_LIMIT};
use crate::layers::visit_blocks;
use crate::morton::{split_by_3, MortonKey};
use crate::radix::radix_sort_and_dedup;
#[cfg(feature = "rayon")]
use crate::storage::PartitionedChunk;
use crate::storage::{
    shard_id_for_key, BbxLeafIter, CastProbe, MortonStorage, OctetBlock, VoxelNode, NUM_SHARDS,
};

/// 32 KB L1-resident direct-mapped filter (`4096 × 8 B`) that drops duplicate free-space
/// `MortonKey`s on-the-fly during Phase 1 ray tracing before writing to RAM or radix sorting.
const L1_FILTER_BITS: u32 = 12;
const L1_FILTER_LEN: usize = 1 << L1_FILTER_BITS;
const L1_FILTER_SHIFT: u32 = 64 - L1_FILTER_BITS;
const L1_FIB_MUL: u64 = 0x9E37_79B9_7F4A_7C15;

#[inline(always)]
fn push_l1_dedup(out: &mut Vec<MortonKey>, seen: &mut [u64; L1_FILTER_LEN], mk: MortonKey) {
    let raw = mk.raw();
    let slot = (raw.wrapping_mul(L1_FIB_MUL) >> L1_FILTER_SHIFT) as usize;
    if seen[slot] != raw {
        seen[slot] = raw;
        out.push(mk);
    }
}

/// Converts a probability `p ∈ (0, 1)` to log-odds, matching upstream `octomap::logodds`.
#[inline(always)]
pub fn logodds(probability: f64) -> f32 {
    libm::log(probability / (1.0 - probability)) as f32
}

/// Converts a log-odds value back to probability `p ∈ (0, 1)`, matching upstream `octomap::probability`.
#[inline(always)]
pub fn probability(log_odds: f64) -> f64 {
    1.0 - (1.0 / (1.0 + libm::exp(log_odds)))
}

/// Minimum point cloud length before spawning Rayon worker chunks.
#[cfg(feature = "rayon")]
const RAYON_PARALLEL_THRESHOLD: usize = 256;

/// Cache-linear, Morton-coded 3D probabilistic occupancy octree.
///
/// Uses 36-byte `OctetBlock` storage partitioned across 64 depth-11 shards so both Phase 1
/// (dilated-Morton 3D DDA) and Phase 2 (radix sort + streaming Z-order update & pruning)
/// execute lock-free across CPU cores while maintaining 100% byte-for-byte compatibility with
/// upstream C++ `octomap::OcTree` (1.10).
#[derive(Clone, Debug)]
pub struct OcTree {
    pub(crate) grid: GridParams,
    pub(crate) storage: MortonStorage,

    // Probabilistic sensor model parameters (defaults match AbstractOccupancyOcTree.cpp)
    pub(crate) prob_hit_log: f32,
    pub(crate) prob_miss_log: f32,
    pub(crate) occ_prob_thres_log: f32,
    pub(crate) clamping_thres_min: f32,
    pub(crate) clamping_thres_max: f32,

    // Optional bounding-box insertion limits
    use_bbx_limit: bool,
    bbx_min: Vec3A,
    bbx_max: Vec3A,
    bbx_min_key: OcTreeKey,
    bbx_max_key: OcTreeKey,

    // Reusable 64-shard scan buffers (zero cross-scan reallocations)
    free_buckets: [Vec<MortonKey>; NUM_SHARDS],
    hit_buckets: [Vec<MortonKey>; NUM_SHARDS],

    // Optional incremental change detection (zero cost when disabled)
    change_detection_enabled: bool,
    changed_keys: HashMap<OcTreeKey, bool, FxBuildHasher>,
}

impl OcTree {
    /// Creates a new empty `OcTree` with voxel `resolution` (in meters) and upstream OctoMap 1.10 defaults:
    /// - `occupancy_thres = 0.5` (`0.0` log-odds)
    /// - `prob_hit = 0.7` (`+0.8473` log-odds)
    /// - `prob_miss = 0.4` (`-0.4055` log-odds)
    /// - `clamping_thres_min = 0.1192` (`-2.0000` log-odds)
    /// - `clamping_thres_max = 0.971` (`+3.5110` log-odds)
    pub fn new(resolution: f64) -> Self {
        Self {
            grid: GridParams::new(resolution),
            storage: MortonStorage::new(),
            prob_hit_log: logodds(0.7),
            prob_miss_log: logodds(0.4),
            occ_prob_thres_log: logodds(0.5),
            clamping_thres_min: logodds(0.1192),
            clamping_thres_max: logodds(0.971),
            use_bbx_limit: false,
            bbx_min: Vec3A::ZERO,
            bbx_max: Vec3A::ZERO,
            bbx_min_key: OcTreeKey::default(),
            bbx_max_key: OcTreeKey::default(),
            free_buckets: core::array::from_fn(|_| Vec::new()),
            hit_buckets: core::array::from_fn(|_| Vec::new()),
            change_detection_enabled: false,
            changed_keys: HashMap::with_hasher(FxBuildHasher),
        }
    }

    /// Checked constructor returning `None` if `resolution <= 0.0` or non-finite (never panics).
    pub fn try_new(resolution: f64) -> Option<Self> {
        if resolution > 0.0 && resolution.is_finite() {
            Some(Self::new(resolution))
        } else {
            None
        }
    }

    /// Creates a new `OcTree` with preallocated voxel storage capacity.
    pub fn with_capacity(resolution: f64, capacity: usize) -> Self {
        let mut tree = Self::new(resolution);
        tree.storage = MortonStorage::with_capacity(capacity);
        tree
    }

    // -------------------------------------------------------------------------
    // Parameters & Configuration
    // -------------------------------------------------------------------------

    #[inline(always)]
    pub const fn resolution(&self) -> f64 {
        self.grid.resolution
    }

    pub fn set_resolution(&mut self, resolution: f64) {
        if resolution > 0.0 && resolution.is_finite() {
            self.grid = GridParams::new(resolution);
        }
    }

    #[inline(always)]
    pub const fn grid(&self) -> &GridParams {
        &self.grid
    }

    #[inline(always)]
    pub const fn storage(&self) -> &MortonStorage {
        &self.storage
    }

    #[inline]
    pub fn set_occupancy_thres(&mut self, prob: f64) {
        if prob > 0.0 && prob < 1.0 && prob.is_finite() {
            self.occ_prob_thres_log = logodds(prob);
        }
    }

    #[inline(always)]
    pub const fn occupancy_thres_log(&self) -> f32 {
        self.occ_prob_thres_log
    }

    #[inline]
    pub fn occupancy_thres(&self) -> f64 {
        probability(self.occ_prob_thres_log as f64)
    }

    #[inline]
    pub fn set_prob_hit(&mut self, prob: f64) {
        if prob > 0.0 && prob < 1.0 && prob.is_finite() {
            self.prob_hit_log = logodds(prob);
        }
    }

    #[inline(always)]
    pub const fn prob_hit_log(&self) -> f32 {
        self.prob_hit_log
    }

    #[inline]
    pub fn prob_hit(&self) -> f64 {
        probability(self.prob_hit_log as f64)
    }

    #[inline]
    pub fn set_prob_miss(&mut self, prob: f64) {
        if prob > 0.0 && prob < 1.0 && prob.is_finite() {
            self.prob_miss_log = logodds(prob);
        }
    }

    #[inline(always)]
    pub const fn prob_miss_log(&self) -> f32 {
        self.prob_miss_log
    }

    #[inline]
    pub fn prob_miss(&self) -> f64 {
        probability(self.prob_miss_log as f64)
    }

    #[inline]
    pub fn set_clamping_thres_min(&mut self, prob: f64) {
        if prob > 0.0 && prob < 1.0 && prob.is_finite() {
            let v = logodds(prob);
            self.clamping_thres_min = v;
            if self.clamping_thres_max < v {
                self.clamping_thres_max = v;
            }
        }
    }

    #[inline(always)]
    pub const fn clamping_thres_min_log(&self) -> f32 {
        self.clamping_thres_min
    }

    #[inline]
    pub fn clamping_thres_min(&self) -> f64 {
        probability(self.clamping_thres_min as f64)
    }

    #[inline]
    pub fn set_clamping_thres_max(&mut self, prob: f64) {
        if prob > 0.0 && prob < 1.0 && prob.is_finite() {
            let v = logodds(prob);
            self.clamping_thres_max = v;
            if self.clamping_thres_min > v {
                self.clamping_thres_min = v;
            }
        }
    }

    #[inline(always)]
    pub const fn clamping_thres_max_log(&self) -> f32 {
        self.clamping_thres_max
    }

    #[inline]
    pub fn clamping_thres_max(&self) -> f64 {
        probability(self.clamping_thres_max as f64)
    }

    pub fn use_bbx_limit(&mut self, enable: bool) {
        self.use_bbx_limit = enable;
    }

    #[inline(always)]
    pub const fn bbx_set(&self) -> bool {
        self.use_bbx_limit
    }

    #[inline(always)]
    pub const fn bbx_min(&self) -> Vec3A {
        self.bbx_min
    }

    #[inline(always)]
    pub const fn bbx_max(&self) -> Vec3A {
        self.bbx_max
    }

    pub fn set_bbx_min(&mut self, min: Vec3A) -> bool {
        let Some(min_k) = self.grid.coord_to_key_checked(min) else {
            return false;
        };
        self.bbx_min = min;
        self.bbx_min_key = min_k;
        true
    }

    pub fn set_bbx_max(&mut self, max: Vec3A) -> bool {
        let Some(max_k) = self.grid.coord_to_key_checked(max) else {
            return false;
        };
        self.bbx_max = max;
        self.bbx_max_key = max_k;
        true
    }

    pub fn set_bbx_bounds(&mut self, min: Vec3A, max: Vec3A) -> bool {
        let (Some(min_k), Some(max_k)) = (
            self.grid.coord_to_key_checked(min),
            self.grid.coord_to_key_checked(max),
        ) else {
            return false;
        };
        self.bbx_min = min;
        self.bbx_max = max;
        self.bbx_min_key = min_k;
        self.bbx_max_key = max_k;
        self.use_bbx_limit = true;
        true
    }

    #[inline]
    pub fn in_bbx_key(&self, key: OcTreeKey) -> bool {
        if !self.use_bbx_limit {
            return true;
        }
        key.0[0] >= self.bbx_min_key.0[0]
            && key.0[0] <= self.bbx_max_key.0[0]
            && key.0[1] >= self.bbx_min_key.0[1]
            && key.0[1] <= self.bbx_max_key.0[1]
            && key.0[2] >= self.bbx_min_key.0[2]
            && key.0[2] <= self.bbx_max_key.0[2]
    }

    #[inline]
    pub fn in_bbx(&self, coord: Vec3A) -> bool {
        if !self.use_bbx_limit {
            return true;
        }
        coord.x >= self.bbx_min.x
            && coord.x <= self.bbx_max.x
            && coord.y >= self.bbx_min.y
            && coord.y <= self.bbx_max.y
            && coord.z >= self.bbx_min.z
            && coord.z <= self.bbx_max.z
    }

    // -------------------------------------------------------------------------
    // Coordinate / Key Helpers
    // -------------------------------------------------------------------------

    #[inline(always)]
    pub fn coord_to_key(&self, coord: Vec3A) -> OcTreeKey {
        self.grid.coord_to_key(coord)
    }

    #[inline(always)]
    pub fn coord_to_key_checked(&self, coord: Vec3A) -> Option<OcTreeKey> {
        self.grid.coord_to_key_checked(coord)
    }

    #[inline(always)]
    pub fn key_to_coord(&self, key: OcTreeKey) -> Vec3A {
        self.grid.key_to_coord(key)
    }

    #[inline(always)]
    pub fn key_to_coord_at_depth(&self, key: OcTreeKey, depth: u8) -> Vec3A {
        self.grid.key_to_coord_at_depth(key, depth)
    }

    // -------------------------------------------------------------------------
    // Tree Introspection & Queries
    // -------------------------------------------------------------------------

    #[inline]
    pub fn len(&self) -> usize {
        self.storage.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.storage.is_empty()
    }

    #[inline]
    pub fn num_leaf_nodes(&self) -> usize {
        self.storage.num_leaf_nodes()
    }

    #[inline]
    pub fn memory_usage(&self) -> usize {
        self.storage.memory_usage()
    }

    /// Shrinks internal storage & scratch capacities to minimize steady-state memory usage.
    pub fn shrink_to_fit(&mut self) {
        self.storage.shrink_to_fit();
        for b in self.free_buckets.iter_mut() {
            b.clear();
            b.shrink_to_fit();
        }
        for b in self.hit_buckets.iter_mut() {
            b.clear();
            b.shrink_to_fit();
        }
    }

    /// Removes all nodes. Like upstream, recorded changes are kept until
    /// [`Self::reset_change_detection`].
    pub fn clear(&mut self) {
        self.storage.clear();
    }

    /// Enables or disables incremental change detection (matching upstream
    /// `OccupancyOcTreeBase::enableChangeDetection`). Zero overhead when disabled.
    pub fn enable_change_detection(&mut self, enable: bool) {
        self.change_detection_enabled = enable;
    }

    /// Returns whether change detection is currently active.
    #[inline(always)]
    pub const fn is_change_detection_enabled(&self) -> bool {
        self.change_detection_enabled
    }

    /// Returns the depth-16 keys changed since the last [`Self::reset_change_detection`] call,
    /// with the same contents as upstream `changedKeysBegin()..changedKeysEnd()`.
    ///
    /// The value is `true` if the voxel was newly created and `false` if an existing voxel switched
    /// between free and occupied. Voxels that switch back are removed again, and updates that leave
    /// the occupancy state unchanged are not recorded. Use [`Self::search_key`] for the current state.
    #[inline]
    pub fn changed_keys(&self) -> &HashMap<OcTreeKey, bool, FxBuildHasher> {
        &self.changed_keys
    }

    /// Returns the number of changed keys recorded since the last reset.
    #[inline]
    pub fn num_changed_keys(&self) -> usize {
        self.changed_keys.len()
    }

    /// Clears all accumulated change-detection records.
    pub fn reset_change_detection(&mut self) {
        self.changed_keys.clear();
    }

    /// Occupancy state of the voxel at `key`, or `None` if it is unknown.
    #[inline]
    fn occupancy_state(&self, key: OcTreeKey) -> Option<bool> {
        self.storage
            .search(key, TREE_DEPTH)
            .map(|(_, n)| self.is_node_occupied(&n))
    }

    /// Records one voxel update with the rules of upstream `updateNodeRecurs`.
    fn record_change(&mut self, key: OcTreeKey, before: Option<bool>, after: bool) {
        match before {
            None => {
                self.changed_keys.entry(key).or_insert(true);
            }
            Some(b) if b != after => match self.changed_keys.get(&key) {
                None => {
                    self.changed_keys.insert(key, false);
                }
                Some(false) => {
                    self.changed_keys.remove(&key);
                }
                Some(true) => {}
            },
            Some(_) => {}
        }
    }

    /// Unique voxels touched by a scan with their occupancy state before the scan is applied.
    fn snapshot_states(&self, mut keys: Vec<MortonKey>) -> Vec<(OcTreeKey, Option<bool>)> {
        radix_sort_and_dedup(&mut keys, &mut Vec::new());
        let state = |mk: &MortonKey| {
            let k = mk.to_key();
            (k, self.occupancy_state(k))
        };
        #[cfg(feature = "rayon")]
        if keys.len() >= 1024 && rayon::current_num_threads() > 1 {
            return keys.par_iter().map(state).collect();
        }
        keys.iter().map(state).collect()
    }

    fn record_scan_changes(&mut self, before: Vec<(OcTreeKey, Option<bool>)>) {
        for (key, state) in before {
            if let Some(after) = self.occupancy_state(key) {
                self.record_change(key, state, after);
            }
        }
    }

    #[inline(always)]
    pub const fn is_node_occupied(&self, node: &VoxelNode) -> bool {
        node.log_odds >= self.occ_prob_thres_log
    }

    #[inline]
    pub fn search(&self, coord: Vec3A) -> Option<VoxelNode> {
        let key = self.grid.coord_to_key_checked(coord)?;
        self.storage.search(key, TREE_DEPTH).map(|(_, n)| n)
    }

    #[inline]
    pub fn search_key(&self, key: OcTreeKey, depth: u8) -> Option<VoxelNode> {
        self.storage.search(key, depth).map(|(_, n)| n)
    }

    #[inline]
    pub fn search_key_with_morton(
        &self,
        key: OcTreeKey,
        depth: u8,
    ) -> Option<(MortonKey, VoxelNode)> {
        self.storage.search(key, depth)
    }

    pub fn iter_leaves(&self) -> impl Iterator<Item = (MortonKey, VoxelNode)> + '_ {
        self.storage.iter_leaves()
    }

    /// Iterates over all leaf nodes overlapping the metric bounding box `[min, max]`,
    /// pruning entire non-overlapping subtrees top-down in $O(\text{output} + \log N)$ time.
    ///
    /// Mirrors upstream `OcTreeBaseImpl::begin_leafs_bbx(min, max)`.
    pub fn iter_leaves_bbx(&self, min: Vec3A, max: Vec3A) -> BbxLeafIter<'_> {
        let empty = || {
            self.storage
                .iter_leaves_bbx_keys(OcTreeKey::new(1, 1, 1), OcTreeKey::new(0, 0, 0))
        };
        if min.is_nan() || max.is_nan() || min.x > max.x || min.y > max.y || min.z > max.z {
            return empty();
        }
        let world_min = -(crate::key::TREE_MAX_VAL as f64) * self.grid.resolution;
        let world_max = (crate::key::TREE_MAX_VAL as f64) * self.grid.resolution;
        if (max.x as f64) < world_min
            || (max.y as f64) < world_min
            || (max.z as f64) < world_min
            || (min.x as f64) >= world_max
            || (min.y as f64) >= world_max
            || (min.z as f64) >= world_max
        {
            return empty();
        }
        let clamp_axis = |c: f64| -> u16 {
            if c <= world_min {
                return 0;
            }
            if c >= world_max {
                return (TREE_KEY_LIMIT - 1) as u16;
            }
            let floored = libm::floor(self.grid.resolution_factor * c);
            let scaled = (floored as i64) + (crate::key::TREE_MAX_VAL as i64);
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
        self.storage.iter_leaves_bbx_keys(min_key, max_key)
    }

    /// Iterates over all leaf nodes overlapping discrete key bounds `[min_key, max_key]`.
    pub fn iter_leaves_bbx_keys(&self, min_key: OcTreeKey, max_key: OcTreeKey) -> BbxLeafIter<'_> {
        self.storage.iter_leaves_bbx_keys(min_key, max_key)
    }

    /// Batch-searches a slice of 3D query points (automatically parallelized via `rayon` when
    /// `points.len() >= 1024`).
    pub fn search_batch(&self, points: &[Vec3A]) -> Vec<Option<VoxelNode>> {
        #[cfg(feature = "rayon")]
        if points.len() >= 1024 && rayon::current_num_threads() > 1 {
            return points.par_iter().map(|&p| self.search(p)).collect();
        }
        points.iter().map(|&p| self.search(p)).collect()
    }

    /// Overwrites the log-odds of all leaves in the inclusive key box (see [`Self::leaves_at_depth`]),
    /// without clamping, splitting or merging voxels. Call [`Self::update_inner_occupancy`] afterwards.
    pub fn set_leaf_values_bbx(&mut self, min: OcTreeKey, max: OcTreeKey, log_odds: f32) {
        for (key, depth, _) in self.leaves_at_depth(0, Some((min, max))) {
            let mk = MortonKey::from_key_at_depth(key, depth);
            if mk.is_root() {
                self.storage.root_log_odds = log_odds;
            } else if let Some(blk) = self.storage.get_block_mut(mk.parent_unchecked()) {
                blk.log_odds[mk.child_index() as usize] = log_odds;
            }
        }
    }

    /// Metric bounds of all leaves in double precision, computed like upstream `getMetricMin/Max`.
    pub fn metric_bounds_f64(&self) -> Option<([f64; 3], [f64; 3])> {
        let (lo, hi) = self.storage.bbox_keys()?;
        let (mut min, mut max) = ([f64::MAX; 3], [f64::MIN; 3]);
        for axis in 0..3 {
            for upper in [false, true] {
                // The key bounds contain every leaf, so the outermost leaves are the first ones
                // found going inwards. The bounds are tight unless voxels were deleted.
                let mut reach = 1u16;
                loop {
                    let (mut a, mut b) = (lo, hi);
                    if upper {
                        a.0[axis] = a.0[axis].max(hi.0[axis].saturating_sub(reach));
                    } else {
                        b.0[axis] = b.0[axis].min(lo.0[axis].saturating_add(reach));
                    }
                    let mut found = false;
                    for (mk, _) in self.storage.iter_leaves_bbx_keys(a, b) {
                        let (depth, key) = (mk.depth(), mk.to_key().0[axis]);
                        let size = self.grid.node_size(depth);
                        let low = self.grid.key_to_coord_axis_at_depth(key, depth) - size / 2.0;
                        if upper {
                            max[axis] = max[axis].max(low + size);
                        } else {
                            min[axis] = min[axis].min(low);
                        }
                        found = true;
                    }
                    if found {
                        break;
                    }
                    if (a, b) == (lo, hi) {
                        return None;
                    }
                    reach = reach.saturating_mul(8);
                }
            }
        }
        Some((min, max))
    }

    /// Copies sensor model and occupancy threshold from another tree, bit for bit.
    pub fn copy_sensor_model(&mut self, other: &OcTree) {
        self.occ_prob_thres_log = other.occ_prob_thres_log;
        self.prob_hit_log = other.prob_hit_log;
        self.prob_miss_log = other.prob_miss_log;
        self.clamping_thres_min = other.clamping_thres_min;
        self.clamping_thres_max = other.clamping_thres_max;
    }

    /// Collects the leaves of the tree cut off at `max_depth` as `(key, depth, node)`, in no
    /// particular order. Nodes at `max_depth` that have children carry their highest child value.
    ///
    /// Mirrors upstream `begin_leafs(maxDepth)`; keys are the center keys of `it.getKey()`.
    /// `bounds` restricts the result to nodes overlapping an inclusive key box.
    pub fn leaves_at_depth(
        &self,
        max_depth: u8,
        bounds: Option<(OcTreeKey, OcTreeKey)>,
    ) -> Vec<(OcTreeKey, u8, VoxelNode)> {
        let max_depth = if max_depth == 0 {
            TREE_DEPTH
        } else {
            max_depth.min(TREE_DEPTH)
        };
        let Some((lo, hi)) = bounds else {
            let mut out = Vec::new();
            let mut add = |_, key, depth, lo| out.push((key, depth, VoxelNode::new_leaf(lo)));
            if self.storage.root_exists && !self.storage.top_blocks.contains_key(&MortonKey::ROOT) {
                add(
                    [0; 3],
                    MortonKey::ROOT.to_key(),
                    0,
                    self.storage.root_log_odds,
                );
            }
            visit_blocks(&self.storage.top_blocks, max_depth, &mut add);
            for shard in &self.storage.shards {
                visit_blocks(&shard.blocks, max_depth, &mut add);
            }
            return out;
        };
        let mut seen: HashSet<MortonKey, FxBuildHasher> = HashSet::with_hasher(FxBuildHasher);
        let cut = |(mk, node): (MortonKey, VoxelNode)| {
            if mk.depth() <= max_depth {
                return Some((mk.to_key(), mk.depth(), node));
            }
            let top = mk.ancestor_at_depth(max_depth);
            if !seen.insert(top) {
                return None;
            }
            let key = top.to_key();
            Some((key, max_depth, self.search_key(key, max_depth)?))
        };

        // Like upstream, nodes above the finest level also count when they only touch the lower
        // side of the box. A coarse node can overlap the box although none of its leaves do.
        let span = ((1u32 << (TREE_DEPTH - max_depth)) - 1) as u16;
        let search_lo = OcTreeKey(lo.0.map(|v| v.saturating_sub(1) & !span));
        let search_hi = OcTreeKey(hi.0.map(|v| v | span));
        let overlaps = |key: OcTreeKey, depth: u8| {
            let size = 1u32 << (TREE_DEPTH - depth);
            (0..3).all(|i| {
                let first = u32::from(key.0[i]) & !(size - 1);
                let last = if size == 1 { first } else { first + size };
                u32::from(lo.0[i]) <= last && u32::from(hi.0[i]) >= first
            })
        };
        self.iter_leaves_bbx_keys(search_lo, search_hi)
            .filter_map(cut)
            .filter(|&(key, depth, _)| overlaps(key, depth))
            .collect()
    }

    pub fn get_metric_bounds(&self) -> Option<(Vec3A, Vec3A)> {
        let mut min = Vec3A::splat(f32::MAX);
        let mut max = Vec3A::splat(f32::MIN);
        let mut any = false;
        for (mk, _) in self.storage.iter_leaves() {
            let d = mk.depth();
            let c = self.grid.key_to_coord_at_depth(mk.to_key(), d);
            let half = (self.grid.node_size(d) * 0.5) as f32;
            min = min.min(c - Vec3A::splat(half));
            max = max.max(c + Vec3A::splat(half));
            any = true;
        }
        if any {
            Some((min, max))
        } else {
            None
        }
    }

    // -------------------------------------------------------------------------
    // Node Updates & Tree Maintenance
    // -------------------------------------------------------------------------

    #[inline]
    pub fn update_node(&mut self, key: OcTreeKey, occupied: bool, lazy_eval: bool) -> VoxelNode {
        let delta = if occupied {
            self.prob_hit_log
        } else {
            self.prob_miss_log
        };
        let before = self
            .change_detection_enabled
            .then(|| self.occupancy_state(key));
        let node = self.storage.update_node_delta(
            key,
            delta,
            self.clamping_thres_min,
            self.clamping_thres_max,
            lazy_eval,
        );
        if let Some(before) = before {
            self.record_change(key, before, self.is_node_occupied(&node));
        }
        node
    }

    #[inline]
    pub fn update_node_log_odds(
        &mut self,
        key: OcTreeKey,
        log_odds_update: f32,
        lazy_eval: bool,
    ) -> VoxelNode {
        let delta = if log_odds_update.is_nan() {
            0.0
        } else {
            log_odds_update
        };
        let before = self
            .change_detection_enabled
            .then(|| self.occupancy_state(key));
        let node = self.storage.update_node_delta(
            key,
            delta,
            self.clamping_thres_min,
            self.clamping_thres_max,
            lazy_eval,
        );
        if let Some(before) = before {
            self.record_change(key, before, self.is_node_occupied(&node));
        }
        node
    }

    #[inline]
    pub fn update_node_coord(
        &mut self,
        coord: Vec3A,
        occupied: bool,
        lazy_eval: bool,
    ) -> Option<VoxelNode> {
        let key = self.grid.coord_to_key_checked(coord)?;
        Some(self.update_node(key, occupied, lazy_eval))
    }

    #[inline]
    pub fn update_node_log_odds_coord(
        &mut self,
        coord: Vec3A,
        log_odds_update: f32,
        lazy_eval: bool,
    ) -> Option<VoxelNode> {
        let key = self.grid.coord_to_key_checked(coord)?;
        Some(self.update_node_log_odds(key, log_odds_update, lazy_eval))
    }

    #[inline]
    pub fn set_node_value(
        &mut self,
        key: OcTreeKey,
        log_odds_value: f32,
        lazy_eval: bool,
    ) -> VoxelNode {
        let val = if log_odds_value.is_nan() {
            0.0
        } else {
            log_odds_value
        };
        let before = self
            .change_detection_enabled
            .then(|| self.occupancy_state(key));
        let node = self.storage.set_node_value(
            key,
            val,
            self.clamping_thres_min,
            self.clamping_thres_max,
            lazy_eval,
        );
        if let Some(before) = before {
            self.record_change(key, before, self.is_node_occupied(&node));
        }
        node
    }

    #[inline]
    pub fn set_node_value_coord(
        &mut self,
        coord: Vec3A,
        log_odds_value: f32,
        lazy_eval: bool,
    ) -> Option<VoxelNode> {
        let key = self.grid.coord_to_key_checked(coord)?;
        Some(self.set_node_value(key, log_odds_value, lazy_eval))
    }

    pub fn delete_node(&mut self, key: OcTreeKey, depth: u8) -> bool {
        self.storage.delete_node(key, depth)
    }

    pub fn delete_node_coord(&mut self, coord: Vec3A) -> bool {
        let Some(key) = self.grid.coord_to_key_checked(coord) else {
            return false;
        };
        self.storage.delete_node(key, TREE_DEPTH)
    }

    pub fn prune(&mut self) {
        self.storage.prune();
    }

    pub fn expand(&mut self) {
        self.storage.expand();
    }

    pub fn update_inner_occupancy(&mut self) {
        self.storage.update_inner_occupancy();
    }

    pub fn to_max_likelihood(&mut self) {
        self.storage.to_max_likelihood(
            self.occ_prob_thres_log,
            self.clamping_thres_min,
            self.clamping_thres_max,
        );
    }

    // -------------------------------------------------------------------------
    // Ray Tracing & Ray Casting
    // -------------------------------------------------------------------------

    #[inline]
    pub fn compute_ray_keys(&self, origin: Vec3A, end: Vec3A, out: &mut Vec<OcTreeKey>) -> bool {
        compute_ray_keys(&self.grid, origin, end, out)
    }

    /// Traces the 3D DDA ray from `origin` to `end` (excluding `end`) and returns metric voxel centers,
    /// mirroring upstream `OccupancyOcTreeBase::computeRay`.
    pub fn compute_ray(&self, origin: Vec3A, end: Vec3A) -> Option<Vec<Vec3A>> {
        let mut keys = Vec::new();
        if !compute_ray_keys(&self.grid, origin, end, &mut keys) {
            return None;
        }
        Some(
            keys.into_iter()
                .map(|k| self.grid.key_to_coord(k))
                .collect(),
        )
    }

    /// Collects the centers of all unknown (unmapped) voxels inside `[min, max]` at `depth`
    /// (`depth = 0` uses maximum tree depth `16`), mirroring upstream
    /// `OccupancyOcTreeBase::getUnknownLeafCenters`.
    pub fn get_unknown_leaf_centers(&self, min: Vec3A, max: Vec3A, depth: u8) -> Vec<Vec3A> {
        let mut out = Vec::new();
        if min.is_nan() || max.is_nan() || min.x > max.x || min.y > max.y || min.z > max.z {
            return out;
        }
        let d = if depth == 0 || depth > TREE_DEPTH {
            TREE_DEPTH
        } else {
            depth
        };
        let (Some(min_k), Some(max_k)) = (
            self.grid.coord_to_key_checked(min),
            self.grid.coord_to_key_checked(max),
        ) else {
            return out;
        };
        let step = 1u32 << (TREE_DEPTH - d);
        let mask = !(step - 1);
        let x0 = (min_k.0[0] as u32) & mask;
        let y0 = (min_k.0[1] as u32) & mask;
        let z0 = (min_k.0[2] as u32) & mask;
        let x1 = (max_k.0[0] as u32) & mask;
        let y1 = (max_k.0[1] as u32) & mask;
        let z1 = (max_k.0[2] as u32) & mask;

        // OOM-DoS guard: cap query volume at 16M cells (~256 MiB max Vec<Vec3A>)
        const MAX_UNKNOWN_CELLS: usize = 16_000_000;
        let nx = ((x1 - x0) / step) as usize + 1;
        let ny = ((y1 - y0) / step) as usize + 1;
        let nz = ((z1 - z0) / step) as usize + 1;
        let Some(total) = nx.checked_mul(ny).and_then(|v| v.checked_mul(nz)) else {
            return out;
        };
        if total > MAX_UNKNOWN_CELLS {
            return out;
        }

        let mut x = x0;
        while x <= x1 {
            let mut y = y0;
            while y <= y1 {
                let mut z = z0;
                while z <= z1 {
                    let k = OcTreeKey::new(x as u16, y as u16, z as u16);
                    if self.storage.search(k, d).is_none() {
                        out.push(self.grid.key_to_coord_at_depth(k, d));
                    }
                    z += step;
                }
                y += step;
            }
            x += step;
        }
        out
    }

    /// Estimates the outward unit surface normal at `point` from its 3×3×3 occupancy neighborhood,
    /// mirroring upstream `OccupancyOcTreeBase::getNormals`.
    ///
    /// Returns an empty vector if `point` is not occupied or lies strictly inside a solid/isolated
    /// block with zero net occupancy gradient. Unknown neighbors are treated as occupied when
    /// `unknown_status` is `true`, and free when `false`.
    pub fn get_normals(&self, point: Vec3A, unknown_status: bool) -> Vec<Vec3A> {
        let Some(center_key) = self.grid.coord_to_key_checked(point) else {
            return Vec::new();
        };
        let Some((_, center_node)) = self.storage.search(center_key, TREE_DEPTH) else {
            return Vec::new();
        };
        if !self.is_node_occupied(&center_node) {
            return Vec::new();
        }

        let mut sum = Vec3A::ZERO;
        for dx in -1i32..=1 {
            for dy in -1i32..=1 {
                for dz in -1i32..=1 {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let nx = center_key.0[0] as i32 + dx;
                    let ny = center_key.0[1] as i32 + dy;
                    let nz = center_key.0[2] as i32 + dz;
                    if nx < 0
                        || ny < 0
                        || nz < 0
                        || nx >= TREE_KEY_LIMIT as i32
                        || ny >= TREE_KEY_LIMIT as i32
                        || nz >= TREE_KEY_LIMIT as i32
                    {
                        continue;
                    }
                    let nk = OcTreeKey::new(nx as u16, ny as u16, nz as u16);
                    let is_occ = match self.storage.search(nk, TREE_DEPTH) {
                        Some((_, node)) => self.is_node_occupied(&node),
                        None => unknown_status,
                    };
                    if !is_occ {
                        // Outward normal points from occupied center toward free neighbor
                        let offset = Vec3A::new(dx as f32, dy as f32, dz as f32);
                        let w = 1.0 / (dx * dx + dy * dy + dz * dz) as f32;
                        sum += offset * w;
                    }
                }
            }
        }

        let len_sq = sum.length_squared();
        if len_sq > 1e-12 {
            let inv_len = (1.0 / libm::sqrt(len_sq as f64)) as f32;
            alloc::vec![sum * inv_len]
        } else {
            Vec::new()
        }
    }

    pub fn cast_ray(
        &self,
        origin: Vec3A,
        direction_in: Vec3A,
        ignore_unknown: bool,
        max_range: f64,
    ) -> Option<Vec3A> {
        let mut current_key = self.grid.coord_to_key_checked(origin)?;

        if let Some((_, start_node)) = self.storage.search(current_key, TREE_DEPTH) {
            if self.is_node_occupied(&start_node) {
                return Some(self.grid.key_to_coord(current_key));
            }
        } else if !ignore_unknown {
            return None;
        }

        let dnorm = libm::sqrt(
            (direction_in.x * direction_in.x
                + direction_in.y * direction_in.y
                + direction_in.z * direction_in.z) as f64,
        );
        if dnorm == 0.0 || !dnorm.is_finite() {
            return None;
        }
        let direction = [
            direction_in.x / dnorm as f32,
            direction_in.y / dnorm as f32,
            direction_in.z / dnorm as f32,
        ];
        let orig = [origin.x, origin.y, origin.z];

        let mut step = [0i32; 3];
        let mut t_max = [f64::MAX; 3];
        let mut t_delta = [f64::MAX; 3];

        for i in 0..3 {
            let d = direction[i] as f64;
            if d > 0.0 {
                step[i] = 1;
            } else if d < 0.0 {
                step[i] = -1;
            }
            if step[i] != 0 {
                let mut voxel_border = self.grid.key_to_coord_axis(current_key.0[i]);
                voxel_border += (step[i] as f64) * self.grid.resolution * 0.5;
                t_max[i] = (voxel_border - orig[i] as f64) / d;
                t_delta[i] = self.grid.resolution / libm::fabs(d);
            }
        }

        if step == [0, 0, 0] {
            return None;
        }

        let max_range_set = max_range > 0.0;
        let max_range_sq = max_range * max_range;
        // Triangle inequality bound: voxel center is within sqrt(3)/2 * res < 1.5 * res of ray entry.
        let max_range_safe = max_range - 1.5 * self.grid.resolution;
        let occ_thres = self.occ_prob_thres_log;
        let bbox = self.storage.bbox_keys();

        // Dilated-integer Morton coordinates updated in 2 ALU ops per DDA step.
        let mut m_axes = [
            split_by_3(current_key.0[0]),
            split_by_3(current_key.0[1]) << 1,
            split_by_3(current_key.0[2]) << 2,
        ];

        // 1-entry depth-15 OctetBlock cache + uniform pruned-free / empty-subtree skip prefix.
        let mut cached_p15 = MortonKey::ROOT; // never equals any depth-15 key
        let mut cached_blk: Option<&OctetBlock> = None;
        let mut skip_shift: u32 = 0; // 0 = no active skip cube
        let mut skip_prefix: u64 = 0;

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

            if (step[dim] < 0 && current_key.0[dim] == 0)
                || (step[dim] > 0 && current_key.0[dim] as u32 == TREE_KEY_LIMIT - 1)
            {
                return None;
            }

            let t_enter = t_max[dim];
            current_key.0[dim] = (current_key.0[dim] as i32 + step[dim]) as u16;
            m_axes[dim] = step_dilated(m_axes[dim], step[dim], AXIS_MASKS[dim]);
            t_max[dim] += t_delta[dim];

            if max_range_set && t_enter >= max_range_safe {
                let end = self.grid.key_to_coord(current_key);
                let dx = (end.x - origin.x) as f64;
                let dy = (end.y - origin.y) as f64;
                let dz = (end.z - origin.z) as f64;
                if dx * dx + dy * dy + dz * dz > max_range_sq {
                    return None;
                }
            }

            let cur_m48 = m_axes[0] | m_axes[1] | m_axes[2];

            // Fast path 1: still inside the previously probed pruned-free or empty-unknown cube!
            if skip_shift != 0 && (cur_m48 >> skip_shift) == skip_prefix {
                continue;
            }
            skip_shift = 0;

            // Fast path 2: conservative map bounding-box check + immediate outward exit!
            if let Some((bmin, bmax)) = bbox {
                let kx = current_key.0[0];
                let ky = current_key.0[1];
                let kz = current_key.0[2];
                if kx < bmin.0[0]
                    || kx > bmax.0[0]
                    || ky < bmin.0[1]
                    || ky > bmax.0[1]
                    || kz < bmin.0[2]
                    || kz > bmax.0[2]
                {
                    if !ignore_unknown {
                        return None;
                    }
                    if (kx < bmin.0[0] && step[0] <= 0)
                        || (kx > bmax.0[0] && step[0] >= 0)
                        || (ky < bmin.0[1] && step[1] <= 0)
                        || (ky > bmax.0[1] && step[1] >= 0)
                        || (kz < bmin.0[2] && step[2] <= 0)
                        || (kz > bmax.0[2] && step[2] >= 0)
                    {
                        return None;
                    }
                    continue;
                }
            }

            match self.storage.probe_morton_leaf_cached(
                MortonKey(cur_m48 | LEAF_DEPTH_TAG),
                &mut cached_p15,
                &mut cached_blk,
            ) {
                CastProbe::Leaf(depth, log_odds) => {
                    if log_odds >= occ_thres {
                        return Some(self.grid.key_to_coord(current_key));
                    }
                    if depth < TREE_DEPTH {
                        if depth == 0 {
                            return None;
                        }
                        skip_shift = 3 * (TREE_DEPTH - depth) as u32;
                        skip_prefix = cur_m48 >> skip_shift;
                    }
                }
                CastProbe::Unknown(depth) => {
                    if !ignore_unknown {
                        return None;
                    }
                    if depth < TREE_DEPTH {
                        skip_shift = 3 * (TREE_DEPTH - depth) as u32;
                        skip_prefix = cur_m48 >> skip_shift;
                    }
                }
            }
        }
    }

    /// Casts a batch of rays `(origins[i], directions[i])` in parallel via `rayon`
    /// (ideal for RL environments, multi-agent robotics simulation, and synthetic LiDAR).
    ///
    /// # Panics
    /// Panics if `origins.len() != directions.len()`.
    pub fn cast_ray_batch(
        &self,
        origins: &[Vec3A],
        directions: &[Vec3A],
        ignore_unknown: bool,
        max_range: f64,
    ) -> Vec<Option<Vec3A>> {
        assert_eq!(
            origins.len(),
            directions.len(),
            "origins and directions must have identical length"
        );
        #[cfg(feature = "rayon")]
        if directions.len() >= 128 && rayon::current_num_threads() > 1 {
            return origins
                .par_iter()
                .zip(directions.par_iter())
                .map(|(&o, &d)| self.cast_ray(o, d, ignore_unknown, max_range))
                .collect();
        }
        origins
            .iter()
            .zip(directions.iter())
            .map(|(&o, &d)| self.cast_ray(o, d, ignore_unknown, max_range))
            .collect()
    }

    /// Casts a batch of rays from a shared `origin` along `directions` in parallel via `rayon`.
    pub fn cast_ray_batch_from_origin(
        &self,
        origin: Vec3A,
        directions: &[Vec3A],
        ignore_unknown: bool,
        max_range: f64,
    ) -> Vec<Option<Vec3A>> {
        #[cfg(feature = "rayon")]
        if directions.len() >= 128 && rayon::current_num_threads() > 1 {
            return directions
                .par_iter()
                .map(|&d| self.cast_ray(origin, d, ignore_unknown, max_range))
                .collect();
        }
        directions
            .iter()
            .map(|&d| self.cast_ray(origin, d, ignore_unknown, max_range))
            .collect()
    }

    pub fn insert_ray(
        &mut self,
        origin: Vec3A,
        end: Vec3A,
        max_range: f64,
        lazy_eval: bool,
    ) -> bool {
        let diff = end - origin;
        let dist = libm::sqrt((diff.x * diff.x + diff.y * diff.y + diff.z * diff.z) as f64);

        let mut ray_buf = Vec::new();
        if max_range > 0.0 && dist > max_range {
            let dir = diff / (dist as f32);
            let new_end = origin + dir * (max_range as f32);
            if !compute_ray_keys(&self.grid, origin, new_end, &mut ray_buf) {
                return false;
            }
            for k in ray_buf {
                self.update_node(k, false, lazy_eval);
            }
            true
        } else {
            if !compute_ray_keys(&self.grid, origin, end, &mut ray_buf) {
                return false;
            }
            for k in ray_buf {
                self.update_node(k, false, lazy_eval);
            }
            self.update_node_coord(end, true, lazy_eval);
            true
        }
    }

    /// Inserts each point ray individually without per-scan free-cell deduplication,
    /// mirroring upstream `OccupancyOcTreeBase::insertPointCloudRays`.
    pub fn insert_point_cloud_rays(
        &mut self,
        points: &[Vec3A],
        sensor_origin: Vec3A,
        max_range: f64,
        lazy_eval: bool,
    ) {
        for &p in points {
            self.insert_ray(sensor_origin, p, max_range, lazy_eval);
        }
    }

    // -------------------------------------------------------------------------
    // Two-Phase Lock-Free 64-Shard Parallel Point Cloud Insertion
    // -------------------------------------------------------------------------

    /// Inserts a 3D point cloud using the lock-free 64-shard two-phase pipeline:
    /// 1. **Phase 1:** Trace rays via dilated-Morton 3D DDA into cache-sized chunks, deduplicate
    ///    with adaptive LSD radix sort in L2/L3 cache, and scatter into 64 depth-11 shard buckets.
    /// 2. **Phase 2:** Process all 64 shards in parallel (radix sort + streaming zero-allocation
    ///    Z-order merge + `OctetBlock` updates + depths `15 -> 11` pruning), then roll up the
    ///    tiny top tree (`depths 10 -> 0`).
    pub fn insert_point_cloud(
        &mut self,
        points: &[Vec3A],
        sensor_origin: Vec3A,
        max_range: f64,
        lazy_eval: bool,
        discretize: bool,
    ) {
        if points.is_empty() {
            return;
        }

        #[cfg(feature = "rayon")]
        if points.len() >= RAYON_PARALLEL_THRESHOLD && rayon::current_num_threads() > 1 {
            self.insert_point_cloud_parallel_inner(
                points,
                sensor_origin,
                None,
                max_range,
                lazy_eval,
                discretize,
            );
            return;
        }

        self.insert_point_cloud_single_thread_inner(
            points,
            sensor_origin,
            None,
            max_range,
            lazy_eval,
            discretize,
        );
    }

    /// Inserts a point cloud with a fused SIMD sensor-to-world transform (`Mat4::transform_point3a`).
    pub fn insert_point_cloud_with_transform(
        &mut self,
        points: &[Vec3A],
        sensor_origin: Vec3A,
        frame_transform: Mat4,
        max_range: f64,
        lazy_eval: bool,
        discretize: bool,
    ) {
        if points.is_empty() {
            return;
        }

        let world_origin = frame_transform.transform_point3a(sensor_origin);

        #[cfg(feature = "rayon")]
        if points.len() >= RAYON_PARALLEL_THRESHOLD && rayon::current_num_threads() > 1 {
            self.insert_point_cloud_parallel_inner(
                points,
                world_origin,
                Some(frame_transform),
                max_range,
                lazy_eval,
                discretize,
            );
            return;
        }

        self.insert_point_cloud_single_thread_inner(
            points,
            world_origin,
            Some(frame_transform),
            max_range,
            lazy_eval,
            discretize,
        );
    }

    /// Inserts one scan with the rules of the ROS `octomap_server` (`OctomapServer::insertScan`).
    ///
    /// Differences to [`insert_point_cloud`](Self::insert_point_cloud):
    /// - rays to `ground` points only clear space; the end point is never marked occupied,
    /// - for points beyond `max_range`, the voxel at `max_range` is marked free as well.
    ///
    /// A voxel hit by any point of the scan stays occupied, whichever rays pass through it.
    pub fn insert_scan(
        &mut self,
        ground: &[Vec3A],
        points: &[Vec3A],
        sensor_origin: Vec3A,
        max_range: f64,
    ) {
        if ground.is_empty() && points.is_empty() {
            return;
        }
        let parts = [(ground, RayMode::Ground), (points, RayMode::Server)];
        #[cfg(feature = "rayon")]
        if ground.len() + points.len() >= RAYON_PARALLEL_THRESHOLD
            && rayon::current_num_threads() > 1
        {
            self.insert_parts_parallel(&parts, sensor_origin, None, max_range, false);
            return;
        }
        self.insert_parts_single_thread(&parts, sensor_origin, None, max_range, false);
    }

    /// Forces single-threaded point-cloud insertion (for fair 1-core vs C++ benchmarks).
    pub fn insert_point_cloud_single_thread(
        &mut self,
        points: &[Vec3A],
        sensor_origin: Vec3A,
        max_range: f64,
        lazy_eval: bool,
        discretize: bool,
    ) {
        if points.is_empty() {
            return;
        }
        self.insert_point_cloud_single_thread_inner(
            points,
            sensor_origin,
            None,
            max_range,
            lazy_eval,
            discretize,
        );
    }

    fn clear_shard_buckets(&mut self) {
        for b in self.free_buckets.iter_mut() {
            b.clear();
        }
        for b in self.hit_buckets.iter_mut() {
            b.clear();
        }
    }

    fn insert_point_cloud_single_thread_inner(
        &mut self,
        points: &[Vec3A],
        sensor_origin: Vec3A,
        transform: Option<Mat4>,
        max_range: f64,
        lazy_eval: bool,
        discretize: bool,
    ) {
        let discrete_buf: Vec<Vec3A>;
        let (scan_points, active_transform): (&[Vec3A], Option<Mat4>) = if discretize {
            discrete_buf = self.discretize_points(points, transform);
            (&discrete_buf, None)
        } else {
            (points, transform)
        };
        let parts = [(scan_points, RayMode::Library)];
        self.insert_parts_single_thread(
            &parts,
            sensor_origin,
            active_transform,
            max_range,
            lazy_eval,
        );
    }

    fn insert_parts_single_thread(
        &mut self,
        parts: &[(&[Vec3A], RayMode)],
        sensor_origin: Vec3A,
        active_transform: Option<Mat4>,
        max_range: f64,
        lazy_eval: bool,
    ) {
        self.clear_shard_buckets();

        let grid = self.grid;
        let bbx = if self.use_bbx_limit {
            Some((
                self.bbx_min,
                self.bbx_max,
                self.bbx_min_key,
                self.bbx_max_key,
            ))
        } else {
            None
        };

        // Process rays in L2/L3-cache-friendly chunks with a persistent 32 KB L1 direct-mapped
        // dedup filter that drops 80–95% of overlapping free voxels before RAM writes & radix sort!
        const CHUNK: usize = 2048;
        let mut chunk_free = Vec::with_capacity(CHUNK * 16);
        let mut chunk_hits = Vec::with_capacity(CHUNK);
        let mut radix_scratch = Vec::new();
        let mut l1_free_seen = alloc::boxed::Box::new([0u64; L1_FILTER_LEN]);

        let chunks = parts
            .iter()
            .flat_map(|&(pts, mode)| pts.chunks(CHUNK).map(move |c| (c, mode)));
        for (chunk, mode) in chunks {
            chunk_free.clear();
            chunk_hits.clear();
            trace_point_slice(
                &grid,
                chunk,
                sensor_origin,
                active_transform,
                max_range,
                bbx,
                mode,
                &mut l1_free_seen,
                &mut chunk_free,
                &mut chunk_hits,
            );
            radix_sort_and_dedup(&mut chunk_free, &mut radix_scratch);
            radix_sort_and_dedup(&mut chunk_hits, &mut radix_scratch);

            for &mk in &chunk_free {
                self.free_buckets[shard_id_for_key(mk)].push(mk);
            }
            for &mk in &chunk_hits {
                self.hit_buckets[shard_id_for_key(mk)].push(mk);
            }
        }

        let before = self.change_detection_enabled.then(|| {
            let buckets = self.free_buckets.iter().chain(self.hit_buckets.iter());
            self.snapshot_states(buckets.flatten().copied().collect())
        });

        self.storage.apply_sharded_scan(
            &mut self.free_buckets,
            &mut self.hit_buckets,
            self.prob_miss_log,
            self.prob_hit_log,
            self.clamping_thres_min,
            self.clamping_thres_max,
            lazy_eval,
            false,
        );

        if let Some(before) = before {
            self.record_scan_changes(before);
        }
    }

    #[cfg(feature = "rayon")]
    fn insert_point_cloud_parallel_inner(
        &mut self,
        points: &[Vec3A],
        sensor_origin: Vec3A,
        transform: Option<Mat4>,
        max_range: f64,
        lazy_eval: bool,
        discretize: bool,
    ) {
        let discrete_buf: Vec<Vec3A>;
        let (scan_points, active_transform): (&[Vec3A], Option<Mat4>) = if discretize {
            discrete_buf = self.discretize_points(points, transform);
            (&discrete_buf, None)
        } else {
            (points, transform)
        };
        let parts = [(scan_points, RayMode::Library)];
        self.insert_parts_parallel(
            &parts,
            sensor_origin,
            active_transform,
            max_range,
            lazy_eval,
        );
    }

    #[cfg(feature = "rayon")]
    fn insert_parts_parallel(
        &mut self,
        parts: &[(&[Vec3A], RayMode)],
        sensor_origin: Vec3A,
        active_transform: Option<Mat4>,
        max_range: f64,
        lazy_eval: bool,
    ) {
        self.clear_shard_buckets();

        let grid = self.grid;
        let bbx = if self.use_bbx_limit {
            Some((
                self.bbx_min,
                self.bbx_max,
                self.bbx_min_key,
                self.bbx_max_key,
            ))
        } else {
            None
        };

        let num_threads = rayon::current_num_threads().max(1);
        let total: usize = parts.iter().map(|(pts, _)| pts.len()).sum();
        let chunk_size = (total / (num_threads * 4)).clamp(128, 2048);
        let work: Vec<(&[Vec3A], RayMode)> = parts
            .iter()
            .flat_map(|&(pts, mode)| pts.chunks(chunk_size).map(move |c| (c, mode)))
            .collect();

        // Phase 1: Parallel dilated-Morton DDA + per-thread 32 KB L1 dedup filter +
        // L3-cache radix dedup + in-worker 64-shard partition (zero serial scatter!).
        let chunks: Vec<PartitionedChunk> = work
            .par_iter()
            .map_init(
                || alloc::boxed::Box::new([0u64; L1_FILTER_LEN]),
                |l1_free_seen, &(chunk, mode)| {
                    let mut local_free = Vec::with_capacity(chunk.len() * 16);
                    let mut local_hits = Vec::with_capacity(chunk.len());
                    let mut scratch = Vec::new();
                    trace_point_slice(
                        &grid,
                        chunk,
                        sensor_origin,
                        active_transform,
                        max_range,
                        bbx,
                        mode,
                        l1_free_seen,
                        &mut local_free,
                        &mut local_hits,
                    );
                    radix_sort_and_dedup(&mut local_free, &mut scratch);
                    radix_sort_and_dedup(&mut local_hits, &mut scratch);
                    PartitionedChunk::from_deduped(&local_free, &local_hits)
                },
            )
            .collect();

        let before = self.change_detection_enabled.then(|| {
            let keys = chunks
                .iter()
                .flat_map(|c| c.free_data.iter().chain(&c.hit_data));
            self.snapshot_states(keys.copied().collect())
        });

        // Phase 2: All 64 shards pull their own slices directly in parallel, then run radix sort +
        // streaming OctetBlock updates + depths 15..11 pruning completely lock-free!
        self.storage.apply_partitioned_chunks(
            &chunks,
            self.prob_miss_log,
            self.prob_hit_log,
            self.clamping_thres_min,
            self.clamping_thres_max,
            lazy_eval,
            true,
        );

        if let Some(before) = before {
            self.record_scan_changes(before);
        }
    }

    fn discretize_points(&self, points: &[Vec3A], transform: Option<Mat4>) -> Vec<Vec3A> {
        let mut seen: HashSet<OcTreeKey, FxBuildHasher> =
            HashSet::with_capacity_and_hasher(points.len(), FxBuildHasher);
        let mut out = Vec::with_capacity(points.len());
        for &raw_p in points {
            let p = match transform {
                Some(m) => m.transform_point3a(raw_p),
                None => raw_p,
            };
            if let Some(k) = self.grid.coord_to_key_checked(p) {
                if seen.insert(k) {
                    out.push(self.grid.key_to_coord(k));
                }
            }
        }
        out
    }
}

/// How the points of a scan are turned into free and occupied voxels.
#[derive(Copy, Clone, PartialEq, Eq)]
enum RayMode {
    /// `OccupancyOcTreeBase::computeUpdate`
    Library,
    /// `octomap_server`: like `Library`, but the clipped end voxel is marked free too
    Server,
    /// `octomap_server` ground points: rays only clear space
    Ground,
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn trace_point_slice(
    grid: &GridParams,
    points: &[Vec3A],
    sensor_origin: Vec3A,
    transform: Option<Mat4>,
    max_range: f64,
    bbx: Option<(Vec3A, Vec3A, OcTreeKey, OcTreeKey)>,
    mode: RayMode,
    l1_free_seen: &mut [u64; L1_FILTER_LEN],
    free_out: &mut Vec<MortonKey>,
    hit_out: &mut Vec<MortonKey>,
) {
    let use_max_range = max_range >= 0.0;

    for &raw_p in points {
        let p = match transform {
            Some(m) => m.transform_point3a(raw_p),
            None => raw_p,
        };

        let diff = p - sensor_origin;
        // Exact match to C++ `Vector3::norm()` = `sqrt((double)(dx*dx + dy*dy + dz*dz))`
        let norm_sq_f32 = diff.x * diff.x + diff.y * diff.y + diff.z * diff.z;
        let dist = libm::sqrt(norm_sq_f32 as f64);
        let exceeds_max = use_max_range && dist > max_range;

        // `octomap_server` ignores bounding-box limits
        match bbx.filter(|_| mode == RayMode::Library) {
            None => {
                if !exceeds_max {
                    trace_ray_morton_with(grid, sensor_origin, p, |mk| {
                        push_l1_dedup(free_out, l1_free_seen, mk);
                    });
                    if mode == RayMode::Ground {
                        continue;
                    }
                    if let Some(k) = grid.coord_to_key_checked(p) {
                        hit_out.push(MortonKey::from_key(k));
                    }
                } else {
                    let dir = if dist > 0.0 {
                        diff / (dist as f32)
                    } else {
                        diff
                    };
                    let new_end = sensor_origin + dir * (max_range as f32);
                    let traced = trace_ray_morton_with(grid, sensor_origin, new_end, |mk| {
                        push_l1_dedup(free_out, l1_free_seen, mk);
                    });
                    if traced && mode == RayMode::Server {
                        if let Some(k) = grid.coord_to_key_checked(new_end) {
                            push_l1_dedup(free_out, l1_free_seen, MortonKey::from_key(k));
                        }
                    }
                }
            }
            Some((bbx_min, bbx_max, bbx_min_key, bbx_max_key)) => {
                let in_bbx = p.x >= bbx_min.x
                    && p.y >= bbx_min.y
                    && p.z >= bbx_min.z
                    && p.x <= bbx_max.x
                    && p.y <= bbx_max.y
                    && p.z <= bbx_max.z;

                if in_bbx && !exceeds_max {
                    if let Some(k) = grid.coord_to_key_checked(p) {
                        hit_out.push(MortonKey::from_key(k));
                    }
                }

                let new_end = if exceeds_max {
                    let dir = if dist > 0.0 {
                        diff / (dist as f32)
                    } else {
                        diff
                    };
                    sensor_origin + dir * (max_range as f32)
                } else {
                    p
                };

                trace_ray_morton_bbx_with(
                    grid,
                    sensor_origin,
                    new_end,
                    bbx_min_key,
                    bbx_max_key,
                    |mk| push_l1_dedup(free_out, l1_free_seen, mk),
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_constants_match_upstream() {
        let tree = OcTree::new(0.1);
        assert!((tree.prob_hit_log() - 0.84729785).abs() < 1e-5);
        assert!((tree.prob_miss_log() - (-0.4054651)).abs() < 1e-5);
        assert!((tree.occupancy_thres_log() - 0.0).abs() < 1e-6);
        assert!((tree.clamping_thres_min_log() - (-2.0000248)).abs() < 1e-4);
        assert!((tree.clamping_thres_max_log() - 3.5110226).abs() < 1e-4);
    }

    #[test]
    fn test_change_detection_matches_upstream_rules() {
        let mut t = OcTree::new(0.1);
        t.enable_change_detection(true);
        let k = OcTreeKey::new(32770, 32770, 32770);

        t.update_node(k, true, false);
        assert_eq!(t.changed_keys().get(&k), Some(&true)); // newly created
        t.reset_change_detection();

        t.update_node(k, true, false); // still occupied
        assert_eq!(t.num_changed_keys(), 0);
        t.set_node_value(k, -1.0, false); // occupied -> free
        assert_eq!(t.changed_keys().get(&k), Some(&false));
        t.set_node_value(k, 1.0, false); // and back again
        assert_eq!(t.num_changed_keys(), 0);

        // Repeating a scan (serial or parallel) changes nothing.
        let pts: Vec<Vec3A> = (0..400)
            .map(|i| Vec3A::new(2.0, i as f32 * 0.01 - 2.0, 0.5))
            .collect();
        t.insert_point_cloud(&pts, Vec3A::ZERO, -1.0, false, false);
        assert!(t.num_changed_keys() > 100);
        t.reset_change_detection();
        t.insert_point_cloud(&pts, Vec3A::ZERO, -1.0, false, false);
        t.insert_point_cloud_single_thread(&pts, Vec3A::ZERO, -1.0, false, false);
        assert_eq!(t.num_changed_keys(), 0);
    }

    #[test]
    fn test_insert_point_cloud_single_and_parallel_identical() {
        let mut pts = Vec::new();
        for ix in -10..=10 {
            for iy in -10..=10 {
                pts.push(Vec3A::new(ix as f32 * 0.25, iy as f32 * 0.25, 2.0));
            }
        }
        let origin = Vec3A::new(0.0, 0.0, 0.0);

        let mut t_single = OcTree::new(0.1);
        t_single.insert_point_cloud_single_thread(&pts, origin, -1.0, false, false);

        let mut t_par = OcTree::new(0.1);
        t_par.insert_point_cloud(&pts, origin, -1.0, false, false);

        assert_eq!(t_single.len(), t_par.len());
        assert_eq!(t_single.num_leaf_nodes(), t_par.num_leaf_nodes());

        for (k, v) in t_single.iter_leaves() {
            let pv = t_par
                .storage()
                .get(k)
                .expect("leaf present in parallel tree");
            assert_eq!(v.log_odds, pv.log_odds);
        }
    }

    #[test]
    fn test_cast_ray_and_batch_hits_occupied_wall() {
        let mut tree = OcTree::new(0.1);
        tree.insert_ray(
            Vec3A::new(0.05, 0.05, 0.05),
            Vec3A::new(1.05, 0.05, 0.05),
            -1.0,
            false,
        );
        let hit = tree
            .cast_ray(
                Vec3A::new(0.05, 0.05, 0.05),
                Vec3A::new(1.0, 0.0, 0.0),
                false,
                10.0,
            )
            .expect("should hit wall");
        assert!((hit.x - 1.05).abs() < 1e-5);

        let dirs = alloc::vec![Vec3A::new(1.0, 0.0, 0.0); 256];
        let batch =
            tree.cast_ray_batch_from_origin(Vec3A::new(0.05, 0.05, 0.05), &dirs, false, 10.0);
        assert_eq!(batch.len(), 256);
        assert!(batch.iter().all(|h| h.is_some()));
    }

    #[test]
    fn test_iter_leaves_bbx_matches_full_filter() {
        let mut tree = OcTree::new(0.1);
        for ix in -10..=10 {
            for iy in -10..=10 {
                tree.update_node_coord(
                    Vec3A::new(ix as f32 * 0.1 + 0.05, iy as f32 * 0.1 + 0.05, 0.05),
                    true,
                    false,
                );
            }
        }
        let min = Vec3A::new(-0.3, -0.3, 0.0);
        let max = Vec3A::new(0.3, 0.3, 0.1);
        let bbx_count = tree.iter_leaves_bbx(min, max).count();
        assert!(bbx_count > 0 && bbx_count < tree.num_leaf_nodes());

        let min_k = tree.coord_to_key(min);
        let max_k = tree.coord_to_key(max);
        for (mk, _) in tree.iter_leaves_bbx(min, max) {
            let d = mk.depth();
            let shift = (TREE_DEPTH - d) as u32;
            let span = ((1u32 << shift) - 1) as u16;
            let base = MortonKey::from_parts(mk.payload() << (3 * shift), TREE_DEPTH).to_key();
            assert!((base.0[0] | span) >= min_k.0[0] && base.0[0] <= max_k.0[0]);
            assert!((base.0[1] | span) >= min_k.0[1] && base.0[1] <= max_k.0[1]);
            assert!((base.0[2] | span) >= min_k.0[2] && base.0[2] <= max_k.0[2]);
        }
    }

    #[test]
    fn test_compute_ray_unknown_centers_normals_and_bbx_params() {
        let mut tree = OcTree::new(0.1);
        tree.set_prob_hit(0.8);
        tree.set_prob_miss(0.3);
        tree.set_occupancy_thres(0.55);
        tree.set_clamping_thres_min(0.1);
        tree.set_clamping_thres_max(0.95);
        assert!((tree.prob_hit() - 0.8).abs() < 1e-4);
        assert!((tree.prob_miss() - 0.3).abs() < 1e-4);
        assert!((tree.occupancy_thres() - 0.55).abs() < 1e-4);
        assert!((tree.clamping_thres_min() - 0.1).abs() < 1e-4);
        assert!((tree.clamping_thres_max() - 0.95).abs() < 1e-4);

        // Build a 3x3 occupied floor slab at z = 0.05 and free air above at z = 0.15
        for ix in 0..3 {
            for iy in 0..3 {
                let x = ix as f32 * 0.1 + 0.05;
                let y = iy as f32 * 0.1 + 0.05;
                tree.update_node_coord(Vec3A::new(x, y, 0.05), true, false);
                tree.update_node_coord(Vec3A::new(x, y, 0.15), false, false);
            }
        }
        // Center of slab has solid below (if unknown_status=true) and free above -> normal = +Z
        let normals = tree.get_normals(Vec3A::new(0.15, 0.15, 0.05), true);
        assert_eq!(normals.len(), 1);
        assert!(
            normals[0].z > 0.99,
            "expected +Z normal, got {:?}",
            normals[0]
        );

        // compute_ray returns metric centers
        let ray = tree
            .compute_ray(Vec3A::new(0.05, 0.05, 0.05), Vec3A::new(0.55, 0.05, 0.05))
            .expect("valid ray");
        assert_eq!(ray.len(), 5);

        // get_unknown_leaf_centers finds unmapped voxels inside [0, 0.2]x[0, 0.2]x[0.2, 0.3]
        let unknown = tree.get_unknown_leaf_centers(
            Vec3A::new(0.05, 0.05, 0.25),
            Vec3A::new(0.25, 0.25, 0.25),
            TREE_DEPTH,
        );
        assert_eq!(unknown.len(), 9);

        // update_node_log_odds_coord & delete_node_coord
        let p = Vec3A::new(0.55, 0.55, 0.55);
        tree.update_node_log_odds_coord(p, 2.0, false);
        assert!(tree.search(p).is_some_and(|n| tree.is_node_occupied(&n)));
        assert!(tree.delete_node_coord(p));
        assert!(tree.search(p).is_none());

        // BBX limit clips insert_point_cloud (matching upstream OccupancyOcTreeBase::computeUpdate)
        assert!(tree.set_bbx_min(Vec3A::new(0.0, 0.0, 0.0)));
        assert!(tree.set_bbx_max(Vec3A::new(0.5, 0.5, 0.5)));
        tree.use_bbx_limit(true);
        assert!(tree.bbx_set());
        assert!(tree.in_bbx(Vec3A::new(0.2, 0.2, 0.2)));
        assert!(!tree.in_bbx(Vec3A::new(0.9, 0.2, 0.2)));
        tree.insert_point_cloud(
            &[Vec3A::new(0.95, 0.15, 0.15)],
            Vec3A::new(0.15, 0.15, 0.15),
            -1.0,
            false,
            false,
        );
        assert!(tree.search(Vec3A::new(0.95, 0.15, 0.15)).is_none());
    }

    fn wavy_scan(n: usize) -> Vec<Vec3A> {
        (0..n)
            .map(|i| {
                let a = i as f32 * 0.37;
                let r = 1.0 + (i % 23) as f32 * 0.2;
                Vec3A::new(
                    r * libm::cosf(a),
                    r * libm::sinf(a),
                    libm::sinf(i as f32 * 0.011),
                )
            })
            .collect()
    }

    /// Map contents without pruning differences: every finest voxel is searched by key.
    fn full_bytes(tree: &mut OcTree) -> Vec<u8> {
        tree.prune();
        tree.to_ros_msg_full()
    }

    /// `OctomapServer::insertScan` written out with plain key sets.
    fn reference_insert_scan(
        tree: &mut OcTree,
        ground: &[Vec3A],
        points: &[Vec3A],
        origin: Vec3A,
        max_range: f64,
    ) {
        let (mut free, mut occupied) = (HashSet::new(), HashSet::new());
        let clip = |p: Vec3A| {
            let d = p - origin;
            let len = libm::sqrt(f64::from(d.x * d.x + d.y * d.y + d.z * d.z));
            (max_range > 0.0 && len > max_range)
                .then(|| origin + d / (len as f32) * (max_range as f32))
        };
        for &p in ground {
            let mut ray = Vec::new();
            if tree.compute_ray_keys(origin, clip(p).unwrap_or(p), &mut ray) {
                free.extend(ray);
            }
        }
        for &p in points {
            let clipped = clip(p);
            let end = clipped.unwrap_or(p);
            let mut ray = Vec::new();
            if tree.compute_ray_keys(origin, end, &mut ray) {
                free.extend(ray);
            }
            if let Some(key) = tree.grid().coord_to_key_checked(end) {
                if clipped.is_some() {
                    free.insert(key);
                } else {
                    occupied.insert(key);
                }
            }
        }
        for &k in free.difference(&occupied) {
            tree.update_node(k, false, false);
        }
        for &k in &occupied {
            tree.update_node(k, true, false);
        }
    }

    #[test]
    fn test_insert_scan_follows_octomap_server() {
        let origin = Vec3A::new(0.03, -0.02, 0.4);
        // Below and above the size where insertion runs in parallel
        for n in [150, 6000] {
            let points = wavy_scan(n);
            let ground: Vec<Vec3A> = wavy_scan(n / 2)
                .iter()
                .map(|p| Vec3A::new(p.x * 0.9, p.y * 1.1, -0.3))
                .collect();
            for max_range in [-1.0, 2.5] {
                let mut fast = OcTree::new(0.1);
                let mut reference = OcTree::new(0.1);
                for _ in 0..2 {
                    fast.insert_scan(&ground, &points, origin, max_range);
                    reference_insert_scan(&mut reference, &ground, &points, origin, max_range);
                }
                assert!(fast.len() > 100);
                let nodes = fast.len();
                fast.prune();
                assert_eq!(fast.len(), nodes, "insertion merges voxels itself");
                assert_eq!(
                    full_bytes(&mut fast),
                    full_bytes(&mut reference),
                    "n = {n}, max_range = {max_range}"
                );
            }
        }
    }

    #[test]
    fn test_coarse_search_reaches_past_the_map_edge() {
        let mut tree = OcTree::new(0.1);
        let key = OcTreeKey::new(32768, 32768, 32768);
        tree.update_node(key, true, false);
        // Another voxel in the same coarse node, outside the finest-level bounds
        let neighbor = OcTreeKey::new(32771, 32770, 32769);
        assert!(tree.search_key(neighbor, 16).is_none());
        assert!(tree.search_key(neighbor, 0).is_none());
        for depth in 1..=14 {
            assert!(tree.search_key(neighbor, depth).is_some(), "depth {depth}");
        }
    }

    #[test]
    fn test_binary_message_leaves_the_map_unchanged() {
        let mut tree = OcTree::new(0.1);
        tree.insert_scan(&[], &wavy_scan(500), Vec3A::ZERO, -1.0);
        let before = tree.to_ros_msg_full();
        let message = tree.to_ros_msg_binary();
        assert_eq!(tree.to_ros_msg_full(), before);
        let decoded = OcTree::from_ros_msg_binary(0.1, &message).unwrap();
        for (key, node) in tree.leaves_at_depth(0, None).iter().map(|l| (l.0, l.2)) {
            let other = decoded.search_key(key, 0).unwrap();
            assert_eq!(
                tree.is_node_occupied(&node),
                decoded.is_node_occupied(&other)
            );
        }
    }

    #[test]
    fn test_leaves_at_depth_covers_the_tree_once() {
        let mut tree = OcTree::new(0.1);
        tree.insert_scan(&[], &wavy_scan(2000), Vec3A::ZERO, -1.0);
        assert_eq!(tree.leaves_at_depth(0, None).len(), tree.num_leaf_nodes());
        for depth in [1, 8, 13, 15, 16] {
            let nodes = tree.leaves_at_depth(depth, None);
            let keys: HashSet<(OcTreeKey, u8)> = nodes.iter().map(|n| (n.0, n.1)).collect();
            assert_eq!(keys.len(), nodes.len());
            for (key, d, node) in nodes {
                assert!(d <= depth);
                assert_eq!(tree.search_key(key, d).unwrap().log_odds, node.log_odds);
            }
        }
        // A one-voxel box returns the coarse node around it, even beside the map's own voxels
        let mut single = OcTree::new(0.1);
        single.update_node(OcTreeKey::new(32768, 32768, 32768), true, false);
        let probe = OcTreeKey::new(32771, 32771, 32771);
        assert_eq!(single.leaves_at_depth(14, Some((probe, probe))).len(), 1);
        assert!(single.leaves_at_depth(16, Some((probe, probe))).is_empty());
    }
}
