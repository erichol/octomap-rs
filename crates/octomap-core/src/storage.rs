//! State-of-the-art cache-linear Morton-indexed octree storage:
//! - **36-byte `OctetBlock`:** packs all 8 sibling children (`[f32; 8]` + `child_mask` + `internal_mask`)
//!   under their parent's [`MortonKey`], reducing hash-table entries by up to 8× and letting rollups,
//!   pruning, and `.bt`/`.ot` serialization inspect all 8 siblings in a single lookup.
//! - **64-Way Depth-11 Sharding:** partitions depths `11..=15` (`>99.9%` of all nodes) into 64
//!   independent spatial shards (`SHARD_DEPTH = 11`, `32³`-voxel macro-tiles) so Phase 2 batch updates,
//!   pruning, and expansion run 100% lock-free in parallel across cores.
//! - **O(1) Miss Rejection:** combines a conservative `[min_key, max_key]` bounding box with exact
//!   per-shard & top-tree `pruned_depth_mask` bitmasks for nanosecond out-of-map lookups.

use alloc::boxed::Box;
use alloc::vec::Vec;
use bytemuck::{Pod, Zeroable};
use hashbrown::{HashMap, HashSet};
use rustc_hash::FxBuildHasher;

#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::key::{OcTreeKey, TREE_DEPTH};
use crate::morton::MortonKey;
use crate::radix::radix_sort_and_dedup;

/// Flat hash map keyed by 64-bit Morton codes using `FxBuildHasher`.
/// Subtrees left out while writing, with their position in the output.
pub(crate) type SplitList<N> = Vec<(usize, N)>;

/// Smaller maps are written on one thread.
#[cfg(feature = "rayon")]
const PARALLEL_WRITE_NODES: usize = 50_000;

pub type MortonMap<V> = HashMap<MortonKey, V, FxBuildHasher>;

/// Flat hash set of 64-bit Morton codes using `FxBuildHasher`.
pub type MortonSet = HashSet<MortonKey, FxBuildHasher>;

/// Node flag: updated during the current scan sweep.
pub const FLAG_UPDATED: u8 = 1 << 0;

/// Node flag: dirty ancestor requiring bottom-up occupancy rollup.
pub const FLAG_DIRTY: u8 = 1 << 1;

/// Tree depth at which the map partitions into 64 disjoint shards (`32³`-voxel macro-tiles).
pub const SHARD_DEPTH: u8 = 11;

/// Number of independent spatial shards covering depths `11..=15`.
pub const NUM_SHARDS: usize = 64;

/// Computes the shard index (`0..64`) for any [`MortonKey`] at `depth >= SHARD_DEPTH`.
#[inline(always)]
pub const fn shard_id_for_key(mk: MortonKey) -> usize {
    let d = mk.depth();
    debug_assert!(d >= SHARD_DEPTH);
    ((mk.payload() >> (3 * (d - SHARD_DEPTH) as u32)) & 63) as usize
}

/// Compact 8-byte voxel node view returned by public queries and iterators.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VoxelNode {
    /// Clamped occupancy log-odds (`[clamping_thres_min, clamping_thres_max]`).
    pub log_odds: f32,
    /// Bitmask of active children (`bit i` set => child octant `i` exists at `depth + 1`).
    pub child_mask: u8,
    /// Per-node state flags (`FLAG_UPDATED`, `FLAG_DIRTY`).
    pub flags: u8,
    /// Explicit padding to guarantee 8-byte alignment and zero-copy `Pod` soundness.
    pub _pad: [u8; 2],
}

const _: () = assert!(core::mem::size_of::<VoxelNode>() == 8);

impl VoxelNode {
    #[inline(always)]
    pub const fn new_leaf(log_odds: f32) -> Self {
        Self {
            log_odds,
            child_mask: 0,
            flags: 0,
            _pad: [0; 2],
        }
    }

    #[inline(always)]
    pub const fn new_internal(log_odds: f32, child_mask: u8) -> Self {
        Self {
            log_odds,
            child_mask,
            flags: 0,
            _pad: [0; 2],
        }
    }

    #[inline(always)]
    pub const fn has_children(&self) -> bool {
        self.child_mask != 0
    }

    #[inline(always)]
    pub const fn has_child(&self, idx: u8) -> bool {
        (self.child_mask & (1u8 << idx)) != 0
    }

    #[inline(always)]
    pub fn set_child(&mut self, idx: u8) {
        self.child_mask |= 1u8 << idx;
    }

    #[inline(always)]
    pub fn clear_child(&mut self, idx: u8) {
        self.child_mask &= !(1u8 << idx);
    }
}

/// Cache-dense 36-byte block packing all 8 sibling children of an internal node (`4.5 bytes/child`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct OctetBlock {
    /// Occupancy log-odds for each child octant `0..8`.
    pub log_odds: [f32; 8],
    /// Bit `i` set => child octant `i` is allocated.
    pub child_mask: u8,
    /// Bit `i` set => child octant `i` is an internal node (has its own `OctetBlock` at `d + 1`).
    pub internal_mask: u8,
    /// Explicit padding to 36 bytes (`Pod` soundness).
    pub _pad: [u8; 2],
}

const _: () = assert!(core::mem::size_of::<OctetBlock>() == 36);

impl OctetBlock {
    /// Creates an `OctetBlock` with all 8 children initialized as leaves with value `log_odds`.
    #[inline(always)]
    pub const fn filled_leaves(log_odds: f32) -> Self {
        Self {
            log_odds: [log_odds; 8],
            child_mask: 0xFF,
            internal_mask: 0,
            _pad: [0; 2],
        }
    }

    /// Creates an empty `OctetBlock`.
    #[inline(always)]
    pub const fn empty() -> Self {
        Self {
            log_odds: [0.0; 8],
            child_mask: 0,
            internal_mask: 0,
            _pad: [0; 2],
        }
    }

    #[inline(always)]
    pub const fn has_child(&self, idx: u8) -> bool {
        (self.child_mask & (1u8 << idx)) != 0
    }

    #[inline(always)]
    pub const fn is_internal(&self, idx: u8) -> bool {
        (self.internal_mask & (1u8 << idx)) != 0
    }

    #[inline(always)]
    pub const fn is_pruned_leaf(&self, idx: u8) -> bool {
        let bit = 1u8 << idx;
        (self.child_mask & bit) != 0 && (self.internal_mask & bit) == 0
    }

    /// Returns `true` if all 8 children exist, are leaves, and share identical `log_odds`.
    #[inline(always)]
    pub fn is_collapsible(&self) -> bool {
        if self.child_mask != 0xFF || self.internal_mask != 0 {
            return false;
        }
        let v0 = self.log_odds[0];
        self.log_odds[1] == v0
            && self.log_odds[2] == v0
            && self.log_odds[3] == v0
            && self.log_odds[4] == v0
            && self.log_odds[5] == v0
            && self.log_odds[6] == v0
            && self.log_odds[7] == v0
    }

    /// Returns `max(log_odds)` across all allocated children.
    #[inline(always)]
    pub fn max_log_odds(&self) -> f32 {
        if self.child_mask == 0xFF {
            let a = self.log_odds[0].max(self.log_odds[1]);
            let b = self.log_odds[2].max(self.log_odds[3]);
            let c = self.log_odds[4].max(self.log_odds[5]);
            let d = self.log_odds[6].max(self.log_odds[7]);
            a.max(b).max(c.max(d))
        } else {
            let mut max_lo = -f32::MAX;
            let mut m = self.child_mask;
            while m != 0 {
                let i = m.trailing_zeros() as usize;
                m &= m - 1;
                if self.log_odds[i] > max_lo {
                    max_lo = self.log_odds[i];
                }
            }
            max_lo
        }
    }

    /// Number of allocated children in this block.
    #[inline(always)]
    pub const fn child_count(&self) -> usize {
        self.child_mask.count_ones() as usize
    }

    /// Number of leaf children in this block.
    #[inline(always)]
    pub const fn leaf_count(&self) -> usize {
        (self.child_mask & !self.internal_mask).count_ones() as usize
    }
}

/// Propagated rollup event emitted upward from depth `d` to depth `d - 1`.
#[derive(Copy, Clone, Debug)]
pub(crate) struct DirtyChildUpdate {
    child_key: MortonKey,
    log_odds: f32,
    is_internal: bool,
}

type ShardScanResult = (Option<(OcTreeKey, OcTreeKey)>, Vec<DirtyChildUpdate>);

/// Flat, single-allocation 64-shard partitioned output of a Phase 1 raycasting chunk.
///
/// Each Phase 1 worker produces one `PartitionedChunk`; Phase 2 workers (`0..64`) pull their
/// own slice `chunk.free_data[chunk.free_offsets[s]..chunk.free_offsets[s+1]]` directly in
/// parallel with **zero serial scatter on the main thread**.
#[cfg(feature = "rayon")]
pub(crate) struct PartitionedChunk {
    pub(crate) free_data: Vec<MortonKey>,
    pub(crate) free_offsets: [usize; NUM_SHARDS + 1],
    pub(crate) hit_data: Vec<MortonKey>,
    pub(crate) hit_offsets: [usize; NUM_SHARDS + 1],
}

#[cfg(feature = "rayon")]
impl PartitionedChunk {
    /// Partitions deduplicated `free_keys` and `hit_keys` into 64 contiguous shard slices
    /// in a single linear counting pass.
    pub(crate) fn from_deduped(free_keys: &[MortonKey], hit_keys: &[MortonKey]) -> Self {
        let (free_data, free_offsets) = partition_by_shard(free_keys);
        let (hit_data, hit_offsets) = partition_by_shard(hit_keys);
        Self {
            free_data,
            free_offsets,
            hit_data,
            hit_offsets,
        }
    }
}

#[cfg(feature = "rayon")]
fn partition_by_shard(keys: &[MortonKey]) -> (Vec<MortonKey>, [usize; NUM_SHARDS + 1]) {
    let mut offsets = [0usize; NUM_SHARDS + 1];
    if keys.is_empty() {
        return (Vec::new(), offsets);
    }
    for &mk in keys {
        offsets[shard_id_for_key(mk) + 1] += 1;
    }
    for s in 1..=NUM_SHARDS {
        offsets[s] += offsets[s - 1];
    }
    let mut out = alloc::vec![MortonKey(0); keys.len()];
    let mut write_pos = [0usize; NUM_SHARDS];
    write_pos.copy_from_slice(&offsets[..NUM_SHARDS]);
    for &mk in keys {
        let s = shard_id_for_key(mk);
        let pos = write_pos[s];
        write_pos[s] = pos + 1;
        out[pos] = mk;
    }
    (out, offsets)
}

/// One of 64 disjoint spatial shards storing `OctetBlock`s at parent depths `11..=15`
/// (children at depths `12..=16`).
#[derive(Clone, Debug)]
pub(crate) struct Shard {
    /// Blocks keyed by parent `MortonKey` at depths `11..=15`.
    pub(crate) blocks: MortonMap<OctetBlock>,
    /// Exact count of pruned leaf nodes at child depths `12..=15` in this shard.
    pruned_depth_counts: [u32; 16],
    /// Bit `d` set iff `pruned_depth_counts[d] > 0` (bits `12..=15`).
    pub(crate) pruned_depth_mask: u16,
    /// Reusable per-shard buffers for zero-scatter parallel Phase 2 gather + radix sort + rollups.
    free_buf: Vec<MortonKey>,
    hit_buf: Vec<MortonKey>,
    radix_scratch: Vec<MortonKey>,
    dirty_curr: Vec<DirtyChildUpdate>,
    dirty_next: Vec<DirtyChildUpdate>,
}

impl Default for Shard {
    fn default() -> Self {
        Self::new()
    }
}

impl Shard {
    pub(crate) fn new() -> Self {
        Self {
            blocks: HashMap::with_hasher(FxBuildHasher),
            pruned_depth_counts: [0; 16],
            pruned_depth_mask: 0,
            free_buf: Vec::new(),
            hit_buf: Vec::new(),
            radix_scratch: Vec::new(),
            dirty_curr: Vec::new(),
            dirty_next: Vec::new(),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.blocks.clear();
        self.pruned_depth_counts = [0; 16];
        self.pruned_depth_mask = 0;
        self.free_buf.clear();
        self.hit_buf.clear();
        self.dirty_curr.clear();
        self.dirty_next.clear();
    }

    #[inline(always)]
    pub(crate) fn adjust_pruned(&mut self, child_depth: u8, was_pruned: bool, is_pruned: bool) {
        if child_depth >= TREE_DEPTH || was_pruned == is_pruned {
            return;
        }
        let d = child_depth as usize;
        if is_pruned {
            self.pruned_depth_counts[d] += 1;
            self.pruned_depth_mask |= 1u16 << d;
        } else {
            self.pruned_depth_counts[d] -= 1;
            if self.pruned_depth_counts[d] == 0 {
                self.pruned_depth_mask &= !(1u16 << d);
            }
        }
    }

    #[inline]
    pub(crate) fn memory_usage(&self) -> usize {
        self.blocks.capacity()
            * (core::mem::size_of::<MortonKey>() + core::mem::size_of::<OctetBlock>() + 1)
    }

    /// Walks pruned depths `15..=12` inside this shard to check if a pruned leaf covers `leaf_mk`.
    #[inline]
    fn find_pruned_ancestor_in_shard(&self, leaf_mk: MortonKey) -> Option<(MortonKey, f32)> {
        let mut mask = self.pruned_depth_mask;
        while mask != 0 {
            let d = (15 - mask.leading_zeros()) as u8;
            mask &= !(1u16 << d);
            let anc = leaf_mk.ancestor_at_depth(d);
            let parent = anc.parent_unchecked();
            let idx = anc.child_index();
            if let Some(blk) = self.blocks.get(&parent) {
                if blk.has_child(idx) {
                    if !blk.is_internal(idx) {
                        return Some((anc, blk.log_odds[idx as usize]));
                    } else {
                        return None;
                    }
                }
            }
        }
        None
    }

    /// Expands a pruned leaf `anc_mk` (depth `12..=15`) inside this shard down along the path
    /// to `target_parent_15` (depth 15), returning a mutable reference to `target_parent_15`'s block.
    fn expand_shard_pruned_to_d15(
        &mut self,
        anc_mk: MortonKey,
        anc_val: f32,
        target_p15: MortonKey,
    ) {
        let anc_depth = anc_mk.depth();
        debug_assert!((SHARD_DEPTH + 1..TREE_DEPTH).contains(&anc_depth));

        // Transition `anc_mk` in its parent block from pruned leaf -> internal.
        let anc_parent = anc_mk.parent_unchecked();
        let anc_idx = anc_mk.child_index();
        if let Some(p_blk) = self.blocks.get_mut(&anc_parent) {
            p_blk.internal_mask |= 1u8 << anc_idx;
        }
        self.adjust_pruned(anc_depth, true, false);

        // Create filled blocks from `anc_depth` down to `15`.
        let mut cur = anc_mk;
        for d in anc_depth..TREE_DEPTH {
            let mut blk = OctetBlock::filled_leaves(anc_val);
            let child_depth = d + 1;
            if child_depth < TREE_DEPTH {
                let next_on_path = target_p15.ancestor_at_depth(child_depth);
                let next_idx = next_on_path.child_index();
                blk.internal_mask = 1u8 << next_idx;
                // 7 off-path siblings become pruned leaves at `child_depth`.
                for _ in 0..7 {
                    self.adjust_pruned(child_depth, false, true);
                }
                self.blocks.insert(cur, blk);
                cur = next_on_path;
            } else {
                // Depth 15 -> depth 16 leaves (never counted as pruned).
                self.blocks.insert(cur, blk);
            }
        }
    }

    /// Ensures shard-local ancestors from `child_mk` (depth `12..=15`) up to depth `11` exist.
    /// Returns `Some(anc11)` if a new depth-11 block was created that must be wired into `top_blocks`.
    #[inline]
    fn ensure_shard_ancestors(&mut self, mut child_mk: MortonKey) -> Option<MortonKey> {
        while child_mk.depth() > SHARD_DEPTH {
            let parent_mk = child_mk.parent_unchecked();
            let idx = child_mk.child_index();
            let bit = 1u8 << idx;
            if let Some(p_blk) = self.blocks.get_mut(&parent_mk) {
                let was_pruned = p_blk.is_pruned_leaf(idx);
                p_blk.child_mask |= bit;
                p_blk.internal_mask |= bit;
                self.adjust_pruned(child_mk.depth(), was_pruned, false);
                return None;
            }
            let mut blk = OctetBlock::empty();
            blk.child_mask = bit;
            blk.internal_mask = bit;
            self.blocks.insert(parent_mk, blk);
            child_mk = parent_mk;
        }
        Some(child_mk)
    }

    /// Processes this shard's raw `(free_keys, hit_keys)` completely lock-free:
    /// 1. Adaptive 8-bit LSD radix sort + dedup.
    /// 2. Zero-allocation streaming two-pointer Z-order merge grouped by `parent_15`.
    /// 3. Single-lookup `OctetBlock` leaf updates + instant register-level octet pruning.
    /// 4. Bottom-up shard-local rollup & pruning from depth 14 down to depth 11.
    ///
    /// Returns `(min_key, max_key, top_updates_at_depth_11)` for the tiny top-tree rollup.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn process_scan_bucket(
        &mut self,
        free_keys: &mut Vec<MortonKey>,
        hit_keys: &mut Vec<MortonKey>,
        miss_delta: f32,
        hit_delta: f32,
        clamp_min: f32,
        clamp_max: f32,
        lazy_eval: bool,
    ) -> (Option<(OcTreeKey, OcTreeKey)>, Vec<DirtyChildUpdate>) {
        if free_keys.is_empty() && hit_keys.is_empty() {
            return (None, Vec::new());
        }

        // 1. O(N) adaptive radix sort + dedup on shard-local buckets!
        radix_sort_and_dedup(hit_keys, &mut self.radix_scratch);
        radix_sort_and_dedup(free_keys, &mut self.radix_scratch);

        // Pre-reserve tight block estimate on empty shard (8 leaves per OctetBlock!).
        let est_unique = free_keys.len() + hit_keys.len();
        if self.blocks.is_empty() && est_unique > 64 {
            self.blocks.reserve(est_unique / 6);
        }

        self.dirty_curr.clear();
        self.dirty_next.clear();

        let mut min_k = OcTreeKey::new(u16::MAX, u16::MAX, u16::MAX);
        let mut max_k = OcTreeKey::new(0, 0, 0);
        let mut any_bbox = false;

        // Track new depth-11 roots created during `lazy_eval = true` mode.
        let mut lazy_top_roots: Vec<MortonKey> = Vec::new();

        // 2. Streaming two-pointer Z-order merge grouped by depth-15 parent (`parent_15`).
        let mut fi = 0usize;
        let mut hi = 0usize;
        let flen = free_keys.len();
        let hlen = hit_keys.len();

        while fi < flen || hi < hlen {
            // Peek next smallest MortonKey across free & hit (hits override free on collision!).
            let (first_mk, first_delta) = next_merged_pair(
                free_keys, &mut fi, flen, hit_keys, &mut hi, hlen, miss_delta, hit_delta,
            );
            let p15 = first_mk.parent_unchecked();

            // Gather all 1..=8 consecutive sibling updates sharing `p15` on the stack!
            let mut group_deltas = [0.0f32; 8];
            let mut group_mask = 1u8 << first_mk.child_index();
            group_deltas[first_mk.child_index() as usize] = first_delta;
            let mut same_delta = true;

            while fi < flen || hi < hlen {
                let peek_mk = peek_merged_key(free_keys, fi, flen, hit_keys, hi, hlen);
                if peek_mk.parent_unchecked() != p15 {
                    break;
                }
                let (mk, delta) = next_merged_pair(
                    free_keys, &mut fi, flen, hit_keys, &mut hi, hlen, miss_delta, hit_delta,
                );
                let idx = mk.child_index();
                group_mask |= 1u8 << idx;
                group_deltas[idx as usize] = delta;
                if delta != first_delta {
                    same_delta = false;
                }
            }

            // Update conservative shard bbox from p15's 2×2×2 voxel cell.
            let c0 = p15.child(0).to_key();
            min_k.0[0] = min_k.0[0].min(c0.0[0]);
            min_k.0[1] = min_k.0[1].min(c0.0[1]);
            min_k.0[2] = min_k.0[2].min(c0.0[2]);
            max_k.0[0] = max_k.0[0].max(c0.0[0] | 1);
            max_k.0[1] = max_k.0[1].max(c0.0[1] | 1);
            max_k.0[2] = max_k.0[2].max(c0.0[2] | 1);
            any_bbox = true;

            // Fast path A: Existing depth-15 OctetBlock (1 single hash probe for up to 8 siblings!)
            if let Some(blk) = self.blocks.get_mut(&p15) {
                let mut changed = false;
                let mut m = group_mask;
                while m != 0 {
                    let i = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let delta = group_deltas[i];
                    let bit = 1u8 << i;
                    if (blk.child_mask & bit) != 0 {
                        let lo = blk.log_odds[i];
                        if (delta >= 0.0 && lo >= clamp_max) || (delta <= 0.0 && lo <= clamp_min) {
                            continue;
                        }
                        blk.log_odds[i] = (lo + delta).clamp(clamp_min, clamp_max);
                        changed = true;
                    } else {
                        blk.child_mask |= bit;
                        blk.log_odds[i] = delta.clamp(clamp_min, clamp_max);
                        changed = true;
                    }
                }
                if changed && !lazy_eval {
                    if blk.is_collapsible() {
                        let collapsed_val = blk.log_odds[0];
                        self.blocks.remove(&p15);
                        self.dirty_curr.push(DirtyChildUpdate {
                            child_key: p15,
                            log_odds: collapsed_val,
                            is_internal: false,
                        });
                    } else {
                        let max_lo = blk.max_log_odds();
                        self.dirty_curr.push(DirtyChildUpdate {
                            child_key: p15,
                            log_odds: max_lo,
                            is_internal: true,
                        });
                    }
                }
                continue;
            }

            // Fast path B: `p15` does not have an OctetBlock yet. Check if a pruned ancestor
            // inside this shard (depths `12..=15`) covers `p15`.
            let p15_pruned_at_15 = {
                let p14 = p15.parent_unchecked();
                let idx15 = p15.child_index();
                self.blocks
                    .get(&p14)
                    .filter(|b| b.is_pruned_leaf(idx15))
                    .map(|b| b.log_odds[idx15 as usize])
            };

            if let Some(prev_val) = p15_pruned_at_15 {
                // `p15` itself is already a pruned leaf!
                if !lazy_eval && group_mask == 0xFF && same_delta {
                    // All 8 siblings got the exact same delta -> update pruned depth-15 leaf IN PLACE!
                    if !((first_delta >= 0.0 && prev_val >= clamp_max)
                        || (first_delta <= 0.0 && prev_val <= clamp_min))
                    {
                        let new_val = (prev_val + first_delta).clamp(clamp_min, clamp_max);
                        self.dirty_curr.push(DirtyChildUpdate {
                            child_key: p15,
                            log_odds: new_val,
                            is_internal: false,
                        });
                    }
                    continue;
                }
                // Check if all requested updates are saturated against `prev_val`.
                let mut any_unsat = false;
                let mut m = group_mask;
                while m != 0 {
                    let i = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let d = group_deltas[i];
                    if !((d >= 0.0 && prev_val >= clamp_max) || (d <= 0.0 && prev_val <= clamp_min))
                    {
                        any_unsat = true;
                        break;
                    }
                }
                if !any_unsat {
                    continue;
                }
                // Expand pruned `p15` into a depth-15 `OctetBlock` and apply updates!
                let mut blk = OctetBlock::filled_leaves(prev_val);
                let mut m = group_mask;
                while m != 0 {
                    let i = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let d = group_deltas[i];
                    if !((d >= 0.0 && prev_val >= clamp_max) || (d <= 0.0 && prev_val <= clamp_min))
                    {
                        blk.log_odds[i] = (prev_val + d).clamp(clamp_min, clamp_max);
                    }
                }
                if !lazy_eval && blk.is_collapsible() {
                    let v = blk.log_odds[0];
                    self.dirty_curr.push(DirtyChildUpdate {
                        child_key: p15,
                        log_odds: v,
                        is_internal: false,
                    });
                } else {
                    let max_lo = blk.max_log_odds();
                    self.blocks.insert(p15, blk);
                    let p14 = p15.parent_unchecked();
                    let idx15 = p15.child_index();
                    if let Some(p14_blk) = self.blocks.get_mut(&p14) {
                        p14_blk.internal_mask |= 1u8 << idx15;
                    }
                    self.adjust_pruned(15, true, false);
                    if !lazy_eval {
                        self.dirty_curr.push(DirtyChildUpdate {
                            child_key: p15,
                            log_odds: max_lo,
                            is_internal: true,
                        });
                    }
                }
                continue;
            }

            // Check shallower shard pruned ancestors (depths `12..=14`) if any exist.
            let sample_leaf = p15.child(0);
            if (self.pruned_depth_mask & 0x7000) != 0 {
                if let Some((anc_mk, anc_val)) = self.find_pruned_ancestor_in_shard(sample_leaf) {
                    let mut any_unsat = false;
                    let mut m = group_mask;
                    while m != 0 {
                        let i = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let d = group_deltas[i];
                        if !((d >= 0.0 && anc_val >= clamp_max)
                            || (d <= 0.0 && anc_val <= clamp_min))
                        {
                            any_unsat = true;
                            break;
                        }
                    }
                    if !any_unsat {
                        continue;
                    }
                    self.expand_shard_pruned_to_d15(anc_mk, anc_val, p15);
                    let blk = self
                        .blocks
                        .entry(p15)
                        .or_insert_with(|| OctetBlock::filled_leaves(anc_val));
                    let mut m = group_mask;
                    while m != 0 {
                        let i = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let d = group_deltas[i];
                        if !((d >= 0.0 && anc_val >= clamp_max)
                            || (d <= 0.0 && anc_val <= clamp_min))
                        {
                            blk.log_odds[i] = (anc_val + d).clamp(clamp_min, clamp_max);
                        }
                    }
                    if !lazy_eval {
                        if blk.is_collapsible() {
                            let v = blk.log_odds[0];
                            self.blocks.remove(&p15);
                            self.dirty_curr.push(DirtyChildUpdate {
                                child_key: p15,
                                log_odds: v,
                                is_internal: false,
                            });
                        } else {
                            let max_lo = blk.max_log_odds();
                            self.dirty_curr.push(DirtyChildUpdate {
                                child_key: p15,
                                log_odds: max_lo,
                                is_internal: true,
                            });
                        }
                    }
                    continue;
                }
            }

            // Brand-new depth-15 octet!
            // If all 8 siblings share the exact same delta and `!lazy_eval`, skip inserting a
            // depth-15 block completely — directly emit a pruned depth-15 leaf to depth 14!
            if !lazy_eval && group_mask == 0xFF && same_delta {
                let val = first_delta.clamp(clamp_min, clamp_max);
                self.dirty_curr.push(DirtyChildUpdate {
                    child_key: p15,
                    log_odds: val,
                    is_internal: false,
                });
                continue;
            }

            let mut blk = OctetBlock::empty();
            blk.child_mask = group_mask;
            let mut m = group_mask;
            while m != 0 {
                let i = m.trailing_zeros() as usize;
                m &= m - 1;
                blk.log_odds[i] = group_deltas[i].clamp(clamp_min, clamp_max);
            }

            if !lazy_eval && blk.is_collapsible() {
                let v = blk.log_odds[0];
                self.dirty_curr.push(DirtyChildUpdate {
                    child_key: p15,
                    log_odds: v,
                    is_internal: false,
                });
            } else {
                let max_lo = blk.max_log_odds();
                self.blocks.insert(p15, blk);
                if lazy_eval {
                    if let Some(anc11) = self.ensure_shard_ancestors(p15) {
                        lazy_top_roots.push(anc11);
                    }
                } else {
                    self.dirty_curr.push(DirtyChildUpdate {
                        child_key: p15,
                        log_odds: max_lo,
                        is_internal: true,
                    });
                }
            }
        }

        if lazy_eval {
            lazy_top_roots.sort_unstable();
            lazy_top_roots.dedup();
            let top_updates = lazy_top_roots
                .into_iter()
                .map(|anc11| DirtyChildUpdate {
                    child_key: anc11,
                    log_odds: 0.0,
                    is_internal: true,
                })
                .collect();
            return (
                if any_bbox { Some((min_k, max_k)) } else { None },
                top_updates,
            );
        }

        // 3. Bottom-up shard-local rollup & pruning across parent depths 14 -> 13 -> 12 -> 11!
        let top_updates = self.rollup_shard_levels();
        (
            if any_bbox { Some((min_k, max_k)) } else { None },
            top_updates,
        )
    }

    /// Bottom-up rollup from `self.dirty_curr` (children at depth 15) through parent depths
    /// `14, 13, 12, 11`, returning the resulting depth-11 updates for `top_blocks`.
    fn rollup_shard_levels(&mut self) -> Vec<DirtyChildUpdate> {
        for parent_depth in (SHARD_DEPTH..TREE_DEPTH - 1).rev() {
            if self.dirty_curr.is_empty() {
                return Vec::new();
            }
            let child_depth = parent_depth + 1;
            self.dirty_next.clear();

            // `dirty_curr` is already in Z-order; group consecutive children by `parent_mk`!
            let total = self.dirty_curr.len();
            let mut i = 0usize;
            while i < total {
                let parent_mk = self.dirty_curr[i].child_key.parent_unchecked();
                debug_assert_eq!(parent_mk.depth(), parent_depth);

                let mut blk = self
                    .blocks
                    .get(&parent_mk)
                    .copied()
                    .unwrap_or_else(OctetBlock::empty);

                while i < total && self.dirty_curr[i].child_key.parent_unchecked() == parent_mk {
                    let upd = self.dirty_curr[i];
                    let idx = upd.child_key.child_index();
                    let bit = 1u8 << idx;
                    let was_pruned = blk.is_pruned_leaf(idx);
                    blk.child_mask |= bit;
                    if upd.is_internal {
                        blk.internal_mask |= bit;
                    } else {
                        blk.internal_mask &= !bit;
                    }
                    blk.log_odds[idx as usize] = upd.log_odds;
                    let is_pruned = !upd.is_internal;
                    self.adjust_pruned(child_depth, was_pruned, is_pruned);
                    i += 1;
                }

                if blk.is_collapsible() {
                    // All 8 children are identical leaves -> collapse into `parent_mk`!
                    let collapsed_val = blk.log_odds[0];
                    self.blocks.remove(&parent_mk);
                    for _ in 0..8 {
                        self.adjust_pruned(child_depth, true, false);
                    }
                    self.dirty_next.push(DirtyChildUpdate {
                        child_key: parent_mk,
                        log_odds: collapsed_val,
                        is_internal: false,
                    });
                } else {
                    let max_lo = blk.max_log_odds();
                    self.blocks.insert(parent_mk, blk);
                    self.dirty_next.push(DirtyChildUpdate {
                        child_key: parent_mk,
                        log_odds: max_lo,
                        is_internal: true,
                    });
                }
            }

            core::mem::swap(&mut self.dirty_curr, &mut self.dirty_next);
        }

        // `self.dirty_curr` now contains updates for depth-11 nodes (children of depth-10 `top_blocks`)!
        core::mem::take(&mut self.dirty_curr)
    }

    /// Prunes all collapsible blocks inside this shard bottom-up (`depths 15 -> 11`),
    /// returning any depth-11 blocks that collapsed into pruned depth-11 leaves!
    fn prune_shard(&mut self) -> Vec<(MortonKey, f32)> {
        if self.blocks.is_empty() {
            return Vec::new();
        }
        let mut levels: [Vec<MortonKey>; 5] = Default::default(); // depths 11..=15
        for (&k, b) in self.blocks.iter() {
            if b.child_mask == 0xFF {
                let d = k.depth() as usize;
                debug_assert!((SHARD_DEPTH as usize..TREE_DEPTH as usize).contains(&d));
                levels[d - SHARD_DEPTH as usize].push(k);
            }
        }

        let mut collapsed_d11 = Vec::new();
        for rel_d in (0..5).rev() {
            let parent_depth = SHARD_DEPTH + rel_d as u8;
            let child_depth = parent_depth + 1;
            let mut num_pruned = 0usize;

            for &parent_mk in &levels[rel_d] {
                let Some(&blk) = self.blocks.get(&parent_mk) else {
                    continue;
                };
                if !blk.is_collapsible() {
                    continue;
                }
                let val = blk.log_odds[0];
                self.blocks.remove(&parent_mk);
                if child_depth < TREE_DEPTH {
                    for _ in 0..8 {
                        self.adjust_pruned(child_depth, true, false);
                    }
                }
                num_pruned += 1;

                if parent_depth == SHARD_DEPTH {
                    collapsed_d11.push((parent_mk, val));
                } else {
                    let gp = parent_mk.parent_unchecked();
                    let idx = parent_mk.child_index();
                    if let Some(gp_blk) = self.blocks.get_mut(&gp) {
                        gp_blk.internal_mask &= !(1u8 << idx);
                        gp_blk.log_odds[idx as usize] = val;
                    }
                    self.adjust_pruned(parent_depth, false, true);
                }
            }

            if num_pruned == 0 {
                break;
            }
        }
        collapsed_d11
    }

    /// Expands all pruned leaves inside this shard (`depths 12..=15`) down to depth 16.
    fn expand_shard(&mut self) {
        if self.pruned_depth_mask == 0 {
            return;
        }
        for parent_depth in SHARD_DEPTH..TREE_DEPTH - 1 {
            let child_depth = parent_depth + 1;
            if (self.pruned_depth_mask & (1u16 << child_depth)) == 0 {
                continue;
            }
            let mut to_expand: Vec<(MortonKey, f32)> = Vec::new();
            for (&pk, blk) in self.blocks.iter_mut() {
                if pk.depth() != parent_depth {
                    continue;
                }
                let pruned_bits = blk.child_mask & !blk.internal_mask;
                if pruned_bits != 0 {
                    let mut m = pruned_bits;
                    while m != 0 {
                        let i = m.trailing_zeros() as u8;
                        m &= m - 1;
                        to_expand.push((pk.child(i), blk.log_odds[i as usize]));
                    }
                    blk.internal_mask |= pruned_bits;
                }
            }
            let num_expanded = to_expand.len();
            if num_expanded > 0 {
                self.pruned_depth_counts[child_depth as usize] = 0;
                self.pruned_depth_mask &= !(1u16 << child_depth);
                self.blocks.reserve(num_expanded);
                let grand_depth = child_depth + 1;
                for (ck, val) in to_expand {
                    self.blocks.insert(ck, OctetBlock::filled_leaves(val));
                    if grand_depth < TREE_DEPTH {
                        self.pruned_depth_counts[grand_depth as usize] += 8;
                        self.pruned_depth_mask |= 1u16 << grand_depth;
                    }
                }
            }
        }
    }

    /// Recomputes `max(child.log_odds)` bottom-up for all internal blocks in this shard
    /// (`depths 15 -> 11`), returning `(anc11, max_log_odds)` for `top_blocks`.
    fn update_inner_occupancy_shard(&mut self) -> Vec<(MortonKey, f32)> {
        if self.blocks.is_empty() {
            return Vec::new();
        }
        let mut levels: [Vec<MortonKey>; 5] = Default::default();
        for &k in self.blocks.keys() {
            let d = k.depth() as usize;
            levels[d - SHARD_DEPTH as usize].push(k);
        }
        let mut d11_vals = Vec::with_capacity(levels[0].len());
        for rel_d in (0..5).rev() {
            let parent_depth = SHARD_DEPTH + rel_d as u8;
            for &pk in &levels[rel_d] {
                let Some(blk) = self.blocks.get(&pk) else {
                    continue;
                };
                let max_lo = blk.max_log_odds();
                if parent_depth == SHARD_DEPTH {
                    d11_vals.push((pk, max_lo));
                } else {
                    let gp = pk.parent_unchecked();
                    let idx = pk.child_index();
                    if let Some(gp_blk) = self.blocks.get_mut(&gp) {
                        gp_blk.log_odds[idx as usize] = max_lo;
                    }
                }
            }
        }
        d11_vals
    }
}

#[inline(always)]
fn peek_merged_key(
    free: &[MortonKey],
    fi: usize,
    flen: usize,
    hit: &[MortonKey],
    hi: usize,
    hlen: usize,
) -> MortonKey {
    if fi < flen && hi < hlen {
        let fk = free[fi];
        let hk = hit[hi];
        if fk < hk {
            fk
        } else {
            hk
        }
    } else if fi < flen {
        free[fi]
    } else {
        hit[hi]
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn next_merged_pair(
    free: &[MortonKey],
    fi: &mut usize,
    flen: usize,
    hit: &[MortonKey],
    hi: &mut usize,
    hlen: usize,
    miss_delta: f32,
    hit_delta: f32,
) -> (MortonKey, f32) {
    if *fi < flen && *hi < hlen {
        let fk = free[*fi];
        let hk = hit[*hi];
        if fk < hk {
            *fi += 1;
            (fk, miss_delta)
        } else if hk < fk {
            *hi += 1;
            (hk, hit_delta)
        } else {
            // Collision: prefer occupied over free (exact match to C++ OctoMap)
            *fi += 1;
            *hi += 1;
            (hk, hit_delta)
        }
    } else if *fi < flen {
        let fk = free[*fi];
        *fi += 1;
        (fk, miss_delta)
    } else {
        let hk = hit[*hi];
        *hi += 1;
        (hk, hit_delta)
    }
}

/// Cache-linear, 64-way sharded `OctetBlock` storage powering `OcTree` and `ColorOcTree`.
#[derive(Clone, Debug)]
pub struct MortonStorage {
    /// Whether the root node (`MortonKey::ROOT`) exists (`false` => empty tree).
    pub(crate) root_exists: bool,
    /// Log-odds of the root node (`MortonKey::ROOT`).
    pub(crate) root_log_odds: f32,
    /// Top-of-tree `OctetBlock`s at parent depths `0..11` (children at depths `1..=11`).
    pub(crate) top_blocks: MortonMap<OctetBlock>,
    /// Exact count of pruned leaf nodes at depths `0..=11`.
    top_pruned_depth_counts: [u32; 12],
    /// Bit `d` set iff `top_pruned_depth_counts[d] > 0` (bits `0..=11`).
    pub(crate) top_pruned_depth_mask: u16,
    /// 64 independent spatial shards covering parent depths `11..=15` (children `12..=16`).
    pub(crate) shards: Box<[Shard]>,
    /// Conservative key bounding box for O(1) out-of-map miss rejection in `search()`.
    has_bbox: bool,
    min_key: OcTreeKey,
    max_key: OcTreeKey,
}

impl Default for MortonStorage {
    fn default() -> Self {
        Self::new()
    }
}

impl MortonStorage {
    /// Creates an empty `MortonStorage`.
    pub fn new() -> Self {
        let mut shards = Vec::with_capacity(NUM_SHARDS);
        for _ in 0..NUM_SHARDS {
            shards.push(Shard::new());
        }
        Self {
            root_exists: false,
            root_log_odds: 0.0,
            top_blocks: HashMap::with_hasher(FxBuildHasher),
            top_pruned_depth_counts: [0; 12],
            top_pruned_depth_mask: 0,
            shards: shards.into_boxed_slice(),
            has_bbox: false,
            min_key: OcTreeKey::new(u16::MAX, u16::MAX, u16::MAX),
            max_key: OcTreeKey::new(0, 0, 0),
        }
    }

    /// Creates an empty `MortonStorage` with preallocated total node capacity.
    pub fn with_capacity(node_capacity: usize) -> Self {
        let mut s = Self::new();
        // ~1 OctetBlock per 6 nodes distributed across 64 shards
        let per_shard_blocks = (node_capacity / (6 * NUM_SHARDS)).max(8);
        for shard in s.shards.iter_mut() {
            shard.blocks.reserve(per_shard_blocks);
        }
        s
    }

    /// Clears all stored nodes and metadata.
    pub fn clear(&mut self) {
        self.root_exists = false;
        self.root_log_odds = 0.0;
        self.top_blocks.clear();
        self.top_pruned_depth_counts = [0; 12];
        self.top_pruned_depth_mask = 0;
        for shard in self.shards.iter_mut() {
            shard.clear();
        }
        self.has_bbox = false;
        self.min_key = OcTreeKey::new(u16::MAX, u16::MAX, u16::MAX);
        self.max_key = OcTreeKey::new(0, 0, 0);
    }

    /// Shrinks internal hash-table capacities to fit current contents (reduces steady-state RAM).
    pub fn shrink_to_fit(&mut self) {
        self.top_blocks.shrink_to_fit();
        for shard in self.shards.iter_mut() {
            shard.blocks.shrink_to_fit();
            shard.free_buf.clear();
            shard.free_buf.shrink_to_fit();
            shard.hit_buf.clear();
            shard.hit_buf.shrink_to_fit();
            shard.radix_scratch.shrink_to_fit();
            shard.dirty_curr.shrink_to_fit();
            shard.dirty_next.shrink_to_fit();
        }
    }

    #[inline(always)]
    pub(crate) fn adjust_top_pruned(&mut self, depth: u8, was_pruned: bool, is_pruned: bool) {
        if depth > SHARD_DEPTH || was_pruned == is_pruned {
            return;
        }
        let d = depth as usize;
        if is_pruned {
            self.top_pruned_depth_counts[d] += 1;
            self.top_pruned_depth_mask |= 1u16 << d;
        } else {
            self.top_pruned_depth_counts[d] -= 1;
            if self.top_pruned_depth_counts[d] == 0 {
                self.top_pruned_depth_mask &= !(1u16 << d);
            }
        }
    }

    /// Expands conservative key bounding box to cover `mk` (any depth `0..=16`).
    #[inline(always)]
    pub(crate) fn expand_bbox_for_morton(&mut self, mk: MortonKey) {
        let d = mk.depth();
        if d == 0 {
            self.has_bbox = true;
            self.min_key = OcTreeKey::new(0, 0, 0);
            self.max_key = OcTreeKey::new(u16::MAX, u16::MAX, u16::MAX);
            return;
        }
        let shift = TREE_DEPTH - d;
        let span_mask = ((1u32 << shift) - 1) as u16;
        let base_leaf =
            MortonKey::from_parts(mk.payload() << (3 * shift as u32), TREE_DEPTH).to_key();
        let hi_x = base_leaf.0[0] | span_mask;
        let hi_y = base_leaf.0[1] | span_mask;
        let hi_z = base_leaf.0[2] | span_mask;
        self.expand_bbox_range(base_leaf, OcTreeKey::new(hi_x, hi_y, hi_z));
    }

    #[inline(always)]
    pub(crate) fn expand_bbox_key(&mut self, k: OcTreeKey) {
        self.expand_bbox_range(k, k);
    }

    #[inline(always)]
    fn expand_bbox_range(&mut self, lo: OcTreeKey, hi: OcTreeKey) {
        if !self.has_bbox {
            self.min_key = lo;
            self.max_key = hi;
            self.has_bbox = true;
        } else {
            self.min_key.0[0] = self.min_key.0[0].min(lo.0[0]);
            self.min_key.0[1] = self.min_key.0[1].min(lo.0[1]);
            self.min_key.0[2] = self.min_key.0[2].min(lo.0[2]);
            self.max_key.0[0] = self.max_key.0[0].max(hi.0[0]);
            self.max_key.0[1] = self.max_key.0[1].max(hi.0[1]);
            self.max_key.0[2] = self.max_key.0[2].max(hi.0[2]);
        }
    }

    /// Returns `true` if the tree contains no nodes.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        !self.root_exists
    }

    /// Returns total allocated node count (root + all children across top & 64 shards),
    /// matching upstream C++ `OcTree::size()`.
    pub fn len(&self) -> usize {
        if !self.root_exists {
            return 0;
        }
        let mut total = 1usize; // root
        for b in self.top_blocks.values() {
            total += b.child_count();
        }
        for shard in self.shards.iter() {
            for b in shard.blocks.values() {
                total += b.child_count();
            }
        }
        total
    }

    /// Returns total number of leaf nodes (`child_mask == 0`).
    pub fn num_leaf_nodes(&self) -> usize {
        if !self.root_exists {
            return 0;
        }
        if !self.top_blocks.contains_key(&MortonKey::ROOT) {
            return 1;
        }
        let mut leaves = 0usize;
        for b in self.top_blocks.values() {
            leaves += b.leaf_count();
        }
        for shard in self.shards.iter() {
            for b in shard.blocks.values() {
                leaves += b.leaf_count();
            }
        }
        leaves
    }

    /// Returns approximate heap memory usage in bytes.
    pub fn memory_usage(&self) -> usize {
        let mut bytes = self.top_blocks.capacity()
            * (core::mem::size_of::<MortonKey>() + core::mem::size_of::<OctetBlock>() + 1);
        for shard in self.shards.iter() {
            bytes += shard.memory_usage();
        }
        bytes
    }

    /// Direct lookup of the [`OctetBlock`] owned by internal node `parent_mk` (`depth 0..=15`).
    #[inline(always)]
    pub fn get_block(&self, parent_mk: MortonKey) -> Option<&OctetBlock> {
        let d = parent_mk.depth();
        if d < SHARD_DEPTH {
            self.top_blocks.get(&parent_mk)
        } else {
            self.shards[shard_id_for_key(parent_mk)]
                .blocks
                .get(&parent_mk)
        }
    }

    /// Mutable lookup of the [`OctetBlock`] owned by internal node `parent_mk` (`depth 0..=15`).
    #[inline(always)]
    pub(crate) fn get_block_mut(&mut self, parent_mk: MortonKey) -> Option<&mut OctetBlock> {
        let d = parent_mk.depth();
        if d < SHARD_DEPTH {
            self.top_blocks.get_mut(&parent_mk)
        } else {
            self.shards[shard_id_for_key(parent_mk)]
                .blocks
                .get_mut(&parent_mk)
        }
    }

    /// Inserts or replaces the [`OctetBlock`] for `parent_mk` (`depth 0..=15`).
    #[inline(always)]
    pub(crate) fn insert_block(&mut self, parent_mk: MortonKey, blk: OctetBlock) {
        let d = parent_mk.depth();
        if d < SHARD_DEPTH {
            self.top_blocks.insert(parent_mk, blk);
        } else {
            self.shards[shard_id_for_key(parent_mk)]
                .blocks
                .insert(parent_mk, blk);
        }
    }

    /// Removes the [`OctetBlock`] for `parent_mk` (`depth 0..=15`).
    #[inline(always)]
    pub(crate) fn remove_block(&mut self, parent_mk: MortonKey) -> Option<OctetBlock> {
        let d = parent_mk.depth();
        if d < SHARD_DEPTH {
            self.top_blocks.remove(&parent_mk)
        } else {
            self.shards[shard_id_for_key(parent_mk)]
                .blocks
                .remove(&parent_mk)
        }
    }

    /// Returns `true` if exact node `mk` (any depth `0..=16`) currently exists in the tree.
    #[inline]
    pub fn contains_key(&self, mk: MortonKey) -> bool {
        if !self.root_exists {
            return false;
        }
        if mk.is_root() {
            return true;
        }
        let parent = mk.parent_unchecked();
        let idx = mk.child_index();
        self.get_block(parent).is_some_and(|b| b.has_child(idx))
    }

    /// Direct O(1) lookup by exact [`MortonKey`], returning its [`VoxelNode`] view.
    #[inline]
    pub fn get(&self, mk: MortonKey) -> Option<VoxelNode> {
        if !self.root_exists {
            return None;
        }
        if mk.is_root() {
            let child_mask = self
                .top_blocks
                .get(&MortonKey::ROOT)
                .map_or(0, |b| b.child_mask);
            return Some(VoxelNode::new_internal(self.root_log_odds, child_mask));
        }
        let parent = mk.parent_unchecked();
        let idx = mk.child_index();
        let p_blk = self.get_block(parent)?;
        if !p_blk.has_child(idx) {
            return None;
        }
        let lo = p_blk.log_odds[idx as usize];
        let child_mask = if p_blk.is_internal(idx) {
            self.get_block(mk).map_or(0, |b| b.child_mask)
        } else {
            0
        };
        Some(VoxelNode::new_internal(lo, child_mask))
    }

    /// Searches for the node corresponding to `key` up to `max_depth` (`0` = full depth `16`).
    ///
    /// - O(1) bounding-box reject for distant out-of-map misses (~1 ns, 0 hash probes!).
    /// - O(1) single-probe hit at depth 15 in a 64× smaller shard table.
    /// - Only probes depths with active pruned leaves (`pruned_depth_mask`) on misses.
    #[inline]
    pub fn search(&self, key: OcTreeKey, max_depth: u8) -> Option<(MortonKey, VoxelNode)> {
        if !self.root_exists {
            return None;
        }
        let target_depth = if max_depth == 0 || max_depth >= TREE_DEPTH {
            TREE_DEPTH
        } else {
            max_depth
        };

        // The bounds are in finest-level keys: a coarser voxel can contain a key outside of them.
        if target_depth == TREE_DEPTH
            && self.has_bbox
            && (key.0[0] < self.min_key.0[0]
                || key.0[0] > self.max_key.0[0]
                || key.0[1] < self.min_key.0[1]
                || key.0[1] > self.max_key.0[1]
                || key.0[2] < self.min_key.0[2]
                || key.0[2] > self.max_key.0[2])
        {
            return None;
        }

        let target = MortonKey::from_key_at_depth(key, target_depth);
        if target_depth == TREE_DEPTH {
            let p15 = target.parent_unchecked();
            let idx = target.child_index();
            let shard = &self.shards[shard_id_for_key(p15)];

            if let Some(blk) = shard.blocks.get(&p15) {
                return if blk.has_child(idx) {
                    Some((target, VoxelNode::new_leaf(blk.log_odds[idx as usize])))
                } else {
                    None
                };
            }

            // Probe ONLY depths that actually contain pruned leaves!
            let mut mask = shard.pruned_depth_mask | self.top_pruned_depth_mask;
            while mask != 0 {
                let d = (15 - mask.leading_zeros()) as u8;
                mask &= !(1u16 << d);
                if d == 0 {
                    if !self.top_blocks.contains_key(&MortonKey::ROOT) {
                        return Some((MortonKey::ROOT, VoxelNode::new_leaf(self.root_log_odds)));
                    }
                    return None;
                }
                let anc = target.ancestor_at_depth(d);
                let parent = anc.parent_unchecked();
                let cidx = anc.child_index();
                let blk_opt = if d > SHARD_DEPTH {
                    shard.blocks.get(&parent)
                } else {
                    self.top_blocks.get(&parent)
                };
                if let Some(blk) = blk_opt {
                    if blk.has_child(cidx) && !blk.is_internal(cidx) {
                        return Some((anc, VoxelNode::new_leaf(blk.log_odds[cidx as usize])));
                    }
                    // Parent block exists in the tree, so no shallower ancestor can be a pruned leaf.
                    return None;
                }
            }
            return None;
        }

        // General `max_depth < 16` search
        if let Some(node) = self.get(target) {
            return Some((target, node));
        }

        let sid = if target_depth >= SHARD_DEPTH {
            shard_id_for_key(target)
        } else {
            0
        };
        let mut mask = self.top_pruned_depth_mask
            | if target_depth > SHARD_DEPTH {
                self.shards[sid].pruned_depth_mask
            } else {
                0
            };
        // Only check depths strictly shallower than `target_depth`
        mask &= (1u16 << target_depth) - 1;
        while mask != 0 {
            let d = (15 - mask.leading_zeros()) as u8;
            mask &= !(1u16 << d);
            if d == 0 {
                if !self.top_blocks.contains_key(&MortonKey::ROOT) {
                    return Some((MortonKey::ROOT, VoxelNode::new_leaf(self.root_log_odds)));
                }
                return None;
            }
            let anc = target.ancestor_at_depth(d);
            let parent = anc.parent_unchecked();
            let cidx = anc.child_index();
            if let Some(blk) = self.get_block(parent) {
                if blk.has_child(cidx) {
                    if !blk.is_internal(cidx) {
                        return Some((anc, VoxelNode::new_leaf(blk.log_odds[cidx as usize])));
                    } else {
                        return None;
                    }
                }
            }
        }
        None
    }

    // -------------------------------------------------------------------------
    // Lock-Free 64-Shard Parallel Phase 2 Entry Point
    // -------------------------------------------------------------------------

    /// Zero-serial-scatter parallel Phase 2: each of the 64 shards pulls its own slices directly
    /// from `chunks` in parallel into shard-local reusable buffers, then runs radix sort +
    /// streaming `OctetBlock` updates + depths `15 -> 11` pruning completely lock-free!
    #[cfg(feature = "rayon")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_partitioned_chunks(
        &mut self,
        chunks: &[PartitionedChunk],
        miss_delta: f32,
        hit_delta: f32,
        clamp_min: f32,
        clamp_max: f32,
        lazy_eval: bool,
        parallel: bool,
    ) {
        if chunks.is_empty() {
            return;
        }

        if self.top_pruned_depth_mask != 0 {
            let mut anc11_set: HashSet<MortonKey, FxBuildHasher> =
                HashSet::with_hasher(FxBuildHasher);
            for c in chunks {
                for &mk in &c.free_data {
                    anc11_set.insert(mk.ancestor_at_depth(SHARD_DEPTH));
                }
                for &mk in &c.hit_data {
                    anc11_set.insert(mk.ancestor_at_depth(SHARD_DEPTH));
                }
            }
            for anc11 in anc11_set {
                self.expand_top_pruned_covering(anc11);
            }
        }

        let run_shard = |(s, shard): (usize, &mut Shard)| -> ShardScanResult {
            let mut free_total = 0usize;
            let mut hit_total = 0usize;
            for c in chunks {
                free_total += c.free_offsets[s + 1] - c.free_offsets[s];
                hit_total += c.hit_offsets[s + 1] - c.hit_offsets[s];
            }
            if free_total == 0 && hit_total == 0 {
                return (None, Vec::new());
            }

            let mut free_buf = core::mem::take(&mut shard.free_buf);
            let mut hit_buf = core::mem::take(&mut shard.hit_buf);
            free_buf.clear();
            hit_buf.clear();
            free_buf.reserve(free_total);
            hit_buf.reserve(hit_total);

            for c in chunks {
                let fs = c.free_offsets[s];
                let fe = c.free_offsets[s + 1];
                if fs < fe {
                    free_buf.extend_from_slice(&c.free_data[fs..fe]);
                }
                let hs = c.hit_offsets[s];
                let he = c.hit_offsets[s + 1];
                if hs < he {
                    hit_buf.extend_from_slice(&c.hit_data[hs..he]);
                }
            }

            let res = shard.process_scan_bucket(
                &mut free_buf,
                &mut hit_buf,
                miss_delta,
                hit_delta,
                clamp_min,
                clamp_max,
                lazy_eval,
            );
            shard.free_buf = free_buf;
            shard.hit_buf = hit_buf;
            res
        };

        #[cfg(feature = "rayon")]
        let shard_results: Vec<ShardScanResult> = if parallel {
            self.shards
                .par_iter_mut()
                .enumerate()
                .map(run_shard)
                .collect()
        } else {
            self.shards.iter_mut().enumerate().map(run_shard).collect()
        };

        #[cfg(not(feature = "rayon"))]
        let shard_results: Vec<ShardScanResult> = {
            let _ = parallel;
            self.shards.iter_mut().enumerate().map(run_shard).collect()
        };

        let mut top_dirty = Vec::new();
        for (bbox_opt, mut ups) in shard_results {
            if let Some((lo, hi)) = bbox_opt {
                self.expand_bbox_range(lo, hi);
            }
            top_dirty.append(&mut ups);
        }

        if !top_dirty.is_empty() {
            self.root_exists = true;
            if lazy_eval {
                for upd in top_dirty {
                    self.ensure_top_ancestors(upd.child_key);
                }
            } else {
                self.rollup_top_levels(top_dirty);
            }
        }
    }

    /// Commits 64 shard-partitioned `(free_buckets, hit_buckets)` buffers into storage:
    /// - Expands any covering pruned ancestors in `top_blocks` (`depth <= 11`).
    /// - Runs radix sort, streaming Z-order merge, `OctetBlock` leaf updates, and bottom-up
    ///   pruning (`depths 15 -> 11`) across all 64 shards (in parallel via `rayon` when `parallel`).
    /// - Rolls up the tiny top tree (`depths 10 -> 0`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_sharded_scan(
        &mut self,
        free_buckets: &mut [Vec<MortonKey>; NUM_SHARDS],
        hit_buckets: &mut [Vec<MortonKey>; NUM_SHARDS],
        miss_delta: f32,
        hit_delta: f32,
        clamp_min: f32,
        clamp_max: f32,
        lazy_eval: bool,
        parallel: bool,
    ) {
        // 1. If any pruned leaves exist in `top_blocks` (depths 0..=11), expand only the
        //    depth-11 macro-tiles touched by this scan before launching parallel shard work.
        if self.top_pruned_depth_mask != 0 {
            self.pre_expand_top_pruned_for_buckets(free_buckets, hit_buckets);
        }

        // 2. Run all 64 shards (lock-free parallel with Rayon when enabled!).
        #[cfg(feature = "rayon")]
        let shard_results: Vec<ShardScanResult> = if parallel {
            self.shards
                .par_iter_mut()
                .zip(free_buckets.par_iter_mut())
                .zip(hit_buckets.par_iter_mut())
                .map(|((shard, fk), hk)| {
                    shard.process_scan_bucket(
                        fk, hk, miss_delta, hit_delta, clamp_min, clamp_max, lazy_eval,
                    )
                })
                .collect()
        } else {
            self.shards
                .iter_mut()
                .zip(free_buckets.iter_mut())
                .zip(hit_buckets.iter_mut())
                .map(|((shard, fk), hk)| {
                    shard.process_scan_bucket(
                        fk, hk, miss_delta, hit_delta, clamp_min, clamp_max, lazy_eval,
                    )
                })
                .collect()
        };

        #[cfg(not(feature = "rayon"))]
        let shard_results: Vec<ShardScanResult> = {
            let _ = parallel;
            self.shards
                .iter_mut()
                .zip(free_buckets.iter_mut())
                .zip(hit_buckets.iter_mut())
                .map(|((shard, fk), hk)| {
                    shard.process_scan_bucket(
                        fk, hk, miss_delta, hit_delta, clamp_min, clamp_max, lazy_eval,
                    )
                })
                .collect()
        };

        // 3. Merge shard bounding boxes & collect depth-11 updates into tiny top-tree rollup!
        let mut top_dirty = Vec::new();
        for (bbox_opt, mut ups) in shard_results {
            if let Some((lo, hi)) = bbox_opt {
                self.expand_bbox_range(lo, hi);
            }
            top_dirty.append(&mut ups);
        }

        if !top_dirty.is_empty() {
            self.root_exists = true;
            if lazy_eval {
                for upd in top_dirty {
                    self.ensure_top_ancestors(upd.child_key);
                }
            } else {
                self.rollup_top_levels(top_dirty);
            }
        }
    }

    /// Pre-expands any pruned leaf at depth `0..=11` that covers keys in the incoming scan buckets.
    fn pre_expand_top_pruned_for_buckets(
        &mut self,
        free_buckets: &[Vec<MortonKey>; NUM_SHARDS],
        hit_buckets: &[Vec<MortonKey>; NUM_SHARDS],
    ) {
        let mut anc11_set: HashSet<MortonKey, FxBuildHasher> = HashSet::with_hasher(FxBuildHasher);
        for s in 0..NUM_SHARDS {
            for &mk in &free_buckets[s] {
                anc11_set.insert(mk.ancestor_at_depth(SHARD_DEPTH));
            }
            for &mk in &hit_buckets[s] {
                anc11_set.insert(mk.ancestor_at_depth(SHARD_DEPTH));
            }
        }
        for anc11 in anc11_set {
            self.expand_top_pruned_covering(anc11);
        }
    }

    /// If a pruned leaf at depth `d <= 11` covers `anc11`, expands it down to depth `11`
    /// (putting a filled `OctetBlock` at `anc11` inside its shard so the shard sees pruned depth-12 leaves).
    fn expand_top_pruned_covering(&mut self, anc11: MortonKey) {
        let mut mask = self.top_pruned_depth_mask;
        let mut found: Option<(MortonKey, f32)> = None;
        while mask != 0 {
            let d = (15 - mask.leading_zeros()) as u8;
            mask &= !(1u16 << d);
            if d == 0 {
                if self.root_exists && !self.top_blocks.contains_key(&MortonKey::ROOT) {
                    found = Some((MortonKey::ROOT, self.root_log_odds));
                }
                break;
            }
            let anc = anc11.ancestor_at_depth(d);
            let parent = anc.parent_unchecked();
            let idx = anc.child_index();
            if let Some(blk) = self.top_blocks.get(&parent) {
                if blk.has_child(idx) {
                    if !blk.is_internal(idx) {
                        found = Some((anc, blk.log_odds[idx as usize]));
                    }
                    break;
                }
            }
        }

        let Some((pruned_mk, val)) = found else {
            return;
        };

        let start_depth = pruned_mk.depth();
        if start_depth == 0 {
            self.adjust_top_pruned(0, true, false);
        } else {
            let p = pruned_mk.parent_unchecked();
            let idx = pruned_mk.child_index();
            if let Some(blk) = self.top_blocks.get_mut(&p) {
                blk.internal_mask |= 1u8 << idx;
            }
            self.adjust_top_pruned(start_depth, true, false);
        }

        let mut cur = pruned_mk;
        for d in start_depth..SHARD_DEPTH {
            let child_depth = d + 1;
            let next_on_path = anc11.ancestor_at_depth(child_depth);
            let next_idx = next_on_path.child_index();
            let mut blk = OctetBlock::filled_leaves(val);
            blk.internal_mask = 1u8 << next_idx;
            self.top_blocks.insert(cur, blk);
            for _ in 0..7 {
                self.adjust_top_pruned(child_depth, false, true);
            }
            cur = next_on_path;
        }

        // Finally, place a filled OctetBlock for `anc11` inside its shard (8 depth-12 pruned leaves).
        let sid = shard_id_for_key(anc11);
        let shard = &mut self.shards[sid];
        shard.blocks.insert(anc11, OctetBlock::filled_leaves(val));
        for _ in 0..8 {
            shard.adjust_pruned(SHARD_DEPTH + 1, false, true);
        }
    }

    /// Ensures top-tree ancestors from `child_mk` (`depth <= 11`) up to `MortonKey::ROOT` exist.
    fn ensure_top_ancestors(&mut self, mut child_mk: MortonKey) {
        self.root_exists = true;
        while let Some(parent_mk) = child_mk.parent() {
            let idx = child_mk.child_index();
            let bit = 1u8 << idx;
            if let Some(blk) = self.top_blocks.get_mut(&parent_mk) {
                let was_pruned = blk.is_pruned_leaf(idx);
                blk.child_mask |= bit;
                blk.internal_mask |= bit;
                self.adjust_top_pruned(child_mk.depth(), was_pruned, false);
                return;
            }
            let mut blk = OctetBlock::empty();
            blk.child_mask = bit;
            blk.internal_mask = bit;
            self.top_blocks.insert(parent_mk, blk);
            child_mk = parent_mk;
        }
    }

    /// Rolls up `dirty` updates starting at child depth `11` (parent depth `10`) up to root (`0`).
    fn rollup_top_levels(&mut self, mut dirty_curr: Vec<DirtyChildUpdate>) {
        let mut dirty_next = Vec::new();
        for parent_depth in (0..SHARD_DEPTH).rev() {
            if dirty_curr.is_empty() {
                break;
            }
            dirty_curr.sort_unstable_by_key(|u| u.child_key);
            let child_depth = parent_depth + 1;
            dirty_next.clear();

            let total = dirty_curr.len();
            let mut i = 0usize;
            while i < total {
                let parent_mk = dirty_curr[i].child_key.parent_unchecked();
                let mut blk = self
                    .top_blocks
                    .get(&parent_mk)
                    .copied()
                    .unwrap_or_else(OctetBlock::empty);

                while i < total && dirty_curr[i].child_key.parent_unchecked() == parent_mk {
                    let upd = dirty_curr[i];
                    let idx = upd.child_key.child_index();
                    let bit = 1u8 << idx;
                    let was_pruned = blk.is_pruned_leaf(idx);
                    blk.child_mask |= bit;
                    if upd.is_internal {
                        blk.internal_mask |= bit;
                    } else {
                        blk.internal_mask &= !bit;
                    }
                    blk.log_odds[idx as usize] = upd.log_odds;
                    self.adjust_top_pruned(child_depth, was_pruned, !upd.is_internal);
                    i += 1;
                }

                if blk.is_collapsible() {
                    let collapsed_val = blk.log_odds[0];
                    self.top_blocks.remove(&parent_mk);
                    for _ in 0..8 {
                        self.adjust_top_pruned(child_depth, true, false);
                    }
                    if parent_depth == 0 {
                        let root_was_pruned = self.top_pruned_depth_counts[0] > 0;
                        self.root_log_odds = collapsed_val;
                        self.adjust_top_pruned(0, root_was_pruned, true);
                    } else {
                        dirty_next.push(DirtyChildUpdate {
                            child_key: parent_mk,
                            log_odds: collapsed_val,
                            is_internal: false,
                        });
                    }
                } else {
                    let max_lo = blk.max_log_odds();
                    self.top_blocks.insert(parent_mk, blk);
                    if parent_depth == 0 {
                        let root_was_pruned = self.top_pruned_depth_counts[0] > 0;
                        self.root_log_odds = max_lo;
                        self.adjust_top_pruned(0, root_was_pruned, false);
                    } else {
                        dirty_next.push(DirtyChildUpdate {
                            child_key: parent_mk,
                            log_odds: max_lo,
                            is_internal: true,
                        });
                    }
                }
            }

            core::mem::swap(&mut dirty_curr, &mut dirty_next);
        }
    }

    // -------------------------------------------------------------------------
    // Single-Node Updates (`update_node_delta`, `set_node_value`, `delete_node`)
    // -------------------------------------------------------------------------

    /// Inserts or updates a single depth-16 leaf with additive `log_odds_update` (clamped).
    pub fn update_node_delta(
        &mut self,
        key: OcTreeKey,
        log_odds_update: f32,
        clamp_min: f32,
        clamp_max: f32,
        lazy_eval: bool,
    ) -> VoxelNode {
        let leaf_mk = MortonKey::from_key(key);
        let p15 = leaf_mk.parent_unchecked();
        let idx = leaf_mk.child_index();
        let sid = shard_id_for_key(p15);

        // Fast path: existing depth-15 block in shard.
        if let Some(blk) = self.shards[sid].blocks.get_mut(&p15) {
            let bit = 1u8 << idx;
            let val = if (blk.child_mask & bit) != 0 {
                let lo = blk.log_odds[idx as usize];
                if (log_odds_update >= 0.0 && lo >= clamp_max)
                    || (log_odds_update <= 0.0 && lo <= clamp_min)
                {
                    return VoxelNode::new_leaf(lo);
                }
                let nv = (lo + log_odds_update).clamp(clamp_min, clamp_max);
                blk.log_odds[idx as usize] = nv;
                nv
            } else {
                blk.child_mask |= bit;
                let nv = log_odds_update.clamp(clamp_min, clamp_max);
                blk.log_odds[idx as usize] = nv;
                nv
            };
            self.expand_bbox_key(key);
            if !lazy_eval {
                self.propagate_single_from_p15(p15);
            }
            return VoxelNode::new_leaf(val);
        }

        // Check for a pruned ancestor covering `key` (and early-abort if saturated).
        if let Some((anc_mk, anc_node)) = self.search(key, TREE_DEPTH) {
            if anc_mk.depth() < TREE_DEPTH && !anc_node.has_children() {
                if (log_odds_update >= 0.0 && anc_node.log_odds >= clamp_max)
                    || (log_odds_update <= 0.0 && anc_node.log_odds <= clamp_min)
                {
                    return anc_node;
                }
                self.expand_pruned_path_to_d15(anc_mk, anc_node.log_odds, p15);
                let blk = self.shards[sid]
                    .blocks
                    .entry(p15)
                    .or_insert_with(|| OctetBlock::filled_leaves(anc_node.log_odds));
                let nv = (blk.log_odds[idx as usize] + log_odds_update).clamp(clamp_min, clamp_max);
                blk.log_odds[idx as usize] = nv;
                if !lazy_eval {
                    self.propagate_single_from_p15(p15);
                }
                return VoxelNode::new_leaf(nv);
            }
        }

        // Brand-new depth-15 block.
        let val = log_odds_update.clamp(clamp_min, clamp_max);
        let mut blk = OctetBlock::empty();
        blk.child_mask = 1u8 << idx;
        blk.log_odds[idx as usize] = val;
        self.shards[sid].blocks.insert(p15, blk);
        self.root_exists = true;
        self.expand_bbox_key(key);

        if let Some(anc11) = self.shards[sid].ensure_shard_ancestors(p15) {
            self.ensure_top_ancestors(anc11);
        }
        if !lazy_eval {
            self.propagate_single_from_p15(p15);
        }
        VoxelNode::new_leaf(val)
    }

    /// Sets a single depth-16 leaf to an explicit clamped `log_odds_value`.
    pub fn set_node_value(
        &mut self,
        key: OcTreeKey,
        log_odds_value: f32,
        clamp_min: f32,
        clamp_max: f32,
        lazy_eval: bool,
    ) -> VoxelNode {
        let clamped = log_odds_value.clamp(clamp_min, clamp_max);
        let leaf_mk = MortonKey::from_key(key);
        let p15 = leaf_mk.parent_unchecked();
        let idx = leaf_mk.child_index();
        let sid = shard_id_for_key(p15);

        if let Some(blk) = self.shards[sid].blocks.get_mut(&p15) {
            blk.child_mask |= 1u8 << idx;
            blk.log_odds[idx as usize] = clamped;
            self.expand_bbox_key(key);
            if !lazy_eval {
                self.propagate_single_from_p15(p15);
            }
            return VoxelNode::new_leaf(clamped);
        }

        if let Some((anc_mk, anc_node)) = self.search(key, TREE_DEPTH) {
            if anc_mk.depth() < TREE_DEPTH && !anc_node.has_children() {
                self.expand_pruned_path_to_d15(anc_mk, anc_node.log_odds, p15);
                let blk = self.shards[sid]
                    .blocks
                    .entry(p15)
                    .or_insert_with(|| OctetBlock::filled_leaves(anc_node.log_odds));
                blk.log_odds[idx as usize] = clamped;
                if !lazy_eval {
                    self.propagate_single_from_p15(p15);
                }
                return VoxelNode::new_leaf(clamped);
            }
        }

        let mut blk = OctetBlock::empty();
        blk.child_mask = 1u8 << idx;
        blk.log_odds[idx as usize] = clamped;
        self.shards[sid].blocks.insert(p15, blk);
        self.root_exists = true;
        self.expand_bbox_key(key);

        if let Some(anc11) = self.shards[sid].ensure_shard_ancestors(p15) {
            self.ensure_top_ancestors(anc11);
        }
        if !lazy_eval {
            self.propagate_single_from_p15(p15);
        }
        VoxelNode::new_leaf(clamped)
    }

    /// Expands any pruned leaf `anc_mk` (depth `0..=15`) down to `target_p15` (depth 15).
    fn expand_pruned_path_to_d15(
        &mut self,
        anc_mk: MortonKey,
        anc_val: f32,
        target_p15: MortonKey,
    ) {
        let start_d = anc_mk.depth();
        if start_d <= SHARD_DEPTH {
            let anc11 = target_p15.ancestor_at_depth(SHARD_DEPTH);
            self.expand_top_pruned_covering(anc11);
            // Now `target_p15.ancestor_at_depth(12)` is a pruned depth-12 leaf in the shard!
            let anc12 = target_p15.ancestor_at_depth(SHARD_DEPTH + 1);
            let sid = shard_id_for_key(target_p15);
            self.shards[sid].expand_shard_pruned_to_d15(anc12, anc_val, target_p15);
        } else {
            let sid = shard_id_for_key(target_p15);
            self.shards[sid].expand_shard_pruned_to_d15(anc_mk, anc_val, target_p15);
        }
    }

    /// Propagates max-child occupancy and lossless pruning up a single branch starting at `p15`.
    fn propagate_single_from_p15(&mut self, p15: MortonKey) {
        let mut cur = p15;
        loop {
            let d = cur.depth();
            let Some(&blk) = self.get_block(cur) else {
                break;
            };
            let child_depth = d + 1;
            let (val, collapsed) = if blk.is_collapsible() {
                let v = blk.log_odds[0];
                self.remove_block(cur);
                if child_depth < TREE_DEPTH {
                    if child_depth <= SHARD_DEPTH {
                        for _ in 0..8 {
                            self.adjust_top_pruned(child_depth, true, false);
                        }
                    } else {
                        let shard = &mut self.shards[shard_id_for_key(cur)];
                        for _ in 0..8 {
                            shard.adjust_pruned(child_depth, true, false);
                        }
                    }
                }
                (v, true)
            } else {
                (blk.max_log_odds(), false)
            };

            if d == 0 {
                let root_was_pruned = self.top_pruned_depth_counts[0] > 0;
                self.root_log_odds = val;
                self.adjust_top_pruned(0, root_was_pruned, collapsed);
                break;
            }

            let parent = cur.parent_unchecked();
            let idx = cur.child_index();
            let bit = 1u8 << idx;
            let was_pruned = self
                .get_block(parent)
                .is_some_and(|b| b.is_pruned_leaf(idx));
            if let Some(p_blk) = self.get_block_mut(parent) {
                p_blk.child_mask |= bit;
                if collapsed {
                    p_blk.internal_mask &= !bit;
                } else {
                    p_blk.internal_mask |= bit;
                }
                p_blk.log_odds[idx as usize] = val;
            }
            if d <= SHARD_DEPTH {
                self.adjust_top_pruned(d, was_pruned, collapsed);
            } else {
                self.shards[shard_id_for_key(parent)].adjust_pruned(d, was_pruned, collapsed);
            }
            cur = parent;
        }
    }

    // -------------------------------------------------------------------------
    // Parallel Whole-Tree Maintenance (`prune`, `expand`, `update_inner_occupancy`, `to_max_likelihood`)
    // -------------------------------------------------------------------------

    /// Losslessly prunes the entire tree bottom-up (depths `15` down to `1`),
    /// parallelizing depths `15..=11` across all 64 shards when `rayon` is enabled.
    pub fn prune(&mut self) {
        if !self.root_exists {
            return;
        }

        #[cfg(feature = "rayon")]
        let collapsed_d11_lists: Vec<Vec<(MortonKey, f32)>> = self
            .shards
            .par_iter_mut()
            .map(|s| s.prune_shard())
            .collect();

        #[cfg(not(feature = "rayon"))]
        let collapsed_d11_lists: Vec<Vec<(MortonKey, f32)>> =
            self.shards.iter_mut().map(|s| s.prune_shard()).collect();

        let mut any_d11_pruned = false;
        for list in collapsed_d11_lists {
            for (anc11, val) in list {
                any_d11_pruned = true;
                let p10 = anc11.parent_unchecked();
                let idx = anc11.child_index();
                if let Some(blk) = self.top_blocks.get_mut(&p10) {
                    blk.internal_mask &= !(1u8 << idx);
                    blk.log_odds[idx as usize] = val;
                }
                self.adjust_top_pruned(SHARD_DEPTH, false, true);
            }
        }

        if !any_d11_pruned && self.top_pruned_depth_mask == 0 {
            return;
        }

        // Cascade pruning through top_blocks (depths 10 down to 1, matching C++ `depth > 0`).
        let mut levels: [Vec<MortonKey>; SHARD_DEPTH as usize] = Default::default();
        for (&k, b) in self.top_blocks.iter() {
            let d = k.depth() as usize;
            if d > 0 && b.child_mask == 0xFF {
                levels[d].push(k);
            }
        }

        for d in (1..SHARD_DEPTH as usize).rev() {
            let child_depth = (d + 1) as u8;
            let mut num_pruned = 0usize;
            for &parent_mk in &levels[d] {
                let Some(&blk) = self.top_blocks.get(&parent_mk) else {
                    continue;
                };
                if !blk.is_collapsible() {
                    continue;
                }
                let val = blk.log_odds[0];
                self.top_blocks.remove(&parent_mk);
                for _ in 0..8 {
                    self.adjust_top_pruned(child_depth, true, false);
                }
                let gp = parent_mk.parent_unchecked();
                let idx = parent_mk.child_index();
                if let Some(gp_blk) = self.top_blocks.get_mut(&gp) {
                    gp_blk.internal_mask &= !(1u8 << idx);
                    gp_blk.log_odds[idx as usize] = val;
                }
                self.adjust_top_pruned(d as u8, false, true);
                num_pruned += 1;
            }
            if num_pruned == 0 {
                break;
            }
        }
    }

    /// Expands all pruned leaves down to depth `16`, parallelizing shard expansion across 64 shards.
    pub fn expand(&mut self) {
        if !self.root_exists {
            return;
        }

        // 1. Expand top_blocks pruned leaves (depths `0..=11`) down into shards at depth 11.
        if self.top_pruned_depth_mask != 0 {
            if !self.top_blocks.contains_key(&MortonKey::ROOT) {
                self.adjust_top_pruned(0, true, false);
                self.top_blocks.insert(
                    MortonKey::ROOT,
                    OctetBlock::filled_leaves(self.root_log_odds),
                );
                for _ in 0..8 {
                    self.adjust_top_pruned(1, false, true);
                }
            }

            for parent_depth in 0..SHARD_DEPTH {
                let child_depth = parent_depth + 1;
                if (self.top_pruned_depth_mask & (1u16 << child_depth)) == 0 {
                    continue;
                }
                let mut to_expand: Vec<(MortonKey, f32)> = Vec::new();
                for (&pk, blk) in self.top_blocks.iter_mut() {
                    if pk.depth() != parent_depth {
                        continue;
                    }
                    let pruned_bits = blk.child_mask & !blk.internal_mask;
                    if pruned_bits != 0 {
                        let mut m = pruned_bits;
                        while m != 0 {
                            let i = m.trailing_zeros() as u8;
                            m &= m - 1;
                            to_expand.push((pk.child(i), blk.log_odds[i as usize]));
                        }
                        blk.internal_mask |= pruned_bits;
                    }
                }
                self.top_pruned_depth_counts[child_depth as usize] = 0;
                self.top_pruned_depth_mask &= !(1u16 << child_depth);

                for (ck, val) in to_expand {
                    if child_depth < SHARD_DEPTH {
                        self.top_blocks.insert(ck, OctetBlock::filled_leaves(val));
                        self.top_pruned_depth_counts[(child_depth + 1) as usize] += 8;
                        self.top_pruned_depth_mask |= 1u16 << (child_depth + 1);
                    } else {
                        // Cross into shard at depth 11!
                        let shard = &mut self.shards[shard_id_for_key(ck)];
                        shard.blocks.insert(ck, OctetBlock::filled_leaves(val));
                        shard.pruned_depth_counts[(SHARD_DEPTH + 1) as usize] += 8;
                        shard.pruned_depth_mask |= 1u16 << (SHARD_DEPTH + 1);
                    }
                }
            }
        }

        // 2. Expand all 64 shards in parallel!
        #[cfg(feature = "rayon")]
        self.shards.par_iter_mut().for_each(|s| s.expand_shard());

        #[cfg(not(feature = "rayon"))]
        self.shards.iter_mut().for_each(|s| s.expand_shard());
    }

    /// Recomputes `max(child.log_odds)` bottom-up across all internal nodes (parallel across shards).
    pub fn update_inner_occupancy(&mut self) {
        if !self.root_exists {
            return;
        }

        #[cfg(feature = "rayon")]
        let d11_lists: Vec<Vec<(MortonKey, f32)>> = self
            .shards
            .par_iter_mut()
            .map(|s| s.update_inner_occupancy_shard())
            .collect();

        #[cfg(not(feature = "rayon"))]
        let d11_lists: Vec<Vec<(MortonKey, f32)>> = self
            .shards
            .iter_mut()
            .map(|s| s.update_inner_occupancy_shard())
            .collect();

        for list in d11_lists {
            for (anc11, max_lo) in list {
                let p10 = anc11.parent_unchecked();
                let idx = anc11.child_index();
                if let Some(blk) = self.top_blocks.get_mut(&p10) {
                    blk.log_odds[idx as usize] = max_lo;
                }
            }
        }

        let mut levels: [Vec<MortonKey>; SHARD_DEPTH as usize] = Default::default();
        for &k in self.top_blocks.keys() {
            levels[k.depth() as usize].push(k);
        }
        for d in (0..SHARD_DEPTH as usize).rev() {
            for &pk in &levels[d] {
                let Some(blk) = self.top_blocks.get(&pk) else {
                    continue;
                };
                let max_lo = blk.max_log_odds();
                if d == 0 {
                    self.root_log_odds = max_lo;
                } else {
                    let gp = pk.parent_unchecked();
                    let idx = pk.child_index();
                    if let Some(gp_blk) = self.top_blocks.get_mut(&gp) {
                        gp_blk.log_odds[idx as usize] = max_lo;
                    }
                }
            }
        }
    }

    /// Converts all nodes to maximum likelihood (`clamp_max` if `log_odds >= occ_thres_log`,
    /// else `clamp_min`).
    pub fn to_max_likelihood(&mut self, occ_thres_log: f32, clamp_min: f32, clamp_max: f32) {
        if !self.root_exists {
            return;
        }
        self.root_log_odds = if self.root_log_odds >= occ_thres_log {
            clamp_max
        } else {
            clamp_min
        };
        let map_block = |blk: &mut OctetBlock| {
            let mut m = blk.child_mask;
            while m != 0 {
                let i = m.trailing_zeros() as usize;
                m &= m - 1;
                blk.log_odds[i] = if blk.log_odds[i] >= occ_thres_log {
                    clamp_max
                } else {
                    clamp_min
                };
            }
        };
        for blk in self.top_blocks.values_mut() {
            map_block(blk);
        }
        #[cfg(feature = "rayon")]
        self.shards.par_iter_mut().for_each(|s| {
            for blk in s.blocks.values_mut() {
                map_block(blk);
            }
        });
        #[cfg(not(feature = "rayon"))]
        for s in self.shards.iter_mut() {
            for blk in s.blocks.values_mut() {
                map_block(blk);
            }
        }
    }

    /// Deletes the node at `(key, depth)` (`depth == 0` means full depth `16`), cleaning up
    /// empty ancestors and updating inner occupancies.
    pub fn delete_node(&mut self, key: OcTreeKey, depth: u8) -> bool {
        if !self.root_exists {
            return true;
        }
        let target_depth = if depth == 0 || depth >= TREE_DEPTH {
            TREE_DEPTH
        } else {
            depth
        };
        let target_mk = MortonKey::from_key_at_depth(key, target_depth);

        // Expand covering pruned ancestor if needed (except root).
        if !self.contains_key(target_mk) {
            if let Some((anc_mk, anc_node)) = self.search(key, target_depth) {
                if anc_mk != MortonKey::ROOT && !anc_node.has_children() {
                    let p15 = MortonKey::from_key(key).parent_unchecked();
                    self.expand_pruned_path_to_d15(anc_mk, anc_node.log_odds, p15);
                } else {
                    return false;
                }
            } else {
                return false;
            }
        }

        // Remove any subtree blocks under `target_mk`.
        self.remove_subtree_blocks(target_mk);

        // Detach `target_mk` from its parent and bubble up empty block cleanup.
        let mut cur = target_mk;
        while let Some(parent_mk) = cur.parent() {
            let idx = cur.child_index();
            let bit = 1u8 << idx;
            let cur_d = cur.depth();

            let (was_pruned, now_empty, max_lo) = if let Some(p_blk) = self.get_block_mut(parent_mk)
            {
                let wp = p_blk.is_pruned_leaf(idx);
                p_blk.child_mask &= !bit;
                p_blk.internal_mask &= !bit;
                let empty = p_blk.child_mask == 0;
                let mlo = if empty { 0.0 } else { p_blk.max_log_odds() };
                (wp, empty, mlo)
            } else {
                (false, true, 0.0)
            };

            if cur_d <= SHARD_DEPTH {
                self.adjust_top_pruned(cur_d, was_pruned, false);
            } else if cur_d < TREE_DEPTH {
                self.shards[shard_id_for_key(parent_mk)].adjust_pruned(cur_d, was_pruned, false);
            }

            if now_empty {
                self.remove_block(parent_mk);
                if parent_mk.is_root() {
                    let root_was_pruned = self.top_pruned_depth_counts[0] > 0;
                    self.root_exists = false;
                    self.adjust_top_pruned(0, root_was_pruned, false);
                    return true;
                }
                cur = parent_mk;
            } else {
                // Propagate updated `max_lo` upward without pruning.
                let mut p_cur = parent_mk;
                let mut p_val = max_lo;
                while let Some(gp) = p_cur.parent() {
                    let gidx = p_cur.child_index();
                    let next_max = if let Some(gp_blk) = self.get_block_mut(gp) {
                        gp_blk.log_odds[gidx as usize] = p_val;
                        gp_blk.max_log_odds()
                    } else {
                        break;
                    };
                    p_cur = gp;
                    p_val = next_max;
                }
                if p_cur.is_root() {
                    self.root_log_odds = p_val;
                }
                break;
            }
        }
        true
    }

    fn remove_subtree_blocks(&mut self, root_mk: MortonKey) {
        let Some(blk) = self.remove_block(root_mk) else {
            return;
        };
        let child_depth = root_mk.depth() + 1;
        let mut m = blk.child_mask;
        while m != 0 {
            let i = m.trailing_zeros() as u8;
            m &= m - 1;
            if blk.is_internal(i) {
                self.remove_subtree_blocks(root_mk.child(i));
            } else if child_depth < TREE_DEPTH {
                if child_depth <= SHARD_DEPTH {
                    self.adjust_top_pruned(child_depth, true, false);
                } else {
                    self.shards[shard_id_for_key(root_mk)].adjust_pruned(child_depth, true, false);
                }
            }
        }
    }

    /// Returns the conservative occupied/free bounding box in integer key coordinates, if initialized.
    #[inline(always)]
    /// Serializes the tree depth-first. `write` handles one subtree; given a [`SplitList`], it only
    /// lists the subtrees at `SHARD_DEPTH`, which are then written in parallel and joined in order.
    pub(crate) fn write_nodes<N: Copy + Send + Sync>(
        &self,
        root: N,
        out: &mut Vec<u8>,
        write: impl Fn(N, &mut Vec<u8>, Option<&mut SplitList<N>>) + Sync,
    ) {
        #[cfg(feature = "rayon")]
        if self.len() > PARALLEL_WRITE_NODES && rayon::current_num_threads() > 1 {
            let mut split = SplitList::new();
            let mut head = Vec::new();
            write(root, &mut head, Some(&mut split));
            let parts: Vec<Vec<u8>> = split
                .par_iter()
                .map(|&(_, node)| {
                    let mut part = Vec::new();
                    write(node, &mut part, None);
                    part
                })
                .collect();
            out.reserve_exact(head.len() + parts.iter().map(Vec::len).sum::<usize>());
            let mut done = 0;
            for (&(position, _), part) in split.iter().zip(parts) {
                out.extend_from_slice(&head[done..position]);
                out.extend_from_slice(&part);
                done = position;
            }
            out.extend_from_slice(&head[done..]);
            return;
        }
        write(root, out, None);
    }

    pub(crate) fn bbox_keys(&self) -> Option<(OcTreeKey, OcTreeKey)> {
        if self.has_bbox {
            Some((self.min_key, self.max_key))
        } else {
            None
        }
    }

    /// Fast depth-16 raycast probe from an already-encoded depth-16 `MortonKey` with a 1-entry
    /// depth-15 `OctetBlock` cache, returning the uniform leaf or empty subtree depth so
    /// `cast_ray` can skip redundant hash probes across pruned cubes and empty subtrees.
    #[inline]
    pub(crate) fn probe_morton_leaf_cached<'a>(
        &'a self,
        target: MortonKey,
        cached_p15: &mut MortonKey,
        cached_blk: &mut Option<&'a OctetBlock>,
    ) -> CastProbe {
        let p15 = target.parent_unchecked();
        let idx = target.child_index();

        let blk_opt = if p15 == *cached_p15 {
            *cached_blk
        } else {
            let shard = &self.shards[shard_id_for_key(p15)];
            let b = shard.blocks.get(&p15);
            *cached_p15 = p15;
            *cached_blk = b;
            b
        };

        if let Some(blk) = blk_opt {
            return if blk.has_child(idx) {
                CastProbe::Leaf(TREE_DEPTH, blk.log_odds[idx as usize])
            } else {
                CastProbe::Unknown(TREE_DEPTH)
            };
        }

        // Depth-15 block doesn't exist: probe ONLY depths that actually contain pruned leaves!
        let shard = &self.shards[shard_id_for_key(p15)];
        let mut mask = shard.pruned_depth_mask | self.top_pruned_depth_mask;
        while mask != 0 {
            let d = (15 - mask.leading_zeros()) as u8;
            mask &= !(1u16 << d);
            if d == 0 {
                if !self.top_blocks.contains_key(&MortonKey::ROOT) {
                    return CastProbe::Leaf(0, self.root_log_odds);
                }
                return CastProbe::Unknown(15);
            }
            let anc = target.ancestor_at_depth(d);
            let parent = anc.parent_unchecked();
            let cidx = anc.child_index();
            let p_blk = if d > SHARD_DEPTH {
                shard.blocks.get(&parent)
            } else {
                self.top_blocks.get(&parent)
            };
            if let Some(blk) = p_blk {
                if blk.has_child(cidx) {
                    if !blk.is_internal(cidx) {
                        return CastProbe::Leaf(d, blk.log_odds[cidx as usize]);
                    }
                    // Internal node exists, so only the missing 2x2x2 depth-15 block is empty.
                    return CastProbe::Unknown(15);
                }
                // Parent exists and child slot `cidx` is absent: entire 2^(16-d) subtree is unknown!
                return CastProbe::Unknown(d);
            }
        }
        // Entire 2x2x2 depth-15 block is missing and no pruned ancestor exists.
        CastProbe::Unknown(15)
    }

    /// Iterates over all leaf nodes `(MortonKey, VoxelNode)` overlapping `[min_key, max_key]`,
    /// pruning entire non-overlapping octree subtrees top-down with zero heap allocations,
    /// LCA fast-entry, and branchless 8-child overlap/containment bitmasks.
    pub fn iter_leaves_bbx_keys(&self, min_key: OcTreeKey, max_key: OcTreeKey) -> BbxLeafIter<'_> {
        let mut iter = BbxLeafIter {
            storage: self,
            min_key,
            max_key,
            root_leaf: None,
            stack: [BbxFrame::EMPTY; 128],
            stack_len: 0,
            cur_parent: MortonKey::ROOT,
            cur_block: OctetBlock::empty(),
            cur_leaf_mask: 0,
        };

        if !self.root_exists
            || min_key.0[0] > max_key.0[0]
            || min_key.0[1] > max_key.0[1]
            || min_key.0[2] > max_key.0[2]
        {
            return iter;
        }
        if self.has_bbox
            && (max_key.0[0] < self.min_key.0[0]
                || min_key.0[0] > self.max_key.0[0]
                || max_key.0[1] < self.min_key.0[1]
                || min_key.0[1] > self.max_key.0[1]
                || max_key.0[2] < self.min_key.0[2]
                || min_key.0[2] > self.max_key.0[2])
        {
            return iter;
        }

        if !self.top_blocks.contains_key(&MortonKey::ROOT) {
            iter.root_leaf = Some((MortonKey::ROOT, VoxelNode::new_leaf(self.root_log_odds)));
            return iter;
        }

        // Compute Lowest Common Ancestor (LCA) depth of [min_key, max_key] in 3 instructions.
        let diff = (min_key.0[0] ^ max_key.0[0])
            | (min_key.0[1] ^ max_key.0[1])
            | (min_key.0[2] ^ max_key.0[2]);
        let lca_depth = diff.leading_zeros() as u8; // 0..=16

        // Walk single path from root down to LCA, catching pruned leaves or empty subtrees early.
        let mut cur_mk = MortonKey::ROOT;
        for d in 0..lca_depth {
            let Some(blk) = self.get_block(cur_mk) else {
                return iter;
            };
            let shift = (TREE_DEPTH - 1 - d) as u32;
            let cidx = (((min_key.0[0] >> shift) & 1)
                | (((min_key.0[1] >> shift) & 1) << 1)
                | (((min_key.0[2] >> shift) & 1) << 2)) as u8;
            if !blk.has_child(cidx) {
                return iter;
            }
            let child_mk = cur_mk.child(cidx);
            if !blk.is_internal(cidx) {
                iter.root_leaf = Some((child_mk, VoxelNode::new_leaf(blk.log_odds[cidx as usize])));
                return iter;
            }
            cur_mk = child_mk;
        }

        // lca_depth < 16 here (if lca_depth == 16, d == 15 hit !is_internal(cidx) and returned above).
        let span_shift = (TREE_DEPTH - lca_depth) as u32;
        let span_mask = if lca_depth == 0 {
            0u16
        } else {
            !((1u32 << span_shift) - 1) as u16
        };
        let lo_x = min_key.0[0] & span_mask;
        let lo_y = min_key.0[1] & span_mask;
        let lo_z = min_key.0[2] & span_mask;
        let hi_mask = ((1u32 << span_shift) - 1) as u16;
        let fully_inside = lo_x >= min_key.0[0]
            && (lo_x | hi_mask) <= max_key.0[0]
            && lo_y >= min_key.0[1]
            && (lo_y | hi_mask) <= max_key.0[1]
            && lo_z >= min_key.0[2]
            && (lo_z | hi_mask) <= max_key.0[2];
        let shard_id = if lca_depth >= SHARD_DEPTH {
            shard_id_for_key(cur_mk) as u8
        } else {
            u8::MAX
        };

        iter.stack[0] = BbxFrame {
            key: cur_mk,
            lo_x,
            lo_y,
            lo_z,
            fully_inside,
            shard_id,
        };
        iter.stack_len = 1;
        iter
    }

    /// Iterates over all leaf nodes `(MortonKey, VoxelNode)`.
    pub fn iter_leaves(&self) -> LeafIter<'_> {
        let root_leaf = if self.root_exists && !self.top_blocks.contains_key(&MortonKey::ROOT) {
            Some((MortonKey::ROOT, VoxelNode::new_leaf(self.root_log_odds)))
        } else {
            None
        };
        LeafIter {
            storage: self,
            root_leaf,
            phase: IterPhase::Top(self.top_blocks.iter()),
            cur_parent: MortonKey::ROOT,
            cur_block: OctetBlock::empty(),
            cur_mask: 0,
        }
    }
}

enum IterPhase<'a> {
    Top(hashbrown::hash_map::Iter<'a, MortonKey, OctetBlock>),
    Shard(usize, hashbrown::hash_map::Iter<'a, MortonKey, OctetBlock>),
    Done,
}

/// Zero-allocation iterator over all leaf nodes across `top_blocks` and all 64 shards.
pub struct LeafIter<'a> {
    storage: &'a MortonStorage,
    root_leaf: Option<(MortonKey, VoxelNode)>,
    phase: IterPhase<'a>,
    cur_parent: MortonKey,
    cur_block: OctetBlock,
    cur_mask: u8,
}

impl<'a> Iterator for LeafIter<'a> {
    type Item = (MortonKey, VoxelNode);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if let Some(rl) = self.root_leaf.take() {
            return Some(rl);
        }
        loop {
            if self.cur_mask != 0 {
                let i = self.cur_mask.trailing_zeros() as u8;
                self.cur_mask &= self.cur_mask - 1;
                return Some((
                    self.cur_parent.child(i),
                    VoxelNode::new_leaf(self.cur_block.log_odds[i as usize]),
                ));
            }
            match &mut self.phase {
                IterPhase::Top(it) => {
                    if let Some((&pk, &blk)) = it.next() {
                        let leaf_bits = blk.child_mask & !blk.internal_mask;
                        if leaf_bits != 0 {
                            self.cur_parent = pk;
                            self.cur_block = blk;
                            self.cur_mask = leaf_bits;
                        }
                    } else {
                        self.phase = IterPhase::Shard(0, self.storage.shards[0].blocks.iter());
                    }
                }
                IterPhase::Shard(idx, it) => {
                    if let Some((&pk, &blk)) = it.next() {
                        let leaf_bits = blk.child_mask & !blk.internal_mask;
                        if leaf_bits != 0 {
                            self.cur_parent = pk;
                            self.cur_block = blk;
                            self.cur_mask = leaf_bits;
                        }
                    } else {
                        let next_idx = *idx + 1;
                        if next_idx < NUM_SHARDS {
                            self.phase = IterPhase::Shard(
                                next_idx,
                                self.storage.shards[next_idx].blocks.iter(),
                            );
                        } else {
                            self.phase = IterPhase::Done;
                        }
                    }
                }
                IterPhase::Done => return None,
            }
        }
    }
}

/// Result of a cached raycast leaf probe in [`MortonStorage::probe_morton_leaf_cached`].
#[derive(Copy, Clone, Debug)]
pub(crate) enum CastProbe {
    /// Hit a leaf (depth `0..=16`) with uniform `log_odds` covering `2^(16-depth)` voxels.
    Leaf(u8, f32),
    /// Unknown space covering at least the `2^(16-depth)` aligned cube (`depth <= 16`).
    Unknown(u8),
}

#[derive(Copy, Clone)]
struct BbxFrame {
    key: MortonKey,
    lo_x: u16,
    lo_y: u16,
    lo_z: u16,
    fully_inside: bool,
    shard_id: u8,
}

impl BbxFrame {
    const EMPTY: Self = Self {
        key: MortonKey::ROOT,
        lo_x: 0,
        lo_y: 0,
        lo_z: 0,
        fully_inside: false,
        shard_id: u8::MAX,
    };
}

/// Zero-allocation hierarchical spatial-pruning iterator over leaf nodes overlapping `[min_key, max_key]`.
pub struct BbxLeafIter<'a> {
    storage: &'a MortonStorage,
    min_key: OcTreeKey,
    max_key: OcTreeKey,
    root_leaf: Option<(MortonKey, VoxelNode)>,
    stack: [BbxFrame; 128],
    stack_len: usize,
    cur_parent: MortonKey,
    cur_block: OctetBlock,
    cur_leaf_mask: u8,
}

impl<'a> Iterator for BbxLeafIter<'a> {
    type Item = (MortonKey, VoxelNode);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if let Some(rl) = self.root_leaf.take() {
            return Some(rl);
        }

        loop {
            if self.cur_leaf_mask != 0 {
                let i = self.cur_leaf_mask.trailing_zeros() as u8;
                self.cur_leaf_mask &= self.cur_leaf_mask - 1;
                return Some((
                    self.cur_parent.child(i),
                    VoxelNode::new_leaf(self.cur_block.log_odds[i as usize]),
                ));
            }

            if self.stack_len == 0 {
                return None;
            }
            self.stack_len -= 1;
            let frame = self.stack[self.stack_len];

            let blk_opt = if frame.shard_id < NUM_SHARDS as u8 {
                self.storage.shards[frame.shard_id as usize]
                    .blocks
                    .get(&frame.key)
            } else {
                self.storage.top_blocks.get(&frame.key)
            };
            let Some(&blk) = blk_opt else {
                continue;
            };

            let child_depth = frame.key.depth() + 1;

            if frame.fully_inside {
                let leaf_mask = blk.child_mask & !blk.internal_mask;
                let mut internal = blk.internal_mask;
                while internal != 0 {
                    let i = internal.trailing_zeros() as u8;
                    internal &= internal - 1;
                    let child_key = frame.key.child(i);
                    let shard_id = if frame.shard_id < NUM_SHARDS as u8 {
                        frame.shard_id
                    } else if child_depth >= SHARD_DEPTH {
                        shard_id_for_key(child_key) as u8
                    } else {
                        u8::MAX
                    };
                    self.stack[self.stack_len] = BbxFrame {
                        key: child_key,
                        lo_x: 0,
                        lo_y: 0,
                        lo_z: 0,
                        fully_inside: true,
                        shard_id,
                    };
                    self.stack_len += 1;
                }
                if leaf_mask != 0 {
                    self.cur_parent = frame.key;
                    self.cur_block = blk;
                    self.cur_leaf_mask = leaf_mask;
                }
                continue;
            }

            // Branchless 8-child overlap & full-containment bitmasks in O(1)!
            let shift = (TREE_DEPTH - child_depth) as u32;
            let child_span = 1u16 << shift;
            let span_max = child_span - 1;
            let mid_x = frame.lo_x.wrapping_add(child_span);
            let mid_y = frame.lo_y.wrapping_add(child_span);
            let mid_z = frame.lo_z.wrapping_add(child_span);

            let x_ov: u8 = (if self.min_key.0[0] < mid_x { 0x55 } else { 0 })
                | (if self.max_key.0[0] >= mid_x { 0xAA } else { 0 });
            let y_ov: u8 = (if self.min_key.0[1] < mid_y { 0x33 } else { 0 })
                | (if self.max_key.0[1] >= mid_y { 0xCC } else { 0 });
            let z_ov: u8 = (if self.min_key.0[2] < mid_z { 0x0F } else { 0 })
                | (if self.max_key.0[2] >= mid_z { 0xF0 } else { 0 });
            let overlap = x_ov & y_ov & z_ov;

            let leaf_mask = (blk.child_mask & !blk.internal_mask) & overlap;
            let mut internal = blk.internal_mask & overlap;

            if internal != 0 {
                let x_in: u8 =
                    (if frame.lo_x >= self.min_key.0[0] && (mid_x - 1) <= self.max_key.0[0] {
                        0x55
                    } else {
                        0
                    }) | (if mid_x >= self.min_key.0[0] && (mid_x | span_max) <= self.max_key.0[0] {
                        0xAA
                    } else {
                        0
                    });
                let y_in: u8 =
                    (if frame.lo_y >= self.min_key.0[1] && (mid_y - 1) <= self.max_key.0[1] {
                        0x33
                    } else {
                        0
                    }) | (if mid_y >= self.min_key.0[1] && (mid_y | span_max) <= self.max_key.0[1] {
                        0xCC
                    } else {
                        0
                    });
                let z_in: u8 =
                    (if frame.lo_z >= self.min_key.0[2] && (mid_z - 1) <= self.max_key.0[2] {
                        0x0F
                    } else {
                        0
                    }) | (if mid_z >= self.min_key.0[2] && (mid_z | span_max) <= self.max_key.0[2] {
                        0xF0
                    } else {
                        0
                    });
                let inside_mask = x_in & y_in & z_in;

                while internal != 0 {
                    let i = internal.trailing_zeros() as u8;
                    internal &= internal - 1;
                    let child_key = frame.key.child(i);
                    let shard_id = if frame.shard_id < NUM_SHARDS as u8 {
                        frame.shard_id
                    } else if child_depth >= SHARD_DEPTH {
                        shard_id_for_key(child_key) as u8
                    } else {
                        u8::MAX
                    };
                    self.stack[self.stack_len] = BbxFrame {
                        key: child_key,
                        lo_x: if (i & 1) != 0 { mid_x } else { frame.lo_x },
                        lo_y: if (i & 2) != 0 { mid_y } else { frame.lo_y },
                        lo_z: if (i & 4) != 0 { mid_z } else { frame.lo_z },
                        fully_inside: (inside_mask & (1u8 << i)) != 0,
                        shard_id,
                    };
                    self.stack_len += 1;
                }
            }

            if leaf_mask != 0 {
                self.cur_parent = frame.key;
                self.cur_block = blk;
                self.cur_leaf_mask = leaf_mask;
            }
        }
    }
}

#[cfg(test)]
impl MortonStorage {
    /// Exhaustively verifies every internal structural invariant of `MortonStorage`:
    /// - empty-tree consistency (`!root_exists` => zero blocks & zero pruned counts)
    /// - bitmask validity (`internal_mask & !child_mask == 0`, no empty blocks)
    /// - exact parent <-> child block bijection across `top_blocks` and all 64 shards
    /// - shard affinity (`shard_id_for_key(pk) == shard_idx` for every shard block)
    /// - exact `pruned_depth_counts` & `pruned_depth_mask` tracking across all depths `0..16`
    pub fn assert_structural_invariants(&self) {
        if !self.root_exists {
            assert!(
                self.top_blocks.is_empty(),
                "non-empty top_blocks when root_exists=false"
            );
            assert_eq!(self.top_pruned_depth_mask, 0);
            assert_eq!(self.top_pruned_depth_counts, [0; 12]);
            for (s, shard) in self.shards.iter().enumerate() {
                assert!(
                    shard.blocks.is_empty(),
                    "non-empty shard {s} when root_exists=false"
                );
                assert_eq!(shard.pruned_depth_mask, 0);
                assert_eq!(shard.pruned_depth_counts, [0; 16]);
            }
            return;
        }

        let mut expected_top_pruned = [0u32; 12];
        if !self.top_blocks.contains_key(&MortonKey::ROOT) {
            expected_top_pruned[0] = 1;
        }

        // Check every block in top_blocks
        for (&pk, blk) in &self.top_blocks {
            let pd = pk.depth();
            assert!(
                pd < SHARD_DEPTH,
                "top_blocks contains invalid parent depth {pd}"
            );
            assert!(blk.child_mask != 0, "empty block in top_blocks at {pk:?}");
            assert_eq!(
                blk.internal_mask & !blk.child_mask,
                0,
                "internal bit set without child bit at {pk:?}"
            );

            // Parent link check (if pk != ROOT)
            if pd > 0 {
                let gp = pk.parent_unchecked();
                let idx = pk.child_index();
                let pblk = self
                    .top_blocks
                    .get(&gp)
                    .expect("top_blocks child missing parent block");
                assert!(pblk.has_child(idx), "parent missing child bit for {pk:?}");
                assert!(
                    pblk.is_internal(idx),
                    "parent missing internal bit for {pk:?}"
                );
            }

            let cd = pd + 1;
            for i in 0..8u8 {
                if !blk.has_child(i) {
                    continue;
                }
                let child_mk = pk.child(i);
                let has_child_block = if cd < SHARD_DEPTH {
                    self.top_blocks.contains_key(&child_mk)
                } else {
                    self.shards[shard_id_for_key(child_mk)]
                        .blocks
                        .contains_key(&child_mk)
                };
                if blk.is_internal(i) {
                    assert!(
                        has_child_block,
                        "internal slot at {child_mk:?} missing child block"
                    );
                } else {
                    assert!(
                        !has_child_block,
                        "leaf slot at {child_mk:?} unexpectedly has child block"
                    );
                    expected_top_pruned[cd as usize] += 1;
                }
            }
        }

        assert_eq!(
            self.top_pruned_depth_counts, expected_top_pruned,
            "top_pruned_depth_counts drift"
        );
        let mut expected_top_mask = 0u16;
        for (d, &c) in expected_top_pruned.iter().enumerate() {
            if c > 0 {
                expected_top_mask |= 1u16 << d;
            }
        }
        assert_eq!(
            self.top_pruned_depth_mask, expected_top_mask,
            "top_pruned_depth_mask drift"
        );

        // Check every block across all 64 shards
        for (s, shard) in self.shards.iter().enumerate() {
            let mut expected_shard_pruned = [0u32; 16];
            for (&pk, blk) in &shard.blocks {
                let pd = pk.depth();
                assert!(
                    (SHARD_DEPTH..TREE_DEPTH).contains(&pd),
                    "shard {s} contains invalid parent depth {pd}"
                );
                assert_eq!(
                    shard_id_for_key(pk),
                    s,
                    "block {pk:?} stored in wrong shard {s}"
                );
                assert!(blk.child_mask != 0, "empty block in shard {s} at {pk:?}");
                assert_eq!(
                    blk.internal_mask & !blk.child_mask,
                    0,
                    "internal bit set without child bit in shard {s} at {pk:?}"
                );

                // Parent link check
                let gp = pk.parent_unchecked();
                let idx = pk.child_index();
                let pblk = if pd == SHARD_DEPTH {
                    self.top_blocks
                        .get(&gp)
                        .expect("shard root block missing depth-10 parent in top_blocks")
                } else {
                    shard
                        .blocks
                        .get(&gp)
                        .expect("shard block missing parent in same shard")
                };
                assert!(pblk.has_child(idx), "parent missing child bit for {pk:?}");
                assert!(
                    pblk.is_internal(idx),
                    "parent missing internal bit for {pk:?}"
                );

                let cd = pd + 1;
                for i in 0..8u8 {
                    if !blk.has_child(i) {
                        continue;
                    }
                    let child_mk = pk.child(i);
                    if cd == TREE_DEPTH {
                        assert!(
                            !blk.is_internal(i),
                            "depth-16 leaf cannot be marked internal at {child_mk:?}"
                        );
                    } else {
                        let has_child_block = shard.blocks.contains_key(&child_mk);
                        if blk.is_internal(i) {
                            assert!(
                                has_child_block,
                                "shard internal slot {child_mk:?} missing child block"
                            );
                        } else {
                            assert!(
                                !has_child_block,
                                "shard leaf slot {child_mk:?} unexpectedly has child block"
                            );
                            expected_shard_pruned[cd as usize] += 1;
                        }
                    }
                }
            }
            assert_eq!(
                shard.pruned_depth_counts, expected_shard_pruned,
                "shard {s} pruned_depth_counts drift"
            );
            let mut expected_smask = 0u16;
            for (d, &c) in expected_shard_pruned.iter().enumerate() {
                if c > 0 {
                    expected_smask |= 1u16 << d;
                }
            }
            assert_eq!(
                shard.pruned_depth_mask, expected_smask,
                "shard {s} pruned_depth_mask drift"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sibling_pruning_and_reexpansion() {
        let mut store = MortonStorage::new();
        for dx in 0..2u16 {
            for dy in 0..2u16 {
                for dz in 0..2u16 {
                    let k = OcTreeKey::new(32768 + dx, 32768 + dy, 32768 + dz);
                    store.update_node_delta(k, 0.85, -2.0, 3.5, false);
                }
            }
        }
        assert_eq!(store.num_leaf_nodes(), 1);
        let (found_key, found_node) = store
            .search(OcTreeKey::new(32769, 32769, 32769), 16)
            .unwrap();
        assert_eq!(found_key.depth(), 15);
        assert!((found_node.log_odds - 0.85).abs() < 1e-6);

        store.update_node_delta(OcTreeKey::new(32768, 32768, 32768), -0.40, -2.0, 3.5, false);
        assert_eq!(store.num_leaf_nodes(), 8);
        let (_, n0) = store
            .search(OcTreeKey::new(32768, 32768, 32768), 16)
            .unwrap();
        let (_, n1) = store
            .search(OcTreeKey::new(32769, 32769, 32769), 16)
            .unwrap();
        assert!((n0.log_odds - 0.45).abs() < 1e-6);
        assert!((n1.log_odds - 0.85).abs() < 1e-6);
    }
}
