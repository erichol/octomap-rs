//! `ColorOcTree` — RGB-colored 3D probabilistic occupancy octree compatible with
//! upstream OctoMap 1.10 (`octomap::ColorOcTree`), backed by a sparse Morton RGB side-table
//! on top of the 64-way sharded `OctetBlock` engine.

use alloc::string::String;
use alloc::vec::Vec;
use bytemuck::{Pod, Zeroable};
use byteorder::{ByteOrder, LittleEndian};
use glam::{Mat4, Vec3A};
use hashbrown::{HashMap, HashSet};
use rustc_hash::FxBuildHasher;

#[cfg(feature = "std")]
use crate::io_bt::BtError;
use crate::io_ot::{format_ot_header, parse_ot_header, OtError};
use crate::key::{GridParams, OcTreeKey, TREE_DEPTH};
use crate::morton::MortonKey;
use crate::octree::{probability, OcTree};
use crate::storage::{shard_id_for_key, MortonMap, OctetBlock, VoxelNode, SHARD_DEPTH};

/// 24-bit RGB voxel color matching `octomap::ColorOcTreeNode::Color`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Pod, Zeroable)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Color {
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

impl Color {
    /// Upstream sentinel for an uncolored node (`(255, 255, 255)`).
    pub const UNSET: Self = Self {
        r: 255,
        g: 255,
        b: 255,
    };

    #[inline(always)]
    pub const fn new(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b }
    }

    #[inline(always)]
    pub const fn is_set(self) -> bool {
        self.r != 255 || self.g != 255 || self.b != 255
    }
}

impl Default for Color {
    #[inline(always)]
    fn default() -> Self {
        Self::UNSET
    }
}

/// Combined occupancy + color view of a node in [`ColorOcTree`].
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ColorVoxelNode {
    pub node: VoxelNode,
    pub color: Color,
}

/// RGB-colored 3D probabilistic occupancy octree compatible with upstream `octomap::ColorOcTree`.
#[derive(Clone, Debug)]
pub struct ColorOcTree {
    tree: OcTree,
    /// Sparse side-table storing only nodes whose color differs from `Color::UNSET` (`255,255,255`).
    colors: MortonMap<Color>,
}

impl ColorOcTree {
    pub fn new(resolution: f64) -> Self {
        Self {
            tree: OcTree::new(resolution),
            colors: HashMap::with_hasher(FxBuildHasher),
        }
    }

    pub fn with_capacity(resolution: f64, capacity: usize) -> Self {
        Self {
            tree: OcTree::with_capacity(resolution, capacity),
            colors: HashMap::with_hasher(FxBuildHasher),
        }
    }

    #[inline(always)]
    pub const fn octree(&self) -> &OcTree {
        &self.tree
    }

    /// Mutable access to the occupancy tree, meant for its settings (sensor model, bounding box,
    /// change detection). Voxels added or removed this way are not reflected in the colors.
    pub fn octree_mut(&mut self) -> &mut OcTree {
        &mut self.tree
    }

    #[inline(always)]
    pub const fn resolution(&self) -> f64 {
        self.tree.resolution()
    }

    #[inline(always)]
    pub const fn grid(&self) -> &GridParams {
        self.tree.grid()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tree.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.tree.is_empty()
    }

    #[inline]
    pub fn num_leaf_nodes(&self) -> usize {
        self.tree.num_leaf_nodes()
    }

    #[inline(always)]
    pub fn num_colored_nodes(&self) -> usize {
        self.colors.len()
    }

    pub fn memory_usage(&self) -> usize {
        self.tree.memory_usage()
            + self.colors.capacity()
                * (core::mem::size_of::<MortonKey>() + core::mem::size_of::<Color>() + 1)
    }

    pub fn clear(&mut self) {
        self.tree.clear();
        self.colors.clear();
    }

    #[inline(always)]
    pub const fn is_node_occupied(&self, node: &VoxelNode) -> bool {
        self.tree.is_node_occupied(node)
    }

    #[inline(always)]
    pub fn color_of(&self, mk: MortonKey) -> Color {
        self.colors.get(&mk).copied().unwrap_or(Color::UNSET)
    }

    #[inline(always)]
    fn write_color(&mut self, mk: MortonKey, color: Color) {
        if color.is_set() {
            self.colors.insert(mk, color);
        } else {
            self.colors.remove(&mk);
        }
    }

    #[inline]
    pub fn search(&self, coord: Vec3A) -> Option<ColorVoxelNode> {
        let key = self.tree.coord_to_key_checked(coord)?;
        self.search_key(key, TREE_DEPTH)
    }

    #[inline]
    pub fn search_key(&self, key: OcTreeKey, depth: u8) -> Option<ColorVoxelNode> {
        let (mk, node) = self.tree.search_key_with_morton(key, depth)?;
        Some(ColorVoxelNode {
            node,
            color: self.color_of(mk),
        })
    }

    // -------------------------------------------------------------------------
    // Occupancy & Color Updates
    // -------------------------------------------------------------------------

    pub fn update_node(
        &mut self,
        key: OcTreeKey,
        occupied: bool,
        lazy_eval: bool,
    ) -> ColorVoxelNode {
        let delta = if occupied {
            self.tree.prob_hit_log()
        } else {
            self.tree.prob_miss_log()
        };
        self.update_node_log_odds(key, delta, lazy_eval)
    }

    pub fn update_node_log_odds(
        &mut self,
        key: OcTreeKey,
        log_odds_update: f32,
        lazy_eval: bool,
    ) -> ColorVoxelNode {
        let leaf_mk = MortonKey::from_key(key);

        if !self.tree.storage.contains_key(leaf_mk) {
            if let Some((anc_mk, anc_node)) = self.tree.search_key_with_morton(key, TREE_DEPTH) {
                if anc_mk.depth() < TREE_DEPTH && !anc_node.has_children() {
                    let saturated = (log_odds_update >= 0.0
                        && anc_node.log_odds >= self.tree.clamping_thres_max)
                        || (log_odds_update <= 0.0
                            && anc_node.log_odds <= self.tree.clamping_thres_min);
                    if !saturated {
                        let anc_color = self.color_of(anc_mk);
                        if anc_color.is_set() {
                            self.propagate_color_along_expansion(anc_mk, anc_color, leaf_mk);
                        }
                    }
                }
            }
        }

        self.tree.update_node_log_odds(key, log_odds_update, true);

        if !lazy_eval {
            let mut cur = leaf_mk;
            while let Some(parent_mk) = cur.parent() {
                if !self.try_prune_color_block(parent_mk) {
                    self.rollup_occupancy_only(parent_mk);
                }
                cur = parent_mk;
            }
        }

        self.search_key(key, TREE_DEPTH).unwrap_or(ColorVoxelNode {
            node: VoxelNode::default(),
            color: Color::UNSET,
        })
    }

    pub fn update_node_coord(
        &mut self,
        coord: Vec3A,
        occupied: bool,
        lazy_eval: bool,
    ) -> Option<ColorVoxelNode> {
        let key = self.tree.coord_to_key_checked(coord)?;
        Some(self.update_node(key, occupied, lazy_eval))
    }

    pub fn set_node_value(
        &mut self,
        key: OcTreeKey,
        log_odds_value: f32,
        lazy_eval: bool,
    ) -> ColorVoxelNode {
        let leaf_mk = MortonKey::from_key(key);
        if !self.tree.storage.contains_key(leaf_mk) {
            if let Some((anc_mk, anc_node)) = self.tree.search_key_with_morton(key, TREE_DEPTH) {
                if anc_mk.depth() < TREE_DEPTH && !anc_node.has_children() {
                    let anc_color = self.color_of(anc_mk);
                    if anc_color.is_set() {
                        self.propagate_color_along_expansion(anc_mk, anc_color, leaf_mk);
                    }
                }
            }
        }

        self.tree.set_node_value(key, log_odds_value, true);

        if !lazy_eval {
            let mut cur = leaf_mk;
            while let Some(parent_mk) = cur.parent() {
                if !self.try_prune_color_block(parent_mk) {
                    self.rollup_occupancy_only(parent_mk);
                }
                cur = parent_mk;
            }
        }

        self.search_key(key, TREE_DEPTH).unwrap_or(ColorVoxelNode {
            node: VoxelNode::default(),
            color: Color::UNSET,
        })
    }

    pub fn set_node_color(
        &mut self,
        key: OcTreeKey,
        r: u8,
        g: u8,
        b: u8,
    ) -> Option<ColorVoxelNode> {
        let (mk, node) = self.tree.search_key_with_morton(key, TREE_DEPTH)?;
        let c = Color::new(r, g, b);
        self.write_color(mk, c);
        Some(ColorVoxelNode { node, color: c })
    }

    pub fn set_node_color_coord(
        &mut self,
        coord: Vec3A,
        r: u8,
        g: u8,
        b: u8,
    ) -> Option<ColorVoxelNode> {
        let key = self.tree.coord_to_key_checked(coord)?;
        self.set_node_color(key, r, g, b)
    }

    pub fn average_node_color(
        &mut self,
        key: OcTreeKey,
        r: u8,
        g: u8,
        b: u8,
    ) -> Option<ColorVoxelNode> {
        let (mk, node) = self.tree.search_key_with_morton(key, TREE_DEPTH)?;
        let prev = self.color_of(mk);
        let next = if prev.is_set() {
            Color::new(
                ((prev.r as u16 + r as u16) / 2) as u8,
                ((prev.g as u16 + g as u16) / 2) as u8,
                ((prev.b as u16 + b as u16) / 2) as u8,
            )
        } else {
            Color::new(r, g, b)
        };
        self.write_color(mk, next);
        Some(ColorVoxelNode { node, color: next })
    }

    pub fn average_node_color_coord(
        &mut self,
        coord: Vec3A,
        r: u8,
        g: u8,
        b: u8,
    ) -> Option<ColorVoxelNode> {
        let key = self.tree.coord_to_key_checked(coord)?;
        self.average_node_color(key, r, g, b)
    }

    pub fn integrate_node_color(
        &mut self,
        key: OcTreeKey,
        r: u8,
        g: u8,
        b: u8,
    ) -> Option<ColorVoxelNode> {
        let (mk, node) = self.tree.search_key_with_morton(key, TREE_DEPTH)?;
        let prev = self.color_of(mk);
        let next = if prev.is_set() {
            let node_prob = probability(node.log_odds as f64);
            let w_new = 0.99 - node_prob;
            let new_r = ((prev.r as f64) * node_prob + (r as f64) * w_new) as u8;
            let new_g = ((prev.g as f64) * node_prob + (g as f64) * w_new) as u8;
            let new_b = ((prev.b as f64) * node_prob + (b as f64) * w_new) as u8;
            Color::new(new_r, new_g, new_b)
        } else {
            Color::new(r, g, b)
        };
        self.write_color(mk, next);
        Some(ColorVoxelNode { node, color: next })
    }

    pub fn integrate_node_color_coord(
        &mut self,
        coord: Vec3A,
        r: u8,
        g: u8,
        b: u8,
    ) -> Option<ColorVoxelNode> {
        let key = self.tree.coord_to_key_checked(coord)?;
        self.integrate_node_color(key, r, g, b)
    }

    pub fn insert_point_cloud(
        &mut self,
        points: &[Vec3A],
        sensor_origin: Vec3A,
        max_range: f64,
        lazy_eval: bool,
        discretize: bool,
    ) {
        self.tree
            .insert_point_cloud(points, sensor_origin, max_range, lazy_eval, discretize);
        self.gc_orphan_colors();
    }

    pub fn insert_colored_point_cloud(
        &mut self,
        points: &[Vec3A],
        colors: &[Color],
        sensor_origin: Vec3A,
        max_range: f64,
        lazy_eval: bool,
        discretize: bool,
    ) {
        assert_eq!(
            points.len(),
            colors.len(),
            "points and colors slices must have identical length"
        );
        self.tree
            .insert_point_cloud(points, sensor_origin, max_range, true, discretize);

        let use_max = max_range >= 0.0;
        for (&p, &c) in points.iter().zip(colors.iter()) {
            if use_max {
                let diff = p - sensor_origin;
                let dist = libm::sqrt((diff.x * diff.x + diff.y * diff.y + diff.z * diff.z) as f64);
                if dist > max_range {
                    continue;
                }
            }
            if let Some(k) = self.tree.coord_to_key_checked(p) {
                self.integrate_node_color(k, c.r, c.g, c.b);
            }
        }

        if !lazy_eval {
            self.prune();
            self.update_inner_occupancy();
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn insert_colored_point_cloud_with_transform(
        &mut self,
        points: &[Vec3A],
        colors: &[Color],
        sensor_origin: Vec3A,
        frame_transform: Mat4,
        max_range: f64,
        lazy_eval: bool,
        discretize: bool,
    ) {
        assert_eq!(points.len(), colors.len());
        let world_origin = frame_transform.transform_point3a(sensor_origin);
        let transformed: Vec<Vec3A> = points
            .iter()
            .map(|&p| frame_transform.transform_point3a(p))
            .collect();
        self.insert_colored_point_cloud(
            &transformed,
            colors,
            world_origin,
            max_range,
            lazy_eval,
            discretize,
        );
    }

    #[inline]
    pub fn cast_ray(
        &self,
        origin: Vec3A,
        direction: Vec3A,
        ignore_unknown: bool,
        max_range: f64,
    ) -> Option<Vec3A> {
        self.tree
            .cast_ray(origin, direction, ignore_unknown, max_range)
    }

    // -------------------------------------------------------------------------
    // Color-Aware Maintenance (Prune, Expand, UpdateInnerOccupancy)
    // -------------------------------------------------------------------------

    /// Losslessly prunes octets with identical occupancy log-odds (ignoring color differences,
    /// averaging child colors into the parent, matching upstream `ColorOcTree::pruneNode`).
    ///
    /// Runs in parallel across all 64 shards for uncolored free-space blocks (the vast majority
    /// of nodes), and performs exact color-averaging pruning for colored blocks.
    pub fn prune(&mut self) {
        if self.tree.is_empty() {
            return;
        }
        // Fast path: if no colors have been set yet, delegate directly to parallel `OcTree::prune`!
        if self.colors.is_empty() {
            self.tree.prune();
            return;
        }

        // Collect all ancestor blocks of colored nodes (usually <15% of the tree).
        let mut colored_ancestors: hashbrown::HashSet<MortonKey, FxBuildHasher> =
            HashSet::with_hasher(FxBuildHasher);
        for &mk in self.colors.keys() {
            let mut cur = mk;
            while let Some(p) = cur.parent() {
                if !colored_ancestors.insert(p) {
                    break;
                }
                cur = p;
            }
        }

        // Parallel pass over all 64 shards: prune ONLY pure-uncolored blocks (guaranteed unset color
        // -> zero color-table contention and 100% identical to `ColorOcTree::pruneNode`!).
        let prune_uncolored_in_shard =
            |shard: &mut crate::storage::Shard| -> Vec<(MortonKey, f32)> {
                let mut levels: [Vec<MortonKey>; 5] = Default::default();
                for (&k, b) in shard.blocks.iter() {
                    if b.child_mask == 0xFF && !colored_ancestors.contains(&k) {
                        levels[k.depth() as usize - SHARD_DEPTH as usize].push(k);
                    }
                }
                let mut collapsed_d11 = Vec::new();
                for rel_d in (0..5).rev() {
                    let parent_depth = SHARD_DEPTH + rel_d as u8;
                    let child_depth = parent_depth + 1;
                    let mut num_pruned = 0usize;
                    for &parent_mk in &levels[rel_d] {
                        let Some(&blk) = shard.blocks.get(&parent_mk) else {
                            continue;
                        };
                        if !blk.is_collapsible() {
                            continue;
                        }
                        let val = blk.log_odds[0];
                        shard.blocks.remove(&parent_mk);
                        if child_depth < TREE_DEPTH {
                            for _ in 0..8 {
                                shard.adjust_pruned(child_depth, true, false);
                            }
                        }
                        num_pruned += 1;
                        if parent_depth == SHARD_DEPTH {
                            collapsed_d11.push((parent_mk, val));
                        } else {
                            let gp = parent_mk.parent_unchecked();
                            let idx = parent_mk.child_index();
                            if let Some(gp_blk) = shard.blocks.get_mut(&gp) {
                                gp_blk.internal_mask &= !(1u8 << idx);
                                gp_blk.log_odds[idx as usize] = val;
                            }
                            shard.adjust_pruned(parent_depth, false, true);
                        }
                    }
                    if num_pruned == 0 {
                        break;
                    }
                }
                collapsed_d11
            };

        #[cfg(feature = "rayon")]
        let d11_lists: Vec<Vec<(MortonKey, f32)>> = {
            use rayon::prelude::*;
            self.tree
                .storage
                .shards
                .par_iter_mut()
                .map(prune_uncolored_in_shard)
                .collect()
        };

        #[cfg(not(feature = "rayon"))]
        let d11_lists: Vec<Vec<(MortonKey, f32)>> = self
            .tree
            .storage
            .shards
            .iter_mut()
            .map(prune_uncolored_in_shard)
            .collect();

        for list in d11_lists {
            for (anc11, val) in list {
                let p10 = anc11.parent_unchecked();
                let idx = anc11.child_index();
                if let Some(blk) = self.tree.storage.top_blocks.get_mut(&p10) {
                    blk.internal_mask &= !(1u8 << idx);
                    blk.log_odds[idx as usize] = val;
                }
                self.tree
                    .storage
                    .adjust_top_pruned(SHARD_DEPTH, false, true);
            }
        }

        // Finally prune the small set of colored-ancestor blocks + top_blocks bottom-up with exact color averaging.
        let mut levels: [Vec<MortonKey>; TREE_DEPTH as usize] = Default::default();
        for &k in &colored_ancestors {
            let d = k.depth() as usize;
            if d > 0 && d < TREE_DEPTH as usize {
                levels[d].push(k);
            }
        }
        for (&k, b) in self.tree.storage.top_blocks.iter() {
            let d = k.depth() as usize;
            if d > 0 && b.child_mask == 0xFF && !colored_ancestors.contains(&k) {
                levels[d].push(k);
            }
        }

        for d in (1..TREE_DEPTH as usize).rev() {
            for &parent_mk in &levels[d] {
                self.try_prune_color_block(parent_mk);
            }
        }
    }

    /// Expands all pruned leaves down to depth `16`, copying parent color to all children.
    pub fn expand(&mut self) {
        if self.tree.is_empty() {
            return;
        }
        // Snapshot colored pruned leaves before expanding, then copy colors down each expanded subtree.
        let colored_pruned: Vec<(MortonKey, Color)> = self
            .colors
            .iter()
            .filter_map(|(&mk, &col)| {
                if mk.depth() < TREE_DEPTH
                    && col.is_set()
                    && self.tree.storage.get_block(mk).is_none()
                    && self.tree.storage.contains_key(mk)
                {
                    Some((mk, col))
                } else {
                    None
                }
            })
            .collect();

        self.tree.expand();

        for (root_mk, col) in colored_pruned {
            let mut stack = alloc::vec![root_mk];
            while let Some(cur) = stack.pop() {
                if cur.depth() < TREE_DEPTH {
                    for c in 0..8u8 {
                        let ck = cur.child(c);
                        self.colors.insert(ck, col);
                        stack.push(ck);
                    }
                }
            }
        }
    }

    /// Recomputes both `max(child.log_odds)` and average child RGB color bottom-up
    /// (exact match to upstream `ColorOcTree::updateInnerOccupancy`).
    pub fn update_inner_occupancy(&mut self) {
        if self.tree.is_empty() {
            return;
        }
        // First run fast parallel occupancy rollup across all 64 shards + top tree!
        self.tree.update_inner_occupancy();

        if self.colors.is_empty() {
            return;
        }

        // Propagate average child colors bottom-up ONLY along ancestors of colored nodes!
        let mut dirty_curr: Vec<MortonKey> = Vec::new();
        for (&mk, _) in self.colors.iter() {
            if let Some(p) = mk.parent() {
                dirty_curr.push(p);
            }
        }
        // Also collect any internal blocks at depths 0..16 that currently have colors or colored children.
        let mut by_depth: [Vec<MortonKey>; TREE_DEPTH as usize] = Default::default();
        for pk in dirty_curr {
            by_depth[pk.depth() as usize].push(pk);
        }

        for d in (0..TREE_DEPTH as usize).rev() {
            if by_depth[d].is_empty() {
                continue;
            }
            by_depth[d].sort_unstable();
            by_depth[d].dedup();

            let count = by_depth[d].len();
            for i in 0..count {
                let parent_mk = by_depth[d][i];
                let Some(blk) = self.tree.storage.get_block(parent_mk) else {
                    continue;
                };
                let mut mr = 0u32;
                let mut mg = 0u32;
                let mut mb = 0u32;
                let mut colored = 0u32;

                let mut m = blk.child_mask;
                while m != 0 {
                    let ci = m.trailing_zeros() as u8;
                    m &= m - 1;
                    let col = self.color_of(parent_mk.child(ci));
                    if col.is_set() {
                        mr += col.r as u32;
                        mg += col.g as u32;
                        mb += col.b as u32;
                        colored += 1;
                    }
                }

                let avg_color = match core::num::NonZeroU32::new(colored) {
                    Some(c) => Color::new((mr / c) as u8, (mg / c) as u8, (mb / c) as u8),
                    None => Color::UNSET,
                };
                self.write_color(parent_mk, avg_color);

                if d > 0 {
                    by_depth[d - 1].push(parent_mk.parent_unchecked());
                }
            }
        }
    }

    pub fn to_max_likelihood(&mut self) {
        self.tree.to_max_likelihood();
    }

    pub fn iter_leaves(&self) -> impl Iterator<Item = (MortonKey, ColorVoxelNode)> + '_ {
        self.tree.iter_leaves().map(|(mk, node)| {
            (
                mk,
                ColorVoxelNode {
                    node,
                    color: self.color_of(mk),
                },
            )
        })
    }

    // -------------------------------------------------------------------------
    // Internal Color Helpers
    // -------------------------------------------------------------------------

    fn propagate_color_along_expansion(
        &mut self,
        anc_mk: MortonKey,
        anc_color: Color,
        target_mk: MortonKey,
    ) {
        let mut cur = anc_mk;
        for d in anc_mk.depth()..target_mk.depth() {
            for c in 0..8u8 {
                self.colors.insert(cur.child(c), anc_color);
            }
            cur = target_mk.ancestor_at_depth(d + 1);
        }
    }

    fn rollup_occupancy_only(&mut self, parent_mk: MortonKey) {
        let Some(blk) = self.tree.storage.get_block(parent_mk) else {
            return;
        };
        let max_lo = blk.max_log_odds();
        if parent_mk.is_root() {
            self.tree.storage.root_log_odds = max_lo;
        } else {
            let gp = parent_mk.parent_unchecked();
            let idx = parent_mk.child_index();
            if let Some(gp_blk) = self.tree.storage.get_block_mut(gp) {
                gp_blk.log_odds[idx as usize] = max_lo;
            }
        }
    }

    /// Exact port of `ColorOcTree::pruneNode` on `OctetBlock`: collapses if all 8 children are
    /// leaves with equal `log_odds`, copying child 0's color and averaging colored children if
    /// child 0 is colored.
    fn try_prune_color_block(&mut self, parent_mk: MortonKey) -> bool {
        let Some(&blk) = self.tree.storage.get_block(parent_mk) else {
            return false;
        };
        if !blk.is_collapsible() {
            return false;
        }
        let val = blk.log_odds[0];
        let parent_depth = parent_mk.depth();
        let child_depth = parent_depth + 1;

        let c0_color = self.color_of(parent_mk.child(0));
        let final_color = if c0_color.is_set() {
            let mut mr = 0u32;
            let mut mg = 0u32;
            let mut mb = 0u32;
            let mut count = 0u32;
            for i in 0..8u8 {
                let col = self.color_of(parent_mk.child(i));
                if col.is_set() {
                    mr += col.r as u32;
                    mg += col.g as u32;
                    mb += col.b as u32;
                    count += 1;
                }
            }
            match core::num::NonZeroU32::new(count) {
                Some(c) => Color::new((mr / c) as u8, (mg / c) as u8, (mb / c) as u8),
                None => Color::UNSET,
            }
        } else {
            Color::UNSET
        };

        self.tree.storage.remove_block(parent_mk);
        for i in 0..8u8 {
            self.colors.remove(&parent_mk.child(i));
        }

        if child_depth < TREE_DEPTH {
            if child_depth <= SHARD_DEPTH {
                for _ in 0..8 {
                    self.tree
                        .storage
                        .adjust_top_pruned(child_depth, true, false);
                }
            } else {
                let shard = &mut self.tree.storage.shards[shard_id_for_key(parent_mk)];
                for _ in 0..8 {
                    shard.adjust_pruned(child_depth, true, false);
                }
            }
        }

        if parent_depth == 0 {
            self.tree.storage.root_log_odds = val;
            self.tree.storage.adjust_top_pruned(0, false, true);
        } else {
            let gp = parent_mk.parent_unchecked();
            let idx = parent_mk.child_index();
            if let Some(gp_blk) = self.tree.storage.get_block_mut(gp) {
                gp_blk.internal_mask &= !(1u8 << idx);
                gp_blk.log_odds[idx as usize] = val;
            }
            if parent_depth <= SHARD_DEPTH {
                self.tree
                    .storage
                    .adjust_top_pruned(parent_depth, false, true);
            } else {
                self.tree.storage.shards[shard_id_for_key(gp)].adjust_pruned(
                    parent_depth,
                    false,
                    true,
                );
            }
        }

        self.write_color(parent_mk, final_color);
        true
    }

    fn gc_orphan_colors(&mut self) {
        if !self.colors.is_empty() {
            let storage = &self.tree.storage;
            self.colors.retain(|&k, _| storage.contains_key(k));
        }
    }

    // -------------------------------------------------------------------------
    // `.ot` (Full-Probability + RGB) & `.bt` (Binary Occupancy) Serialization
    // -------------------------------------------------------------------------

    pub fn to_ot_bytes(&self) -> Vec<u8> {
        let size = self.len();
        let mut out = Vec::with_capacity(128 + size * 8);
        let header = format_ot_header("ColorOcTree", size, self.resolution());
        out.extend_from_slice(header.as_bytes());

        if self.tree.storage.root_exists {
            self.write_color_ot_node(MortonKey::ROOT, self.tree.storage.root_log_odds, &mut out);
        }
        out
    }

    fn write_color_ot_node(&self, key: MortonKey, log_odds: f32, out: &mut Vec<u8>) {
        let col = self.color_of(key);
        out.extend_from_slice(&log_odds.to_le_bytes());
        out.push(col.r);
        out.push(col.g);
        out.push(col.b);

        let Some(blk) = self.tree.storage.get_block(key) else {
            out.push(0);
            return;
        };

        out.push(blk.child_mask);

        let mut m = blk.child_mask;
        while m != 0 {
            let i = m.trailing_zeros() as u8;
            m &= m - 1;
            let ck = key.child(i);
            let child_lo = blk.log_odds[i as usize];
            if blk.is_internal(i) {
                self.write_color_ot_node(ck, child_lo, out);
            } else {
                let cc = self.color_of(ck);
                out.extend_from_slice(&child_lo.to_le_bytes());
                out.push(cc.r);
                out.push(cc.g);
                out.push(cc.b);
                out.push(0);
            }
        }
    }

    pub fn from_ot_bytes(data: &[u8]) -> Result<Self, OtError> {
        let hdr = parse_ot_header(data)?;
        if hdr.id != "ColorOcTree" {
            return Err(OtError::TreeTypeMismatch {
                expected: String::from("ColorOcTree"),
                actual: String::from(hdr.id),
            });
        }

        // Guard against untrusted headers claiming huge `size` on a tiny payload (OOM DoS).
        // Every `.ot` ColorOcTree node occupies exactly 8 bytes (f32 + [u8; 3] + u8).
        if hdr.size > hdr.body.len() / 8 {
            return Err(OtError::UnexpectedEof);
        }

        let mut tree = Self::with_capacity(hdr.resolution, hdr.size);
        if hdr.size > 0 {
            let mut cursor = 0usize;
            let (root_lo, has_kids) =
                tree.read_color_ot_node(MortonKey::ROOT, hdr.body, &mut cursor)?;
            tree.tree.storage.root_exists = true;
            tree.tree.storage.root_log_odds = root_lo;
            if !has_kids {
                tree.tree.storage.adjust_top_pruned(0, false, true);
                tree.tree.storage.expand_bbox_for_morton(MortonKey::ROOT);
            }
        }

        let actual = tree.len();
        if actual != hdr.size {
            return Err(OtError::SizeMismatch {
                expected: hdr.size,
                actual,
            });
        }

        Ok(tree)
    }

    fn read_color_ot_node(
        &mut self,
        key: MortonKey,
        body: &[u8],
        cursor: &mut usize,
    ) -> Result<(f32, bool), OtError> {
        if *cursor + 8 > body.len() {
            return Err(OtError::UnexpectedEof);
        }
        let log_odds = LittleEndian::read_f32(&body[*cursor..*cursor + 4]);
        let col = Color::new(body[*cursor + 4], body[*cursor + 5], body[*cursor + 6]);
        let child_mask = body[*cursor + 7];
        *cursor += 8;

        let depth = key.depth();
        if depth >= TREE_DEPTH && child_mask != 0 {
            return Err(OtError::MaxDepthExceeded);
        }

        if col.is_set() {
            self.colors.insert(key, col);
        }

        if child_mask == 0 {
            return Ok((log_odds, false));
        }

        let mut blk = OctetBlock::empty();
        blk.child_mask = child_mask;
        let child_depth = depth + 1;

        let mut m = child_mask;
        while m != 0 {
            let i = m.trailing_zeros() as u8;
            m &= m - 1;
            let ck = key.child(i);
            let (child_lo, child_has_kids) = self.read_color_ot_node(ck, body, cursor)?;
            blk.log_odds[i as usize] = child_lo;
            if child_has_kids {
                blk.internal_mask |= 1u8 << i;
            } else {
                self.tree.storage.expand_bbox_for_morton(ck);
                if child_depth < TREE_DEPTH {
                    if child_depth <= SHARD_DEPTH {
                        self.tree
                            .storage
                            .adjust_top_pruned(child_depth, false, true);
                    } else {
                        self.tree.storage.shards[shard_id_for_key(key)].adjust_pruned(
                            child_depth,
                            false,
                            true,
                        );
                    }
                }
            }
        }

        self.tree.storage.insert_block(key, blk);
        Ok((log_odds, true))
    }

    pub fn to_bt_bytes(&mut self) -> Vec<u8> {
        self.to_max_likelihood();
        self.prune();
        self.tree.to_bt_bytes_const()
    }

    #[cfg(feature = "std")]
    pub fn write_ot_file<P: AsRef<std::path::Path>>(&self, path: P) -> Result<(), OtError> {
        let bytes = self.to_ot_bytes();
        std::fs::write(path, bytes)?;
        Ok(())
    }

    #[cfg(feature = "std")]
    pub fn read_ot_file<P: AsRef<std::path::Path>>(path: P) -> Result<Self, OtError> {
        let bytes = std::fs::read(path)?;
        Self::from_ot_bytes(&bytes)
    }

    #[cfg(feature = "std")]
    pub fn write_bt_file<P: AsRef<std::path::Path>>(&mut self, path: P) -> Result<(), BtError> {
        let bytes = self.to_bt_bytes();
        std::fs::write(path, bytes)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_color_octree_integrate_average_and_ot_roundtrip() {
        let mut tree = ColorOcTree::new(0.1);
        let p = Vec3A::new(0.55, 0.25, 0.15);
        tree.update_node_coord(p, true, false);
        tree.set_node_color_coord(p, 200, 100, 50);
        let avg = tree.average_node_color_coord(p, 100, 200, 150).unwrap();
        assert_eq!(avg.color, Color::new(150, 150, 100));

        tree.update_inner_occupancy();
        let bytes = tree.to_ot_bytes();
        let parsed = ColorOcTree::from_ot_bytes(&bytes).unwrap();
        assert_eq!(parsed.len(), tree.len());
        assert_eq!(parsed.search(p).unwrap().color, Color::new(150, 150, 100));
        assert_eq!(bytes, parsed.to_ot_bytes());
    }
}
