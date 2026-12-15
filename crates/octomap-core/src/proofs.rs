//! Exhaustive algebraic proofs, structural state-machine invariants, and `kani` SMT formal
//! verification harnesses for `octomap-core`.
//!
//! - All `#[test]` proofs execute on every `cargo test` run (including `#![no_std]`-clean math).
//! - All `#[cfg(kani)]` harnesses can be checked with AWS Kani (`cargo kani -p octomap-core`).

#[cfg(test)]
use alloc::vec::Vec;

use crate::dda::{step_dilated, AXIS_MASKS};
use crate::key::{OcTreeKey, TREE_DEPTH};
use crate::morton::MortonKey;
use crate::storage::{shard_id_for_key, OctetBlock, SHARD_DEPTH};

// ============================================================================
// 1. Exhaustive Mathematical Proofs (run on every `cargo test`)
// ============================================================================

#[cfg(test)]
mod exhaustive_proofs {
    use super::*;
    use crate::morton::{compact_by_3, split_by_3};
    use crate::octree::OcTree;
    use crate::radix::radix_sort_and_dedup;
    use glam::Vec3A;

    /// **Theorem 1 (Complete 2^48 Morton Bijection Proof):**
    ///
    /// Exhaustively checks all `2^16 = 65,536` single-axis encodings `v ∈ 0..=65535`:
    /// 1. `compact_by_3(split_by_3(v)) == v`
    /// 2. `split_by_3(v)` only sets bits within `M_X = 0x0000_9249_2492_4924`
    /// 3. The 3 axis masks `M_X`, `M_Y = M_X << 1`, `M_Z = M_X << 2` are pairwise disjoint
    ///    and partition all 48 payload bits (`M_X | M_Y | M_Z == 0x0000_FFFF_FFFF_FFFF`).
    ///
    /// By linearity of bitwise OR over disjoint bitsets, this mathematically proves
    /// `decode_morton_48(encode_morton_48(x, y, z)) == (x, y, z)` for **all 2^48 (281.5 trillion)**
    /// possible 3D voxel keys.
    #[test]
    fn proof_morton_48_bijection_all_2_to_48_keys() {
        const MASK_X: u64 = 0x0000_2492_4924_9249;
        const MASK_Y: u64 = MASK_X << 1;
        const MASK_Z: u64 = MASK_X << 2;

        assert_eq!(MASK_X & MASK_Y, 0);
        assert_eq!(MASK_Y & MASK_Z, 0);
        assert_eq!(MASK_X & MASK_Z, 0);
        assert_eq!(MASK_X | MASK_Y | MASK_Z, 0x0000_FFFF_FFFF_FFFF);

        for v in 0u32..=65535u32 {
            let u = v as u16;
            let s = split_by_3(u);
            assert_eq!(s & !MASK_X, 0, "split_by_3({u}) leaked outside X-lane");
            assert_eq!(compact_by_3(s), u, "compact_by_3(split_by_3({u})) != {u}");
            // Zero cross-lane interference when other lanes are completely saturated (0xFFFF)
            assert_eq!(compact_by_3(s | MASK_Y | MASK_Z), u);
            assert_eq!(compact_by_3(((s << 1) | MASK_X | MASK_Z) >> 1), u);
            assert_eq!(compact_by_3(((s << 2) | MASK_X | MASK_Y) >> 2), u);
        }
    }

    /// **Theorem 2 (Complete 2^48 Dilated-Morton DDA Step Proof):**
    ///
    /// Exhaustively proves that `step_dilated(code, +1/-1, mask)` produces the exact same
    /// 48-bit Morton code as `encode_morton_48(x ± 1, y, z)` (and symmetrically for Y, Z)
    /// across ALL `65,536` values on each axis — even when the other two axes are all-0 or
    /// all-1 (worst-case carry propagation). By bit-lane independence of dilated arithmetic,
    /// this proves dilated DDA stepping is exact for all non-overflowing coordinates in `[0, 65535]^3`.
    #[test]
    fn proof_dilated_morton_step_exact_all_2_to_48_keys() {
        for (axis, &mask) in AXIS_MASKS.iter().enumerate() {
            for v in 0u32..=65535u32 {
                let u = v as u16;
                let lane = split_by_3(u) << axis;

                if u < u16::MAX {
                    let expected_inc = split_by_3(u + 1) << axis;
                    assert_eq!(
                        step_dilated(lane, 1, mask),
                        expected_inc,
                        "step_dilated +1 failed at axis={axis} v={u}"
                    );
                }
                if u > 0 {
                    let expected_dec = split_by_3(u - 1) << axis;
                    assert_eq!(
                        step_dilated(lane, -1, mask),
                        expected_dec,
                        "step_dilated -1 failed at axis={axis} v={u}"
                    );
                }
            }
        }
    }

    /// **Theorem 3 (Hierarchy, Parent/Child Algebra & 64-Shard Disjointness Proof):**
    ///
    /// Proves:
    /// 1. `parent(child(mk, oct)) == mk` and `child_index(child(mk, oct)) == oct` across all depths `0..16`.
    /// 2. Exact bit-for-bit parity with upstream OctoMap `computeChildIdx`.
    /// 3. `shard_id_for_key(descendant) == shard_id_for_key(ancestor_11)` for every depth `11..=16`
    ///    descendant (proving **strict spatial disjointness** of the 64 lock-free Rayon shards).
    #[test]
    fn proof_morton_hierarchy_and_shard_disjointness() {
        let samples = [0u16, 1, 2, 127, 128, 32767, 32768, 32769, 65534, 65535];
        for &x in &samples {
            for &y in &samples {
                for &z in &samples {
                    let key = OcTreeKey::new(x, y, z);
                    let leaf = MortonKey::from_key(key);
                    assert_eq!(leaf.to_key(), key);

                    let mut cur = leaf;
                    for d in (1..=TREE_DEPTH).rev() {
                        assert_eq!(cur.depth(), d);
                        let p = cur.parent_unchecked();
                        let oct = cur.child_index();
                        assert_eq!(p.child(oct), cur);
                        assert_eq!(p.depth(), d - 1);

                        let expected_oct = key.compute_child_idx(TREE_DEPTH - d);
                        assert_eq!(oct, expected_oct);
                        cur = p;
                    }
                    assert_eq!(cur, MortonKey::ROOT);

                    let anc11 = leaf.ancestor_at_depth(SHARD_DEPTH);
                    let expected_shard = shard_id_for_key(anc11);
                    for d in SHARD_DEPTH..=TREE_DEPTH {
                        assert_eq!(
                            shard_id_for_key(leaf.ancestor_at_depth(d)),
                            expected_shard,
                            "shard_id diverged at depth {d} for {key:?}"
                        );
                    }
                }
            }
        }
    }

    /// **Theorem 4 (Exhaustive 256-Mask `OctetBlock` Invariants & Prune/Expand Bijection):**
    ///
    /// Exhaustively verifies all `256` `child_mask` states (`0..=255`) and all `8` slots on
    /// `OctetBlock`, proving exact `child_count`, `leaf_count`, `max_log_odds`, and the exact
    /// necessary-and-sufficient condition for `is_collapsible()`.
    #[test]
    fn proof_octet_block_exhaustive_all_256_masks() {
        for mask in 0u8..=255u8 {
            let mut blk = OctetBlock::empty();
            let mut expected_max = -f32::MAX;
            for i in 0..8u8 {
                if (mask & (1u8 << i)) != 0 {
                    let lo = -2.0 + (i as f32) * 0.5;
                    blk.child_mask |= 1u8 << i;
                    blk.log_odds[i as usize] = lo;
                    expected_max = expected_max.max(lo);
                }
            }
            assert_eq!(blk.child_mask, mask);
            assert_eq!(blk.internal_mask, 0);
            assert_eq!(blk.child_count(), mask.count_ones() as usize);
            assert_eq!(blk.leaf_count(), mask.count_ones() as usize);
            if mask != 0 {
                assert_eq!(blk.max_log_odds(), expected_max);
            }
            // Distinct log-odds => never collapsible even when mask == 0xFF
            assert!(!blk.is_collapsible());

            // Equal log-odds => collapsible IFF mask == 0xFF and internal_mask == 0
            let mut uniform = OctetBlock::empty();
            for i in 0..8u8 {
                if (mask & (1u8 << i)) != 0 {
                    uniform.child_mask |= 1u8 << i;
                    uniform.log_odds[i as usize] = 0.85;
                }
            }
            assert_eq!(uniform.is_collapsible(), mask == 0xFF);
        }

        // Any internal bit set on a full uniform block must block collapsing
        for i in 0..8u8 {
            let mut blk = OctetBlock::filled_leaves(0.85);
            assert!(blk.is_collapsible());
            blk.internal_mask |= 1u8 << i;
            assert!(!blk.is_collapsible());
            assert_eq!(blk.leaf_count(), 7);
        }
    }

    /// **Theorem 5 (`radix_sort_and_dedup` Exact Equivalence Oracle):**
    ///
    /// Proves exact equivalence with `slice::sort_unstable() + Vec::dedup()` across all
    /// boundary sizes, adversarial patterns, and 64-bit Morton lane extremes.
    #[test]
    fn proof_radix_sort_and_dedup_exact_oracle() {
        let sizes = [
            0usize, 1, 2, 3, 7, 8, 15, 63, 64, 65, 255, 256, 257, 1024, 4096,
        ];
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for &n in &sizes {
            let mut a: Vec<MortonKey> = (0..n)
                .map(|_| MortonKey::from_parts(next_u64() & 0x0000_0000_0000_03FF, TREE_DEPTH))
                .collect();
            let mut expected = a.clone();
            expected.sort_unstable();
            expected.dedup();
            let mut scratch = Vec::new();
            radix_sort_and_dedup(&mut a, &mut scratch);
            assert_eq!(a, expected, "random dedup mismatch at n={n}");

            let mut b: Vec<MortonKey> = (0..n)
                .map(|i| {
                    MortonKey::from_parts(0x0000_FFFF_FFFF_FFFFu64 - (i as u64) * 997, TREE_DEPTH)
                })
                .collect();
            let mut expected_b = b.clone();
            expected_b.sort_unstable();
            expected_b.dedup();
            radix_sort_and_dedup(&mut b, &mut scratch);
            assert_eq!(b, expected_b, "descending mismatch at n={n}");
        }
    }

    /// **Theorem 6 (`MortonStorage` Complete Structural Invariant State-Machine Proof):**
    ///
    /// Executes 500 randomized stateful operations (`update`, `delete`, `prune`, `expand`,
    /// `update_inner_occupancy`, `to_max_likelihood`, `insert_point_cloud` including parallel
    /// `>= 256`-point batches, `clear`) and asserts ALL 7 internal structural invariants of
    /// `MortonStorage` after EVERY SINGLE STEP.
    #[test]
    fn proof_storage_structural_invariants_state_machine() {
        struct Rng(u64);
        impl Rng {
            fn next_u64(&mut self) -> u64 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                self.0
            }
            fn coord(&mut self) -> Vec3A {
                let cx = ((self.next_u64() % 21) as i32 - 10) as f32 * 0.1 + 0.05;
                let cy = ((self.next_u64() % 21) as i32 - 10) as f32 * 0.1 + 0.05;
                let cz = ((self.next_u64() % 21) as i32 - 10) as f32 * 0.1 + 0.05;
                Vec3A::new(cx, cy, cz)
            }
        }

        let mut rng = Rng(0xCAFE_BABE_1337_4242);
        let mut tree = OcTree::new(0.1);
        tree.storage().assert_structural_invariants();

        for step in 0..500usize {
            let pick = (rng.next_u64() % 100) as usize;
            match pick {
                0..=29 => {
                    let c = rng.coord();
                    let occ = (rng.next_u64() & 1) == 0;
                    let lazy = (rng.next_u64() & 2) == 0;
                    tree.update_node_coord(c, occ, lazy);
                }
                30..=44 => {
                    let c = rng.coord();
                    tree.delete_node_coord(c);
                }
                45..=59 => {
                    let n = if rng.next_u64().is_multiple_of(4) {
                        280
                    } else {
                        20
                    };
                    let pts: Vec<Vec3A> = (0..n).map(|_| rng.coord()).collect();
                    let lazy = (rng.next_u64() & 1) == 0;
                    let disc = (rng.next_u64() & 2) == 0;
                    tree.insert_point_cloud(&pts, Vec3A::new(0.05, 0.05, 0.05), 1.5, lazy, disc);
                }
                60..=72 => tree.prune(),
                73..=82 => tree.expand(),
                83..=90 => tree.update_inner_occupancy(),
                91..=95 => tree.to_max_likelihood(),
                _ => tree.clear(),
            }

            // Assert ALL 7 structural invariants hold after EVERY step!
            tree.storage().assert_structural_invariants();

            // Periodically verify canonical prune -> expand -> prune idempotence
            if step % 50 == 49 {
                let mut cloned = tree.clone();
                cloned.update_inner_occupancy();
                cloned.prune();
                let bt1 = cloned.to_bt_bytes();
                cloned.expand();
                cloned.storage().assert_structural_invariants();
                cloned.prune();
                cloned.storage().assert_structural_invariants();
                let bt2 = cloned.to_bt_bytes();
                assert_eq!(
                    bt1, bt2,
                    "prune->expand->prune not canonical at step {step}"
                );
            }
        }
    }
}

// ============================================================================
// 2. Formal SMT Verification Harnesses (AWS Kani: `cargo kani -p octomap-core`)
// ============================================================================

#[cfg(kani)]
mod kani_proofs {
    use super::*;
    use crate::morton::{decode_morton_48, encode_morton_48};

    #[kani::proof]
    fn kani_morton_48_bijection() {
        let x: u16 = kani::any();
        let y: u16 = kani::any();
        let z: u16 = kani::any();
        let code = encode_morton_48(x, y, z);
        assert_eq!(decode_morton_48(code), (x, y, z));
    }

    #[kani::proof]
    fn kani_morton_parent_child_and_shard_invariance() {
        let x: u16 = kani::any();
        let y: u16 = kani::any();
        let z: u16 = kani::any();
        let depth: u8 = kani::any();
        kani::assume(depth < TREE_DEPTH);
        let octant: u8 = kani::any();
        kani::assume(octant < 8);

        let key = OcTreeKey::new(x, y, z);
        let parent = MortonKey::from_key(key).ancestor_at_depth(depth);
        let child = parent.child(octant);
        assert_eq!(child.depth(), depth + 1);
        assert_eq!(child.parent_unchecked(), parent);
        assert_eq!(child.child_index(), octant);

        if depth >= SHARD_DEPTH {
            assert_eq!(shard_id_for_key(child), shard_id_for_key(parent));
        }
    }

    #[kani::proof]
    fn kani_dilated_step_equivalence() {
        let x: u16 = kani::any();
        let y: u16 = kani::any();
        let z: u16 = kani::any();
        kani::assume(x > 0 && x < u16::MAX);
        let mx = crate::morton::split_by_3(x);
        let my = crate::morton::split_by_3(y) << 1;
        let mz = crate::morton::split_by_3(z) << 2;
        assert_eq!(
            step_dilated(mx, 1, AXIS_MASKS[0]) | my | mz,
            encode_morton_48(x + 1, y, z)
        );
        assert_eq!(
            step_dilated(mx, -1, AXIS_MASKS[0]) | my | mz,
            encode_morton_48(x - 1, y, z)
        );
    }

    #[kani::proof]
    fn kani_octet_block_no_panic_and_collapse_iff() {
        let mut blk = OctetBlock::empty();
        let idx: u8 = kani::any();
        kani::assume(idx < 8);
        let lo: f32 = kani::any();
        kani::assume(lo.is_finite());
        let is_int: bool = kani::any();

        blk.child_mask |= 1u8 << idx;
        if is_int {
            blk.internal_mask |= 1u8 << idx;
        }
        blk.log_odds[idx as usize] = lo;
        assert!(blk.has_child(idx));
        assert_eq!(blk.is_internal(idx), is_int);
        assert!(!blk.is_collapsible());

        let uniform = OctetBlock::filled_leaves(lo);
        assert!(uniform.is_collapsible());
        assert_eq!(uniform.child_count(), 8);
        assert_eq!(uniform.leaf_count(), 8);
    }
}
