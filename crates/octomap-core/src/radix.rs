//! Branchless 8-bit LSD radix sort for [`MortonKey`] slices (`#![no_std]` + `alloc`).
//!
//! Automatically inspects bit variance across the input slice and skips constant upper bytes,
//! turning typical 3D spatial Morton sorting into a linear 2–4 pass $O(N)$ operation with zero
//! comparison branch mispredictions.

use alloc::vec::Vec;

use crate::morton::MortonKey;

/// Minimum length below which `sort_unstable` beats radix-sort histogram setup.
const RADIX_THRESHOLD: usize = 512;

/// Sorts `keys` in ascending order using an adaptive 8-bit LSD radix sort (reusing `scratch`
/// to avoid allocations across calls), then deduplicates in place.
#[inline]
pub fn radix_sort_and_dedup(keys: &mut Vec<MortonKey>, scratch: &mut Vec<MortonKey>) {
    radix_sort_morton(keys, scratch);
    keys.dedup();
}

/// Sorts `keys` in ascending order using an adaptive 8-bit LSD radix sort.
pub fn radix_sort_morton(keys: &mut [MortonKey], scratch: &mut Vec<MortonKey>) {
    let n = keys.len();
    if n < RADIX_THRESHOLD {
        keys.sort_unstable();
        return;
    }

    // Determine which of the 6 payload bytes (48-bit Morton payload) actually vary.
    // Bits 48..64 hold the constant leaf depth tag (16) during Phase 1/2, so checking all
    // 8 bytes via XOR diff automatically skips constant upper bytes in 1 linear scan!
    let first = keys[0].0;
    let mut diff_mask = 0u64;
    for &k in &keys[1..] {
        diff_mask |= k.0 ^ first;
    }
    if diff_mask == 0 {
        return;
    }

    // Collect active byte shifts (0, 8, 16, ..., 56) that have at least one varying bit.
    let mut active_shifts = [0u32; 8];
    let mut num_passes = 0usize;
    for byte_idx in 0..8u32 {
        let shift = byte_idx * 8;
        if ((diff_mask >> shift) & 0xFF) != 0 {
            active_shifts[num_passes] = shift;
            num_passes += 1;
        }
    }

    // Build all active histograms in a SINGLE pass over `keys` (reduces DRAM traffic!).
    let mut histograms = [[0u32; 256]; 8];
    for &k in keys.iter() {
        let v = k.0;
        for p in 0..num_passes {
            let b = ((v >> active_shifts[p]) & 0xFF) as usize;
            histograms[p][b] += 1;
        }
    }

    // Convert counts into exclusive prefix offsets.
    for hist in histograms.iter_mut().take(num_passes) {
        let mut sum = 0u32;
        for slot in hist.iter_mut() {
            let c = *slot;
            *slot = sum;
            sum += c;
        }
    }

    scratch.resize(n, MortonKey(0));

    let mut src_is_keys = true;
    for p in 0..num_passes {
        let shift = active_shifts[p];
        let offsets = &mut histograms[p];
        if src_is_keys {
            for &k in keys.iter() {
                let b = ((k.0 >> shift) & 0xFF) as usize;
                let dst_idx = offsets[b] as usize;
                offsets[b] += 1;
                scratch[dst_idx] = k;
            }
        } else {
            for &k in scratch.iter() {
                let b = ((k.0 >> shift) & 0xFF) as usize;
                let dst_idx = offsets[b] as usize;
                offsets[b] += 1;
                keys[dst_idx] = k;
            }
        }
        src_is_keys = !src_is_keys;
    }

    if !src_is_keys {
        keys.copy_from_slice(&scratch[..n]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_radix_sort_matches_std_sort() {
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut a = Vec::with_capacity(5000);
        for _ in 0..5000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            a.push(MortonKey((state & 0x0000_FFFF_FFFF_FFFF) | (16u64 << 48)));
        }
        let mut b = a.clone();
        let mut scratch = Vec::new();
        radix_sort_morton(&mut a, &mut scratch);
        b.sort_unstable();
        assert_eq!(a, b);
    }

    #[test]
    fn test_radix_sort_constant_and_dedup() {
        let mut a = alloc::vec![MortonKey(42 | (16 << 48)); 1000];
        let mut scratch = Vec::new();
        radix_sort_and_dedup(&mut a, &mut scratch);
        assert_eq!(a.len(), 1);
    }
}
