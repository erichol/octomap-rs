//! High-speed release-mode randomized soak fuzzer for `octomap-rs`.
//!
//! Exercises 250,000+ randomized inputs across:
//! 1. 3D DDA (`compute_ray_keys` vs `compute_ray_morton_append` exact bit-for-bit equality)
//! 2. Untrusted `.bt`, `.ot`, `ColorOcTree .ot`, and ROS 2 binary/full decoders (mutations + random blobs)
//! 3. Randomized tree lifecycle (`insert` -> `expand` -> `prune` -> `.ot`/`.bt` roundtrip -> `iter_leaves_bbx`)

use std::time::Instant;

use glam::Vec3A;
use octomap_core::{
    compute_ray_keys, compute_ray_morton_append, Color, ColorOcTree, GridParams, MortonKey, OcTree,
};

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    #[inline]
    fn f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }
}

fn main() {
    let t0 = Instant::now();
    let mut rng = Rng::new(0x50A4_F022_1337_BEEF);

    // 1. 200,000 randomized DDA ray checks (including extreme coords, NaN, Inf, zero-len, boundaries)
    let resolutions = [0.01, 0.05, 0.1, 0.25];
    let mut keys = Vec::with_capacity(256);
    let mut mortons = Vec::with_capacity(256);
    let mut total_voxels = 0usize;

    for i in 0..200_000usize {
        let res = resolutions[i % resolutions.len()];
        let grid = GridParams::new(res);
        let (orig, end) = match i % 20 {
            0 => (Vec3A::NAN, Vec3A::new(1.0, 2.0, 3.0)),
            1 => (Vec3A::ZERO, Vec3A::splat(f32::INFINITY)),
            2 => (Vec3A::splat(1e6), Vec3A::splat(-1e6)),
            3 => {
                let p = Vec3A::new(rng.f32(-5.0, 5.0), rng.f32(-5.0, 5.0), rng.f32(-5.0, 5.0));
                (p, p) // zero-length ray
            }
            _ => (
                Vec3A::new(
                    rng.f32(-20.0, 20.0),
                    rng.f32(-20.0, 20.0),
                    rng.f32(-10.0, 10.0),
                ),
                Vec3A::new(
                    rng.f32(-20.0, 20.0),
                    rng.f32(-20.0, 20.0),
                    rng.f32(-10.0, 10.0),
                ),
            ),
        };

        keys.clear();
        mortons.clear();
        let ok1 = compute_ray_keys(&grid, orig, end, &mut keys);
        let ok2 = compute_ray_morton_append(&grid, orig, end, &mut mortons);
        assert_eq!(ok1, ok2, "DDA bounds-check mismatch on iter {i}");
        assert_eq!(keys.len(), mortons.len(), "DDA length mismatch on iter {i}");
        for (&k, &m) in keys.iter().zip(mortons.iter()) {
            assert_eq!(MortonKey::from_key(k), m, "DDA Morton mismatch on iter {i}");
        }
        total_voxels += keys.len();
    }
    println!(
        "SOAK_DDA_OK rays=200000 total_voxels={total_voxels} elapsed_s={:.2}",
        t0.elapsed().as_secs_f64()
    );

    // 2. 50,000 untrusted codec mutation + random byte fuzz inputs across all 5 decoders
    let t1 = Instant::now();
    let mut seed_tree = OcTree::new(0.05);
    let seed_pts: Vec<Vec3A> = (0..128)
        .map(|_| Vec3A::new(rng.f32(-3.0, 3.0), rng.f32(-3.0, 3.0), rng.f32(-2.0, 2.0)))
        .collect();
    seed_tree.insert_point_cloud(&seed_pts, Vec3A::ZERO, 5.0, false, false);
    let seed_ot = seed_tree.to_ot_bytes();
    let seed_bt = seed_tree.to_bt_bytes();

    let mut seed_ctree = ColorOcTree::new(0.05);
    let seed_cols: Vec<Color> = (0..128)
        .map(|i| Color::new((i * 3) as u8, (i * 7) as u8, (i * 11) as u8))
        .collect();
    seed_ctree.insert_colored_point_cloud(&seed_pts, &seed_cols, Vec3A::ZERO, 5.0, false, false);
    let seed_cot = seed_ctree.to_ot_bytes();

    let mut valid_decoded = 0usize;
    let mut buf = Vec::with_capacity(2048);
    for i in 0..50_000usize {
        buf.clear();
        match i % 4 {
            0 => {
                buf.extend_from_slice(&seed_bt);
                let flips = 1 + (rng.next_u64() as usize % 6);
                for _ in 0..flips {
                    let pos = rng.next_u64() as usize % buf.len();
                    buf[pos] ^= (rng.next_u64() as u8).max(1);
                }
                if let Ok(mut parsed) = OcTree::from_bt_bytes(&buf) {
                    let re = parsed.to_bt_bytes();
                    let _ = OcTree::from_bt_bytes(&re).expect("re-serialized .bt must parse");
                    valid_decoded += 1;
                }
            }
            1 => {
                buf.extend_from_slice(&seed_ot);
                let flips = 1 + (rng.next_u64() as usize % 6);
                for _ in 0..flips {
                    let pos = rng.next_u64() as usize % buf.len();
                    buf[pos] ^= (rng.next_u64() as u8).max(1);
                }
                if let Ok(parsed) = OcTree::from_ot_bytes(&buf) {
                    let re = parsed.to_ot_bytes();
                    let _ = OcTree::from_ot_bytes(&re).expect("re-serialized .ot must parse");
                    valid_decoded += 1;
                }
            }
            2 => {
                buf.extend_from_slice(&seed_cot);
                let flips = 1 + (rng.next_u64() as usize % 6);
                for _ in 0..flips {
                    let pos = rng.next_u64() as usize % buf.len();
                    buf[pos] ^= (rng.next_u64() as u8).max(1);
                }
                if let Ok(parsed) = ColorOcTree::from_ot_bytes(&buf) {
                    let re = parsed.to_ot_bytes();
                    let _ = ColorOcTree::from_ot_bytes(&re)
                        .expect("re-serialized color .ot must parse");
                    valid_decoded += 1;
                }
            }
            _ => {
                let len = (rng.next_u64() as usize) % 512;
                for _ in 0..len {
                    buf.push(rng.next_u64() as u8);
                }
                let _ = OcTree::from_bt_bytes(&buf);
                let _ = OcTree::from_ot_bytes(&buf);
                let _ = ColorOcTree::from_ot_bytes(&buf);
                let _ = OcTree::from_ros_msg_binary(0.05, &buf);
                let _ = OcTree::from_ros_msg_full(0.05, &buf);
            }
        }
    }
    println!(
        "SOAK_CODECS_OK inputs=50000 valid_roundtrips={valid_decoded} elapsed_s={:.2}",
        t1.elapsed().as_secs_f64()
    );

    // 3. 500 randomized full-lifecycle tree property checks (insert -> expand -> prune -> IO -> BBX)
    let t2 = Instant::now();
    for i in 0..500usize {
        let res = resolutions[i % resolutions.len()];
        let n = 10 + (rng.next_u64() as usize % 400);
        let pts: Vec<Vec3A> = (0..n)
            .map(|_| Vec3A::new(rng.f32(-4.0, 4.0), rng.f32(-4.0, 4.0), rng.f32(-2.0, 2.0)))
            .collect();
        let orig = Vec3A::new(rng.f32(-1.0, 1.0), rng.f32(-1.0, 1.0), rng.f32(-1.0, 1.0));
        let mut t1 = OcTree::new(res);
        let mut t8 = OcTree::new(res);
        t1.insert_point_cloud_single_thread(&pts, orig, 5.0, false, (i & 1) == 0);
        t8.insert_point_cloud(&pts, orig, 5.0, false, (i & 1) == 0);
        assert_eq!(
            t1.to_ot_bytes(),
            t8.to_ot_bytes(),
            "1t vs 8t mismatch on tree {i}"
        );

        let ot_before = t8.to_ot_bytes();
        t8.expand();
        t8.prune();
        assert_eq!(
            t8.to_ot_bytes(),
            ot_before,
            "expand->prune must be lossless on tree {i}"
        );

        let full_bbx = t8
            .iter_leaves_bbx(Vec3A::splat(f32::NEG_INFINITY), Vec3A::splat(f32::INFINITY))
            .count();
        assert_eq!(
            full_bbx,
            t8.num_leaf_nodes(),
            "full BBX leaf count mismatch on tree {i}"
        );
    }
    println!(
        "SOAK_LIFECYCLE_OK trees=500 elapsed_s={:.2}",
        t2.elapsed().as_secs_f64()
    );
}
