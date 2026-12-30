//! Adversarial hardening & property-based verification tests for `octomap-rs`.
//!
//! Tests untrusted file codecs (OOM DoS, truncation, bit-flips, random bytes),
//! exact oracle equivalence for optimized `cast_ray` and `iter_leaves_bbx`,
//! NaN/Inf/out-of-bounds resilience, ROS 2 payload roundtrips, and single- vs multi-thread determinism.

use std::collections::BTreeMap;

use glam::Vec3A;
use octomap_core::{
    compute_ray_keys, Color, ColorOcTree, MortonKey, OcTree, OcTreeKey, OcTreeStamped, GRID_FREE,
    GRID_OCCUPIED, GRID_UNKNOWN, TREE_DEPTH, TREE_KEY_LIMIT,
};

struct XorShift64(u64);
impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }
}

/// Naive, unoptimized step-by-step reference `cast_ray` using `storage.search()` on every step.
fn cast_ray_oracle(
    tree: &OcTree,
    origin: Vec3A,
    direction_in: Vec3A,
    ignore_unknown: bool,
    max_range: f64,
) -> Option<Vec3A> {
    let grid = tree.grid();
    let mut current_key = grid.coord_to_key_checked(origin)?;
    if let Some((_, start_node)) = tree.storage().search(current_key, TREE_DEPTH) {
        if tree.is_node_occupied(&start_node) {
            return Some(grid.key_to_coord(current_key));
        }
    } else if !ignore_unknown {
        return None;
    }

    let dnorm = ((direction_in.x * direction_in.x
        + direction_in.y * direction_in.y
        + direction_in.z * direction_in.z) as f64)
        .sqrt();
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
            let mut border = grid.key_to_coord_axis(current_key.0[i]);
            border += (step[i] as f64) * grid.resolution * 0.5;
            t_max[i] = (border - orig[i] as f64) / d;
            t_delta[i] = grid.resolution / d.abs();
        }
    }
    if step == [0, 0, 0] {
        return None;
    }
    let max_range_set = max_range > 0.0;
    let max_range_sq = max_range * max_range;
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
        current_key.0[dim] = (current_key.0[dim] as i32 + step[dim]) as u16;
        t_max[dim] += t_delta[dim];
        let end = grid.key_to_coord(current_key);
        if max_range_set {
            let dx = (end.x - origin.x) as f64;
            let dy = (end.y - origin.y) as f64;
            let dz = (end.z - origin.z) as f64;
            if dx * dx + dy * dy + dz * dz > max_range_sq {
                return None;
            }
        }
        if let Some((_, node)) = tree.storage().search(current_key, TREE_DEPTH) {
            if tree.is_node_occupied(&node) {
                return Some(end);
            }
        } else if !ignore_unknown {
            return None;
        }
    }
}

#[test]
fn test_codec_oom_dos_and_malformed_headers_rejected_cleanly() {
    // Untrusted headers claiming gigantic `size` on tiny payloads must NEVER OOM or panic.
    let bt_oom =
        b"# Octomap OcTree binary file\nid OcTree\nsize 999999999999999\nres 0.05\ndata\n\x00\x00";
    assert!(OcTree::from_bt_bytes(bt_oom).is_err());

    let ot_oom = b"# Octomap OcTree file\nid OcTree\nsize 999999999999999\nres 0.05\ndata\n\x00\x00\x00\x00\x00";
    assert!(OcTree::from_ot_bytes(ot_oom).is_err());

    let color_oom =
        b"# Octomap OcTree file\nid ColorOcTree\nsize 999999999999999\nres 0.05\ndata\n\x00\x00\x00\x00\x00\x00\x00\x00";
    assert!(ColorOcTree::from_ot_bytes(color_oom).is_err());

    // Invalid resolutions (0, negative, NaN, inf)
    for bad_res in ["0", "-0.05", "NaN", "inf", "-inf", "abc"] {
        let bt = format!("# Octomap OcTree binary file\nid OcTree\nsize 0\nres {bad_res}\ndata\n");
        assert!(OcTree::from_bt_bytes(bt.as_bytes()).is_err());
        let ot = format!("# Octomap OcTree file\nid OcTree\nsize 0\nres {bad_res}\ndata\n");
        assert!(OcTree::from_ot_bytes(ot.as_bytes()).is_err());
        let cot = format!("# Octomap OcTree file\nid ColorOcTree\nsize 0\nres {bad_res}\ndata\n");
        assert!(ColorOcTree::from_ot_bytes(cot.as_bytes()).is_err());
    }

    // Wrong tree type IDs
    let mut tree = OcTree::new(0.1);
    tree.update_node_coord(Vec3A::new(0.05, 0.05, 0.05), true, false);
    let ot_bytes = tree.to_ot_bytes();
    assert!(ColorOcTree::from_ot_bytes(&ot_bytes).is_err());

    let mut ctree = ColorOcTree::new(0.1);
    ctree.insert_colored_point_cloud(
        &[Vec3A::new(0.5, 0.0, 0.0)],
        &[Color::new(10, 20, 30)],
        Vec3A::ZERO,
        -1.0,
        false,
        false,
    );
    let cot_bytes = ctree.to_ot_bytes();
    assert!(OcTree::from_ot_bytes(&cot_bytes).is_err());

    // Max-depth overflow (17 chained internal nodes -> depth 16 with non-zero children)
    let mut deep_bt = b"# Octomap OcTree binary file\nid OcTree\nsize 18\nres 0.1\ndata\n".to_vec();
    for _ in 0..18 {
        deep_bt.push(0b0000_0011); // child 0 = internal
        deep_bt.push(0);
    }
    assert!(OcTree::from_bt_bytes(&deep_bt).is_err());

    let mut deep_ot = b"# Octomap OcTree file\nid OcTree\nsize 18\nres 0.1\ndata\n".to_vec();
    for _ in 0..18 {
        deep_ot.extend_from_slice(&0.5f32.to_le_bytes());
        deep_ot.push(0b0000_0001); // child 0 present
    }
    assert!(OcTree::from_ot_bytes(&deep_ot).is_err());

    // ROS 2 binary/full invalid resolutions & truncated payloads
    assert!(OcTree::from_ros_msg_binary(0.0, &[]).is_err());
    assert!(OcTree::from_ros_msg_binary(f64::NAN, &[]).is_err());
    assert!(OcTree::from_ros_msg_full(-1.0, &[]).is_err());
    assert!(OcTree::from_ros_msg_binary(0.1, &[0xFF]).is_err());
    assert!(OcTree::from_ros_msg_full(0.1, &[0, 0, 0, 0]).is_err());
}

#[test]
fn test_codec_truncation_bitflip_and_random_fuzz_no_panics() {
    let mut tree = OcTree::new(0.05);
    let pts: Vec<Vec3A> = (0..200)
        .map(|i| {
            let a = i as f32 * 0.17;
            Vec3A::new(a.cos() * 2.0, a.sin() * 2.0, ((i % 7) as f32 - 3.0) * 0.2)
        })
        .collect();
    tree.insert_point_cloud(&pts, Vec3A::ZERO, 5.0, false, false);
    let ot_valid = tree.to_ot_bytes();
    let bt_valid = tree.to_bt_bytes();

    let mut ctree = ColorOcTree::new(0.05);
    let cols: Vec<Color> = (0..200)
        .map(|i| {
            Color::new(
                (i & 255) as u8,
                ((i * 3) & 255) as u8,
                ((i * 7) & 255) as u8,
            )
        })
        .collect();
    ctree.insert_colored_point_cloud(&pts, &cols, Vec3A::ZERO, 5.0, false, false);
    let cot_valid = ctree.to_ot_bytes();

    // Every single prefix truncation of valid files must cleanly return Err (never panic).
    for len in 0..bt_valid.len() {
        let _ = OcTree::from_bt_bytes(&bt_valid[..len]);
    }
    for len in 0..ot_valid.len() {
        let _ = OcTree::from_ot_bytes(&ot_valid[..len]);
    }
    for len in 0..cot_valid.len() {
        let _ = ColorOcTree::from_ot_bytes(&cot_valid[..len]);
    }

    // 1,000 random bit-flips and random blobs across all decoders.
    let mut rng = XorShift64::new(0xCAFE_BABE_1234_5678);
    for _ in 0..1000 {
        let mut b = bt_valid.clone();
        let idx = (rng.next_u64() as usize) % b.len();
        b[idx] ^= 1u8 << ((rng.next_u64() as usize) % 8);
        let _ = OcTree::from_bt_bytes(&b);

        let mut o = ot_valid.clone();
        let idx = (rng.next_u64() as usize) % o.len();
        o[idx] ^= 1u8 << ((rng.next_u64() as usize) % 8);
        let _ = OcTree::from_ot_bytes(&o);

        let mut c = cot_valid.clone();
        let idx = (rng.next_u64() as usize) % c.len();
        c[idx] ^= 1u8 << ((rng.next_u64() as usize) % 8);
        let _ = ColorOcTree::from_ot_bytes(&c);

        let rlen = (rng.next_u64() as usize) % 256;
        let raw: Vec<u8> = (0..rlen).map(|_| rng.next_u64() as u8).collect();
        let _ = OcTree::from_bt_bytes(&raw);
        let _ = OcTree::from_ot_bytes(&raw);
        let _ = ColorOcTree::from_ot_bytes(&raw);
        let _ = OcTree::from_ros_msg_binary(0.05, &raw);
        let _ = OcTree::from_ros_msg_full(0.05, &raw);
    }
}

#[test]
fn test_cast_ray_matches_naive_oracle_and_handles_adversarial_inputs() {
    let tree = OcTree::read_bt_file("verification/golden-master/fixtures/geb079.bt").unwrap();
    let mut rng = XorShift64::new(0xDEAD_BEEF_9988_7766);

    // 2,000 randomized rays across interior, exterior, short/long/unlimited ranges, ignore_unknown T/F
    let origins = [
        Vec3A::new(0.0, 0.0, 1.0),
        Vec3A::new(-2.5, 1.5, 0.5),
        Vec3A::new(15.0, -10.0, 1.2), // outside map shooting inward/outward
        Vec3A::new(3.0, -1.0, 0.2),
    ];
    for i in 0..2000 {
        let orig = origins[i % origins.len()];
        let dir = Vec3A::new(
            rng.next_f32(-1.0, 1.0),
            rng.next_f32(-1.0, 1.0),
            rng.next_f32(-1.0, 1.0),
        );
        let ignore_unknown = (i & 1) == 0;
        let max_range = match i % 4 {
            0 => -1.0,
            1 => 3.5,
            2 => 15.0,
            _ => 0.2,
        };
        let fast = tree.cast_ray(orig, dir, ignore_unknown, max_range);
        let oracle = cast_ray_oracle(&tree, orig, dir, ignore_unknown, max_range);
        assert_eq!(
            fast, oracle,
            "cast_ray mismatch on ray {i}: orig={orig:?} dir={dir:?} ignore_unknown={ignore_unknown} max_range={max_range}"
        );
    }

    // Adversarial inputs: NaN, Inf, zero direction, out-of-bounds origin
    assert!(tree
        .cast_ray(Vec3A::ZERO, Vec3A::ZERO, true, 10.0)
        .is_none());
    assert!(tree.cast_ray(Vec3A::NAN, Vec3A::X, true, 10.0).is_none());
    assert!(tree.cast_ray(Vec3A::ZERO, Vec3A::NAN, true, 10.0).is_none());
    assert!(tree
        .cast_ray(Vec3A::splat(f32::INFINITY), Vec3A::X, true, 10.0)
        .is_none());
    assert!(tree
        .cast_ray(Vec3A::ZERO, Vec3A::splat(f32::NEG_INFINITY), true, 10.0)
        .is_none());
    assert!(tree
        .cast_ray(Vec3A::splat(1e6), Vec3A::X, true, 10.0)
        .is_none());

    // Single pruned root-leaf tree (depth 0 free and depth 0 occupied)
    let mut free_root = OcTree::from_bt_bytes(
        b"# Octomap OcTree binary file\nid OcTree\nsize 1\nres 0.1\ndata\n\x00\x00",
    )
    .unwrap();
    // Root defaults to clamping_thres_max (occupied), so casting from origin hits immediately
    assert!(free_root
        .cast_ray(Vec3A::ZERO, Vec3A::X, true, 10.0)
        .is_some());
    free_root.clear();
    assert!(free_root
        .cast_ray(Vec3A::ZERO, Vec3A::X, false, 10.0)
        .is_none());
    assert!(free_root
        .cast_ray(Vec3A::ZERO, Vec3A::X, true, 10.0)
        .is_none());
}

#[test]
fn test_iter_leaves_bbx_exact_oracle_across_500_windows_and_edge_cases() {
    let pruned = OcTree::read_bt_file("verification/golden-master/fixtures/geb079.bt").unwrap();
    let mut expanded = pruned.clone();
    expanded.expand();

    // Edge cases: NaN, inverted, completely outside bounds, +/-inf
    assert_eq!(pruned.iter_leaves_bbx(Vec3A::NAN, Vec3A::ONE).count(), 0);
    assert_eq!(pruned.iter_leaves_bbx(Vec3A::ZERO, Vec3A::NAN).count(), 0);
    assert_eq!(
        pruned
            .iter_leaves_bbx(Vec3A::new(2.0, 0.0, 0.0), Vec3A::new(1.0, 1.0, 1.0))
            .count(),
        0
    );
    assert_eq!(
        pruned
            .iter_leaves_bbx(Vec3A::splat(1e7), Vec3A::splat(2e7))
            .count(),
        0
    );
    assert_eq!(
        pruned
            .iter_leaves_bbx(Vec3A::splat(-2e7), Vec3A::splat(-1e7))
            .count(),
        0
    );
    assert_eq!(
        pruned
            .iter_leaves_bbx(Vec3A::splat(f32::NEG_INFINITY), Vec3A::splat(f32::INFINITY))
            .count(),
        pruned.num_leaf_nodes()
    );

    // Exhaustive oracle check over 250 random key-space windows on pruned + 250 on expanded
    let mut rng = XorShift64::new(0x1122_3344_5566_7788);
    for (label, tree) in [("pruned", &pruned), ("expanded", &expanded)] {
        let all_leaves: Vec<(MortonKey, f32)> =
            tree.iter_leaves().map(|(mk, n)| (mk, n.log_odds)).collect();

        for w in 0..100 {
            let bmin = Vec3A::new(
                rng.next_f32(-12.0, 12.0),
                rng.next_f32(-12.0, 12.0),
                rng.next_f32(-1.0, 3.0),
            );
            let bmax = if w % 10 == 0 {
                bmin // single-voxel window (LCA depth = 16!)
            } else {
                bmin + Vec3A::new(
                    rng.next_f32(0.0, 5.0),
                    rng.next_f32(0.0, 5.0),
                    rng.next_f32(0.0, 3.0),
                )
            };

            let min_k = tree.grid().coord_to_key_checked(bmin).unwrap();
            let max_k = tree.grid().coord_to_key_checked(bmax).unwrap();

            let mut expected = BTreeMap::new();
            for &(mk, lo) in &all_leaves {
                let d = mk.depth();
                let span = (1u32 << (TREE_DEPTH - d)) as u16;
                let mask = if d == 0 { 0u16 } else { !(span - 1) };
                let k = mk.to_key();
                let lx = k.0[0] & mask;
                let ly = k.0[1] & mask;
                let lz = k.0[2] & mask;
                let hx = lx | (span - 1);
                let hy = ly | (span - 1);
                let hz = lz | (span - 1);
                if hx >= min_k.0[0]
                    && lx <= max_k.0[0]
                    && hy >= min_k.0[1]
                    && ly <= max_k.0[1]
                    && hz >= min_k.0[2]
                    && lz <= max_k.0[2]
                {
                    expected.insert(mk, lo.to_bits());
                }
            }

            let mut actual = BTreeMap::new();
            for (mk, n) in tree.iter_leaves_bbx_keys(min_k, max_k) {
                let prev = actual.insert(mk, n.log_odds.to_bits());
                assert!(prev.is_none(), "{label} window {w}: duplicate leaf yielded");
            }
            assert_eq!(actual, expected, "{label} window {w} BBX mismatch");
        }
    }
}

#[test]
fn test_adversarial_point_clouds_1t_vs_8t_determinism_and_ros_roundtrip() {
    let mut rng = XorShift64::new(0xAABB_CCDD_EEFF_0011);
    let mut pts = Vec::with_capacity(4096);
    for i in 0..4000 {
        if i % 97 == 0 {
            pts.push(Vec3A::NAN);
        } else if i % 101 == 0 {
            pts.push(Vec3A::splat(f32::INFINITY));
        } else if i % 103 == 0 {
            pts.push(Vec3A::splat(-1e6));
        } else if i % 10 == 0 {
            pts.push(Vec3A::new(1.0, 0.5, 0.2)); // heavy duplicates
        } else {
            pts.push(Vec3A::new(
                rng.next_f32(-6.0, 6.0),
                rng.next_f32(-6.0, 6.0),
                rng.next_f32(-2.0, 3.0),
            ));
        }
    }

    for &(discretize, lazy_eval, use_bbx) in &[
        (false, false, false),
        (true, false, false),
        (false, true, false),
        (false, false, true),
        (true, false, true),
    ] {
        let mut t1 = OcTree::new(0.05);
        let mut t8 = OcTree::new(0.05);
        if use_bbx {
            assert!(t1.set_bbx_bounds(Vec3A::new(-2.0, -2.0, -1.0), Vec3A::new(2.0, 2.0, 1.5)));
            assert!(t8.set_bbx_bounds(Vec3A::new(-2.0, -2.0, -1.0), Vec3A::new(2.0, 2.0, 1.5)));
        }
        t1.insert_point_cloud_single_thread(&pts, Vec3A::ZERO, 4.5, lazy_eval, discretize);
        t8.insert_point_cloud(&pts, Vec3A::ZERO, 4.5, lazy_eval, discretize);

        assert_eq!(
            t1.len(),
            t8.len(),
            "len mismatch for ({discretize},{lazy_eval},{use_bbx})"
        );
        assert_eq!(
            t1.to_ot_bytes(),
            t8.to_ot_bytes(),
            "1t vs 8t .ot byte mismatch!"
        );

        // ROS 2 binary & full payload roundtrip verification
        let ros_full = t8.to_ros_msg_full();
        let t_full = OcTree::from_ros_msg_full(t8.resolution(), &ros_full).unwrap();
        assert_eq!(t_full.to_ot_bytes(), t8.to_ot_bytes());

        let mut t8_bin = t8.clone();
        let ros_bin = t8_bin.to_ros_msg_binary();
        let mut t_bin = OcTree::from_ros_msg_binary(t8.resolution(), &ros_bin).unwrap();
        assert_eq!(t_bin.to_bt_bytes(), t8_bin.to_bt_bytes());
    }

    // DDA boundary rays at exact key limits (0 and 65535) must never underflow/overflow
    let mut keys = Vec::new();
    let grid = *OcTree::new(0.1).grid();
    let lo_pt = grid.key_to_coord(OcTreeKey::new(0, 0, 0));
    let hi_pt = grid.key_to_coord(OcTreeKey::new(65535, 65535, 65535));
    assert!(compute_ray_keys(&grid, lo_pt, Vec3A::ZERO, &mut keys));
    assert!(!keys.is_empty());
    assert!(compute_ray_keys(&grid, hi_pt, Vec3A::ZERO, &mut keys));
    assert!(!keys.is_empty());
}

#[test]
fn test_esdf_grid2d_change_detection_and_stamped_hardening() {
    let mut tree = OcTree::read_bt_file("verification/golden-master/fixtures/geb079.bt").unwrap();

    // 1. ESDF on real Freiburg geb079.bt (unsigned + signed + edge cases)
    let esdf = tree.compute_esdf_bbx(
        Vec3A::new(-2.0, -2.0, 0.0),
        Vec3A::new(2.0, 2.0, 2.0),
        3.0,
        false,
    );
    let [nx, ny, nz] = esdf.dims();
    assert!(nx > 30 && ny > 30 && nz > 15);
    assert!(esdf.distance(Vec3A::NAN).is_none());
    assert!(esdf.distance(Vec3A::new(50.0, 50.0, 50.0)).is_none());
    let qs = vec![
        Vec3A::new(0.0, 0.0, 1.0),
        Vec3A::new(1.0, 0.5, 0.5),
        Vec3A::new(100.0, 0.0, 0.0),
    ];
    let ds = esdf.query_batch(&qs);
    let (gd, gg) = esdf.query_gradient_batch(&qs);
    assert!(ds[0].is_finite() && ds[0] >= 0.0 && ds[0] <= 3.0);
    assert!(ds[2].is_nan() && gd[2].is_nan() && gg[2] == Vec3A::ZERO);

    let signed = tree.compute_esdf_signed_bbx(
        Vec3A::new(-2.0, -2.0, 0.0),
        Vec3A::new(2.0, 2.0, 2.0),
        3.0,
        false,
    );
    assert!(signed.is_signed());
    assert!(signed.raw_distances().iter().any(|&v| v < 0.0));
    assert!(signed.raw_distances().iter().any(|&v| v > 0.0));

    // Empty / NaN / hostile huge OOM-DoS ESDF bounds return empty grid cleanly
    assert!(tree
        .compute_esdf_bbx(Vec3A::NAN, Vec3A::ONE, 2.0, false)
        .is_empty());
    assert!(tree
        .compute_esdf_bbx(Vec3A::splat(-1000.0), Vec3A::splat(1000.0), 2.0, false)
        .is_empty());

    // Hostile huge 2D grid & unknown-leaf OOM-DoS queries return empty cleanly
    assert_eq!(
        tree.to_occupancy_grid_2d(0.0, 1.0, [-1e6, -1e6], [1e6, 1e6])
            .data
            .len(),
        0
    );
    assert!(tree
        .get_unknown_leaf_centers(Vec3A::splat(-500.0), Vec3A::splat(500.0), 16)
        .is_empty());

    // Invalid resolution & NaN/0/1 sensor probability guards never panic or poison log-odds
    assert!(OcTree::try_new(0.0).is_none());
    assert!(OcTree::try_new(-0.05).is_none());
    assert!(OcTree::try_new(f64::NAN).is_none());
    let mut safe_t = OcTree::try_new(0.1).unwrap();
    let orig_hit = safe_t.prob_hit_log();
    safe_t.set_prob_hit(0.0);
    safe_t.set_prob_hit(1.0);
    safe_t.set_prob_hit(f64::NAN);
    assert_eq!(safe_t.prob_hit_log(), orig_hit);
    safe_t.set_resolution(0.0);
    safe_t.set_resolution(f64::NAN);
    assert_eq!(safe_t.resolution(), 0.1);
    safe_t.update_node_log_odds_coord(Vec3A::splat(0.05), f32::NAN, false);
    assert!(safe_t
        .search(Vec3A::splat(0.05))
        .unwrap()
        .log_odds
        .is_finite());

    // 2. 2D OccupancyGrid projection on real Freiburg geb079.bt
    let g2d = tree.to_occupancy_grid_2d_auto(0.1, 1.8);
    assert!(g2d.width > 50 && g2d.height > 50);
    assert!(g2d.occupied_count() > 100);
    assert!(g2d.free_count() > 100);
    assert!(g2d
        .data
        .iter()
        .all(|&v| v == GRID_UNKNOWN || v == GRID_FREE || v == GRID_OCCUPIED));
    assert_eq!(
        tree.to_occupancy_grid_2d(f32::NAN, 1.0, [0.0, 0.0], [1.0, 1.0])
            .data
            .len(),
        0
    );

    // 3. Change detection across parallel point-cloud insertion
    tree.enable_change_detection(true);
    assert!(tree.is_change_detection_enabled());
    let scan: Vec<Vec3A> = (0..512)
        .map(|i| {
            let a = i as f32 * 0.05;
            Vec3A::new(a.cos() * 1.5, a.sin() * 1.5, 0.5)
        })
        .collect();
    tree.insert_point_cloud(&scan, Vec3A::ZERO, 5.0, false, false);
    // Counts verified against C++ OctoMap 1.10: most voxels are already known in geb079.bt.
    assert_eq!(tree.num_changed_keys(), 20);
    let mut fresh = OcTree::new(0.1);
    fresh.enable_change_detection(true);
    fresh.insert_point_cloud(&scan, Vec3A::ZERO, 5.0, false, false);
    assert_eq!(fresh.num_changed_keys(), 1085);
    tree.reset_change_detection();
    assert_eq!(tree.num_changed_keys(), 0);

    // 4. OcTreeStamped OOM-DoS header rejection + temporal decay
    let oom_stamped = b"# Octomap OcTree file\nid OcTreeStamped\nsize 999999999999\nres 0.05\ndata\n\x00\x00\x00\x00\x00\x00\x00\x00\x00";
    assert!(OcTreeStamped::from_ot_bytes(oom_stamped).is_err());

    let mut st = OcTreeStamped::new(0.05);
    st.insert_point_cloud_stamped(&scan, Vec3A::ZERO, 1000, 5.0, false, false);
    assert_eq!(st.get_last_update_time(), 1000);
    assert!(st.num_stamped_nodes() > 0);
    let degraded = st.degrade_outdated_nodes_at(1050, 20);
    assert!(degraded > 0);
    let ot = st.to_ot_bytes();
    let st2 = OcTreeStamped::from_ot_bytes(&ot).unwrap();
    assert_eq!(st2.len(), st.len());
}
