#![no_main]

use glam::Vec3A;
use libfuzzer_sys::fuzz_target;
use octomap_core::{MortonKey, OcTree};

fuzz_target!(|data: &[u8]| {
    if data.len() < 28 {
        return;
    }

    let read_f32 = |offset: usize| -> f32 {
        f32::from_le_bytes(data[offset..offset + 4].try_into().unwrap())
    };

    // Map resolution into a realistic [0.01, 2.0] range
    let raw_res = read_f32(0).abs();
    if !raw_res.is_finite() {
        return;
    }
    let resolution = (raw_res as f64 % 1.99) + 0.01;

    let origin = Vec3A::new(read_f32(4), read_f32(8), read_f32(12));
    let end = Vec3A::new(read_f32(16), read_f32(20), read_f32(24));

    if !origin.is_finite() || !end.is_finite() {
        return;
    }

    // Clamp coordinates inside realistic map span so rays exercise DDA heavily
    let limit = (resolution * 500.0) as f32;
    let origin = origin.clamp(Vec3A::splat(-limit), Vec3A::splat(limit));
    let end = end.clamp(Vec3A::splat(-limit), Vec3A::splat(limit));

    let tree = OcTree::new(resolution);
    let mut keys = Vec::new();
    let ok = tree.compute_ray_keys(origin, end, &mut keys);

    let key_origin = tree.coord_to_key_checked(origin);
    let key_end = tree.coord_to_key_checked(end);

    assert_eq!(ok, key_origin.is_some() && key_end.is_some());
    if !ok {
        assert!(keys.is_empty());
        return;
    }

    let ko = key_origin.unwrap();
    let ke = key_end.unwrap();
    if ko == ke {
        assert!(keys.is_empty());
    } else {
        assert_eq!(keys.first().copied(), Some(ko));
        assert!(!keys.contains(&ke), "DDA ray must exclude endpoint voxel");

        // Every consecutive step must advance by exactly 1 unit along 1 axis (6-connected)
        for pair in keys.windows(2) {
            let dx = (pair[0][0] as i32 - pair[1][0] as i32).abs();
            let dy = (pair[0][1] as i32 - pair[1][1] as i32).abs();
            let dz = (pair[0][2] as i32 - pair[1][2] as i32).abs();
            assert_eq!(dx + dy + dz, 1, "DDA ray must be strictly 6-connected");

            // Morton encode/decode bijection invariant
            let m = MortonKey::from_key(pair[1]);
            assert_eq!(m.to_key(), pair[1]);
        }
    }
});
