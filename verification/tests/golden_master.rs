//! Golden Master differential verification tests comparing `octomap-rs` bit-for-bit
//! against upstream C++ `OctoMap/octomap` 1.10.

use std::path::Path;

use glam::Vec3A;
use octomap_core::{ColorOcTree, OcTree, OcTreeKey};

#[test]
fn test_geb079_bt_matches_cpp_ground_truth() {
    let bt_path = Path::new("verification/golden-master/fixtures/geb079.bt");
    let raw_bytes = std::fs::read(bt_path).expect("read geb079.bt fixture");
    let tree = OcTree::from_bt_bytes(&raw_bytes).expect("parse geb079.bt");

    // Ground truth from upstream C++ OctoMap 1.10 (`dump_golden`):
    // [Golden geb079.bt] res=0.08 nodes=532566 leaves=428144 occupied=143729 free=284415
    assert!((tree.resolution() - 0.08).abs() < 1e-12);
    assert_eq!(tree.len(), 532_566);
    assert_eq!(tree.num_leaf_nodes(), 428_144);

    let mut occ = 0usize;
    let mut free = 0usize;
    for (_, node) in tree.iter_leaves() {
        if tree.is_node_occupied(&node) {
            occ += 1;
        } else {
            free += 1;
        }
    }
    assert_eq!(occ, 143_729);
    assert_eq!(free, 284_415);

    // Re-serialize and verify exact binary body parity with upstream geb079.bt!
    let reencoded = tree.to_bt_bytes_const();
    let find_body = |b: &[u8]| -> usize {
        let marker = b"data\n";
        b.windows(marker.len())
            .position(|w| w == marker)
            .expect("data marker")
            + marker.len()
    };
    let orig_body = &raw_bytes[find_body(&raw_bytes)..];
    let reenc_body = &reencoded[find_body(&reencoded)..];
    assert_eq!(
        orig_body, reenc_body,
        "re-encoded geb079.bt binary payload must be byte-for-byte identical to upstream"
    );
}

#[test]
fn test_golden_keys_parity_with_cpp() {
    let path = Path::new("verification/golden-master/build/golden_keys.txt");
    if !path.exists() {
        eprintln!("Skipping C++ golden_keys.txt test (build golden-master first)");
        return;
    }

    let tree = OcTree::new(0.05);
    let content = std::fs::read_to_string(path).unwrap();
    let mut count = 0usize;

    for line in content.lines() {
        let cols: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(cols.len(), 13);
        let x: f32 = cols[0].parse().unwrap();
        let y: f32 = cols[1].parse().unwrap();
        let z: f32 = cols[2].parse().unwrap();
        let ok: i32 = cols[3].parse().unwrap();
        let kx: u16 = cols[4].parse().unwrap();
        let ky: u16 = cols[5].parse().unwrap();
        let kz: u16 = cols[6].parse().unwrap();
        let cx: f32 = cols[7].parse().unwrap();
        let cy: f32 = cols[8].parse().unwrap();
        let cz: f32 = cols[9].parse().unwrap();
        let k12x: u16 = cols[10].parse().unwrap();
        let k12y: u16 = cols[11].parse().unwrap();
        let k12z: u16 = cols[12].parse().unwrap();

        let p = Vec3A::new(x, y, z);
        let got = tree.coord_to_key_checked(p);
        assert_eq!(got.is_some(), ok == 1);
        let k = got.unwrap();
        assert_eq!(
            k,
            OcTreeKey::new(kx, ky, kz),
            "key mismatch for ({x}, {y}, {z})"
        );

        let center = tree.key_to_coord(k);
        assert!((center.x - cx).abs() < 1e-5);
        assert!((center.y - cy).abs() < 1e-5);
        assert!((center.z - cz).abs() < 1e-5);

        assert_eq!(k.adjust_at_depth(12), OcTreeKey::new(k12x, k12y, k12z));
        count += 1;
    }
    assert!(count >= 200);
}

#[test]
fn test_golden_dda_rays_parity_with_cpp() {
    let path = Path::new("verification/golden-master/build/golden_rays.txt");
    if !path.exists() {
        eprintln!("Skipping C++ golden_rays.txt test (build golden-master first)");
        return;
    }

    let tree = OcTree::new(0.05);
    let content = std::fs::read_to_string(path).unwrap();
    let mut rust_ray = Vec::new();
    let mut total_rays = 0usize;
    let mut total_keys = 0usize;

    for (line_idx, line) in content.lines().enumerate() {
        let cols: Vec<&str> = line.split_whitespace().collect();
        let ox: f32 = cols[0].parse().unwrap();
        let oy: f32 = cols[1].parse().unwrap();
        let oz: f32 = cols[2].parse().unwrap();
        let ex: f32 = cols[3].parse().unwrap();
        let ey: f32 = cols[4].parse().unwrap();
        let ez: f32 = cols[5].parse().unwrap();
        let cpp_ok: i32 = cols[6].parse().unwrap();
        let cpp_len: usize = cols[7].parse().unwrap();

        let mut cpp_keys = Vec::with_capacity(cpp_len);
        for tok in &cols[8..] {
            let mut parts = tok.split(',');
            let kx: u16 = parts.next().unwrap().parse().unwrap();
            let ky: u16 = parts.next().unwrap().parse().unwrap();
            let kz: u16 = parts.next().unwrap().parse().unwrap();
            cpp_keys.push(OcTreeKey::new(kx, ky, kz));
        }
        assert_eq!(cpp_keys.len(), cpp_len);

        let rust_ok = tree.compute_ray_keys(
            Vec3A::new(ox, oy, oz),
            Vec3A::new(ex, ey, ez),
            &mut rust_ray,
        );
        assert_eq!(rust_ok, cpp_ok == 1, "ray #{line_idx} ok mismatch");
        assert_eq!(
            rust_ray, cpp_keys,
            "ray #{line_idx} ({ox},{oy},{oz})->({ex},{ey},{ez}) key sequence mismatch"
        );
        total_rays += 1;
        total_keys += rust_ray.len();
    }
    assert!(total_rays >= 200);
    assert!(total_keys > 10_000);
}

#[test]
fn test_golden_synthetic_bt_exact_byte_parity_with_cpp() {
    let path = Path::new("verification/golden-master/build/golden_synthetic.bt");
    let pts_path = Path::new("verification/golden-master/build/golden_synthetic_points.bin");
    if !path.exists() || !pts_path.exists() {
        eprintln!("Skipping C++ golden_synthetic.bt test (build golden-master first)");
        return;
    }

    let cpp_bytes = std::fs::read(path).unwrap();
    let raw_pts = std::fs::read(pts_path).unwrap();
    let sweep: Vec<Vec3A> = raw_pts
        .as_chunks::<12>()
        .0
        .iter()
        .map(|c| {
            let x = f32::from_le_bytes(c[0..4].try_into().unwrap());
            let y = f32::from_le_bytes(c[4..8].try_into().unwrap());
            let z = f32::from_le_bytes(c[8..12].try_into().unwrap());
            Vec3A::new(x, y, z)
        })
        .collect();
    assert_eq!(sweep.len(), 5000);

    let mut tree = OcTree::new(0.05);
    tree.insert_point_cloud(&sweep, Vec3A::ZERO, -1.0, false, false);
    tree.insert_point_cloud(&sweep, Vec3A::new(0.3, -0.2, 0.1), 5.0, false, false);

    let rust_bytes = tree.to_bt_bytes();

    // Verify exact node count & byte-for-byte `.bt` parity!
    let cpp_parsed = OcTree::from_bt_bytes(&cpp_bytes).unwrap();
    assert_eq!(
        tree.len(),
        cpp_parsed.len(),
        "synthetic tree node count must match C++ OctoMap 1.10"
    );
    assert_eq!(
        tree.num_leaf_nodes(),
        cpp_parsed.num_leaf_nodes(),
        "synthetic tree leaf count must match C++ OctoMap 1.10"
    );
    assert_eq!(
        rust_bytes, cpp_bytes,
        "synthetic .bt output must be 100% byte-for-byte identical to C++ OctoMap 1.10"
    );
}

#[test]
fn test_golden_spherical_bt_exact_byte_parity_with_cpp() {
    let cpp_path = Path::new("verification/golden-master/build/golden_spherical.bt");
    let rust_path = Path::new("verification/golden-master/build/rust_spherical.bt");
    if !cpp_path.exists() || !rust_path.exists() {
        eprintln!("Skipping spherical .bt comparison (run dump_golden + octomap-cli first)");
        return;
    }
    let cpp_bytes = std::fs::read(cpp_path).unwrap();
    let rust_bytes = std::fs::read(rust_path).unwrap();
    assert_eq!(
        rust_bytes, cpp_bytes,
        "spherical_scan.graph .bt output must be 100% byte-for-byte identical to C++ OctoMap 1.10"
    );
}

#[test]
fn test_golden_synthetic_ot_exact_byte_parity_with_cpp() {
    let ot_path = Path::new("verification/golden-master/build/golden_synthetic.ot");
    let pts_path = Path::new("verification/golden-master/build/golden_synthetic_points.bin");
    if !ot_path.exists() || !pts_path.exists() {
        eprintln!("Skipping golden_synthetic.ot test (build golden-master first)");
        return;
    }

    let cpp_bytes = std::fs::read(ot_path).unwrap();
    let raw_pts = std::fs::read(pts_path).unwrap();
    let sweep: Vec<Vec3A> = raw_pts
        .as_chunks::<12>()
        .0
        .iter()
        .map(|c| {
            let x = f32::from_le_bytes(c[0..4].try_into().unwrap());
            let y = f32::from_le_bytes(c[4..8].try_into().unwrap());
            let z = f32::from_le_bytes(c[8..12].try_into().unwrap());
            Vec3A::new(x, y, z)
        })
        .collect();

    let mut tree = OcTree::new(0.05);
    tree.insert_point_cloud(&sweep, Vec3A::ZERO, -1.0, false, false);
    tree.insert_point_cloud(&sweep, Vec3A::new(0.3, -0.2, 0.1), 5.0, false, false);

    let rust_bytes = tree.to_ot_bytes();
    assert_eq!(
        rust_bytes, cpp_bytes,
        "full-probability .ot output (1M+ nodes) must be 100% byte-for-byte identical to C++ OctoMap 1.10"
    );

    // Also verify parsing upstream C++ `.ot` reproduces the exact tree
    let parsed = OcTree::from_ot_bytes(&cpp_bytes).unwrap();
    assert_eq!(parsed.len(), tree.len());
    assert_eq!(parsed.to_ot_bytes(), cpp_bytes);
}

#[test]
fn test_golden_color_octree_ot_exact_byte_parity_with_cpp() {
    let ot_path = Path::new("verification/golden-master/build/golden_color.ot");
    if !ot_path.exists() {
        eprintln!("Skipping golden_color.ot test (build golden-master first)");
        return;
    }

    let cpp_bytes = std::fs::read(ot_path).unwrap();

    let mut ctree = ColorOcTree::new(0.05);
    for ix in 0..6i32 {
        for iy in 0..4i32 {
            for iz in 0..4i32 {
                let p = Vec3A::new(
                    (ix as f32 + 0.5) * 0.05,
                    (iy as f32 + 0.5) * 0.05,
                    (iz as f32 + 0.5) * 0.05,
                );
                let occ = ix < 4;
                ctree.update_node_coord(p, occ, true);
                if occ {
                    let r = (20 + ix * 40) as u8;
                    let g = (30 + iy * 50) as u8;
                    let b = (40 + iz * 50) as u8;
                    ctree.set_node_color_coord(p, r, g, b);
                    if (ix + iy + iz) % 2 == 0 {
                        ctree.average_node_color_coord(p, 200, 100, 50);
                    }
                    if (ix + iy) % 3 == 0 {
                        ctree.update_node_coord(p, true, true);
                        ctree.integrate_node_color_coord(p, 10, 220, 180);
                    }
                }
            }
        }
    }
    ctree.prune();
    ctree.update_inner_occupancy();

    let rust_bytes = ctree.to_ot_bytes();
    assert_eq!(
        rust_bytes, cpp_bytes,
        "ColorOcTree .ot output must be 100% byte-for-byte identical to C++ OctoMap 1.10"
    );

    // Also verify parsing upstream C++ ColorOcTree `.ot` roundtrips identically
    let parsed = ColorOcTree::from_ot_bytes(&cpp_bytes).unwrap();
    assert_eq!(parsed.len(), ctree.len());
    assert_eq!(parsed.num_leaf_nodes(), ctree.num_leaf_nodes());
    assert_eq!(parsed.to_ot_bytes(), cpp_bytes);
}
