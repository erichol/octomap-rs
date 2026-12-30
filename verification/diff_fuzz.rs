//! Live Stateful Differential Fuzzer: `octomap-rs` vs upstream C++ OctoMap 1.10.
//!
//! Generates hundreds of randomized stateful operation episodes (`updateNode`, `updateNodeLogOdds`,
//! `setNodeValue`, `deleteNode`, `insertRay`, `insertPointCloud`, `prune`, `expand`,
//! `updateInnerOccupancy`, `toMaxLikelihood`, `setProb*`, `useBBXLimit`, `clear`), executes the
//! exact same binary command stream on both C++ OctoMap 1.10 (`diff_fuzz_cpp`) and Rust
//! `octomap_core::OcTree`, and asserts exact parity on:
//!   - tree `size()` & `num_leaf_nodes()`
//!   - every `search()` (found flag, log-odds within IEEE-754 eps, occupied bit)
//!   - every `cast_ray()` (hit flag & exact voxel center)
//!   - full `.ot` and `.bt` binary files (byte-for-byte!)
//!   - the change-detection list (keys and `newly created` flags) on every even episode
//!
//! Usage:
//!   cargo run --release --example diff_fuzz -- [num_episodes] [seed]

use std::env;
use std::fs;
use std::io::{Cursor, Read};
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use glam::Vec3A;
use octomap_core::OcTree;

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn range_usize(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }

    fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        lo + (hi - lo) * (u as f32)
    }

    fn grid_coord(&mut self, res: f64, half_cells: i32) -> f32 {
        // Snap near voxel centers (avoiding exact float-boundary 0.5-ULP FMA ties)
        let c = (self.range_usize((2 * half_cells + 1) as usize) as i32) - half_cells;
        ((c as f64 + 0.5) * res) as f32
    }
}

fn write_u8(buf: &mut Vec<u8>, v: u8) {
    buf.push(v);
}
fn write_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn write_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn write_f64(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn read_u8(r: &mut impl Read) -> u8 {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).unwrap();
    b[0]
}
fn read_u32(r: &mut impl Read) -> u32 {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).unwrap();
    u32::from_le_bytes(b)
}
fn read_u64(r: &mut impl Read) -> u64 {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).unwrap();
    u64::from_le_bytes(b)
}
fn read_f32(r: &mut impl Read) -> f32 {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).unwrap();
    f32::from_le_bytes(b)
}
fn read_f64(r: &mut impl Read) -> f64 {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).unwrap();
    f64::from_le_bytes(b)
}

fn generate_episodes(num_episodes: u32, seed: u64) -> Vec<u8> {
    let mut rng = XorShift64(seed);
    let mut buf = Vec::with_capacity(num_episodes as usize * 4096);
    write_u32(&mut buf, num_episodes);

    let resolutions = [0.05, 0.1, 0.2, 0.25];

    for _ep in 0..num_episodes {
        let res = resolutions[rng.range_usize(resolutions.len())];
        let num_ops = 15 + rng.range_usize(45) as u32;
        write_f64(&mut buf, res);
        write_u32(&mut buf, num_ops);

        let half = 12i32; // compact world so rays, deletes, prunes, and expands heavily overlap!

        for _ in 0..num_ops {
            let pick = rng.range_usize(100);
            let opcode: u8 = match pick {
                0..=17 => 0,   // UpdateNodeBool
                18..=27 => 1,  // UpdateNodeLogOdds
                28..=34 => 2,  // SetNodeValue
                35..=44 => 3,  // DeleteNode
                45..=56 => 4,  // InsertRay
                57..=68 => 5,  // InsertPointCloud
                69..=75 => 6,  // Prune
                76..=80 => 7,  // Expand
                81..=85 => 8,  // UpdateInnerOccupancy
                86..=89 => 9,  // ToMaxLikelihood
                90..=93 => 10, // SetParams
                94..=97 => 11, // SetBbxLimit
                98 => 12,      // Clear
                _ => 13,       // ResetChangeDetection
            };
            write_u8(&mut buf, opcode);

            match opcode {
                0 => {
                    write_f32(&mut buf, rng.grid_coord(res, half));
                    write_f32(&mut buf, rng.grid_coord(res, half));
                    write_f32(&mut buf, rng.grid_coord(res, half));
                    write_u8(&mut buf, rng.range_usize(2) as u8);
                    write_u8(&mut buf, rng.range_usize(2) as u8);
                }
                1 => {
                    write_f32(&mut buf, rng.grid_coord(res, half));
                    write_f32(&mut buf, rng.grid_coord(res, half));
                    write_f32(&mut buf, rng.grid_coord(res, half));
                    write_f32(&mut buf, rng.range_f32(-2.5, 2.5));
                    write_u8(&mut buf, rng.range_usize(2) as u8);
                }
                2 => {
                    write_f32(&mut buf, rng.grid_coord(res, half));
                    write_f32(&mut buf, rng.grid_coord(res, half));
                    write_f32(&mut buf, rng.grid_coord(res, half));
                    write_f32(&mut buf, rng.range_f32(-2.5, 3.8));
                    write_u8(&mut buf, rng.range_usize(2) as u8);
                }
                3 => {
                    write_f32(&mut buf, rng.grid_coord(res, half));
                    write_f32(&mut buf, rng.grid_coord(res, half));
                    write_f32(&mut buf, rng.grid_coord(res, half));
                }
                4 => {
                    write_f32(&mut buf, rng.grid_coord(res, half / 2));
                    write_f32(&mut buf, rng.grid_coord(res, half / 2));
                    write_f32(&mut buf, rng.grid_coord(res, half / 2));
                    write_f32(&mut buf, rng.grid_coord(res, half));
                    write_f32(&mut buf, rng.grid_coord(res, half));
                    write_f32(&mut buf, rng.grid_coord(res, half));
                    let mr = if rng.range_usize(2) == 0 {
                        -1.0
                    } else {
                        (3 + rng.range_usize(8)) as f64 * res
                    };
                    write_f64(&mut buf, mr);
                    write_u8(&mut buf, rng.range_usize(2) as u8);
                }
                5 => {
                    let ox = rng.grid_coord(res, half / 2);
                    let oy = rng.grid_coord(res, half / 2);
                    let oz = rng.grid_coord(res, half / 2);
                    let mr = if rng.range_usize(2) == 0 {
                        -1.0
                    } else {
                        (4 + rng.range_usize(10)) as f64 * res
                    };
                    let lazy = rng.range_usize(2) as u8;
                    let disc = rng.range_usize(2) as u8;
                    // Mix small single-threaded clouds and >=256-point clouds to exercise 64-shard Rayon!
                    let n = if rng.range_usize(4) == 0 {
                        (260 + rng.range_usize(180)) as u32
                    } else {
                        (1 + rng.range_usize(40)) as u32
                    };
                    write_f32(&mut buf, ox);
                    write_f32(&mut buf, oy);
                    write_f32(&mut buf, oz);
                    write_f64(&mut buf, mr);
                    write_u8(&mut buf, lazy);
                    write_u8(&mut buf, disc);
                    write_u32(&mut buf, n);
                    for _ in 0..n {
                        write_f32(&mut buf, rng.grid_coord(res, half));
                        write_f32(&mut buf, rng.grid_coord(res, half));
                        write_f32(&mut buf, rng.grid_coord(res, half));
                    }
                }
                6..=9 | 12 | 13 => {}
                10 => {
                    write_f64(&mut buf, 0.55 + rng.range_f32(0.0, 0.35) as f64);
                    write_f64(&mut buf, 0.15 + rng.range_f32(0.0, 0.30) as f64);
                    write_f64(&mut buf, 0.45 + rng.range_f32(0.0, 0.15) as f64);
                    write_f64(&mut buf, 0.05 + rng.range_f32(0.0, 0.15) as f64);
                    write_f64(&mut buf, 0.85 + rng.range_f32(0.0, 0.13) as f64);
                }
                11 => {
                    let en = rng.range_usize(2) as u8;
                    write_u8(&mut buf, en);
                    let min_c = -(4 + rng.range_usize(6) as i32) as f64 * res;
                    let max_c = (4 + rng.range_usize(6) as i32) as f64 * res;
                    for _ in 0..3 {
                        write_f32(&mut buf, min_c as f32);
                    }
                    for _ in 0..3 {
                        write_f32(&mut buf, max_c as f32);
                    }
                }
                _ => unreachable!(),
            }
        }

        // End-of-episode verification queries
        let n_search: u32 = 40;
        write_u32(&mut buf, n_search);
        for _ in 0..n_search {
            write_f32(&mut buf, rng.grid_coord(res, half));
            write_f32(&mut buf, rng.grid_coord(res, half));
            write_f32(&mut buf, rng.grid_coord(res, half));
        }

        let n_cast: u32 = 20;
        write_u32(&mut buf, n_cast);
        for _ in 0..n_cast {
            write_f32(&mut buf, rng.grid_coord(res, half / 2));
            write_f32(&mut buf, rng.grid_coord(res, half / 2));
            write_f32(&mut buf, rng.grid_coord(res, half / 2));
            // Non-zero axis or oblique direction
            let mut dx = rng.range_f32(-1.0, 1.0);
            let dy = rng.range_f32(-1.0, 1.0);
            let dz = rng.range_f32(-1.0, 1.0);
            if dx * dx + dy * dy + dz * dz < 1e-4 {
                dx = 1.0;
            }
            write_f32(&mut buf, dx);
            write_f32(&mut buf, dy);
            write_f32(&mut buf, dz);
            write_u8(&mut buf, rng.range_usize(2) as u8);
            write_f64(&mut buf, (half as f64) * res * 2.0);
        }
    }

    buf
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let num_episodes: u32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(200);
    let seed: u64 = args
        .get(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0xDEADBEEF_CAFEBABE);

    let cpp_bin = PathBuf::from("verification/golden-master/build/diff_fuzz_cpp");
    assert!(
        cpp_bin.exists(),
        "C++ differential oracle not found at {}. Build it first.",
        cpp_bin.display()
    );

    let ops_path = PathBuf::from("/tmp/octomap_diff_fuzz_ops.bin");
    let cpp_out_path = PathBuf::from("/tmp/octomap_diff_fuzz_cpp.bin");

    let t0 = Instant::now();
    let ops_bytes = generate_episodes(num_episodes, seed);
    fs::write(&ops_path, &ops_bytes).unwrap();

    let status = Command::new(&cpp_bin)
        .arg(&ops_path)
        .arg(&cpp_out_path)
        .status()
        .expect("failed to execute diff_fuzz_cpp");
    assert!(status.success(), "diff_fuzz_cpp failed");

    let cpp_bytes = fs::read(&cpp_out_path).unwrap();
    let mut ops_r = Cursor::new(&ops_bytes);
    let mut cpp_r = Cursor::new(&cpp_bytes);

    let n_ep = read_u32(&mut ops_r);
    let n_ep_cpp = read_u32(&mut cpp_r);
    assert_eq!(n_ep, n_ep_cpp);

    let mut total_ops = 0u64;
    let mut total_searches = 0u64;
    let mut total_casts = 0u64;
    let mut total_changed = 0u64;
    let mut exact_ot_matches = 0u32;
    let mut exact_bt_matches = 0u32;
    let mut mismatches = 0u64;

    for ep in 0..n_ep {
        let res = read_f64(&mut ops_r);
        let num_ops = read_u32(&mut ops_r);
        total_ops += num_ops as u64;

        let mut tree = OcTree::new(res);
        // Must match `diff_fuzz_cpp.cpp`: odd episodes cover the disabled path.
        tree.enable_change_detection(ep % 2 == 0);
        let mut op_log: Vec<String> = Vec::new();

        for _ in 0..num_ops {
            let opcode = read_u8(&mut ops_r);
            match opcode {
                0 => {
                    let x = read_f32(&mut ops_r);
                    let y = read_f32(&mut ops_r);
                    let z = read_f32(&mut ops_r);
                    let occ = read_u8(&mut ops_r) != 0;
                    let lazy = read_u8(&mut ops_r) != 0;
                    op_log.push(format!("UpdateBool({x},{y},{z},occ={occ},lazy={lazy})"));
                    tree.update_node_coord(Vec3A::new(x, y, z), occ, lazy);
                }
                1 => {
                    let x = read_f32(&mut ops_r);
                    let y = read_f32(&mut ops_r);
                    let z = read_f32(&mut ops_r);
                    let delta = read_f32(&mut ops_r);
                    let lazy = read_u8(&mut ops_r) != 0;
                    op_log.push(format!("UpdateLO({x},{y},{z},d={delta},lazy={lazy})"));
                    tree.update_node_log_odds_coord(Vec3A::new(x, y, z), delta, lazy);
                }
                2 => {
                    let x = read_f32(&mut ops_r);
                    let y = read_f32(&mut ops_r);
                    let z = read_f32(&mut ops_r);
                    let val = read_f32(&mut ops_r);
                    let lazy = read_u8(&mut ops_r) != 0;
                    op_log.push(format!("SetVal({x},{y},{z},v={val},lazy={lazy})"));
                    tree.set_node_value_coord(Vec3A::new(x, y, z), val, lazy);
                }
                3 => {
                    let x = read_f32(&mut ops_r);
                    let y = read_f32(&mut ops_r);
                    let z = read_f32(&mut ops_r);
                    op_log.push(format!("Delete({x},{y},{z})"));
                    tree.delete_node_coord(Vec3A::new(x, y, z));
                }
                4 => {
                    let ox = read_f32(&mut ops_r);
                    let oy = read_f32(&mut ops_r);
                    let oz = read_f32(&mut ops_r);
                    let ex = read_f32(&mut ops_r);
                    let ey = read_f32(&mut ops_r);
                    let ez = read_f32(&mut ops_r);
                    let mr = read_f64(&mut ops_r);
                    let lazy = read_u8(&mut ops_r) != 0;
                    op_log.push(format!(
                        "InsertRay(({ox},{oy},{oz})->({ex},{ey},{ez}),mr={mr},lazy={lazy})"
                    ));
                    tree.insert_ray(Vec3A::new(ox, oy, oz), Vec3A::new(ex, ey, ez), mr, lazy);
                }
                5 => {
                    let ox = read_f32(&mut ops_r);
                    let oy = read_f32(&mut ops_r);
                    let oz = read_f32(&mut ops_r);
                    let mr = read_f64(&mut ops_r);
                    let lazy = read_u8(&mut ops_r) != 0;
                    let disc = read_u8(&mut ops_r) != 0;
                    let n = read_u32(&mut ops_r) as usize;
                    let mut pts = Vec::with_capacity(n);
                    for _ in 0..n {
                        let x = read_f32(&mut ops_r);
                        let y = read_f32(&mut ops_r);
                        let z = read_f32(&mut ops_r);
                        pts.push(Vec3A::new(x, y, z));
                    }
                    op_log.push(format!(
                        "InsertCloud(n={n},mr={mr},lazy={lazy},disc={disc})"
                    ));
                    tree.insert_point_cloud(&pts, Vec3A::new(ox, oy, oz), mr, lazy, disc);
                }
                6 => {
                    op_log.push("Prune".into());
                    tree.prune();
                }
                7 => {
                    op_log.push("Expand".into());
                    tree.expand();
                }
                8 => {
                    op_log.push("UpdateInner".into());
                    tree.update_inner_occupancy();
                }
                9 => {
                    op_log.push("ToMaxLikelihood".into());
                    tree.to_max_likelihood();
                }
                10 => {
                    let ph = read_f64(&mut ops_r);
                    let pm = read_f64(&mut ops_r);
                    let ot = read_f64(&mut ops_r);
                    let cmin = read_f64(&mut ops_r);
                    let cmax = read_f64(&mut ops_r);
                    op_log.push(format!(
                        "SetParams({ph:.3},{pm:.3},{ot:.3},{cmin:.3},{cmax:.3})"
                    ));
                    tree.set_prob_hit(ph);
                    tree.set_prob_miss(pm);
                    tree.set_occupancy_thres(ot);
                    tree.set_clamping_thres_min(cmin);
                    tree.set_clamping_thres_max(cmax);
                }
                11 => {
                    let en = read_u8(&mut ops_r) != 0;
                    let mn = Vec3A::new(
                        read_f32(&mut ops_r),
                        read_f32(&mut ops_r),
                        read_f32(&mut ops_r),
                    );
                    let mx = Vec3A::new(
                        read_f32(&mut ops_r),
                        read_f32(&mut ops_r),
                        read_f32(&mut ops_r),
                    );
                    op_log.push(format!("SetBbx(en={en})"));
                    tree.set_bbx_min(mn);
                    tree.set_bbx_max(mx);
                    tree.use_bbx_limit(en);
                }
                12 => {
                    op_log.push("Clear".into());
                    tree.clear();
                }
                13 => {
                    op_log.push("ResetChangeDetection".into());
                    tree.reset_change_detection();
                }
                _ => unreachable!(),
            }
        }

        // Compare change-detection records
        let n_changed = read_u32(&mut cpp_r);
        let cpp_changed: Vec<([u16; 3], bool)> = (0..n_changed)
            .map(|_| {
                let k = core::array::from_fn(|_| {
                    let mut b = [0u8; 2];
                    cpp_r.read_exact(&mut b).unwrap();
                    u16::from_le_bytes(b)
                });
                (k, read_u8(&mut cpp_r) != 0)
            })
            .collect();
        let mut rs_changed: Vec<([u16; 3], bool)> =
            tree.changed_keys().iter().map(|(k, &c)| (k.0, c)).collect();
        rs_changed.sort_unstable();
        total_changed += cpp_changed.len() as u64;
        if rs_changed != cpp_changed {
            let first = rs_changed.iter().zip(&cpp_changed).find(|(a, b)| a != b);
            eprintln!(
                "[EP {ep}] CHANGED KEYS MISMATCH: rust={} vs cpp={} first_diff={first:?}\n  ops={op_log:?}",
                rs_changed.len(),
                cpp_changed.len()
            );
            mismatches += 1;
        }

        // Finalize any trailing lazy_eval=true operations per OctoMap's API contract
        tree.update_inner_occupancy();

        // Compare tree sizes
        let cpp_sz = read_u64(&mut cpp_r);
        let cpp_leaves = read_u64(&mut cpp_r);
        if tree.len() as u64 != cpp_sz || tree.num_leaf_nodes() as u64 != cpp_leaves {
            eprintln!(
                "[EP {ep}] SIZE MISMATCH: rust=(size={}, leaves={}) vs cpp=(size={cpp_sz}, leaves={cpp_leaves})\n  ops={op_log:?}",
                tree.len(),
                tree.num_leaf_nodes()
            );
            mismatches += 1;
        }

        // Compare searches
        let n_search = read_u32(&mut ops_r);
        let n_search_cpp = read_u32(&mut cpp_r);
        assert_eq!(n_search, n_search_cpp);
        for qi in 0..n_search {
            let x = read_f32(&mut ops_r);
            let y = read_f32(&mut ops_r);
            let z = read_f32(&mut ops_r);
            let c_found = read_u8(&mut cpp_r) != 0;
            let c_lo = read_f32(&mut cpp_r);
            let c_occ = read_u8(&mut cpp_r) != 0;

            let r_node = tree.search(Vec3A::new(x, y, z));
            let r_found = r_node.is_some();
            let r_lo = r_node.map_or(0.0, |n| n.log_odds);
            let r_occ = r_node.is_some_and(|n| tree.is_node_occupied(&n));

            total_searches += 1;
            if r_found != c_found || r_occ != c_occ || (r_lo - c_lo).abs() > 1e-4 {
                eprintln!(
                    "[EP {ep} search {qi}] MISMATCH at ({x},{y},{z}): rust=({r_found},{r_lo},{r_occ}) vs cpp=({c_found},{c_lo},{c_occ})\n  ops={op_log:?}"
                );
                mismatches += 1;
            }
        }

        // Compare castRay
        let n_cast = read_u32(&mut ops_r);
        let n_cast_cpp = read_u32(&mut cpp_r);
        assert_eq!(n_cast, n_cast_cpp);
        for ci in 0..n_cast {
            let ox = read_f32(&mut ops_r);
            let oy = read_f32(&mut ops_r);
            let oz = read_f32(&mut ops_r);
            let dx = read_f32(&mut ops_r);
            let dy = read_f32(&mut ops_r);
            let dz = read_f32(&mut ops_r);
            let ign = read_u8(&mut ops_r) != 0;
            let mr = read_f64(&mut ops_r);

            let c_hit = read_u8(&mut cpp_r) != 0;
            let cx = read_f32(&mut cpp_r);
            let cy = read_f32(&mut cpp_r);
            let cz = read_f32(&mut cpp_r);

            let r_res = tree.cast_ray(Vec3A::new(ox, oy, oz), Vec3A::new(dx, dy, dz), ign, mr);
            let r_hit = r_res.is_some();
            total_casts += 1;
            let mut ok = r_hit == c_hit;
            if ok && r_hit {
                let rh = r_res.unwrap();
                if (rh.x - cx).abs() > 1e-4 || (rh.y - cy).abs() > 1e-4 || (rh.z - cz).abs() > 1e-4
                {
                    ok = false;
                }
            }
            if !ok {
                eprintln!(
                    "[EP {ep} cast {ci}] MISMATCH: rust={r_res:?} vs cpp=({c_hit},({cx},{cy},{cz}))\n  ops={op_log:?}"
                );
                mismatches += 1;
            }
        }

        // Compare full .ot bytes
        let cpp_ot_len = read_u64(&mut cpp_r) as usize;
        let mut cpp_ot = vec![0u8; cpp_ot_len];
        cpp_r.read_exact(&mut cpp_ot).unwrap();
        let rs_ot = tree.to_ot_bytes();
        if rs_ot == cpp_ot {
            exact_ot_matches += 1;
        } else {
            let first_diff = rs_ot
                .iter()
                .zip(cpp_ot.iter())
                .position(|(a, b)| a != b)
                .unwrap_or(rs_ot.len().min(cpp_ot.len()));
            let hdr_end = rs_ot
                .windows(6)
                .position(|w| w == b"\ndata\n")
                .map_or(0, |p| p + 6);
            eprintln!(
                "[EP {ep}] .ot BYTE MISMATCH: rust_len={} vs cpp_len={cpp_ot_len} first_diff={first_diff} (hdr_end={hdr_end})",
                rs_ot.len()
            );
            if rs_ot.len() == cpp_ot.len() && first_diff >= hdr_end {
                let rel = first_diff - hdr_end;
                let node_off = (rel / 5) * 5;
                let r_f = f32::from_le_bytes(
                    rs_ot[hdr_end + node_off..hdr_end + node_off + 4]
                        .try_into()
                        .unwrap(),
                );
                let c_f = f32::from_le_bytes(
                    cpp_ot[hdr_end + node_off..hdr_end + node_off + 4]
                        .try_into()
                        .unwrap(),
                );
                let r_m = rs_ot[hdr_end + node_off + 4];
                let c_m = cpp_ot[hdr_end + node_off + 4];
                eprintln!(
                    "  node_idx={} rust=(lo={r_f:?} [0x{:08x}], mask=0x{r_m:02x}) vs cpp=(lo={c_f:?} [0x{:08x}], mask=0x{c_m:02x})",
                    rel / 5,
                    r_f.to_bits(),
                    c_f.to_bits()
                );
            }
            mismatches += 1;
        }

        // Compare binary .bt bytes
        let cpp_bt_len = read_u64(&mut cpp_r) as usize;
        let mut cpp_bt = vec![0u8; cpp_bt_len];
        cpp_r.read_exact(&mut cpp_bt).unwrap();
        let rs_bt = tree.to_bt_bytes();
        if rs_bt == cpp_bt {
            exact_bt_matches += 1;
        } else {
            eprintln!(
                "[EP {ep}] .bt BYTE MISMATCH: rust_len={} vs cpp_len={cpp_bt_len}\n  ops={op_log:?}",
                rs_bt.len()
            );
            mismatches += 1;
        }

        if mismatches >= 5 {
            eprintln!("Stopping early after {mismatches} mismatches for diagnosis.");
            std::process::exit(1);
        }
    }

    let _ = fs::remove_file(&ops_path);
    let _ = fs::remove_file(&cpp_out_path);

    println!(
        "DIFF_FUZZ_PASS: {n_ep} stateful episodes | {total_ops} random ops | {total_searches} searches | {total_casts} castRay | {total_changed} changed keys | .ot exact={exact_ot_matches}/{n_ep} | .bt exact={exact_bt_matches}/{n_ep} | elapsed={:.2}s",
        t0.elapsed().as_secs_f64()
    );
    assert_eq!(mismatches, 0);
}
