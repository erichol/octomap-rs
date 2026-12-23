//! One workload per process, for OS peak-RSS measurement by `benchmarks/python/bench_memory.py`.
//! Mirrors `benchmarks/cpp/bench_memory.cpp` exactly. Thread count comes from `RAYON_NUM_THREADS`.
//!
//!   bench_memory freiburg_2cm | decay | esdf | castray

use glam::Vec3A;
use octomap_core::{OcTree, OcTreeStamped};
use std::io::{BufRead, BufReader};

fn gen_office(n: usize) -> Vec<Vec3A> {
    let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
    (0..n)
        .map(|i| {
            let t = (i as f32 + 0.5) / n as f32;
            let dz = 1.0 - 2.0 * t;
            let rxy = (1.0 - dz * dz).max(0.0).sqrt();
            let th = golden * i as f32;
            let (dx, dy) = (rxy * th.cos(), rxy * th.sin());
            let mut dist = 10.0f32;
            if dx.abs() > 1e-5 {
                dist = dist.min(6.0 / dx.abs());
            }
            if dy.abs() > 1e-5 {
                dist = dist.min(6.0 / dy.abs());
            }
            if dz > 1e-5 {
                dist = dist.min(2.2 / dz);
            } else if dz < -1e-5 {
                dist = dist.min(1.2 / -dz);
            }
            let pillar = (th * 9.0).sin() * (dz * 7.0).cos();
            if pillar > 0.65 {
                dist = dist.min(1.5 + 2.5 * (1.0 - pillar));
            }
            dist = dist.max(0.3);
            Vec3A::new(dx * dist, dy * dist, dz * dist)
        })
        .collect()
}

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("freiburg_2cm") => {
            let f =
                std::fs::File::open("/tmp/freiburg_scan.dat").expect("open /tmp/freiburg_scan.dat");
            let pts: Vec<Vec3A> = BufReader::new(f)
                .lines()
                .map_while(Result::ok)
                .filter_map(|l| {
                    let v: Vec<f32> = l
                        .split_whitespace()
                        .filter_map(|s| s.parse().ok())
                        .collect();
                    (v.len() >= 3).then(|| Vec3A::new(v[0], v[1], v[2]))
                })
                .collect();
            let mut t = OcTree::new(0.02);
            t.insert_point_cloud(&pts, Vec3A::ZERO, -1.0, false, false);
            println!("nodes={}", t.len());
        }
        Some("decay") => {
            let pts = gen_office(50_000);
            let mut st = OcTreeStamped::new(0.05);
            st.insert_point_cloud_stamped(&pts, Vec3A::ZERO, 100, 10.0, false, false);
            st.degrade_outdated_nodes_at(200, 10);
            println!("nodes={}", st.len());
        }
        Some("esdf") => {
            let pts = gen_office(60_000);
            let mut office = OcTree::new(0.05);
            office.insert_point_cloud(&pts, Vec3A::ZERO, -1.0, false, false);
            let e = office.compute_esdf_bbx(
                Vec3A::new(-6.0, -6.0, -1.5),
                Vec3A::new(6.0, 6.0, 2.5),
                2.5,
                false,
            );
            println!("nodes={} dims={:?}", office.len(), e.dims());
        }
        Some("castray") => {
            let tree =
                OcTree::read_bt_file("verification/golden-master/fixtures/geb079.bt").unwrap();
            let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
            let dirs: Vec<Vec3A> = (0..100_000)
                .map(|i| {
                    let t = (i as f32 + 0.5) / 100_000.0;
                    let z = 1.0 - 2.0 * t;
                    let r = (1.0 - z * z).max(0.0).sqrt();
                    let th = golden * i as f32;
                    Vec3A::new(r * th.cos(), r * th.sin(), z)
                })
                .collect();
            let res = tree.cast_ray_batch_from_origin(Vec3A::new(0.0, 0.0, 1.0), &dirs, true, 20.0);
            println!("hits={}", res.iter().filter(|x| x.is_some()).count());
        }
        _ => {
            eprintln!("usage: bench_memory freiburg_2cm|decay|esdf|castray");
            std::process::exit(1);
        }
    }
}
