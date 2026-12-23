//! Strictly fair 1-core vs 1-core (+ 8-core) comparison of `octomap-rs` against
//! C++ OctoMap 1.10 AND C++ Bonxai 2023 on real Freiburg 3D laser scans (`scan.dat`)
//! and robotics stress scenes.

use std::fs::File;
use std::hint::black_box;
use std::io::{BufRead, BufReader};
use std::time::Instant;

use glam::Vec3A;
use octomap_core::OcTree;

fn ms_since(t0: Instant) -> f64 {
    t0.elapsed().as_secs_f64() * 1000.0
}

/// Maps built inside a timed region are parked here and dropped after the clock stops,
/// so timings measure the operation itself, not tree teardown (applied identically in C++).
static KEEP: std::sync::Mutex<Vec<Box<dyn std::any::Any + Send>>> =
    std::sync::Mutex::new(Vec::new());

fn keep<T: Send + 'static>(v: T) {
    KEEP.lock().unwrap().push(Box::new(v));
}

fn median_ms<F: FnMut()>(iters: usize, mut f: F) -> f64 {
    let mut t = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        t.push(ms_since(t0));
        KEEP.lock().unwrap().clear();
    }
    t.sort_by(|a, b| a.total_cmp(b));
    t[t.len() / 2]
}

fn load_xyz_file(path: &str) -> Vec<Vec3A> {
    let f = File::open(path).expect("open freiburg_scan.dat");
    let reader = BufReader::new(f);
    let mut pts = Vec::with_capacity(90_000);
    for line in reader.lines().map_while(Result::ok) {
        let mut it = line.split_whitespace();
        if let (Some(sx), Some(sy), Some(sz)) = (it.next(), it.next(), it.next()) {
            if let (Ok(x), Ok(y), Ok(z)) = (sx.parse::<f32>(), sy.parse::<f32>(), sz.parse::<f32>())
            {
                pts.push(Vec3A::new(x, y, z));
            }
        }
    }
    pts
}

fn gen_outdoor_lidar() -> Vec<Vec3A> {
    let mut pts = Vec::with_capacity(131_072);
    let pi = std::f32::consts::PI;
    for ring in 0..128 {
        let elev = (-22.5 + 45.0 * (ring as f32 / 127.0)) * (pi / 180.0);
        let (se, ce) = elev.sin_cos();
        for az in 0..1024 {
            let yaw = (2.0 * pi) * (az as f32 / 1024.0);
            let dx = ce * yaw.cos();
            let dy = ce * yaw.sin();
            let dz = se;
            let mut dist = 75.0f32;
            if dz < -1e-4 {
                dist = dist.min(-1.8 / dz);
            }
            if dy.abs() > 1e-4 {
                dist = dist.min(18.0 / dy.abs());
            }
            let modx = (yaw * 6.0).sin().abs();
            if modx > 0.85 && dz.abs() < 0.15 {
                dist = dist.min(12.0 + 15.0 * (1.0 - modx));
            }
            dist = dist.max(1.0);
            pts.push(Vec3A::new(dx * dist, dy * dist, dz * dist));
        }
    }
    pts
}

fn gen_tabletop(n: usize) -> Vec<Vec3A> {
    let mut pts = Vec::with_capacity(n);
    let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
    for i in 0..n {
        let u = (i as f32 + 0.5) / n as f32;
        let theta = golden * i as f32;
        let x = 0.4 + 1.2 * u;
        let y = -0.6 + 1.2 * (0.5 + 0.5 * theta.sin());
        let d1 = (x - 0.8) * (x - 0.8) + (y - 0.1) * (y - 0.1);
        let d2 = (x - 1.2) * (x - 1.2) + (y + 0.25) * (y + 0.25);
        let z = if d1 < 0.02 {
            0.18
        } else if d2 < 0.03 {
            0.25
        } else {
            0.0
        };
        pts.push(Vec3A::new(x, y, z));
    }
    pts
}

fn gen_cluttered_office(n: usize) -> Vec<Vec3A> {
    let mut pts = Vec::with_capacity(n);
    let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
    for i in 0..n {
        let t = (i as f32 + 0.5) / n as f32;
        let dz = 1.0 - 2.0 * t;
        let rxy = (1.0 - dz * dz).max(0.0).sqrt();
        let th = golden * i as f32;
        let dx = rxy * th.cos();
        let dy = rxy * th.sin();
        let mut dist = 16.0f32;
        if dx.abs() > 1e-5 {
            dist = dist.min(14.0 / dx.abs());
        }
        if dy.abs() > 1e-5 {
            dist = dist.min(10.0 / dy.abs());
        }
        if dz > 1e-5 {
            dist = dist.min(2.8 / dz);
        } else if dz < -1e-5 {
            dist = dist.min(1.2 / -dz);
        }
        if dx > 0.1 && (dy / dx).abs() > 0.3 {
            dist = dist.min(4.0 / dx);
        }
        if dy < -0.1 && (dx / dy).abs() < 0.6 {
            dist = dist.min(-3.5 / dy);
        }
        let clutter = (th * 11.0).sin() * (dz * 9.0).cos();
        if clutter > 0.6 {
            dist = dist.min(1.5 + 3.0 * (1.0 - clutter));
        }
        dist = dist.max(0.3);
        pts.push(Vec3A::new(dx * dist, dy * dist, dz * dist));
    }
    pts
}

fn bench_dataset(name: &str, pts: &[Vec3A], orig: Vec3A, res: f64, max_range: f64) {
    let rs_1c_dfalse = median_ms(3, || {
        let mut t = OcTree::new(res);
        t.insert_point_cloud_single_thread(black_box(pts), orig, max_range, false, false);
        black_box(t.len());
        keep(t);
    });
    let rs_1c_dtrue = median_ms(3, || {
        let mut t = OcTree::new(res);
        t.insert_point_cloud_single_thread(black_box(pts), orig, max_range, false, true);
        black_box(t.len());
        keep(t);
    });
    let rs_8c_dfalse = median_ms(3, || {
        let mut t = OcTree::new(res);
        t.insert_point_cloud(black_box(pts), orig, max_range, false, false);
        black_box(t.len());
        keep(t);
    });
    let rs_8c_dtrue = median_ms(3, || {
        let mut t = OcTree::new(res);
        t.insert_point_cloud(black_box(pts), orig, max_range, false, true);
        black_box(t.len());
        keep(t);
    });

    let mut t = OcTree::new(res);
    t.insert_point_cloud(pts, orig, max_range, false, true);
    t.shrink_to_fit();
    let mem_mib = t.memory_usage() as f64 / (1024.0 * 1024.0);

    let nq = 200_000usize;
    let mut qs = Vec::with_capacity(nq);
    for i in 0..nq {
        let p = pts[i % pts.len()];
        if i < nq / 2 {
            qs.push(p);
        } else {
            qs.push(p + Vec3A::new(100.0, 100.0, 50.0));
        }
    }
    let mut hits = 0usize;
    let rs_q1c = median_ms(5, || {
        let mut h = 0usize;
        for &q in &qs {
            if t.search(black_box(q))
                .is_some_and(|n| t.is_node_occupied(&n))
            {
                h += 1;
            }
        }
        hits = h;
    });
    let rs_q8c = median_ms(5, || {
        let res = t.search_batch(black_box(&qs));
        hits = res
            .iter()
            .filter(|o| o.is_some_and(|n| t.is_node_occupied(&n)))
            .count();
    });

    println!(
        "RS_COMPARE {name} pts={} rs_1c_dfalse={rs_1c_dfalse:.3} rs_1c_dtrue={rs_1c_dtrue:.3} rs_8c_dfalse={rs_8c_dfalse:.3} rs_8c_dtrue={rs_8c_dtrue:.3} rs_q200k_1c={rs_q1c:.3} rs_q200k_8c={rs_q8c:.3} rs_mem_mib={mem_mib:.3} hits={hits}",
        pts.len()
    );
}

fn main() {
    println!("=== Rust octomap-rs (1-core vs 8-core, --release) ===");
    let freiburg = load_xyz_file("/tmp/freiburg_scan.dat");
    bench_dataset("freiburg_scan_0.05m", &freiburg, Vec3A::ZERO, 0.05, -1.0);
    bench_dataset("freiburg_scan_0.02m", &freiburg, Vec3A::ZERO, 0.02, -1.0);
    bench_dataset(
        "outdoor_131k_0.10m",
        &gen_outdoor_lidar(),
        Vec3A::ZERO,
        0.10,
        60.0,
    );
    bench_dataset(
        "office_80k_0.05m",
        &gen_cluttered_office(80_000),
        Vec3A::ZERO,
        0.05,
        -1.0,
    );
    bench_dataset(
        "tabletop_100k_0.01m",
        &gen_tabletop(100_000),
        Vec3A::new(0.0, 0.0, 0.8),
        0.01,
        3.0,
    );
}
