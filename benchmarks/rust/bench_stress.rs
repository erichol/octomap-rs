//! Diverse, difficult robotics stress benchmark suite for `octomap-rs` v3
//! matching `verification/golden-master/bench_stress.cpp` and `benches/bench_python.py`.

use std::hint::black_box;
use std::time::Instant;

use glam::Vec3A;
use octomap_core::{Color, ColorOcTree, OcTree};
use rayon::prelude::*;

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

fn gen_tabletop_1cm(n: usize) -> Vec<Vec3A> {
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
        } else if x > 1.45 {
            0.4 * (0.5 + 0.5 * (theta * 3.0).cos())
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

fn gen_dynamic_frame(n: usize, frame: i32) -> Vec<Vec3A> {
    let mut pts = Vec::with_capacity(n);
    let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
    let box_x = -3.0 + 0.3 * frame as f32;
    let box_y = (frame as f32 * 0.4).sin() * 2.0;
    for i in 0..n {
        let t = (i as f32 + 0.5) / n as f32;
        let dz = 1.0 - 2.0 * t;
        let rxy = (1.0 - dz * dz).max(0.0).sqrt();
        let th = golden * i as f32;
        let dx = rxy * th.cos();
        let dy = rxy * th.sin();

        let mut dist = 12.0f32;
        if dx.abs() > 1e-5 {
            dist = dist.min(6.0 / dx.abs());
        }
        if dy.abs() > 1e-5 {
            dist = dist.min(5.0 / dy.abs());
        }
        if dz > 1e-5 {
            dist = dist.min(2.2 / dz);
        } else if dz < -1e-5 {
            dist = dist.min(1.2 / -dz);
        }
        let (ocx, ocy, ocz) = (-box_x, -box_y, -0.3f32);
        let b = dx * ocx + dy * ocy + dz * ocz;
        let c = ocx * ocx + ocy * ocy + ocz * ocz - 0.85 * 0.85;
        let disc = b * b - c;
        if disc > 0.0 {
            let hit = -b - disc.sqrt();
            if hit > 0.4 && hit < dist {
                dist = hit;
            }
        }
        pts.push(Vec3A::new(dx * dist, dy * dist, dz * dist));
    }
    pts
}

fn gen_extreme_multiscale(n: usize) -> Vec<Vec3A> {
    let mut pts = Vec::with_capacity(n);
    let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
    for i in 0..n {
        let t = (i as f32 + 0.5) / n as f32;
        let dz = 1.0 - 2.0 * t;
        let rxy = (1.0 - dz * dz).max(0.0).sqrt();
        let th = golden * i as f32;
        let r = 10.0 + 50.0 * (0.5 + 0.5 * (th * 5.0).sin());
        pts.push(Vec3A::new(
            300.0 + rxy * th.cos() * r,
            -250.0 + rxy * th.sin() * r,
            80.0 + dz * 25.0,
        ));
    }
    pts
}

fn gen_drone_corridor_frame(n: usize, frame: i32) -> (Vec<Vec3A>, Vec3A) {
    let mut pts = Vec::with_capacity(n);
    let ox = frame as f32 * 2.0;
    let oy = 3.0 * (frame as f32 * 0.25).sin();
    let oz = 1.5 + 0.5 * (frame as f32 * 0.2).cos();
    let origin = Vec3A::new(ox, oy, oz);
    let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
    for i in 0..n {
        let t = (i as f32 + 0.5) / n as f32;
        let dz = 1.0 - 2.0 * t;
        let rxy = (1.0 - dz * dz).max(0.0).sqrt();
        let th = golden * i as f32;
        let dx = rxy * th.cos();
        let dy = rxy * th.sin();
        let mut dist = 18.0f32;
        if dx.abs() > 1e-4 {
            dist = dist.min(15.0 / dx.abs());
        }
        if dy.abs() > 1e-4 {
            dist = dist.min(4.0 / dy.abs());
        }
        if dz > 1e-4 {
            dist = dist.min(2.5 / dz);
        } else if dz < -1e-4 {
            dist = dist.min(1.5 / -dz);
        }
        let arch = ((ox + dx * dist) * 0.8).sin();
        if arch > 0.85 {
            dist = dist.min(3.0 + 4.0 * (1.0 - arch));
        }
        dist = dist.max(0.5);
        pts.push(Vec3A::new(ox + dx * dist, oy + dy * dist, oz + dz * dist));
    }
    (pts, origin)
}

fn gen_vga_rgbd_640x480() -> (Vec<Vec3A>, Vec<Color>) {
    let mut pts = Vec::with_capacity(640 * 480);
    let mut cols = Vec::with_capacity(640 * 480);
    let mut i = 0usize;
    for v in 0..480 {
        let ny = -(v as f32 - 240.0) / 525.0;
        for u in 0..640 {
            let nx = -(u as f32 - 320.0) / 525.0;
            let mut depth = 4.2 - 0.6 * nx.abs() - 0.4 * ny.abs();
            if u > 180 && u < 440 && v > 220 && v < 420 {
                depth = 1.4 + 0.35 * (nx * 8.0).sin() * (ny * 8.0).cos();
            } else if v >= 420 {
                depth = 0.8 + 2.0 * (480.0 - v as f32) / 60.0;
            }
            pts.push(Vec3A::new(depth, nx * depth, ny * depth));
            cols.push(Color::new(
                (i & 255) as u8,
                ((i >> 3) & 255) as u8,
                ((i >> 6) & 255) as u8,
            ));
            i += 1;
        }
    }
    (pts, cols)
}

fn gen_hotspot_cluster(n: usize) -> Vec<Vec3A> {
    let mut pts = Vec::with_capacity(n);
    let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
    for i in 0..n {
        let u = (i as f32 + 0.5) / n as f32;
        let th = golden * i as f32;
        let x = 0.75 + 0.25 * (th * 3.0).cos() * u;
        let y = 0.25 * th.sin() * u.sqrt();
        let z = 0.25 * th.cos() * (1.0 - 0.5 * u).sqrt();
        pts.push(Vec3A::new(x, y, z));
    }
    pts
}

fn main() {
    println!("=== Rust octomap-rs v3 Diverse Stress Benchmark (--release) ===");

    // S1: Outdoor 131k LiDAR (res=0.10m, max_range=60m)
    {
        let pts = gen_outdoor_lidar();
        let mut nodes = 0;
        let ms_1t = median_ms(3, || {
            let mut t = OcTree::new(0.10);
            t.insert_point_cloud_single_thread(black_box(&pts), Vec3A::ZERO, 60.0, false, false);
            nodes = t.len();
            keep(t);
        });
        let ms_8t = median_ms(3, || {
            let mut t = OcTree::new(0.10);
            t.insert_point_cloud(black_box(&pts), Vec3A::ZERO, 60.0, false, false);
            nodes = t.len();
            keep(t);
        });
        println!("STRESS s1_outdoor_131k ms_1t={ms_1t:.3} ms_8t={ms_8t:.3} nodes={nodes}");
    }

    // S2: Tabletop 1cm manipulation (100k OcTree + 100k ColorOcTree)
    {
        let pts = gen_tabletop_1cm(100_000);
        let origin = Vec3A::new(0.0, 0.0, 0.8);
        let mut nodes = 0;
        let ms_1t = median_ms(3, || {
            let mut t = OcTree::new(0.01);
            t.insert_point_cloud_single_thread(black_box(&pts), origin, 3.0, false, false);
            nodes = t.len();
            keep(t);
        });
        let ms_8t = median_ms(3, || {
            let mut t = OcTree::new(0.01);
            t.insert_point_cloud(black_box(&pts), origin, 3.0, false, false);
            nodes = t.len();
            keep(t);
        });
        println!("STRESS s2_tabletop_1cm_100k ms_1t={ms_1t:.3} ms_8t={ms_8t:.3} nodes={nodes}");

        let colors: Vec<Color> = (0..100_000)
            .map(|i| {
                Color::new(
                    (i & 255) as u8,
                    ((i * 5) & 255) as u8,
                    ((i * 9) & 255) as u8,
                )
            })
            .collect();
        let pool_1t = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let ms_c1 = median_ms(3, || {
            pool_1t.install(|| {
                let mut ct = ColorOcTree::new(0.01);
                ct.insert_colored_point_cloud(&pts, &colors, origin, 3.0, false, false);
                nodes = ct.len();
                keep(ct);
            });
        });
        let ms_c8 = median_ms(3, || {
            let mut ct = ColorOcTree::new(0.01);
            ct.insert_colored_point_cloud(&pts, &colors, origin, 3.0, false, false);
            nodes = ct.len();
            keep(ct);
        });
        println!(
            "STRESS s2_tabletop_1cm_color_100k ms_1t={ms_c1:.3} ms_8t={ms_c8:.3} nodes={nodes}"
        );
    }

    // S3: Cluttered multi-room office (80k rays, res=0.05m)
    {
        let pts = gen_cluttered_office(80_000);
        let mut nodes = 0;
        let ms_1t = median_ms(3, || {
            let mut t = OcTree::new(0.05);
            t.insert_point_cloud_single_thread(black_box(&pts), Vec3A::ZERO, -1.0, false, false);
            nodes = t.len();
            keep(t);
        });
        let ms_8t = median_ms(3, || {
            let mut t = OcTree::new(0.05);
            t.insert_point_cloud(black_box(&pts), Vec3A::ZERO, -1.0, false, false);
            nodes = t.len();
            keep(t);
        });
        println!("STRESS s3_cluttered_office_80k ms_1t={ms_1t:.3} ms_8t={ms_8t:.3} nodes={nodes}");
    }

    // S4: Dynamic obstacle stress (20 frames x 15k = 300k rays, res=0.05m)
    {
        let frames: Vec<Vec<Vec3A>> = (0..20).map(|f| gen_dynamic_frame(15_000, f)).collect();
        let mut nodes = 0;
        let ms_1t = median_ms(3, || {
            let mut t = OcTree::new(0.05);
            for f in &frames {
                t.insert_point_cloud_single_thread(f, Vec3A::ZERO, -1.0, false, false);
            }
            nodes = t.len();
            keep(t);
        });
        let ms_8t = median_ms(3, || {
            let mut t = OcTree::new(0.05);
            for f in &frames {
                t.insert_point_cloud(f, Vec3A::ZERO, -1.0, false, false);
            }
            nodes = t.len();
            keep(t);
        });
        println!("STRESS s4_dynamic_20x15k ms_1t={ms_1t:.3} ms_8t={ms_8t:.3} nodes={nodes}");
    }

    // S5: High range-cutoff truncation (max_range=4.0m on 80k office rays)
    {
        let pts = gen_cluttered_office(80_000);
        let mut nodes = 0;
        let ms_1t = median_ms(3, || {
            let mut t = OcTree::new(0.05);
            t.insert_point_cloud_single_thread(black_box(&pts), Vec3A::ZERO, 4.0, false, false);
            nodes = t.len();
            keep(t);
        });
        let ms_8t = median_ms(3, || {
            let mut t = OcTree::new(0.05);
            t.insert_point_cloud(black_box(&pts), Vec3A::ZERO, 4.0, false, false);
            nodes = t.len();
            keep(t);
        });
        println!("STRESS s5_maxrange_cutoff_80k ms_1t={ms_1t:.3} ms_8t={ms_8t:.3} nodes={nodes}");
    }

    // S6: Extreme multi-scale coordinates (+-400m drone corridor, 40k rays, res=0.10m)
    {
        let pts = gen_extreme_multiscale(40_000);
        let origin = Vec3A::new(300.0, -250.0, 80.0);
        let mut nodes = 0;
        let ms_1t = median_ms(3, || {
            let mut t = OcTree::new(0.10);
            t.insert_point_cloud_single_thread(black_box(&pts), origin, 60.0, false, false);
            nodes = t.len();
            keep(t);
        });
        let ms_8t = median_ms(3, || {
            let mut t = OcTree::new(0.10);
            t.insert_point_cloud(black_box(&pts), origin, 60.0, false, false);
            nodes = t.len();
            keep(t);
        });
        println!("STRESS s6_extreme_coords_40k ms_1t={ms_1t:.3} ms_8t={ms_8t:.3} nodes={nodes}");
    }

    // S7, S8, S9 on real Freiburg geb079.bt
    {
        let tree = OcTree::read_bt_file("verification/golden-master/fixtures/geb079.bt").unwrap();

        // S7: 100,000 castRay (1-core vs 8-core parallel cast_ray_batch)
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
        let orig = Vec3A::new(0.0, 0.0, 1.0);
        let mut hits = 0usize;
        let ms_cast_1t = median_ms(3, || {
            let mut h = 0usize;
            for &d in &dirs {
                if tree.cast_ray(orig, black_box(d), true, 20.0).is_some() {
                    h += 1;
                }
            }
            hits = h;
        });
        let ms_cast_8t = median_ms(3, || {
            let res = tree.cast_ray_batch_from_origin(orig, black_box(&dirs), true, 20.0);
            hits = res.iter().filter(|x| x.is_some()).count();
        });
        println!("STRESS s7_castray_100k ms_1t={ms_cast_1t:.3} ms_8t={ms_cast_8t:.3} hits={hits}");

        // S8: 200 local 3m x 3m x 2m MoveIt/Nav2 BBX extractions across geb079.bt (1c & 8c)
        let windows: Vec<(Vec3A, Vec3A)> = (0..200)
            .map(|w| {
                let cx = -4.0 + (w % 20) as f32 * 1.5;
                let cy = -4.0 + (w / 20) as f32 * 1.0;
                (
                    Vec3A::new(cx - 1.5, cy - 1.5, 0.0),
                    Vec3A::new(cx + 1.5, cy + 1.5, 2.0),
                )
            })
            .collect();
        let mut total_bbx = 0usize;
        let ms_bbx_1t = median_ms(5, || {
            let mut count = 0usize;
            for &(bmin, bmax) in &windows {
                for (_, n) in tree.iter_leaves_bbx(bmin, bmax) {
                    if tree.is_node_occupied(&n) {
                        count += 1;
                    }
                }
            }
            total_bbx = count;
        });
        let ms_bbx_8t = median_ms(5, || {
            let count: usize = windows
                .par_iter()
                .map(|&(bmin, bmax)| {
                    tree.iter_leaves_bbx(bmin, bmax)
                        .filter(|(_, n)| tree.is_node_occupied(n))
                        .count()
                })
                .sum();
            total_bbx = count;
        });
        println!("STRESS s8_bbx_200_windows ms_1t={ms_bbx_1t:.3} ms_8t={ms_bbx_8t:.3} occ_leaves={total_bbx}");

        // S9: 200,000 batch searches (100k in-map + 100k out-of-map) — 1t & 8t
        let mut queries: Vec<Vec3A> = tree
            .iter_leaves()
            .take(100_000)
            .map(|(mk, _)| tree.key_to_coord_at_depth(mk.to_key(), mk.depth()))
            .collect();
        for i in 0..100_000 {
            let p = queries[i];
            queries.push(Vec3A::new(p.x + 100.0, p.y + 100.0, p.z + 50.0));
        }
        let mut sh = 0usize;
        let ms_s1 = median_ms(5, || {
            let mut h = 0usize;
            for &q in &queries {
                if tree.search(black_box(q)).is_some() {
                    h += 1;
                }
            }
            sh = h;
        });
        let ms_s8 = median_ms(5, || {
            let res = tree.search_batch(black_box(&queries));
            sh = res.iter().filter(|x| x.is_some()).count();
        });
        println!("STRESS s9_search_200k ms_1t={ms_s1:.3} ms_8t={ms_s8:.3} hits={sh}");
    }

    // S10: Dense 1cm tabletop with discretize=true
    {
        let pts = gen_tabletop_1cm(100_000);
        let origin = Vec3A::new(0.0, 0.0, 0.8);
        let mut nodes = 0;
        let ms_1t = median_ms(3, || {
            let mut t = OcTree::new(0.01);
            t.insert_point_cloud_single_thread(black_box(&pts), origin, 3.0, false, true);
            nodes = t.len();
            keep(t);
        });
        let ms_8t = median_ms(3, || {
            let mut t = OcTree::new(0.01);
            t.insert_point_cloud(black_box(&pts), origin, 3.0, false, true);
            nodes = t.len();
            keep(t);
        });
        println!(
            "STRESS s10_tabletop_discretize_100k ms_1t={ms_1t:.3} ms_8t={ms_8t:.3} nodes={nodes}"
        );
    }

    // S11: Multi-pose 3D drone SLAM tunnel (30 poses x 10k = 300k rays, res=0.10m)
    {
        let frames: Vec<(Vec<Vec3A>, Vec3A)> = (0..30)
            .map(|f| gen_drone_corridor_frame(10_000, f))
            .collect();
        let mut nodes = 0;
        let ms_1t = median_ms(3, || {
            let mut t = OcTree::new(0.10);
            for (pts, orig) in &frames {
                t.insert_point_cloud_single_thread(pts, *orig, 20.0, false, false);
            }
            nodes = t.len();
            keep(t);
        });
        let ms_8t = median_ms(3, || {
            let mut t = OcTree::new(0.10);
            for (pts, orig) in &frames {
                t.insert_point_cloud(pts, *orig, 20.0, false, false);
            }
            nodes = t.len();
            keep(t);
        });
        println!("STRESS s11_drone_slam_30x10k ms_1t={ms_1t:.3} ms_8t={ms_8t:.3} nodes={nodes}");
    }

    // S12: Full VGA 640x480 RGB-D frame (307,200 colored points, res=0.02m, ColorOcTree)
    {
        let (pts, cols) = gen_vga_rgbd_640x480();
        let mut nodes = 0;
        let pool_1t = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let ms_1t = median_ms(3, || {
            pool_1t.install(|| {
                let mut ct = ColorOcTree::new(0.02);
                ct.insert_colored_point_cloud(&pts, &cols, Vec3A::ZERO, 5.0, false, false);
                nodes = ct.len();
                keep(ct);
            });
        });
        let ms_8t = median_ms(3, || {
            let mut ct = ColorOcTree::new(0.02);
            ct.insert_colored_point_cloud(&pts, &cols, Vec3A::ZERO, 5.0, false, false);
            nodes = ct.len();
            keep(ct);
        });
        println!("STRESS s12_vga_rgbd_307k_color ms_1t={ms_1t:.3} ms_8t={ms_8t:.3} nodes={nodes}");
    }

    // S13: Large-scale 16.6M-node outdoor LiDAR map — 25k castRay (ignore_unknown=true, 60m)
    {
        let pts = gen_outdoor_lidar();
        let mut t = OcTree::new(0.10);
        t.insert_point_cloud(&pts, Vec3A::ZERO, 60.0, false, false);
        let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
        let dirs: Vec<Vec3A> = (0..25_000)
            .map(|i| {
                let u = (i as f32 + 0.5) / 25_000.0;
                let z = 1.0 - 2.0 * u;
                let r = (1.0 - z * z).max(0.0).sqrt();
                let th = golden * i as f32;
                Vec3A::new(r * th.cos(), r * th.sin(), z)
            })
            .collect();
        let orig = Vec3A::new(0.0, 0.0, 0.5);
        let mut hits = 0usize;
        let ms_1t = median_ms(3, || {
            let mut h = 0usize;
            for &d in &dirs {
                if t.cast_ray(orig, black_box(d), true, 60.0).is_some() {
                    h += 1;
                }
            }
            hits = h;
        });
        let ms_8t = median_ms(3, || {
            let res = t.cast_ray_batch_from_origin(orig, black_box(&dirs), true, 60.0);
            hits = res.iter().filter(|x| x.is_some()).count();
        });
        println!("STRESS s13_outdoor_castray_25k ms_1t={ms_1t:.3} ms_8t={ms_8t:.3} hits={hits}");
    }

    // S14: Adversarial single-cluster hotspot (100k rays targeting one 0.5m cube, res=0.02m)
    {
        let pts = gen_hotspot_cluster(100_000);
        let mut nodes = 0;
        let ms_1t = median_ms(3, || {
            let mut t = OcTree::new(0.02);
            t.insert_point_cloud_single_thread(black_box(&pts), Vec3A::ZERO, -1.0, false, false);
            nodes = t.len();
            keep(t);
        });
        let ms_8t = median_ms(3, || {
            let mut t = OcTree::new(0.02);
            t.insert_point_cloud(black_box(&pts), Vec3A::ZERO, -1.0, false, false);
            nodes = t.len();
            keep(t);
        });
        println!("STRESS s14_hotspot_cluster_100k ms_1t={ms_1t:.3} ms_8t={ms_8t:.3} nodes={nodes}");
    }

    // S15: Full persistence + maintenance pipeline on 3.7M-node cluttered office map
    {
        let pts = gen_cluttered_office(80_000);
        let mut base = OcTree::new(0.05);
        base.insert_point_cloud(&pts, Vec3A::ZERO, -1.0, false, false);
        let mut final_nodes = 0usize;
        let ms = median_ms(3, || {
            let mut t = base.clone();
            t.expand();
            t.prune();
            t.write_ot_file("/tmp/octomap_stress_s15_rs.ot").unwrap();
            let _ot = OcTree::read_ot_file("/tmp/octomap_stress_s15_rs.ot").unwrap();
            t.write_bt_file("/tmp/octomap_stress_s15_rs.bt").unwrap();
            let bt = OcTree::read_bt_file("/tmp/octomap_stress_s15_rs.bt").unwrap();
            final_nodes = bt.len();
            keep(t);
        });
        println!("STRESS s15_maint_io_pipeline_3.7M ms={ms:.3} nodes={final_nodes}");
    }
}
