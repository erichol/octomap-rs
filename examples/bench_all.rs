//! Comprehensive apples-to-apples benchmark suite for `octomap-rs`
//! matching `golden-master/bench_all.cpp` input-for-input and operation-for-operation.

use std::hint::black_box;
use std::time::Instant;

use glam::{Mat4, Quat, Vec3, Vec3A};
use octomap_core::{Color, ColorOcTree, OcTree};

fn ms_since(t0: Instant) -> f64 {
    t0.elapsed().as_secs_f64() * 1000.0
}

fn generate_lidar_sweep(num_points: usize, ox: f32, oy: f32, oz: f32) -> Vec<Vec3A> {
    let mut pts = Vec::with_capacity(num_points);
    let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());

    for i in 0..num_points {
        let t = (i as f32 + 0.5) / num_points as f32;
        let z_dir = 1.0 - 2.0 * t;
        let r_xy = (1.0 - z_dir * z_dir).max(0.0).sqrt();
        let theta = golden * i as f32;
        let dx = r_xy * theta.cos();
        let dy = r_xy * theta.sin();
        let dz = z_dir;

        let mut dist = 15.0f32;
        if dx > 1e-6 {
            dist = dist.min((6.0 - ox) / dx);
        } else if dx < -1e-6 {
            dist = dist.min((-6.0 - ox) / dx);
        }
        if dy > 1e-6 {
            dist = dist.min((5.0 - oy) / dy);
        } else if dy < -1e-6 {
            dist = dist.min((-5.0 - oy) / dy);
        }
        if dz > 1e-6 {
            dist = dist.min((2.5 - oz) / dz);
        } else if dz < -1e-6 {
            dist = dist.min((-1.5 - oz) / dz);
        }

        dist = dist.max(0.2);
        pts.push(Vec3A::new(ox + dx * dist, oy + dy * dist, oz + dz * dist));
    }
    pts
}

fn median_ms<F: FnMut()>(iters: usize, mut f: F) -> f64 {
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        times.push(ms_since(t0));
    }
    times.sort_by(|a, b| a.total_cmp(b));
    times[times.len() / 2]
}

fn read_spherical_graph() -> (Vec<Vec3A>, Vec3A) {
    let data = std::fs::read("golden-master/fixtures/spherical_scan.graph").unwrap();
    let mut pos = 0usize;
    let read_u32 = |pos: &mut usize| -> u32 {
        let v = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap());
        *pos += 4;
        v
    };
    let read_f64 = |pos: &mut usize| -> f64 {
        let v = f64::from_le_bytes(data[*pos..*pos + 8].try_into().unwrap());
        *pos += 8;
        v
    };

    let _num_nodes = read_u32(&mut pos);
    let pc_size = read_u32(&mut pos) as usize;
    let mut raw_pts = Vec::with_capacity(pc_size);
    for _ in 0..pc_size {
        let _d = read_u32(&mut pos);
        let x = read_f64(&mut pos) as f32;
        let y = read_f64(&mut pos) as f32;
        let z = read_f64(&mut pos) as f32;
        raw_pts.push(Vec3A::new(x, y, z));
    }
    let _td = read_u32(&mut pos);
    let tx = read_f64(&mut pos) as f32;
    let ty = read_f64(&mut pos) as f32;
    let tz = read_f64(&mut pos) as f32;
    let _qd = read_u32(&mut pos);
    let qw = read_f64(&mut pos) as f32;
    let qx = read_f64(&mut pos) as f32;
    let qy = read_f64(&mut pos) as f32;
    let qz = read_f64(&mut pos) as f32;

    let pose = Mat4::from_rotation_translation(
        Quat::from_xyzw(qx, qy, qz, qw).normalize(),
        Vec3::new(tx, ty, tz),
    );
    let world_origin = pose.transform_point3a(Vec3A::ZERO);
    let world_pts = raw_pts
        .into_iter()
        .map(|p| pose.transform_point3a(p))
        .collect();
    (world_pts, world_origin)
}

fn run_rss_mode(mode: &str) {
    match mode {
        "--rss-100k-1t" => {
            let pts = generate_lidar_sweep(100_000, 0.0, 0.0, 0.0);
            let mut tree = OcTree::new(0.05);
            let t0 = Instant::now();
            tree.insert_point_cloud_single_thread(&pts, Vec3A::ZERO, -1.0, false, false);
            println!(
                "rss_100k_1t_ms={:.2} nodes={} reported_mib={:.2}",
                ms_since(t0),
                tree.len(),
                tree.memory_usage() as f64 / (1024.0 * 1024.0)
            );
        }
        "--rss-100k-8t" => {
            let pts = generate_lidar_sweep(100_000, 0.0, 0.0, 0.0);
            let mut tree = OcTree::new(0.05);
            let t0 = Instant::now();
            tree.insert_point_cloud(&pts, Vec3A::ZERO, -1.0, false, false);
            println!(
                "rss_100k_8t_ms={:.2} nodes={} reported_mib={:.2}",
                ms_since(t0),
                tree.len(),
                tree.memory_usage() as f64 / (1024.0 * 1024.0)
            );
        }
        "--rss-slam-1t" | "--rss-slam-8t" => {
            let parallel = mode.ends_with("8t");
            let mut scans = Vec::new();
            let mut origins = Vec::new();
            for s in 0..10 {
                let ox = -2.25 + s as f32 * 0.5;
                let oy = (s as f32 * 0.4).sin();
                origins.push(Vec3A::new(ox, oy, 0.0));
                scans.push(generate_lidar_sweep(20_000, ox, oy, 0.0));
            }
            let mut tree = OcTree::new(0.05);
            let t0 = Instant::now();
            for s in 0..10 {
                if parallel {
                    tree.insert_point_cloud(&scans[s], origins[s], 8.0, false, false);
                } else {
                    tree.insert_point_cloud_single_thread(&scans[s], origins[s], 8.0, false, false);
                }
            }
            println!(
                "rss_slam_ms={:.2} nodes={} reported_mib={:.2}",
                ms_since(t0),
                tree.len(),
                tree.memory_usage() as f64 / (1024.0 * 1024.0)
            );
        }
        "--rss-color" => {
            let pts = generate_lidar_sweep(50_000, 0.0, 0.0, 0.0);
            let colors: Vec<Color> = (0..50_000)
                .map(|i| {
                    Color::new(
                        (i & 255) as u8,
                        ((i * 3) & 255) as u8,
                        ((i * 7) & 255) as u8,
                    )
                })
                .collect();
            let mut ctree = ColorOcTree::new(0.05);
            let t0 = Instant::now();
            ctree.insert_colored_point_cloud(&pts, &colors, Vec3A::ZERO, -1.0, false, false);
            println!(
                "rss_color_ms={:.2} nodes={} reported_mib={:.2}",
                ms_since(t0),
                ctree.len(),
                ctree.memory_usage() as f64 / (1024.0 * 1024.0)
            );
        }
        "--rss-geb079" => {
            let t0 = Instant::now();
            let tree = OcTree::read_bt_file("golden-master/fixtures/geb079.bt").unwrap();
            println!(
                "rss_geb079_ms={:.2} nodes={} reported_mib={:.2}",
                ms_since(t0),
                tree.len(),
                tree.memory_usage() as f64 / (1024.0 * 1024.0)
            );
        }
        _ => panic!("unknown mode {mode}"),
    }
}

fn main() {
    if let Some(arg) = std::env::args().nth(1) {
        run_rss_mode(&arg);
        return;
    }

    println!("=== Rust octomap-rs Full Benchmark Suite (--release) ===");

    // 1. Single-sweep point cloud insertion (10k, 50k, 100k, 250k) — 1-core AND 8-core
    for &n in &[10_000usize, 50_000, 100_000, 250_000] {
        let pts = generate_lidar_sweep(n, 0.0, 0.0, 0.0);
        let iters = if n <= 50_000 { 5 } else { 3 };

        let (mut nodes, mut leaves, mut mem) = (0, 0, 0);
        let med_1t = median_ms(iters, || {
            let mut tree = OcTree::new(0.05);
            tree.insert_point_cloud_single_thread(black_box(&pts), Vec3A::ZERO, -1.0, false, false);
            nodes = tree.len();
            leaves = tree.num_leaf_nodes();
            mem = tree.memory_usage();
        });
        println!(
            "BENCH insert_pc_{n}_1t ms={med_1t:.3} rays_s={:.3} nodes={nodes} leaves={leaves} mem_mib={:.3}",
            n as f64 / (med_1t / 1000.0),
            mem as f64 / (1024.0 * 1024.0)
        );

        let med_8t = median_ms(iters, || {
            let mut tree = OcTree::new(0.05);
            tree.insert_point_cloud(black_box(&pts), Vec3A::ZERO, -1.0, false, false);
            nodes = tree.len();
            leaves = tree.num_leaf_nodes();
            mem = tree.memory_usage();
        });
        println!(
            "BENCH insert_pc_{n}_8t ms={med_8t:.3} rays_s={:.3} nodes={nodes} leaves={leaves} mem_mib={:.3}",
            n as f64 / (med_8t / 1000.0),
            mem as f64 / (1024.0 * 1024.0)
        );
    }

    // 2. Multi-sweep SLAM trajectory (10 x 20k rays = 200k rays, moving sensor) — 1t & 8t
    {
        let mut scans = Vec::new();
        let mut origins = Vec::new();
        for s in 0..10 {
            let ox = -2.25 + s as f32 * 0.5;
            let oy = (s as f32 * 0.4).sin();
            origins.push(Vec3A::new(ox, oy, 0.0));
            scans.push(generate_lidar_sweep(20_000, ox, oy, 0.0));
        }

        let (mut nodes, mut leaves, mut mem) = (0, 0, 0);
        let med_1t = median_ms(3, || {
            let mut tree = OcTree::new(0.05);
            for s in 0..10 {
                tree.insert_point_cloud_single_thread(&scans[s], origins[s], 8.0, false, false);
            }
            nodes = tree.len();
            leaves = tree.num_leaf_nodes();
            mem = tree.memory_usage();
        });
        println!(
            "BENCH slam_10x20k_1t ms={med_1t:.3} rays_s={:.3} nodes={nodes} leaves={leaves} mem_mib={:.3}",
            200_000.0 / (med_1t / 1000.0),
            mem as f64 / (1024.0 * 1024.0)
        );

        let med_8t = median_ms(3, || {
            let mut tree = OcTree::new(0.05);
            for s in 0..10 {
                tree.insert_point_cloud(&scans[s], origins[s], 8.0, false, false);
            }
            nodes = tree.len();
            leaves = tree.num_leaf_nodes();
            mem = tree.memory_usage();
        });
        println!(
            "BENCH slam_10x20k_8t ms={med_8t:.3} rays_s={:.3} nodes={nodes} leaves={leaves} mem_mib={:.3}",
            200_000.0 / (med_8t / 1000.0),
            mem as f64 / (1024.0 * 1024.0)
        );
    }

    // 3. Freiburg spherical_scan.graph — 1t & 8t
    {
        let (pts, origin) = read_spherical_graph();
        let (mut nodes, mut leaves) = (0, 0);
        let med_1t = median_ms(5, || {
            let mut tree = OcTree::new(0.05);
            tree.insert_point_cloud_single_thread(&pts, origin, -1.0, false, false);
            nodes = tree.len();
            leaves = tree.num_leaf_nodes();
        });
        println!("BENCH spherical_graph_1t ms={med_1t:.3} nodes={nodes} leaves={leaves}");

        let med_8t = median_ms(5, || {
            let mut tree = OcTree::new(0.05);
            tree.insert_point_cloud(&pts, origin, -1.0, false, false);
            nodes = tree.len();
            leaves = tree.num_leaf_nodes();
        });
        println!("BENCH spherical_graph_8t ms={med_8t:.3} nodes={nodes} leaves={leaves}");
    }

    // 4. ColorOcTree 50k RGB-D insertion + color integration + prune + updateInnerOccupancy (1t & 8t)
    {
        let pts = generate_lidar_sweep(50_000, 0.0, 0.0, 0.0);
        let colors: Vec<Color> = (0..50_000)
            .map(|i| {
                Color::new(
                    (i & 255) as u8,
                    ((i * 3) & 255) as u8,
                    ((i * 7) & 255) as u8,
                )
            })
            .collect();

        let (mut nodes, mut leaves, mut mem) = (0, 0, 0);
        let pool_1t = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let med_1t = median_ms(3, || {
            pool_1t.install(|| {
                let mut ctree = ColorOcTree::new(0.05);
                ctree.insert_colored_point_cloud(&pts, &colors, Vec3A::ZERO, -1.0, false, false);
                nodes = ctree.len();
                leaves = ctree.num_leaf_nodes();
                mem = ctree.memory_usage();
            });
        });
        println!(
            "BENCH color_50k_1t ms={med_1t:.3} rays_s={:.3} nodes={nodes} leaves={leaves} mem_mib={:.3}",
            50_000.0 / (med_1t / 1000.0),
            mem as f64 / (1024.0 * 1024.0)
        );

        let mut color_ot_buf = Vec::new();
        let med_8t = median_ms(3, || {
            let mut ctree = ColorOcTree::new(0.05);
            ctree.insert_colored_point_cloud(&pts, &colors, Vec3A::ZERO, -1.0, false, false);
            nodes = ctree.len();
            leaves = ctree.num_leaf_nodes();
            mem = ctree.memory_usage();
            if color_ot_buf.is_empty() {
                color_ot_buf = ctree.to_ot_bytes();
            }
        });
        println!(
            "BENCH color_50k_8t ms={med_8t:.3} rays_s={:.3} nodes={nodes} leaves={leaves} mem_mib={:.3}",
            50_000.0 / (med_8t / 1000.0),
            mem as f64 / (1024.0 * 1024.0)
        );

        let med_read = median_ms(5, || {
            let parsed = ColorOcTree::from_ot_bytes(black_box(&color_ot_buf)).unwrap();
            black_box(parsed.len());
        });
        println!(
            "BENCH color_ot_read ms={med_read:.3} bytes={}",
            color_ot_buf.len()
        );
    }

    // 5. 3D DDA 50k rays
    {
        let pts = generate_lidar_sweep(50_000, 0.0, 0.0, 0.0);
        let tree = OcTree::new(0.05);
        let mut buf = Vec::with_capacity(512);
        let mut total_keys = 0usize;
        let med = median_ms(5, || {
            let mut t = 0usize;
            for &p in &pts {
                tree.compute_ray_keys(Vec3A::ZERO, black_box(p), &mut buf);
                t += buf.len();
            }
            total_keys = t;
        });
        println!("BENCH dda_50k ms={med:.3} keys={total_keys}");
    }

    // 6. geb079.bt: parse, write, 100k search (50k hits + 50k misses), 5k castRay, expand + prune
    {
        let bt_bytes = std::fs::read("golden-master/fixtures/geb079.bt").unwrap();

        let med_bt_read = median_ms(7, || {
            let t = OcTree::from_bt_bytes(black_box(&bt_bytes)).unwrap();
            black_box(t.len());
        });

        let tree = OcTree::from_bt_bytes(&bt_bytes).unwrap();
        let mut out_len = 0usize;
        let med_bt_write = median_ms(7, || {
            let b = tree.to_bt_bytes_const();
            out_len = b.len();
            black_box(b);
        });
        println!(
            "BENCH geb079_bt_read ms={med_bt_read:.3} bytes={}",
            bt_bytes.len()
        );
        println!("BENCH geb079_bt_write ms={med_bt_write:.3} bytes={out_len}");

        let mut queries: Vec<Vec3A> = tree
            .iter_leaves()
            .take(50_000)
            .map(|(mk, _)| tree.key_to_coord_at_depth(mk.to_key(), mk.depth()))
            .collect();
        for i in 0..50_000 {
            let p = queries[i];
            queries.push(Vec3A::new(p.x + 100.0, p.y + 100.0, p.z + 50.0));
        }

        let mut hits = 0usize;
        let med_search = median_ms(9, || {
            let mut h = 0usize;
            for &q in &queries {
                if tree.search(black_box(q)).is_some() {
                    h += 1;
                }
            }
            hits = h;
        });
        println!("BENCH geb079_search_100k ms={med_search:.3} hits={hits}");

        let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
        let dirs: Vec<Vec3A> = (0..5000)
            .map(|i| {
                let t = (i as f32 + 0.5) / 5000.0;
                let z = 1.0 - 2.0 * t;
                let r = (1.0 - z * z).max(0.0).sqrt();
                let th = golden * i as f32;
                Vec3A::new(r * th.cos(), r * th.sin(), z)
            })
            .collect();
        let origin = Vec3A::new(0.0, 0.0, 1.0);
        let mut ray_hits = 0usize;
        let med_cast = median_ms(5, || {
            let mut h = 0usize;
            for &d in &dirs {
                if tree.cast_ray(origin, black_box(d), true, 20.0).is_some() {
                    h += 1;
                }
            }
            ray_hits = h;
        });
        println!("BENCH geb079_castray_5k ms={med_cast:.3} hits={ray_hits}");

        let mut t_exp = Vec::new();
        let mut t_prn = Vec::new();
        let (mut expanded_nodes, mut pruned_nodes) = (0, 0);
        for _ in 0..5 {
            let mut copy = tree.clone();
            let e0 = Instant::now();
            copy.expand();
            t_exp.push(ms_since(e0));
            expanded_nodes = copy.len();

            let p0 = Instant::now();
            copy.prune();
            t_prn.push(ms_since(p0));
            pruned_nodes = copy.len();
        }
        t_exp.sort_by(|a, b| a.total_cmp(b));
        t_prn.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH geb079_expand ms={:.3} nodes={expanded_nodes}",
            t_exp[2]
        );
        println!("BENCH geb079_prune ms={:.3} nodes={pruned_nodes}", t_prn[2]);
    }

    // 7. Full-probability .ot read & write on 1,003,007-node golden_synthetic.ot
    if let Ok(ot_bytes) = std::fs::read("golden-master/build/golden_synthetic.ot") {
        let med_ot_read = median_ms(5, || {
            let t = OcTree::from_ot_bytes(black_box(&ot_bytes)).unwrap();
            black_box(t.len());
        });
        let tree = OcTree::from_ot_bytes(&ot_bytes).unwrap();
        let mut out_bytes = 0usize;
        let med_ot_write = median_ms(5, || {
            let b = tree.to_ot_bytes();
            out_bytes = b.len();
            black_box(b);
        });
        println!(
            "BENCH synthetic_ot_read ms={med_ot_read:.3} bytes={}",
            ot_bytes.len()
        );
        println!("BENCH synthetic_ot_write ms={med_ot_write:.3} bytes={out_bytes}");
    }
}
