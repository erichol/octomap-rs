//! Full-Stack Robotics Benchmark Suite for `octomap-rs` matching `verification/golden-master/bench_stacks.cpp`
//! and `benches/bench_stacks_py.py` across all 4 robotics stacks:
//!   Stack 1: UAV / Drone Planner (parallel exact 3D ESDF + gradients + full tick)
//!   Stack 2: Nav2 / AMR / Quadruped (2D OccupancyGrid projection + OcTreeStamped decay + full tick)
//!   Stack 3: MoveIt 2 / Manipulation (Tabletop signed ESDF + change detection)
//!   Stack 4: RL / Simulation (64-agent synthetic LiDAR + dense ESDF/search reward queries)

use std::hint::black_box;
use std::time::Instant;

use glam::Vec3A;
use octomap_core::{OcTree, OcTreeStamped};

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

fn gen_office(n: usize) -> Vec<Vec3A> {
    let mut pts = Vec::with_capacity(n);
    let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
    for i in 0..n {
        let t = (i as f32 + 0.5) / n as f32;
        let dz = 1.0 - 2.0 * t;
        let rxy = (1.0 - dz * dz).max(0.0).sqrt();
        let th = golden * i as f32;
        let dx = rxy * th.cos();
        let dy = rxy * th.sin();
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
        pts.push(Vec3A::new(dx * dist, dy * dist, dz * dist));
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

fn main() {
    println!("=== Rust octomap-rs Full-Stack Robotics Benchmarks (--release) ===");
    let pool_1t = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();

    let geb = OcTree::read_bt_file("verification/golden-master/fixtures/geb079.bt").unwrap();

    let office_pc = gen_office(60_000);
    let mut office = OcTree::new(0.05);
    office.insert_point_cloud(&office_pc, Vec3A::ZERO, -1.0, false, false);

    // ---- STACK 1: UAV / Drone Planner ----
    {
        // 1A: 10m x 10m x 4m @ 0.08m ESDF on real Freiburg geb079.bt (~810k voxels)
        let ms_1a_1t = median_ms(3, || {
            pool_1t.install(|| {
                let e = geb.compute_esdf_bbx(
                    Vec3A::new(-5.0, -5.0, 0.0),
                    Vec3A::new(5.0, 5.0, 4.0),
                    3.0,
                    false,
                );
                black_box(e.dims());
            });
        });
        let ms_1a_8t = median_ms(3, || {
            let e = geb.compute_esdf_bbx(
                Vec3A::new(-5.0, -5.0, 0.0),
                Vec3A::new(5.0, 5.0, 4.0),
                3.0,
                false,
            );
            black_box(e.dims());
        });
        println!("STACK s1a_uav_esdf_geb079_810k ms_1t={ms_1a_1t:.3} ms_8t={ms_1a_8t:.3}");

        // 1B: 12m x 12m x 4m @ 0.05m ESDF on cluttered office (~4.70M voxels)
        let ms_1b_1t = median_ms(3, || {
            pool_1t.install(|| {
                let e = office.compute_esdf_bbx(
                    Vec3A::new(-6.0, -6.0, -1.5),
                    Vec3A::new(6.0, 6.0, 2.5),
                    2.5,
                    false,
                );
                black_box(e.dims());
            });
        });
        let ms_1b_8t = median_ms(3, || {
            let e = office.compute_esdf_bbx(
                Vec3A::new(-6.0, -6.0, -1.5),
                Vec3A::new(6.0, 6.0, 2.5),
                2.5,
                false,
            );
            black_box(e.dims());
        });
        println!("STACK s1b_uav_esdf_office_4.7M ms_1t={ms_1b_1t:.3} ms_8t={ms_1b_8t:.3}");

        // 1C: 200k trajectory distance (+ gradient) queries on geb079 ESDF
        let esdf = geb.compute_esdf_bbx(
            Vec3A::new(-5.0, -5.0, 0.0),
            Vec3A::new(5.0, 5.0, 4.0),
            3.0,
            false,
        );
        let qs: Vec<Vec3A> = (0..200_000)
            .map(|i| {
                let u = i as f32 / 200_000.0;
                Vec3A::new(
                    -4.5 + 9.0 * (u * 137.0).fract(),
                    -4.5 + 9.0 * (u * 293.0).fract(),
                    0.2 + 3.5 * (u * 541.0).fract(),
                )
            })
            .collect();
        let ms_1c_d_1t = median_ms(5, || {
            pool_1t.install(|| {
                let d = esdf.query_batch(black_box(&qs));
                black_box(d.len());
            });
        });
        let ms_1c_d = median_ms(5, || {
            let d = esdf.query_batch(black_box(&qs));
            black_box(d.len());
        });
        let ms_1c_g_1t = median_ms(5, || {
            pool_1t.install(|| {
                let (d, g) = esdf.query_gradient_batch(black_box(&qs));
                black_box((d.len(), g.len()));
            });
        });
        let ms_1c_g = median_ms(5, || {
            let (d, g) = esdf.query_gradient_batch(black_box(&qs));
            black_box((d.len(), g.len()));
        });
        println!("STACK s1c_uav_esdf_query_200k ms_dist1t={ms_1c_d_1t:.3} ms_dist8t={ms_1c_d:.3} ms_grad1t={ms_1c_g_1t:.3} ms_grad8t={ms_1c_g:.3}");

        // 1D: Full Drone Tick (15k LiDAR insert + 8x8x3m 5cm ESDF rebuild + 10k trajectory gradient queries)
        let drone_scan = gen_office(15_000);
        let traj = &qs[..10_000];
        let ms_1d_1t = median_ms(3, || {
            pool_1t.install(|| {
                let mut t = OcTree::new(0.05);
                t.insert_point_cloud_single_thread(&drone_scan, Vec3A::ZERO, 10.0, false, false);
                let e = t.compute_esdf_bbx(
                    Vec3A::new(-4.0, -4.0, -1.0),
                    Vec3A::new(4.0, 4.0, 2.0),
                    2.5,
                    false,
                );
                let (d, g) = e.query_gradient_batch(traj);
                black_box((d.len(), g.len()));
                keep(t);
            });
        });
        let ms_1d = median_ms(3, || {
            let mut t = OcTree::new(0.05);
            t.insert_point_cloud(&drone_scan, Vec3A::ZERO, 10.0, false, false);
            let e = t.compute_esdf_bbx(
                Vec3A::new(-4.0, -4.0, -1.0),
                Vec3A::new(4.0, 4.0, 2.0),
                2.5,
                false,
            );
            let (d, g) = e.query_gradient_batch(traj);
            black_box((d.len(), g.len()));
            keep(t);
        });
        println!("STACK s1d_uav_full_tick ms_1t={ms_1d_1t:.3} ms_8t={ms_1d:.3}");
    }

    // ---- STACK 2: Nav2 / AMR / Quadruped ----
    {
        // 2A: 2D OccupancyGrid projection on Freiburg geb079.bt
        let mut occ_cnt = 0usize;
        let ms_2a = median_ms(5, || {
            let g = geb.to_occupancy_grid_2d(0.1, 1.8, [-15.0, -15.0], [25.0, 15.0]);
            occ_cnt = g.occupied_count();
        });
        println!("STACK s2a_nav2_grid2d_geb079 ms={ms_2a:.3} occ={occ_cnt}");

        // 2B: 2D OccupancyGrid projection on 3.7M office map
        let ms_2b = median_ms(5, || {
            let g = office.to_occupancy_grid_2d(0.1, 2.0, [-6.0, -6.0], [6.0, 6.0]);
            occ_cnt = g.occupied_count();
        });
        println!("STACK s2b_nav2_grid2d_office ms={ms_2b:.3} occ={occ_cnt}");

        // 2C: OcTreeStamped insert (50k) + temporal decay clearing stale ghosts
        let amr_scan = gen_office(50_000);
        let mut st_nodes = 0usize;
        let ms_2c_1t = median_ms(3, || {
            pool_1t.install(|| {
                let mut st = OcTreeStamped::new(0.05);
                st.insert_point_cloud_stamped(&amr_scan, Vec3A::ZERO, 100, 10.0, false, false);
                let deg = st.degrade_outdated_nodes_at(200, 10);
                black_box(deg);
                st_nodes = st.len();
                keep(st);
            });
        });
        let ms_2c = median_ms(3, || {
            let mut st = OcTreeStamped::new(0.05);
            st.insert_point_cloud_stamped(&amr_scan, Vec3A::ZERO, 100, 10.0, false, false);
            let deg = st.degrade_outdated_nodes_at(200, 10);
            black_box(deg);
            st_nodes = st.len();
            keep(st);
        });
        println!(
            "STACK s2c_amr_stamped_50k_decay ms_1t={ms_2c_1t:.3} ms_8t={ms_2c:.3} nodes={st_nodes}"
        );

        // 2D: Full AMR Tick (20k scan + temporal decay + 2D Nav2 OccupancyGrid projection)
        let tick_scan = gen_office(20_000);
        let ms_2d_1t = median_ms(3, || {
            pool_1t.install(|| {
                let mut st = OcTreeStamped::new(0.05);
                st.insert_point_cloud_stamped(&tick_scan, Vec3A::ZERO, 100, 10.0, false, false);
                let deg = st.degrade_outdated_nodes_at(200, 10);
                let g = st
                    .octree()
                    .to_occupancy_grid_2d(0.1, 1.8, [-6.0, -6.0], [6.0, 6.0]);
                black_box((deg, g.width));
                keep(st);
            });
        });
        let ms_2d = median_ms(3, || {
            let mut st = OcTreeStamped::new(0.05);
            st.insert_point_cloud_stamped(&tick_scan, Vec3A::ZERO, 100, 10.0, false, false);
            let deg = st.degrade_outdated_nodes_at(200, 10);
            let g = st
                .octree()
                .to_occupancy_grid_2d(0.1, 1.8, [-6.0, -6.0], [6.0, 6.0]);
            black_box((deg, g.width));
            keep(st);
        });
        println!("STACK s2d_amr_full_tick ms_1t={ms_2d_1t:.3} ms_8t={ms_2d:.3}");
    }

    // ---- STACK 3: MoveIt 2 / Manipulation ----
    {
        let tt_pc = gen_tabletop(100_000);
        let mut chg = 0usize;
        let ms_3a_1t = median_ms(3, || {
            let mut t = OcTree::new(0.01);
            t.enable_change_detection(true);
            t.insert_point_cloud_single_thread(&tt_pc, Vec3A::new(0.0, 0.0, 0.8), 3.0, false, true);
            chg = t.num_changed_keys();
            keep(t);
        });
        let ms_3a = median_ms(3, || {
            let mut t = OcTree::new(0.01);
            t.enable_change_detection(true);
            t.insert_point_cloud(&tt_pc, Vec3A::new(0.0, 0.0, 0.8), 3.0, false, true);
            chg = t.num_changed_keys();
            keep(t);
        });
        println!("STACK s3a_moveit_tabletop_changedet ms_1t={ms_3a_1t:.3} ms_8t={ms_3a:.3} changed={chg}");

        let mut tt = OcTree::new(0.01);
        tt.insert_point_cloud(&tt_pc, Vec3A::new(0.0, 0.0, 0.8), 3.0, false, true);
        let arm_pts: Vec<Vec3A> = (0..50_000)
            .map(|i| {
                let u = i as f32 / 50_000.0;
                Vec3A::new(
                    0.45 + 1.1 * (u * 137.0).fract(),
                    -0.55 + 1.1 * (u * 293.0).fract(),
                    0.02 + 0.7 * (u * 541.0).fract(),
                )
            })
            .collect();
        let ms_3b_1t = median_ms(3, || {
            pool_1t.install(|| {
                let e = tt.compute_esdf_bbx(
                    Vec3A::new(0.4, -0.6, 0.0),
                    Vec3A::new(1.6, 0.6, 0.8),
                    0.5,
                    false,
                );
                let (d, g) = e.query_gradient_batch(&arm_pts);
                black_box((d.len(), g.len()));
            });
        });
        let ms_3b = median_ms(3, || {
            let e = tt.compute_esdf_bbx(
                Vec3A::new(0.4, -0.6, 0.0),
                Vec3A::new(1.6, 0.6, 0.8),
                0.5,
                false,
            );
            let (d, g) = e.query_gradient_batch(&arm_pts);
            black_box((d.len(), g.len()));
        });
        let ms_3b_signed = median_ms(3, || {
            let e = tt.compute_esdf_signed_bbx(
                Vec3A::new(0.4, -0.6, 0.0),
                Vec3A::new(1.6, 0.6, 0.8),
                0.5,
                false,
            );
            let (d, g) = e.query_gradient_batch(&arm_pts);
            black_box((d.len(), g.len()));
        });
        println!("STACK s3b_moveit_tabletop_esdf_1.2M_50k_q ms_1t={ms_3b_1t:.3} ms_8t={ms_3b:.3} ms_signed8t={ms_3b_signed:.3}");
    }

    // ---- STACK 4: RL / Simulation ----
    {
        let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
        let dirs: Vec<Vec3A> = (0..131_072)
            .map(|i| {
                let u = (i as f32 + 0.5) / 131_072.0;
                let z = 1.0 - 2.0 * u;
                let r = (1.0 - z * z).max(0.0).sqrt();
                let th = golden * i as f32;
                Vec3A::new(r * th.cos(), r * th.sin(), z)
            })
            .collect();
        let mut hits = 0usize;
        let ms_4a_1t = median_ms(3, || {
            let mut h = 0usize;
            for &d in &dirs {
                if geb
                    .cast_ray(Vec3A::new(0.0, 0.0, 1.0), black_box(d), true, 20.0)
                    .is_some()
                {
                    h += 1;
                }
            }
            hits = h;
        });
        let ms_4a = median_ms(3, || {
            let res = geb.cast_ray_batch_from_origin(
                Vec3A::new(0.0, 0.0, 1.0),
                black_box(&dirs),
                true,
                20.0,
            );
            hits = res.iter().filter(|x| x.is_some()).count();
        });
        println!(
            "STACK s4a_rl_64agent_lidar_131k ms_1t={ms_4a_1t:.3} ms_8t={ms_4a:.3} hits={hits}"
        );
    }
}
