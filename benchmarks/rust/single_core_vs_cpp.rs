use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use glam::Vec3A;
use octomap_core::OcTree;

fn generate_lidar_sweep(num_points: usize) -> Vec<Vec3A> {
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
        if dx.abs() > 1e-6 {
            dist = dist.min(6.0 / dx.abs());
        }
        if dy.abs() > 1e-6 {
            dist = dist.min(5.0 / dy.abs());
        }
        if dz > 1e-6 {
            dist = dist.min(2.5 / dz);
        } else if dz < -1e-6 {
            dist = dist.min(1.5 / -dz);
        }
        pts.push(Vec3A::new(dx * dist, dy * dist, dz * dist));
    }
    pts
}

fn bench_single_core_insertion(c: &mut Criterion) {
    let mut group = c.benchmark_group("single_core_insert_point_cloud");
    for &n in &[10_000usize, 50_000, 100_000] {
        let pts = generate_lidar_sweep(n);
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::new("octomap_rs_1t", n), &pts, |b, pts| {
            b.iter(|| {
                let mut tree = OcTree::new(0.05);
                tree.insert_point_cloud_single_thread(
                    black_box(pts),
                    Vec3A::ZERO,
                    -1.0,
                    false,
                    false,
                );
                black_box(tree.len())
            });
        });
    }
    group.finish();
}

fn bench_single_core_dda_and_bt(c: &mut Criterion) {
    let pts = generate_lidar_sweep(10_000);
    let tree = OcTree::new(0.05);

    c.bench_function("single_core_dda_10k_rays", |b| {
        let mut buf = Vec::with_capacity(512);
        b.iter(|| {
            let mut total = 0usize;
            for &p in &pts {
                tree.compute_ray_keys(Vec3A::ZERO, black_box(p), &mut buf);
                total += buf.len();
            }
            black_box(total)
        });
    });

    let bt_path = std::path::Path::new("verification/golden-master/fixtures/geb079.bt");
    if let Ok(bt_bytes) = std::fs::read(bt_path) {
        c.bench_function("bt_parse_geb079", |b| {
            b.iter(|| {
                let parsed = OcTree::from_bt_bytes(black_box(&bt_bytes)).unwrap();
                black_box(parsed.len())
            });
        });

        let parsed = OcTree::from_bt_bytes(&bt_bytes).unwrap();
        let query_pts: Vec<Vec3A> = parsed
            .iter_leaves()
            .take(10_000)
            .map(|(mk, _)| parsed.key_to_coord_at_depth(mk.to_key(), mk.depth()))
            .collect();

        c.bench_function("single_core_search_10k_geb079", |b| {
            b.iter(|| {
                let mut hits = 0usize;
                for &q in &query_pts {
                    if parsed.search(black_box(q)).is_some() {
                        hits += 1;
                    }
                }
                black_box(hits)
            });
        });
    }
}

criterion_group!(
    benches,
    bench_single_core_insertion,
    bench_single_core_dda_and_bt
);
criterion_main!(benches);
