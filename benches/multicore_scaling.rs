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

fn bench_multicore_scaling(c: &mut Criterion) {
    let pts = generate_lidar_sweep(100_000);
    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    let mut thread_counts = vec![1usize, 2, 4, 8, 16];
    thread_counts.retain(|&t| t <= max_threads);
    if !thread_counts.contains(&max_threads) {
        thread_counts.push(max_threads);
    }

    let mut group = c.benchmark_group("multicore_scaling_100k_rays");
    group.throughput(Throughput::Elements(pts.len() as u64));

    for threads in thread_counts {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();

        group.bench_with_input(BenchmarkId::new("threads", threads), &threads, |b, &t| {
            b.iter(|| {
                let mut tree = OcTree::new(0.05);
                if t == 1 {
                    tree.insert_point_cloud_single_thread(
                        black_box(&pts),
                        Vec3A::ZERO,
                        -1.0,
                        false,
                        false,
                    );
                } else {
                    pool.install(|| {
                        tree.insert_point_cloud(black_box(&pts), Vec3A::ZERO, -1.0, false, false);
                    });
                }
                black_box(tree.len())
            });
        });
    }

    group.finish();
}

criterion_group!(benches, bench_multicore_scaling);
criterion_main!(benches);
