//! `octomap-rs` CLI — Drop-in utility mirroring OctoMap's `graph2tree`, plus `.bt` inspection
//! and multi-core benchmarking.

use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::Instant;

use byteorder::{ByteOrder, LittleEndian};
use clap::{Parser, Subcommand};
use glam::{Mat4, Quat, Vec3, Vec3A};
use memmap2::Mmap;
use octomap_core::{parse_ot_header, ColorOcTree, OcTree};

#[derive(Parser, Debug)]
#[command(
    name = "octomap-rs",
    version,
    about = "Cache-linear, Morton-coded 3D probabilistic occupancy engine CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Convert an OctoMap binary `.graph` scan graph or ASCII `.pcd` cloud into a `.bt` or `.ot` octree
    /// (drop-in replacement for upstream `graph2tree`).
    Graph2tree {
        /// Input `.graph` or `.pcd` file path.
        #[arg(short = 'i', long = "input")]
        input: PathBuf,

        /// Output `.bt` (binary) or `.ot` (full-probability) file path.
        #[arg(short = 'o', long = "output")]
        output: PathBuf,

        /// Voxel resolution in meters.
        #[arg(short = 'r', long = "res", default_value_t = 0.05)]
        resolution: f64,

        /// Maximum sensor range in meters (`-1` for unlimited).
        #[arg(short = 'm', long = "maxrange", default_value_t = -1.0)]
        max_range: f64,

        /// Maximum number of scans to process (`-1` for all).
        #[arg(short = 'n', long = "maxscans", default_value_t = -1)]
        max_scans: i64,

        /// Discretize scan endpoints to voxel centers before raycasting.
        #[arg(long = "discretize", default_value_t = false)]
        discretize: bool,

        /// Number of worker threads (`0` = all logical cores, `1` = single-threaded).
        #[arg(short = 't', long = "threads", default_value_t = 0)]
        threads: usize,
    },

    /// Inspect metadata, depth histogram, and bounds of an existing `.bt` or `.ot` file
    /// (supports both `OcTree` and `ColorOcTree`).
    Inspect {
        /// Path to a `.bt` or `.ot` octree file.
        input: PathBuf,
    },

    /// Convert between `.ot` (full-probability) and `.bt` (binary) formats
    /// (drop-in replacement for upstream `convert_octree`).
    Convert {
        /// Input `.ot` or `.bt` file path.
        #[arg(short = 'i', long = "input")]
        input: PathBuf,

        /// Output `.bt` or `.ot` file path.
        #[arg(short = 'o', long = "output")]
        output: PathBuf,
    },

    /// Run a synthetic or `.graph`-backed throughput & scaling benchmark.
    Benchmark {
        /// Optional `.graph` file; if omitted, generates a 100,000-point synthetic LiDAR sweep.
        #[arg(short = 'i', long = "input")]
        input: Option<PathBuf>,

        /// Voxel resolution in meters.
        #[arg(short = 'r', long = "res", default_value_t = 0.05)]
        resolution: f64,

        /// Number of points for synthetic scan benchmark.
        #[arg(short = 'p', long = "points", default_value_t = 100_000)]
        points: usize,

        /// Number of worker threads (`0` = Rayon default, `1` = single-threaded).
        #[arg(short = 't', long = "threads", default_value_t = 0)]
        threads: usize,
    },
}

/// A single scan node parsed from an OctoMap binary `.graph` file.
struct ScanNode {
    id: u32,
    pose: Mat4,
    sensor_origin: Vec3A,
    points: Vec<Vec3A>,
}

/// Reads an upstream OctoMap binary `.graph` file via memory-mapped I/O.
///
/// Exact binary layout verified against `ScanGraph.cpp` & `Pointcloud.cpp`:
/// - `u32 num_nodes`
/// - Repeated `num_nodes` times:
///   - `Pointcloud`: `u32 pc_size`, then `pc_size` x (`i32(3)`, `f64 x`, `f64 y`, `f64 z`)
///   - `Pose6D`: `Vector3` (`i32(3)`, `f64 tx, ty, tz`) + `Quaternion` (`i32(4)`, `f64 u/w, x, y, z`)
///   - `u32 id`
fn read_binary_graph(path: &Path) -> io::Result<Vec<ScanNode>> {
    let file = File::open(path)?;
    // SAFETY: Read-only mapping of a local input file for the duration of parsing.
    let mmap = unsafe { Mmap::map(&file)? };
    let data: &[u8] = &mmap;

    let mut pos = 0usize;
    let read_u32 = |pos: &mut usize| -> io::Result<u32> {
        if *pos + 4 > data.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF reading u32",
            ));
        }
        let v = LittleEndian::read_u32(&data[*pos..*pos + 4]);
        *pos += 4;
        Ok(v)
    };
    let read_f64 = |pos: &mut usize| -> io::Result<f64> {
        if *pos + 8 > data.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF reading f64",
            ));
        }
        let v = LittleEndian::read_f64(&data[*pos..*pos + 8]);
        *pos += 8;
        Ok(v)
    };

    let num_nodes = read_u32(&mut pos)? as usize;
    let mut nodes = Vec::with_capacity(num_nodes);

    for _ in 0..num_nodes {
        let pc_size = read_u32(&mut pos)? as usize;
        let mut points = Vec::with_capacity(pc_size);

        for _ in 0..pc_size {
            let _dim = read_u32(&mut pos)?;
            let x = read_f64(&mut pos)? as f32;
            let y = read_f64(&mut pos)? as f32;
            let z = read_f64(&mut pos)? as f32;
            points.push(Vec3A::new(x, y, z));
        }

        // Pose6D translation
        let _tdim = read_u32(&mut pos)?;
        let tx = read_f64(&mut pos)? as f32;
        let ty = read_f64(&mut pos)? as f32;
        let tz = read_f64(&mut pos)? as f32;

        // Pose6D quaternion: OctoMap stores (u/w, x, y, z)
        let _qdim = read_u32(&mut pos)?;
        let qw = read_f64(&mut pos)? as f32;
        let qx = read_f64(&mut pos)? as f32;
        let qy = read_f64(&mut pos)? as f32;
        let qz = read_f64(&mut pos)? as f32;

        let id = read_u32(&mut pos)?;

        let rot = Quat::from_xyzw(qx, qy, qz, qw).normalize();
        let trans = Vec3::new(tx, ty, tz);
        let pose = Mat4::from_rotation_translation(rot, trans);

        nodes.push(ScanNode {
            id,
            pose,
            sensor_origin: Vec3A::ZERO,
            points,
        });
    }

    Ok(nodes)
}

/// Reads an ASCII `.pcd` point cloud file (extracts `x y z` columns).
fn read_ascii_pcd(path: &Path) -> io::Result<Vec<Vec3A>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut points = Vec::new();
    let mut in_data = false;

    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !in_data {
            if trimmed.starts_with("DATA") {
                if !trimmed.contains("ascii") {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "only ASCII PCD files are currently supported",
                    ));
                }
                in_data = true;
            }
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        if let (Some(xs), Some(ys), Some(zs)) = (parts.next(), parts.next(), parts.next()) {
            if let (Ok(x), Ok(y), Ok(z)) = (xs.parse::<f32>(), ys.parse::<f32>(), zs.parse::<f32>())
            {
                if x.is_finite() && y.is_finite() && z.is_finite() {
                    points.push(Vec3A::new(x, y, z));
                }
            }
        }
    }

    Ok(points)
}

/// Generates a deterministic synthetic 3D LiDAR point cloud inside a structured room.
fn generate_synthetic_lidar(num_points: usize) -> Vec<Vec3A> {
    let mut pts = Vec::with_capacity(num_points);
    // Golden-angle Fibonacci sphere projected onto a 12m x 10m x 4m room with pillars.
    let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
    for i in 0..num_points {
        let t = (i as f32 + 0.5) / num_points as f32;
        let z_dir = 1.0 - 2.0 * t;
        let r_xy = (1.0 - z_dir * z_dir).max(0.0).sqrt();
        let theta = golden * i as f32;
        let dx = r_xy * theta.cos();
        let dy = r_xy * theta.sin();
        let dz = z_dir;

        // Intersect ray from (0,0,0) with room box [-6, 6] x [-5, 5] x [-1.5, 2.5]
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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Graph2tree {
            input,
            output,
            resolution,
            max_range,
            max_scans,
            discretize,
            threads,
        } => {
            if threads > 0 {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build_global()
                    .ok();
            }

            let ext = input
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();

            let mut tree = OcTree::new(resolution);
            let t0 = Instant::now();
            let mut total_points = 0usize;
            let mut total_scans = 0usize;

            if ext == "pcd" {
                let pts = read_ascii_pcd(&input)?;
                total_points = pts.len();
                total_scans = 1;
                if threads == 1 {
                    tree.insert_point_cloud_single_thread(
                        &pts,
                        Vec3A::ZERO,
                        max_range,
                        false,
                        discretize,
                    );
                } else {
                    tree.insert_point_cloud(&pts, Vec3A::ZERO, max_range, false, discretize);
                }
            } else {
                let scans = read_binary_graph(&input)?;
                let limit = if max_scans < 0 {
                    scans.len()
                } else {
                    scans.len().min(max_scans as usize)
                };

                for scan in scans.iter().take(limit) {
                    total_points += scan.points.len();
                    total_scans += 1;
                    let _ = scan.id;
                    if threads == 1 {
                        // Transform into world frame and call single-thread path
                        let world_origin = scan.pose.transform_point3a(scan.sensor_origin);
                        let transformed: Vec<Vec3A> = scan
                            .points
                            .iter()
                            .map(|&p| scan.pose.transform_point3a(p))
                            .collect();
                        tree.insert_point_cloud_single_thread(
                            &transformed,
                            world_origin,
                            max_range,
                            false,
                            discretize,
                        );
                    } else {
                        tree.insert_point_cloud_with_transform(
                            &scan.points,
                            scan.sensor_origin,
                            scan.pose,
                            max_range,
                            false,
                            discretize,
                        );
                    }
                }
            }

            let elapsed = t0.elapsed();
            let out_ext = output
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if out_ext == "ot" {
                tree.write_ot_file(&output)?;
            } else {
                tree.write_bt_file(&output)?;
            }

            println!("octomap-rs graph2tree complete:");
            println!("  Input       : {}", input.display());
            println!("  Output      : {}", output.display());
            println!("  Scans       : {total_scans}");
            println!("  Points      : {total_points}");
            println!("  Resolution  : {resolution} m");
            println!(
                "  Nodes       : {} ({} leaves)",
                tree.len(),
                tree.num_leaf_nodes()
            );
            println!(
                "  Memory      : {:.2} MiB",
                tree.memory_usage() as f64 / (1024.0 * 1024.0)
            );
            println!(
                "  Elapsed     : {:.2} ms ({:.0} pts/sec)",
                elapsed.as_secs_f64() * 1000.0,
                total_points as f64 / elapsed.as_secs_f64().max(1e-9)
            );
        }

        Commands::Inspect { input } => {
            let t0 = Instant::now();
            let raw = std::fs::read(&input)?;

            if let Ok(hdr) = parse_ot_header(&raw) {
                if hdr.id == "ColorOcTree" {
                    let tree = ColorOcTree::from_ot_bytes(&raw)?;
                    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let mut occupied_leaves = 0usize;
                    let mut free_leaves = 0usize;
                    let mut depth_hist = [0usize; 17];
                    for (mk, cv) in tree.iter_leaves() {
                        depth_hist[mk.depth() as usize] += 1;
                        if tree.is_node_occupied(&cv.node) {
                            occupied_leaves += 1;
                        } else {
                            free_leaves += 1;
                        }
                    }
                    println!("ColorOcTree (.ot) inspection: {}", input.display());
                    println!("  Load time       : {load_ms:.2} ms");
                    println!("  Resolution      : {} m", tree.resolution());
                    println!("  Total nodes     : {}", tree.len());
                    println!("  Colored nodes   : {}", tree.num_colored_nodes());
                    println!(
                        "  Leaf nodes      : {} ({occupied_leaves} occupied, {free_leaves} free)",
                        occupied_leaves + free_leaves
                    );
                    println!(
                        "  Memory usage    : {:.2} MiB",
                        tree.memory_usage() as f64 / (1024.0 * 1024.0)
                    );
                    if let Some((min, max)) = tree.octree().get_metric_bounds() {
                        println!(
                            "  Metric bounds   : [{:.2}, {:.2}, {:.2}] .. [{:.2}, {:.2}, {:.2}]",
                            min.x, min.y, min.z, max.x, max.y, max.z
                        );
                    }
                    println!("  Leaf depth histogram:");
                    for (d, &count) in depth_hist.iter().enumerate() {
                        if count > 0 {
                            println!(
                                "    depth {d:2} (size {:6.3} m): {count}",
                                tree.grid().node_size(d as u8)
                            );
                        }
                    }
                    return Ok(());
                } else {
                    let tree = OcTree::from_ot_bytes(&raw)?;
                    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    print_octree_inspection("OcTree (.ot)", &input, &tree, load_ms);
                    return Ok(());
                }
            }

            let tree = OcTree::from_bt_bytes(&raw)?;
            let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
            print_octree_inspection("OcTree (.bt)", &input, &tree, load_ms);
        }

        Commands::Convert { input, output } => {
            let raw = std::fs::read(&input)?;
            let out_ext = output
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();

            if let Ok(hdr) = parse_ot_header(&raw) {
                if hdr.id == "ColorOcTree" {
                    let mut tree = ColorOcTree::from_ot_bytes(&raw)?;
                    if out_ext == "ot" {
                        tree.write_ot_file(&output)?;
                    } else {
                        tree.write_bt_file(&output)?;
                    }
                    println!(
                        "Converted ColorOcTree ({} nodes) -> {}",
                        tree.len(),
                        output.display()
                    );
                    return Ok(());
                } else {
                    let mut tree = OcTree::from_ot_bytes(&raw)?;
                    if out_ext == "ot" {
                        tree.write_ot_file(&output)?;
                    } else {
                        tree.write_bt_file(&output)?;
                    }
                    println!(
                        "Converted OcTree ({} nodes) -> {}",
                        tree.len(),
                        output.display()
                    );
                    return Ok(());
                }
            }

            let mut tree = OcTree::from_bt_bytes(&raw)?;
            if out_ext == "ot" {
                tree.write_ot_file(&output)?;
            } else {
                tree.write_bt_file(&output)?;
            }
            println!(
                "Converted binary OcTree ({} nodes) -> {}",
                tree.len(),
                output.display()
            );
        }

        Commands::Benchmark {
            input,
            resolution,
            points,
            threads,
        } => {
            if threads > 0 {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build_global()
                    .ok();
            }

            let pts = if let Some(path) = input {
                let scans = read_binary_graph(&path)?;
                scans
                    .into_iter()
                    .flat_map(|s| {
                        let pose = s.pose;
                        s.points.into_iter().map(move |p| pose.transform_point3a(p))
                    })
                    .collect()
            } else {
                generate_synthetic_lidar(points)
            };

            let mut tree = OcTree::new(resolution);
            let t0 = Instant::now();
            if threads == 1 {
                tree.insert_point_cloud_single_thread(&pts, Vec3A::ZERO, -1.0, false, false);
            } else {
                tree.insert_point_cloud(&pts, Vec3A::ZERO, -1.0, false, false);
            }
            let elapsed = t0.elapsed();

            println!(
                "Benchmark ({} points, res={resolution}m, threads={}):",
                pts.len(),
                if threads == 1 {
                    1
                } else {
                    rayon::current_num_threads()
                }
            );
            println!(
                "  Time   : {:.2} ms ({:.0} rays/sec)",
                elapsed.as_secs_f64() * 1000.0,
                pts.len() as f64 / elapsed.as_secs_f64().max(1e-9)
            );
            println!(
                "  Nodes  : {} ({} leaves)",
                tree.len(),
                tree.num_leaf_nodes()
            );
            println!(
                "  Memory : {:.2} MiB",
                tree.memory_usage() as f64 / (1024.0 * 1024.0)
            );
        }
    }

    Ok(())
}

fn print_octree_inspection(label: &str, path: &Path, tree: &OcTree, load_ms: f64) {
    let mut occupied_leaves = 0usize;
    let mut free_leaves = 0usize;
    let mut depth_hist = [0usize; 17];

    for (mk, node) in tree.iter_leaves() {
        depth_hist[mk.depth() as usize] += 1;
        if tree.is_node_occupied(&node) {
            occupied_leaves += 1;
        } else {
            free_leaves += 1;
        }
    }

    println!("{label} inspection: {}", path.display());
    println!("  Load time       : {load_ms:.2} ms");
    println!("  Resolution      : {} m", tree.resolution());
    println!("  Total nodes     : {}", tree.len());
    println!(
        "  Leaf nodes      : {} ({occupied_leaves} occupied, {free_leaves} free)",
        occupied_leaves + free_leaves
    );
    println!(
        "  Memory usage    : {:.2} MiB",
        tree.memory_usage() as f64 / (1024.0 * 1024.0)
    );
    if let Some((min, max)) = tree.get_metric_bounds() {
        println!(
            "  Metric bounds   : [{:.2}, {:.2}, {:.2}] .. [{:.2}, {:.2}, {:.2}]",
            min.x, min.y, min.z, max.x, max.y, max.z
        );
    }
    println!("  Leaf depth histogram:");
    for (d, &count) in depth_hist.iter().enumerate() {
        if count > 0 {
            println!(
                "    depth {d:2} (size {:6.3} m): {count}",
                tree.grid().node_size(d as u8)
            );
        }
    }
}
