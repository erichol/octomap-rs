//! Clean, isolated native Rust `octomap-rs` benchmark runner for `bench_mcap.py`.
//! Streams LiDAR frames one-by-one from the exact same `frames.bin` file as `bench_mcap_cpp`
//! so OS Peak RSS (`/usr/bin/time -l`) and per-frame latency are 100% apples-to-apples.

use std::env;
use std::fs::File;
use std::io::{BufReader, Read};
use std::time::Instant;

use glam::Vec3A;
use octomap_core::OcTree;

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

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: bench_mcap_rs <frames.bin>");
        std::process::exit(1);
    }

    let file = File::open(&args[1]).expect("failed to open frames.bin");
    let mut r = BufReader::new(file);

    let num_frames = read_u32(&mut r) as usize;
    let res = read_f64(&mut r);
    let max_range = read_f64(&mut r);
    let discretize = read_u8(&mut r) != 0;

    let mut tree = OcTree::new(res);
    let mut raw_bytes: Vec<u8> = Vec::new();
    let mut pts: Vec<Vec3A> = Vec::new();
    let mut times_ms: Vec<f64> = Vec::with_capacity(num_frames);

    for _ in 0..num_frames {
        let _ts = read_f64(&mut r);
        let ox = read_f32(&mut r);
        let oy = read_f32(&mut r);
        let oz = read_f32(&mut r);
        let npts = read_u32(&mut r) as usize;

        raw_bytes.resize(npts * 12, 0);
        if npts > 0 {
            r.read_exact(&mut raw_bytes).unwrap();
        }
        pts.clear();
        pts.reserve(npts);
        for chunk in raw_bytes.chunks_exact(12) {
            let x = f32::from_le_bytes(chunk[0..4].try_into().unwrap());
            let y = f32::from_le_bytes(chunk[4..8].try_into().unwrap());
            let z = f32::from_le_bytes(chunk[8..12].try_into().unwrap());
            pts.push(Vec3A::new(x, y, z));
        }

        let t0 = Instant::now();
        tree.insert_point_cloud(&pts, Vec3A::new(ox, oy, oz), max_range, false, discretize);
        times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    print!(
        "{{\"nodes\":{},\"leaves\":{},\"steady_bytes\":{},\"times_ms\":[",
        tree.len(),
        tree.num_leaf_nodes(),
        tree.memory_usage()
    );
    for (i, t) in times_ms.iter().enumerate() {
        if i > 0 {
            print!(",");
        }
        print!("{t:.4}");
    }
    println!("]}}");
}
