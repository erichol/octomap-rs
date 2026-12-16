#!/usr/bin/env python3
"""Real-sensor-rate LiDAR replay benchmark: C++ OctoMap 1.10 vs octomap-rs (1-core & 8-core).

Measures whether each mapper keeps up with a live 10 Hz / 20 Hz 3D LiDAR stream
(ROS 2 BestEffort / queue-size-1 semantics: scans arriving while busy are dropped).

Supported datasets:
  1. --geb079 (default, zero download): 32/64-beam LiDAR flight through real Freiburg Building 079 (`geb079.bt`)
  2. --graph <path.graph>: Real OctoMap binary ScanGraph sequence (e.g. Freiburg `fr_079_corridor.graph`)
  3. --kitti <seq_dir>: Real KITTI Odometry sequence (`velodyne/*.bin` + optional `poses.txt`)

Examples:
  python3 benchmarks/python/replay_sensor_rate.py --geb079 --frames 50 --rays 32768 --res 0.05 --hz 10 20
  python3 benchmarks/python/replay_sensor_rate.py --graph /tmp/fr_079_corridor.graph --res 0.05 --hz 10 20
  python3 benchmarks/python/replay_sensor_rate.py --kitti /data/kitti/sequences/00 --frames 50 --res 0.10 --hz 10
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
import octomap_rs  # noqa: E402


# ---------------------------------------------------------------------------
# Dataset Loaders
# ---------------------------------------------------------------------------


def load_geb079_lidar_sequence(
    bt_path: Path, num_frames: int, rays_per_frame: int, max_range: float
) -> List[Tuple[Tuple[float, float, float], np.ndarray]]:
    """Generates a multi-frame 3D LiDAR sequence by raycasting inside real Freiburg Building 079."""
    env = octomap_rs.OcTree.read_bt(str(bt_path))

    # Realistic spinning 3D LiDAR beam pattern (e.g. Ouster OS1-32 / Velodyne VLP-32C / HDL-64E)
    rings = 32 if rays_per_frame <= 40000 else 64
    az_steps = max(1, rays_per_frame // rings)
    elev = np.linspace(np.deg2rad(-22.5), np.deg2rad(22.5), rings, dtype=np.float32)
    az = np.linspace(0.0, 2.0 * np.pi, az_steps, endpoint=False, dtype=np.float32)
    ee, aa = np.meshgrid(elev, az, indexing="ij")
    dirs = np.stack(
        [
            np.cos(ee) * np.cos(aa),
            np.cos(ee) * np.sin(aa),
            np.sin(ee),
        ],
        axis=-1,
    ).reshape(-1, 3).astype(np.float32)

    # Walk down the main Freiburg 079 corridor (-2.0m -> +10.0m) with slight realistic sway
    frames: List[Tuple[Tuple[float, float, float], np.ndarray]] = []
    for i in range(num_frames):
        u = i / max(1, num_frames - 1)
        ox = -1.5 + 11.0 * u
        oy = 0.25 * np.sin(2.0 * np.pi * u)
        oz = 1.15 + 0.08 * np.cos(4.0 * np.pi * u)
        origin = (float(ox), float(oy), float(oz))
        hits, mask = env.cast_ray_batch(origin, dirs, ignore_unknown=True, max_range=max_range)
        pts = np.ascontiguousarray(hits[mask], dtype=np.float32)
        frames.append((origin, pts))
    return frames


def _quat_to_rot(w: float, x: float, y: float, z: float) -> np.ndarray:
    n = np.sqrt(w * w + x * x + y * y + z * z)
    if n > 0.0:
        w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def load_binary_graph(
    graph_path: Path, max_frames: int = 0
) -> List[Tuple[Tuple[float, float, float], np.ndarray]]:
    """Parses an upstream OctoMap binary ScanGraph (.graph) into world-frame (origin, points_nx3)."""
    data = graph_path.read_bytes()
    pos = 0

    def read_u32() -> int:
        nonlocal pos
        (v,) = struct.unpack_from("<I", data, pos)
        pos += 4
        return v

    def read_f64() -> float:
        nonlocal pos
        (v,) = struct.unpack_from("<d", data, pos)
        pos += 8
        return v

    num_nodes = read_u32()
    if max_frames > 0:
        num_nodes = min(num_nodes, max_frames)

    frames: List[Tuple[Tuple[float, float, float], np.ndarray]] = []
    # Each point in binary ScanGraph is (u32 dim=3, f64 x, f64 y, f64 z) = 28 bytes
    pt_dtype = np.dtype([("dim", "<u4"), ("x", "<f8"), ("y", "<f8"), ("z", "<f8")])

    for _ in range(num_nodes):
        pc_size = read_u32()
        byte_len = pc_size * 28
        raw_pts = np.frombuffer(data, dtype=pt_dtype, count=pc_size, offset=pos)
        pos += byte_len
        pts_local = np.column_stack([raw_pts["x"], raw_pts["y"], raw_pts["z"]])

        _tdim = read_u32()
        tx, ty, tz = read_f64(), read_f64(), read_f64()
        _qdim = read_u32()
        qw, qx, qy, qz = read_f64(), read_f64(), read_f64(), read_f64()
        _node_id = read_u32()

        rot = _quat_to_rot(qw, qx, qy, qz)
        t = np.array([tx, ty, tz], dtype=np.float64)
        pts_world = (pts_local @ rot.T + t).astype(np.float32)
        frames.append(((float(tx), float(ty), float(tz)), np.ascontiguousarray(pts_world)))
    return frames


def load_kitti_sequence(
    seq_dir: Path, max_frames: int = 50
) -> List[Tuple[Tuple[float, float, float], np.ndarray]]:
    """Loads KITTI Odometry velodyne/*.bin scans and optional poses.txt."""
    vel_dir = seq_dir / "velodyne"
    bin_files = sorted(glob.glob(str(vel_dir / "*.bin")))
    if not bin_files:
        raise FileNotFoundError(f"No .bin scans found in {vel_dir}")
    if max_frames > 0:
        bin_files = bin_files[:max_frames]

    poses_file = seq_dir / "poses.txt"
    poses = []
    if poses_file.exists():
        for line in poses_file.read_text().splitlines():
            vals = [float(x) for x in line.strip().split()]
            if len(vals) == 12:
                poses.append(np.array(vals, dtype=np.float64).reshape(3, 4))

    frames: List[Tuple[Tuple[float, float, float], np.ndarray]] = []
    for idx, fpath in enumerate(bin_files):
        raw = np.fromfile(fpath, dtype=np.float32).reshape(-1, 4)[:, :3]
        if idx < len(poses):
            rot = poses[idx][:, :3]
            t = poses[idx][:, 3]
            pts_w = (raw.astype(np.float64) @ rot.T + t).astype(np.float32)
            origin = (float(t[0]), float(t[1]), float(t[2]))
        else:
            pts_w = np.ascontiguousarray(raw, dtype=np.float32)
            origin = (0.0, 0.0, 0.0)
        frames.append((origin, np.ascontiguousarray(pts_w)))
    return frames


# ---------------------------------------------------------------------------
# Engine Runners (C++ OctoMap 1.10, Rust 1-core, Rust 8-core)
# ---------------------------------------------------------------------------


def write_frames_bin(
    path: Path,
    frames: List[Tuple[Tuple[float, float, float], np.ndarray]],
    res: float,
    max_range: float,
) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack("<Idd", len(frames), res, max_range))
        for (ox, oy, oz), pts in frames:
            f.write(struct.pack("<fffI", ox, oy, oz, pts.shape[0]))
            f.write(pts.astype(np.float32, copy=False).tobytes())


def run_cpp_benchmark(
    frames_bin: Path, cpp_bin: Path
) -> Tuple[List[float], int]:
    """Runs upstream C++ OctoMap 1.10 (-O3) on the exact binary frame sequence."""
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        trace_path = Path(tf.name)
    try:
        subprocess.run(
            [str(cpp_bin), str(frames_bin), str(trace_path)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        per_frame_ms: List[float] = []
        last_nodes = 0
        with open(trace_path, "rb") as f:
            (nframes,) = struct.unpack("<I", f.read(4))
            for _ in range(nframes):
                ins_ms, total_nodes, num_occ = struct.unpack("<dQI", f.read(20))
                f.seek(num_occ * 16, os.SEEK_CUR)  # skip centers (12B) + sizes (4B)
                per_frame_ms.append(float(ins_ms))
                last_nodes = int(total_nodes)
        return per_frame_ms, last_nodes
    finally:
        trace_path.unlink(missing_ok=True)


def run_rust_subprocess(
    frames_bin: Path, threads: int
) -> Tuple[List[float], int]:
    """Runs octomap-rs in a clean isolated process pinned to `threads` cores."""
    env = os.environ.copy()
    env["RAYON_NUM_THREADS"] = str(threads)
    code = f"""
import json, struct, sys, time, numpy as np
sys.path.insert(0, {str(ROOT)!r})
import octomap_rs
with open({str(frames_bin)!r}, "rb") as f:
    nframes, res, max_range = struct.unpack("<Idd", f.read(20))
    frames = []
    for _ in range(nframes):
        ox, oy, oz, npts = struct.unpack("<fffI", f.read(16))
        pts = np.frombuffer(f.read(npts * 12), dtype=np.float32).reshape(npts, 3).copy()
        frames.append(((ox, oy, oz), pts))
tree = octomap_rs.OcTree(res)
times_ms = []
for origin, pts in frames:
    t0 = time.perf_counter()
    tree.insert_point_cloud(pts, origin, max_range, False, False)
    times_ms.append((time.perf_counter() - t0) * 1000.0)
print(json.dumps({{"times_ms": times_ms, "nodes": len(tree)}}))
"""
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(res.stdout.strip())
    return payload["times_ms"], int(payload["nodes"])


# ---------------------------------------------------------------------------
# Real-Sensor-Rate Clock Simulation (ROS 2 BestEffort / queue_size=1)
# ---------------------------------------------------------------------------


def simulate_sensor_rate(times_ms: List[float], sensor_hz: float) -> dict:
    """Simulates a live fixed-rate LiDAR stream (drop-stale-scan when mapper is busy)."""
    period_ms = 1000.0 / sensor_hz
    n = len(times_ms)
    worker_free_ms = 0.0
    processed = 0
    dropped = 0
    lags_ms: List[float] = []

    for i, dur_ms in enumerate(times_ms):
        t_arrive = i * period_ms
        if t_arrive + 1e-9 < worker_free_ms:
            dropped += 1
            continue
        start_ms = t_arrive
        finish_ms = start_ms + dur_ms
        worker_free_ms = finish_ms
        processed += 1
        lags_ms.append(dur_ms)

    arr = np.array(times_ms, dtype=np.float64)
    total_proc_s = float(arr.sum()) / 1000.0
    stream_dur_s = n / sensor_hz
    rtf = stream_dur_s / total_proc_s if total_proc_s > 0 else float("inf")
    return {
        "processed": processed,
        "dropped": dropped,
        "drop_pct": 100.0 * dropped / max(1, n),
        "mean_ms": float(arr.mean()),
        "p95_ms": float(np.percentile(arr, 95)),
        "max_ms": float(arr.max()),
        "sustained_hz": n / total_proc_s if total_proc_s > 0 else float("inf"),
        "rtf": rtf,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Real-sensor-rate LiDAR replay benchmark")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--geb079", action="store_true", help="Freiburg Building 079 LiDAR flight (default)")
    src.add_argument("--graph", type=Path, help="Path to OctoMap binary ScanGraph (.graph)")
    src.add_argument("--kitti", type=Path, help="Path to KITTI Odometry sequence directory")
    ap.add_argument("--frames", type=int, default=50, help="Number of frames to replay (default: 50)")
    ap.add_argument("--rays", type=int, default=32768, help="Rays/frame for --geb079 mode (default: 32768)")
    ap.add_argument("--res", type=float, default=0.05, help="Voxel resolution in meters (default: 0.05)")
    ap.add_argument("--max-range", type=float, default=15.0, help="Max sensor range in meters (default: 15.0)")
    ap.add_argument("--hz", type=float, nargs="+", default=[10.0, 20.0], help="Sensor rates in Hz (default: 10 20)")
    ap.add_argument("--threads", type=int, default=8, help="Multi-core thread count (default: 8)")
    args = ap.parse_args()

    cpp_bin = ROOT / "verification" / "golden-master" / "build" / "demo_stream_cpp"
    if not cpp_bin.exists():
        raise FileNotFoundError(f"C++ helper binary not found at {cpp_bin}. Build golden-master first.")

    if args.graph:
        dataset_name = f"Freiburg ScanGraph ({args.graph.name})"
        frames = load_binary_graph(args.graph, max_frames=args.frames)
    elif args.kitti:
        dataset_name = f"KITTI Odometry ({args.kitti.name})"
        frames = load_kitti_sequence(args.kitti, max_frames=args.frames)
    else:
        bt = ROOT / "verification" / "golden-master" / "fixtures" / "geb079.bt"
        dataset_name = f"Freiburg Building 079 ({args.frames}x {args.rays:,} rays @ {args.res*100:.0f}cm)"
        frames = load_geb079_lidar_sequence(bt, args.frames, args.rays, args.max_range)

    avg_pts = float(np.mean([p.shape[0] for _, p in frames]))
    print(f"\nDataset : {dataset_name}")
    print(f"Frames  : {len(frames)}  |  Avg points/scan: {avg_pts:,.0f}  |  res={args.res}m  max_range={args.max_range}m")

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        frames_bin = Path(tf.name)
    try:
        write_frames_bin(frames_bin, frames, args.res, args.max_range)

        print("\nRunning engines strictly sequentially...")
        cpp_ms, cpp_nodes = run_cpp_benchmark(frames_bin, cpp_bin)
        rs1_ms, rs1_nodes = run_rust_subprocess(frames_bin, threads=1)
        rsn_ms, rsn_nodes = run_rust_subprocess(frames_bin, threads=args.threads)

        engines = [
            ("OctoMap 1.10 (C++ -O3, 1c)", cpp_ms, cpp_nodes),
            ("octomap-rs (1-core fair)", rs1_ms, rs1_nodes),
            (f"octomap-rs ({args.threads}-core)", rsn_ms, rsn_nodes),
        ]

        for hz in args.hz:
            budget = 1000.0 / hz
            print(f"\n=== Real-Sensor-Rate Replay @ {hz:.0f} Hz (frame budget = {budget:.1f} ms) ===")
            print(
                f"{'Engine':<28} {'Mean ms':>9} {'p95 ms':>9} {'Sustained':>11} {'RTF':>7} {'Dropped':>16} {'Nodes':>10}"
            )
            print("-" * 96)
            for name, ms, nodes in engines:
                s = simulate_sensor_rate(ms, hz)
                drop_str = f"{s['dropped']}/{len(frames)} ({s['drop_pct']:4.1f}%)"
                print(
                    f"{name:<28} {s['mean_ms']:>8.1f}  {s['p95_ms']:>8.1f}  "
                    f"{s['sustained_hz']:>8.1f} Hz {s['rtf']:>6.2f}x {drop_str:>16} {nodes:>10,}"
                )
    finally:
        frames_bin.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
