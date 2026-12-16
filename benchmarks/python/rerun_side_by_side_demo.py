#!/usr/bin/env python3
"""Side-by-Side Live 3D Rerun.io Benchmark Demo: `octomap-rs` (Rust) vs C++ OctoMap 1.10.

Streams an identical moving 3D LiDAR trajectory into BOTH `octomap-rs` (via PyO3 + NumPy)
and upstream C++ OctoMap 1.10 (`verification/golden-master/build/demo_stream_cpp`, -O3), logging both
3D multi-resolution voxel maps and per-frame latency telemetry onto a shared **real wall-clock**
Rerun timeline so the speedup plays out live in a side-by-side 3-pane viewer.

Usage:
    # Record a .rrd file (open anytime with `rerun demo_side_by_side.rrd`):
    .venv/bin/python benchmarks/python/rerun_side_by_side_demo.py --save demo_side_by_side.rrd

    # Or launch the live Rerun desktop viewer immediately:
    .venv/bin/python benchmarks/python/rerun_side_by_side_demo.py --spawn
"""

import argparse
import math
import os
import struct
import subprocess
import tempfile
import time
import numpy as np
import octomap_rs
import rerun as rr
import rerun.blueprint as rrb


def _set_wall_time(sec: float) -> None:
    if hasattr(rr, "set_time"):
        rr.set_time("wall_clock", duration=sec)
    else:
        rr.set_time_seconds("wall_clock", sec)


def _log_scalar(path: str, val: float) -> None:
    if hasattr(rr, "Scalars"):
        rr.log(path, rr.Scalars(val))
    else:
        rr.log(path, rr.Scalar(val))


def height_colors_rgba(centers: np.ndarray, z_min: float = -0.2, z_max: float = 2.8) -> np.ndarray:
    """Maps voxel Z elevation to a crisp turbo-like RGBA palette for 3D visualization."""
    if centers.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.uint8)
    t = np.clip((centers[:, 2] - z_min) / max(z_max - z_min, 1e-3), 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0.0, 1.0)
    rgba = np.empty((centers.shape[0], 4), dtype=np.uint8)
    rgba[:, 0] = (r * 255.0).astype(np.uint8)
    rgba[:, 1] = (g * 255.0).astype(np.uint8)
    rgba[:, 2] = (b * 255.0).astype(np.uint8)
    rgba[:, 3] = 255
    return rgba


def generate_corridor_lidar_frames(num_frames: int, points_per_frame: int):
    """Generates a deterministic moving 3D drone LiDAR trajectory through a pillared gallery."""
    frames = []
    i = np.arange(points_per_frame, dtype=np.float32)
    golden = np.float32(math.pi * (3.0 - math.sqrt(5.0)))
    t_s = (i + 0.5) / np.float32(points_per_frame)
    dz = 1.0 - 2.0 * t_s
    rxy = np.sqrt(np.maximum(0.0, 1.0 - dz * dz))
    th = golden * i
    dx = rxy * np.cos(th)
    dy = rxy * np.sin(th)

    # Pillars spaced along the gallery
    pillars = [(x, y, 0.55) for x in np.linspace(3.0, 27.0, 7) for y in (-2.4, 2.4)]

    for f in range(num_frames):
        frac = f / max(num_frames - 1, 1)
        ox = float(frac * 24.0)
        oy = float(1.4 * math.sin(frac * 2.0 * math.pi))
        oz = float(1.3 + 0.35 * math.cos(frac * 3.0 * math.pi))

        dist = np.full(points_per_frame, 14.0, dtype=np.float32)
        # Side walls at y = +-4.5m, floor at z = 0.0m, ceiling at z = 3.0m, end walls x in [-2, 28]
        my_p = dy > 1e-4
        dist[my_p] = np.minimum(dist[my_p], (4.5 - oy) / dy[my_p])
        my_n = dy < -1e-4
        dist[my_n] = np.minimum(dist[my_n], (-4.5 - oy) / dy[my_n])
        mz_p = dz > 1e-4
        dist[mz_p] = np.minimum(dist[mz_p], (3.0 - oz) / dz[mz_p])
        mz_n = dz < -1e-4
        dist[mz_n] = np.minimum(dist[mz_n], (0.0 - oz) / dz[mz_n])
        mx_p = dx > 1e-4
        dist[mx_p] = np.minimum(dist[mx_p], (28.0 - ox) / dx[mx_p])
        mx_n = dx < -1e-4
        dist[mx_n] = np.minimum(dist[mx_n], (-2.0 - ox) / dx[mx_n])

        # Vertical cylinder pillars
        for px, py, rad in pillars:
            ocx = ox - px
            ocy = oy - py
            a = dx * dx + dy * dy
            b = 2.0 * (ocx * dx + ocy * dy)
            c = ocx * ocx + ocy * ocy - rad * rad
            disc = b * b - 4.0 * a * c
            hit_m = (disc > 0.0) & (a > 1e-6)
            if np.any(hit_m):
                t_hit = (-b[hit_m] - np.sqrt(disc[hit_m])) / (2.0 * a[hit_m])
                valid = (t_hit > 0.3) & (t_hit < dist[hit_m])
                idx_m = np.flatnonzero(hit_m)
                dist[idx_m[valid]] = t_hit[valid]

        # Moving dynamic obstacle sphere crossing the corridor
        mx_c = 6.0 + frac * 14.0
        my_c = -2.2 * math.cos(frac * 4.0 * math.pi)
        mz_c = 1.1
        ocx, ocy, ocz = ox - mx_c, oy - my_c, oz - mz_c
        b = dx * ocx + dy * ocy + dz * ocz
        c = ocx * ocx + ocy * ocy + ocz * ocz - 0.75 * 0.75
        disc = b * b - c
        m_s = disc > 0.0
        if np.any(m_s):
            t_hit = -b[m_s] - np.sqrt(disc[m_s])
            valid = (t_hit > 0.3) & (t_hit < dist[m_s])
            idx_s = np.flatnonzero(m_s)
            dist[idx_s[valid]] = t_hit[valid]

        dist = np.maximum(dist, 0.3)
        pts = np.ascontiguousarray(
            np.stack([ox + dx * dist, oy + dy * dist, oz + dz * dist], axis=1),
            dtype=np.float32,
        )
        frames.append(((ox, oy, oz), pts))

    return frames


def run_cpp_stream(cpp_bin: str, frames, res: float, max_range: float):
    """Runs upstream C++ OctoMap 1.10 on the exact binary frame stream and returns per-frame snapshots."""
    with tempfile.TemporaryDirectory() as td:
        in_path = os.path.join(td, "frames.bin")
        out_path = os.path.join(td, "cpp_trace.bin")

        with open(in_path, "wb") as f:
            f.write(struct.pack("<Idd", len(frames), res, max_range))
            for (ox, oy, oz), pts in frames:
                f.write(struct.pack("<fffI", ox, oy, oz, pts.shape[0]))
                f.write(pts.tobytes())

        subprocess.run([cpp_bin, in_path, out_path], check=True)

        results = []
        with open(out_path, "rb") as f:
            (n_frames,) = struct.unpack("<I", f.read(4))
            for _ in range(n_frames):
                insert_ms, total_nodes, num_occ = struct.unpack("<dQI", f.read(20))
                if num_occ > 0:
                    centers = np.frombuffer(f.read(num_occ * 12), dtype=np.float32).reshape(num_occ, 3).copy()
                    sizes = np.frombuffer(f.read(num_occ * 4), dtype=np.float32).copy()
                else:
                    centers = np.zeros((0, 3), dtype=np.float32)
                    sizes = np.zeros((0,), dtype=np.float32)
                results.append((insert_ms, total_nodes, centers, sizes))
        return results


def make_blueprint() -> rrb.Blueprint:
    return rrb.Blueprint(
        rrb.Vertical(
            rrb.Horizontal(
                rrb.Spatial3DView(name="octomap-rs (Rust, 8-core)", origin="/rust"),
                rrb.Spatial3DView(name="OctoMap 1.10 (C++, -O3)", origin="/cpp"),
            ),
            rrb.Horizontal(
                rrb.TimeSeriesView(name="Frame Latency (ms) — lower is better", origin="/telemetry/latency_ms"),
                rrb.TimeSeriesView(name="Frames Processed vs Wall-Clock Time", origin="/telemetry/frames_completed"),
            ),
            row_shares=[0.72, 0.28],
        ),
        collapse_panels=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Side-by-side Rerun.io benchmark demo: octomap-rs vs C++ OctoMap 1.10")
    parser.add_argument("--frames", type=int, default=45, help="Number of LiDAR frames (default: 45)")
    parser.add_argument("--points", type=int, default=20000, help="Rays per LiDAR frame (default: 20000)")
    parser.add_argument("--res", type=float, default=0.08, help="Voxel resolution in meters (default: 0.08)")
    parser.add_argument("--max-range", type=float, default=14.0, help="LiDAR max range in meters (default: 14.0)")
    parser.add_argument("--cpp-bin", type=str, default="verification/golden-master/build/demo_stream_cpp", help="Path to C++ helper binary")
    parser.add_argument("--save", type=str, default="demo_side_by_side.rrd", help="Output .rrd recording path")
    parser.add_argument("--spawn", action="store_true", help="Launch live Rerun viewer instead of only saving .rrd")
    args = parser.parse_args()

    print(f"Generating {args.frames} LiDAR frames x {args.points:,} rays (res={args.res}m)...")
    frames = generate_corridor_lidar_frames(args.frames, args.points)

    # 1. Benchmark & capture Rust octomap-rs snapshots
    print("Running Rust octomap-rs...")
    rs_tree = octomap_rs.OcTree(args.res)
    rs_results = []
    for (ox, oy, oz), pts in frames:
        t0 = time.perf_counter()
        rs_tree.insert_point_cloud(pts, (ox, oy, oz), args.max_range, False, False)
        insert_ms = (time.perf_counter() - t0) * 1000.0
        centers, sizes = rs_tree.get_occupied_voxels_bbx((-50.0, -50.0, -50.0), (50.0, 50.0, 50.0))
        rs_results.append((insert_ms, len(rs_tree), centers, sizes))

    # 2. Benchmark & capture C++ OctoMap 1.10 snapshots
    cpp_results = None
    if os.path.exists(args.cpp_bin):
        print(f"Running C++ OctoMap 1.10 ({args.cpp_bin})...")
        cpp_results = run_cpp_stream(args.cpp_bin, frames, args.res, args.max_range)
    else:
        print(f"[warning] C++ helper not found at {args.cpp_bin}; logging Rust side only.")

    rs_total_ms = sum(r[0] for r in rs_results)
    rs_hz = args.frames / (rs_total_ms / 1000.0)
    print(f"  octomap-rs (Rust): {rs_total_ms:.1f} ms total ({rs_total_ms / args.frames:.2f} ms/frame, {rs_hz:.1f} Hz)")
    if cpp_results is not None:
        cpp_total_ms = sum(r[0] for r in cpp_results)
        cpp_hz = args.frames / (cpp_total_ms / 1000.0)
        print(f"  OctoMap 1.10 (C++): {cpp_total_ms:.1f} ms total ({cpp_total_ms / args.frames:.2f} ms/frame, {cpp_hz:.1f} Hz)")
        print(f"  Overall Speedup:    {cpp_total_ms / rs_total_ms:.2f}x faster!")

    # 3. Record synchronized real wall-clock timeline into Rerun
    rr.init("octomap_rs_vs_cpp_octomap", spawn=args.spawn)
    if not args.spawn:
        rr.save(args.save, default_blueprint=make_blueprint())
    else:
        rr.send_blueprint(make_blueprint())

    # Static coordinate system + series styling
    rr.log("/rust", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log("/cpp", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    rs_wall_s = 0.0
    rs_trail = []
    for f, ((ox, oy, oz), pts) in enumerate(frames):
        insert_ms, _, centers, sizes = rs_results[f]
        rs_wall_s += insert_ms / 1000.0
        rs_trail.append([ox, oy, oz])

        _set_wall_time(rs_wall_s)
        half = np.repeat((sizes * 0.5)[:, None], 3, axis=1)
        rr.log(
            "/rust/voxels",
            rr.Boxes3D(centers=centers, half_sizes=half, colors=height_colors_rgba(centers)),
        )
        rr.log("/rust/scan", rr.Points3D(pts[::4], radii=0.025, colors=[0, 235, 255]))
        rr.log("/rust/drone", rr.Points3D([[ox, oy, oz]], radii=0.22, colors=[0, 255, 160]))
        if len(rs_trail) >= 2:
            rr.log("/rust/trajectory", rr.LineStrips3D([rs_trail], colors=[0, 255, 160], radii=0.05))

        _log_scalar("/telemetry/latency_ms/octomap_rs", insert_ms)
        _log_scalar("/telemetry/frames_completed/octomap_rs", float(f + 1))

    if cpp_results is not None:
        cpp_wall_s = 0.0
        cpp_trail = []
        for f, ((ox, oy, oz), pts) in enumerate(frames):
            insert_ms, _, centers, sizes = cpp_results[f]
            cpp_wall_s += insert_ms / 1000.0
            cpp_trail.append([ox, oy, oz])

            _set_wall_time(cpp_wall_s)
            half = np.repeat((sizes * 0.5)[:, None], 3, axis=1)
            rr.log(
                "/cpp/voxels",
                rr.Boxes3D(centers=centers, half_sizes=half, colors=height_colors_rgba(centers)),
            )
            rr.log("/cpp/scan", rr.Points3D(pts[::4], radii=0.025, colors=[255, 140, 40]))
            rr.log("/cpp/drone", rr.Points3D([[ox, oy, oz]], radii=0.22, colors=[255, 90, 40]))
            if len(cpp_trail) >= 2:
                rr.log("/cpp/trajectory", rr.LineStrips3D([cpp_trail], colors=[255, 90, 40], radii=0.05))

            _log_scalar("/telemetry/latency_ms/cpp_octomap_1_10", insert_ms)
            _log_scalar("/telemetry/frames_completed/cpp_octomap_1_10", float(f + 1))

        # Keep Rust's final completed frame count flat at N until C++ finishes so the race graph is crystal clear!
        _set_wall_time(cpp_wall_s)
        _log_scalar("/telemetry/frames_completed/octomap_rs", float(args.frames))

    if not args.spawn:
        size_mb = os.path.getsize(args.save) / (1024.0 * 1024.0)
        print(f"Saved Rerun recording -> {args.save} ({size_mb:.2f} MiB)")
        print(f"Open with: .venv/bin/rerun {args.save}")


if __name__ == "__main__":
    main()
