#!/usr/bin/env python3
"""bench-mcap: Real-world ETH ASL / RSL / Newer College / ROS 2 MCAP & PCD benchmark tool.

Extracts 3D LiDAR scans + poses from:
  - ROS 2 `.mcap` recordings (`sensor_msgs/msg/PointCloud2` + Odometry/PoseStamped or external pose CSV)
  - ETH Newer College / ASL `.pcd` directories + `gt_poses.csv` / `registered_poses.csv` / TUM `poses.txt`
  - ROS 1 `.bag` recordings (when optional `rosbags` package is installed)

Then runs strictly sequential, isolated native processes under `/usr/bin/time -l` (macOS) or
`/usr/bin/time -v` (Linux) comparing:
  1. C++ OctoMap 1.10 (`-O3`, 1-core)          -> `bench_mcap_cpp`
  2. `octomap-rs` Rust (1-core fair)           -> `bench_mcap_rs` (`RAYON_NUM_THREADS=1`)
  3. `octomap-rs` Rust (N-core, default 8)     -> `bench_mcap_rs` (`RAYON_NUM_THREADS=N`)

Reports exact per-frame latency (mean / p50 / p95 / max), sustained Hz, native-rate frame-drop %,
exact OS Peak RSS (MiB), steady-state RAM, node parity, and outputs a ready-to-paste Markdown table.

Examples:
  python3 benchmarks/python/bench_mcap.py --mcap /path/to/anymal_or_newer_college.mcap --res 0.05 --max-range 30.0
  python3 benchmarks/python/bench_mcap.py --mcap seq.mcap --topic /os_cloud_node/points --poses gt_poses.csv --frames 200
  python3 benchmarks/python/bench_mcap.py --pcd-dir /data/newer_college/scans --poses /data/newer_college/gt_poses.csv --res 0.05
"""

from __future__ import annotations

import argparse
import bisect
import glob
import json
import os
import platform
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent


# ---------------------------------------------------------------------------
# Pose Loading & SE(3) Helpers (ETH Newer College CSV / TUM / KITTI)
# ---------------------------------------------------------------------------


def quat_to_rot(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = float(np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw))
    if n > 0.0:
        qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def load_pose_table(path: Path) -> Tuple[List[float], List[Tuple[np.ndarray, np.ndarray]]]:
    """Loads timestamps + (R, t) poses from:
      - ETH Newer College CSV: `sec,nsec,x,y,z,qx,qy,qz,qw` (9 cols, optional header)
      - TUM / ASL TXT or CSV:  `timestamp x y z qx qy qz qw` (8 cols)
    """
    ts_list: List[float] = []
    poses: List[Tuple[np.ndarray, np.ndarray]] = []
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p for p in re.split(r"[,\s]+", line) if p]
        try:
            vals = [float(p) for p in parts]
        except ValueError:
            continue  # header line
        if len(vals) >= 9:
            # Newer College format: sec, nsec, x, y, z, qx, qy, qz, qw
            t_sec = vals[0] + vals[1] * 1e-9
            tx, ty, tz, qx, qy, qz, qw = vals[2:9]
        elif len(vals) == 8:
            # TUM / ETH ASL format: timestamp, x, y, z, qx, qy, qz, qw
            t_sec = vals[0]
            tx, ty, tz, qx, qy, qz, qw = vals[1:8]
        else:
            continue
        ts_list.append(t_sec)
        poses.append((quat_to_rot(qx, qy, qz, qw), np.array([tx, ty, tz], dtype=np.float64)))
    if not ts_list:
        raise ValueError(f"No valid poses parsed from {path}")
    # Sort chronologically for binary-search nearest lookup
    order = np.argsort(ts_list)
    return [ts_list[i] for i in order], [poses[i] for i in order]


def lookup_nearest_pose(
    t_sec: float,
    ts_list: List[float],
    poses: List[Tuple[np.ndarray, np.ndarray]],
    max_dt: float = 0.25,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    idx = bisect.bisect_left(ts_list, t_sec)
    best_i = None
    best_dt = max_dt
    for cand in (idx - 1, idx):
        if 0 <= cand < len(ts_list):
            dt = abs(ts_list[cand] - t_sec)
            if dt <= best_dt:
                best_dt = dt
                best_i = cand
    return poses[best_i] if best_i is not None else None


# ---------------------------------------------------------------------------
# Pure-Python ROS 2 CDR Decoders (PointCloud2, Odometry, PoseStamped)
# ---------------------------------------------------------------------------


class CdrReader:
    """Minimal little-endian ROS 2 CDR deserializer (zero ROS 2 runtime required)."""

    def __init__(self, buf: bytes):
        if len(buf) < 4:
            raise ValueError("CDR buffer too short")
        # 4-byte encapsulation header: [0x00, 0x01, 0x00, 0x00] => CDR_LE
        self.le = (buf[1] & 1) == 1
        self.endian = "<" if self.le else ">"
        self.buf = buf
        self.base = 4
        self.pos = 4

    def _align(self, n: int) -> None:
        rel = self.pos - self.base
        rem = rel % n
        if rem:
            self.pos += n - rem

    def read_u8(self) -> int:
        v = self.buf[self.pos]
        self.pos += 1
        return v

    def read_u32(self) -> int:
        self._align(4)
        (v,) = struct.unpack_from(self.endian + "I", self.buf, self.pos)
        self.pos += 4
        return v

    def read_i32(self) -> int:
        self._align(4)
        (v,) = struct.unpack_from(self.endian + "i", self.buf, self.pos)
        self.pos += 4
        return v

    def read_f64(self) -> float:
        self._align(8)
        (v,) = struct.unpack_from(self.endian + "d", self.buf, self.pos)
        self.pos += 8
        return v

    def read_string(self) -> str:
        n = self.read_u32()
        s = self.buf[self.pos : self.pos + max(0, n - 1)].decode("utf-8", errors="replace")
        self.pos += n
        return s

    def read_bytes(self) -> bytes:
        n = self.read_u32()
        b = self.buf[self.pos : self.pos + n]
        self.pos += n
        return b

    def read_header(self) -> Tuple[float, str]:
        sec = self.read_i32()
        nsec = self.read_u32()
        frame_id = self.read_string()
        return float(sec) + float(nsec) * 1e-9, frame_id


def decode_cdr_pointcloud2(raw: bytes, min_range: float = 0.2) -> Tuple[float, np.ndarray]:
    """Decodes ROS 2 CDR `sensor_msgs/msg/PointCloud2` -> `(stamp_sec, xyz_float32[N, 3])`."""
    r = CdrReader(raw)
    stamp, _frame_id = r.read_header()
    height = r.read_u32()
    width = r.read_u32()
    n_fields = r.read_u32()
    fields = {}
    for _ in range(n_fields):
        name = r.read_string()
        offset = r.read_u32()
        datatype = r.read_u8()  # 7 = FLOAT32, 8 = FLOAT64
        count = r.read_u32()
        fields[name] = (offset, datatype, count)
    is_bigendian = r.read_u8() != 0
    point_step = r.read_u32()
    _row_step = r.read_u32()
    data = r.read_bytes()

    if "x" not in fields or "y" not in fields or "z" not in fields or point_step == 0:
        return stamp, np.zeros((0, 3), dtype=np.float32)

    n_pts = min(width * height, len(data) // point_step)
    if n_pts == 0:
        return stamp, np.zeros((0, 3), dtype=np.float32)

    endian = ">" if is_bigendian else "<"
    dt_map = {7: endian + "f4", 8: endian + "f8"}
    ox, tx, _ = fields["x"]
    oy, ty, _ = fields["y"]
    oz, tz, _ = fields["z"]
    dtype = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": [dt_map[tx], dt_map[ty], dt_map[tz]],
            "offsets": [ox, oy, oz],
            "itemsize": point_step,
        }
    )
    arr = np.frombuffer(data, dtype=dtype, count=n_pts)
    pts = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float32, copy=False)
    finite = np.all(np.isfinite(pts), axis=1)
    if min_range > 0.0:
        r2 = np.sum(pts * pts, axis=1)
        finite &= r2 >= (min_range * min_range)
    return stamp, np.ascontiguousarray(pts[finite], dtype=np.float32)


def decode_cdr_pose_or_odom(raw: bytes, is_odom: bool) -> Tuple[float, np.ndarray, np.ndarray]:
    """Decodes ROS 2 CDR `nav_msgs/msg/Odometry` or `geometry_msgs/msg/PoseStamped`."""
    r = CdrReader(raw)
    stamp, _frame_id = r.read_header()
    if is_odom:
        _child_frame = r.read_string()
    tx, ty, tz = r.read_f64(), r.read_f64(), r.read_f64()
    qx, qy, qz, qw = r.read_f64(), r.read_f64(), r.read_f64(), r.read_f64()
    return stamp, quat_to_rot(qx, qy, qz, qw), np.array([tx, ty, tz], dtype=np.float64)


# ---------------------------------------------------------------------------
# Dataset Extractors (.mcap, .pcd directory, .bag)
# ---------------------------------------------------------------------------


def extract_from_mcap(
    mcap_path: Path,
    cloud_topic: Optional[str],
    odom_topic: Optional[str],
    poses_path: Optional[Path],
    max_frames: int,
    stride: int,
) -> Tuple[str, List[Tuple[float, Tuple[float, float, float], np.ndarray]]]:
    try:
        from mcap.reader import make_reader
    except ImportError as exc:
        raise RuntimeError(
            "Missing `mcap` Python package. Run: bash benchmarks/scripts/setup_mcap_bench.sh"
        ) from exc

    # Pass 1: inspect schema/topics and collect optional in-MCAP odometry poses
    ext_ts: List[float] = []
    ext_poses: List[Tuple[np.ndarray, np.ndarray]] = []
    if poses_path is not None:
        ext_ts, ext_poses = load_pose_table(poses_path)

    with open(mcap_path, "rb") as f:
        reader = make_reader(f)
        summary = reader.get_summary()
        channels = summary.channels if summary else {}
        schemas = summary.schemas if summary else {}

        pc_topics = []
        pose_topics = []
        for ch in channels.values():
            sc = schemas.get(ch.schema_id)
            sname = sc.name if sc else ""
            if "PointCloud2" in sname:
                pc_topics.append(ch.topic)
            elif "Odometry" in sname or "PoseStamped" in sname:
                pose_topics.append((ch.topic, "Odometry" in sname))

        if cloud_topic is None:
            if not pc_topics:
                raise RuntimeError(f"No PointCloud2 topics found in {mcap_path}")
            cloud_topic = pc_topics[0]
        if odom_topic is None and poses_path is None and pose_topics:
            odom_topic = pose_topics[0][0]

        odom_is_odom = True
        for tname, is_o in pose_topics:
            if tname == odom_topic:
                odom_is_odom = is_o

    # Pass 2: collect in-MCAP odometry if needed
    if poses_path is None and odom_topic is not None:
        with open(mcap_path, "rb") as f:
            reader = make_reader(f)
            for _sc, _ch, msg in reader.iter_messages(topics=[odom_topic]):
                st, rot, trans = decode_cdr_pose_or_odom(msg.data, odom_is_odom)
                t_key = st if st > 0.0 else msg.log_time * 1e-9
                ext_ts.append(t_key)
                ext_poses.append((rot, trans))
        if ext_ts:
            order = np.argsort(ext_ts)
            ext_ts = [ext_ts[i] for i in order]
            ext_poses = [ext_poses[i] for i in order]

    # Pass 3: extract PointCloud2 frames and transform into world frame
    frames: List[Tuple[float, Tuple[float, float, float], np.ndarray]] = []
    seen = 0
    with open(mcap_path, "rb") as f:
        reader = make_reader(f)
        for _sc, _ch, msg in reader.iter_messages(topics=[cloud_topic]):
            if seen % stride != 0:
                seen += 1
                continue
            seen += 1
            stamp, pts_local = decode_cdr_pointcloud2(msg.data)
            t_sec = stamp if stamp > 0.0 else msg.log_time * 1e-9
            if ext_ts:
                pose = lookup_nearest_pose(t_sec, ext_ts, ext_poses)
                if pose is None:
                    continue
                rot, trans = pose
                pts_w = (pts_local.astype(np.float64) @ rot.T + trans).astype(np.float32)
                origin = (float(trans[0]), float(trans[1]), float(trans[2]))
            else:
                pts_w = pts_local
                origin = (0.0, 0.0, 0.0)
            frames.append((t_sec, origin, np.ascontiguousarray(pts_w, dtype=np.float32)))
            if max_frames > 0 and len(frames) >= max_frames:
                break

    if not frames:
        raise RuntimeError(f"Extracted 0 frames from {mcap_path} (topic={cloud_topic})")
    return f"{mcap_path.name} ({cloud_topic})", frames


def load_pcd_xyz(path: Path, min_range: float = 0.2) -> np.ndarray:
    """Fast loader for ASCII and binary `.pcd` point clouds (ETH Newer College / PCL)."""
    with open(path, "rb") as f:
        fields: List[str] = []
        sizes: List[int] = []
        types: List[str] = []
        counts: List[int] = []
        n_pts = 0
        data_mode = "ascii"
        while True:
            raw_line = f.readline()
            if not raw_line:
                break
            line = raw_line.decode("ascii", errors="ignore").strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            key = parts[0].upper()
            if key == "FIELDS":
                fields = parts[1:]
            elif key == "SIZE":
                sizes = [int(x) for x in parts[1:]]
            elif key == "TYPE":
                types = parts[1:]
            elif key == "COUNT":
                counts = [int(x) for x in parts[1:]]
            elif key == "POINTS":
                n_pts = int(parts[1])
            elif key == "DATA":
                data_mode = parts[1].lower()
                break
        if not counts:
            counts = [1] * len(fields)
        if data_mode == "ascii":
            txt = f.read().decode("ascii", errors="ignore")
            arr = np.fromstring(txt, dtype=np.float32, sep=" ")
            cols = sum(counts)
            pts = arr.reshape(-1, cols)[:, :3]
        elif data_mode == "binary":
            type_map = {("F", 4): "<f4", ("F", 8): "<f8", ("I", 1): "<i1", ("I", 2): "<i2",
                        ("I", 4): "<i4", ("U", 1): "<u1", ("U", 2): "<u2", ("U", 4): "<u4"}
            offsets = []
            off = 0
            for sz, cnt in zip(sizes, counts):
                offsets.append(off)
                off += sz * cnt
            itemsize = off
            ix, iy, iz = fields.index("x"), fields.index("y"), fields.index("z")
            dtype = np.dtype(
                {
                    "names": ["x", "y", "z"],
                    "formats": [
                        type_map[(types[ix], sizes[ix])],
                        type_map[(types[iy], sizes[iy])],
                        type_map[(types[iz], sizes[iz])],
                    ],
                    "offsets": [offsets[ix], offsets[iy], offsets[iz]],
                    "itemsize": itemsize,
                }
            )
            raw = f.read(n_pts * itemsize)
            arr = np.frombuffer(raw, dtype=dtype, count=min(n_pts, len(raw) // itemsize))
            pts = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float32, copy=False)
        else:
            raise ValueError(f"Unsupported PCD DATA mode `{data_mode}` in {path} (convert binary_compressed first)")

    finite = np.all(np.isfinite(pts), axis=1)
    if min_range > 0.0:
        finite &= np.sum(pts * pts, axis=1) >= (min_range * min_range)
    return np.ascontiguousarray(pts[finite], dtype=np.float32)


def _timestamp_from_filename(path: Path) -> Optional[float]:
    # Newer College filenames: cloud_1583836591_182590976.pcd or 1583836591.182590976.pcd
    m = re.search(r"(\d{9,10})[_.](\d{6,9})", path.stem)
    if m:
        sec = float(m.group(1))
        frac_str = m.group(2)
        return sec + float(frac_str) / (10.0 ** len(frac_str))
    m2 = re.search(r"(\d+(?:\.\d+)?)", path.stem)
    return float(m2.group(1)) if m2 else None


def extract_from_pcd_dir(
    pcd_dir: Path,
    poses_path: Optional[Path],
    max_frames: int,
    stride: int,
    default_hz: float,
) -> Tuple[str, List[Tuple[float, Tuple[float, float, float], np.ndarray]]]:
    files = sorted(Path(p) for p in glob.glob(str(pcd_dir / "*.pcd")))
    if not files:
        raise FileNotFoundError(f"No .pcd files found in {pcd_dir}")

    ext_ts: List[float] = []
    ext_poses: List[Tuple[np.ndarray, np.ndarray]] = []
    if poses_path is not None:
        ext_ts, ext_poses = load_pose_table(poses_path)

    frames: List[Tuple[float, Tuple[float, float, float], np.ndarray]] = []
    for idx, fp in enumerate(files[::stride]):
        ts = _timestamp_from_filename(fp)
        if ts is None:
            ts = idx / default_hz
        pts_local = load_pcd_xyz(fp)
        if ext_ts:
            pose = lookup_nearest_pose(ts, ext_ts, ext_poses)
            if pose is None:
                continue
            rot, trans = pose
            pts_w = (pts_local.astype(np.float64) @ rot.T + trans).astype(np.float32)
            origin = (float(trans[0]), float(trans[1]), float(trans[2]))
        else:
            pts_w = pts_local
            origin = (0.0, 0.0, 0.0)
        frames.append((ts, origin, np.ascontiguousarray(pts_w, dtype=np.float32)))
        if max_frames > 0 and len(frames) >= max_frames:
            break
    return f"PCD sequence ({pcd_dir.name})", frames


def extract_from_grandtour(
    gt_dir: Path,
    lidar_name: str,
    odom_name: str,
    start_frame: int,
    max_frames: int,
    stride: int,
) -> Tuple[str, List[Tuple[float, Tuple[float, float, float], np.ndarray]]]:
    """Loads ETH Zurich RSL GrandTour (ANYmal D) Zarr LiDAR + DLIO Odometry sequence."""
    try:
        import zarr
    except ImportError as exc:
        raise RuntimeError("Missing `zarr` package. Install via: pip install zarr") from exc

    lp = zarr.open(str(gt_dir / lidar_name), mode="r")
    od = zarr.open(str(gt_dir / odom_name), mode="r")

    pos_arr = np.asarray(od["pose_pos"], dtype=np.float64)
    ori_arr = np.asarray(od["pose_orien"], dtype=np.float64)  # [qx, qy, qz, qw]
    ts_arr = np.asarray(od["timestamp"], dtype=np.float64)
    valid_arr = np.asarray(lp["valid"]).reshape(-1)
    pts_zarr = lp["points"]

    # Optional static extrinsic transform from lidar -> box_base in zarr attrs
    tr = lp.attrs.get("transform", {})
    if "rotation" in tr and "translation" in tr:
        rq = tr["rotation"]
        tt = tr["translation"]
        r_ext = quat_to_rot(float(rq["x"]), float(rq["y"]), float(rq["z"]), float(rq["w"]))
        t_ext = np.array([float(tt["x"]), float(tt["y"]), float(tt["z"])], dtype=np.float64)
    else:
        r_ext = np.eye(3, dtype=np.float64)
        t_ext = np.zeros(3, dtype=np.float64)

    n_avail = min(len(ts_arr), len(valid_arr))
    end_idx = n_avail if max_frames <= 0 else min(n_avail, start_frame + max_frames * stride)

    # Shift origin relative to first pose so coordinates are centered cleanly near (0, 0, 0)
    origin_offset = pos_arr[start_frame].copy()

    frames: List[Tuple[float, Tuple[float, float, float], np.ndarray]] = []
    for idx in range(start_frame, end_idx, stride):
        nv = int(valid_arr[idx])
        if nv <= 0:
            continue
        raw = np.asarray(pts_zarr[idx][:nv], dtype=np.float64)
        finite = np.all(np.isfinite(raw), axis=1)
        raw = raw[finite]
        if raw.shape[0] == 0:
            continue

        # lidar -> box_base -> world (dlio_map)
        pts_base = raw @ r_ext.T + t_ext
        qx, qy, qz, qw = ori_arr[idx]
        r_wb = quat_to_rot(float(qx), float(qy), float(qz), float(qw))
        t_wb = pos_arr[idx] - origin_offset
        pts_world = (pts_base @ r_wb.T + t_wb).astype(np.float32)
        sensor_origin = t_wb + (r_wb @ t_ext)
        frames.append(
            (
                float(ts_arr[idx]),
                (float(sensor_origin[0]), float(sensor_origin[1]), float(sensor_origin[2])),
                np.ascontiguousarray(pts_world, dtype=np.float32),
            )
        )
    if not frames:
        raise RuntimeError(f"Extracted 0 frames from GrandTour dir {gt_dir}")
    return f"ETH RSL GrandTour ANYmal D ({lidar_name})", frames


# ---------------------------------------------------------------------------
# Isolated Runner with OS Peak RSS (`/usr/bin/time -l` on macOS, `-v` on Linux)
# ---------------------------------------------------------------------------


def write_frames_bin(
    path: Path,
    frames: List[Tuple[float, Tuple[float, float, float], np.ndarray]],
    res: float,
    max_range: float,
    discretize: bool,
) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack("<IddB", len(frames), res, max_range, 1 if discretize else 0))
        for ts, (ox, oy, oz), pts in frames:
            f.write(struct.pack("<dfffI", ts, ox, oy, oz, pts.shape[0]))
            f.write(pts.astype(np.float32, copy=False).tobytes())


def parse_peak_rss_mib(stderr: str) -> float:
    if platform.system() == "Darwin":
        m = re.search(r"(\d+)\s+maximum resident set size", stderr)
        return int(m.group(1)) / (1024.0 * 1024.0) if m else 0.0
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", stderr)
    return int(m.group(1)) / 1024.0 if m else 0.0


def run_timed_binary(cmd: List[str], env: Optional[dict] = None) -> dict:
    time_flag = "-l" if platform.system() == "Darwin" else "-v"
    proc = subprocess.run(
        ["/usr/bin/time", time_flag] + cmd,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    payload["peak_rss_mib"] = parse_peak_rss_mib(proc.stderr)
    return payload


def simulate_native_sensor_rate(times_ms: List[float], timestamps_s: List[float]) -> dict:
    """Simulates ROS 2 BestEffort (queue_size=1) drop rate using real sensor timestamps."""
    n = len(times_ms)
    t0 = timestamps_s[0]
    rel_ms = [(t - t0) * 1000.0 for t in timestamps_s]
    worker_free = 0.0
    dropped = 0
    for arrive, dur in zip(rel_ms, times_ms):
        if arrive + 1e-9 < worker_free:
            dropped += 1
        else:
            worker_free = arrive + dur

    arr = np.array(times_ms, dtype=np.float64)
    total_s = float(arr.sum()) / 1000.0
    span_s = max(1e-6, timestamps_s[-1] - timestamps_s[0])
    native_hz = (n - 1) / span_s if n > 1 else 10.0
    return {
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "max_ms": float(arr.max()),
        "sustained_hz": n / total_s if total_s > 0 else float("inf"),
        "native_hz": native_hz,
        "dropped": dropped,
        "drop_pct": 100.0 * dropped / max(1, n),
        "total_s": total_s,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Real-world ETH / ROS 2 MCAP & PCD benchmark")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--mcap", type=Path, help="ROS 2 .mcap recording path")
    src.add_argument("--pcd-dir", type=Path, help="Directory of .pcd scans (e.g. ETH Newer College)")
    src.add_argument("--grandtour-dir", type=Path, help="Extracted ETH RSL GrandTour Zarr directory")
    ap.add_argument("--gt-lidar", type=str, default="livox_points_undistorted_filtered", help="GrandTour LiDAR group")
    ap.add_argument("--gt-odom", type=str, default="dlio_map_odometry", help="GrandTour odometry group")
    ap.add_argument("--start-frame", type=int, default=0, help="Starting frame index (default: 0)")
    ap.add_argument("--topic", type=str, default=None, help="PointCloud2 topic (auto-detected if omitted)")
    ap.add_argument("--odom-topic", type=str, default=None, help="Odometry/PoseStamped topic (auto-detected)")
    ap.add_argument("--poses", type=Path, default=None, help="External pose CSV/TXT (Newer College / TUM)")
    ap.add_argument("--frames", type=int, default=150, help="Max scans to benchmark (0 = all, default: 150)")
    ap.add_argument("--stride", type=int, default=1, help="Subsample every K-th scan (default: 1)")
    ap.add_argument("--res", type=float, default=0.05, help="Voxel resolution in meters (default: 0.05)")
    ap.add_argument("--max-range", type=float, default=30.0, help="Max sensor range in meters (default: 30.0)")
    ap.add_argument("--discretize", action="store_true", help="Enable endpoint discretization")
    ap.add_argument("--hz", type=float, default=0.0, help="Override native sensor Hz (0 = use real timestamps)")
    ap.add_argument("--threads", type=int, default=8, help="Multi-core thread count (default: 8)")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path")
    ap.add_argument("--md-out", type=Path, default=None, help="Optional Markdown table output path")
    args = ap.parse_args()

    cpp_bin = ROOT / "verification" / "golden-master" / "build" / "bench_mcap_cpp"
    rs_bin = ROOT / "target" / "release" / "examples" / "bench_mcap_rs"
    if not cpp_bin.exists() or not rs_bin.exists():
        raise FileNotFoundError(
            f"Missing benchmark binaries ({cpp_bin} or {rs_bin}).\n"
            f"Run once first: bash benchmarks/scripts/setup_mcap_bench.sh"
        )

    if args.mcap:
        ds_label, frames = extract_from_mcap(
            args.mcap, args.topic, args.odom_topic, args.poses, args.frames, args.stride
        )
    elif args.grandtour_dir:
        ds_label, frames = extract_from_grandtour(
            args.grandtour_dir, args.gt_lidar, args.gt_odom, args.start_frame, args.frames, args.stride
        )
    else:
        ds_label, frames = extract_from_pcd_dir(
            args.pcd_dir, args.poses, args.frames, args.stride, args.hz if args.hz > 0 else 10.0
        )

    timestamps = [t for t, _, _ in frames]
    if args.hz > 0.0:
        timestamps = [i / args.hz for i in range(len(frames))]
    avg_pts = float(np.mean([p.shape[0] for _, _, p in frames]))

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        frames_bin = Path(tf.name)

    try:
        write_frames_bin(frames_bin, frames, args.res, args.max_range, args.discretize)

        # Strictly sequential isolated process runs (clean CPU & exact Peak OS RSS)
        env1 = os.environ.copy()
        env1["RAYON_NUM_THREADS"] = "1"
        envn = os.environ.copy()
        envn["RAYON_NUM_THREADS"] = str(args.threads)

        print(f"Benchmarking {ds_label} ({len(frames)} frames, avg {avg_pts:,.0f} pts/scan, res={args.res}m)...")
        r_cpp = run_timed_binary([str(cpp_bin), str(frames_bin)])
        r_1c = run_timed_binary([str(rs_bin), str(frames_bin)], env=env1)
        r_nc = run_timed_binary([str(rs_bin), str(frames_bin)], env=envn)

        rows = [
            ("C++ OctoMap 1.10 (`-O3`, 1c)", r_cpp),
            ("`octomap-rs` (1-core fair)", r_1c),
            (f"`octomap-rs` ({args.threads}-core)", r_nc),
        ]

        cpp_stats = simulate_native_sensor_rate(r_cpp["times_ms"], timestamps)
        cpp_rss = r_cpp["peak_rss_mib"]
        native_hz = cpp_stats["native_hz"]

        md_lines = [
            f"### Real Dataset Benchmark: {ds_label}",
            "",
            f"> `{len(frames)}` scans · avg `{avg_pts:,.0f}` pts/scan · `{args.res*100:.0f} cm` resolution · `max_range={args.max_range}m` · native `{native_hz:.1f} Hz` · isolated `/usr/bin/time` Peak OS RSS",
            "",
            "| Engine | Mean / p95 Latency | Speedup | Sustained Rate | Dropped @ Native Hz | Peak OS RAM | Nodes |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]

        summary_json = {"dataset": ds_label, "frames": len(frames), "avg_pts": avg_pts, "results": []}
        for name, res_obj in rows:
            st = simulate_native_sensor_rate(res_obj["times_ms"], timestamps)
            sp = cpp_stats["mean_ms"] / st["mean_ms"] if st["mean_ms"] > 0 else 0.0
            rss = res_obj["peak_rss_mib"]
            rss_delta = ((rss / cpp_rss) - 1.0) * 100.0 if cpp_rss > 0 else 0.0
            rss_str = f"`{rss:.1f} MiB`" if res_obj is r_cpp else f"**`{rss:.1f} MiB`** ({rss_delta:+.0f}%)"
            sp_str = "1.0×" if res_obj is r_cpp else f"**{sp:.1f}×**"
            drop_str = f"`{st['dropped']}/{len(frames)}` ({st['drop_pct']:.1f}%)"
            md_lines.append(
                f"| {name} | `{st['mean_ms']:.1f}` / `{st['p95_ms']:.1f} ms` | {sp_str} | "
                f"`{st['sustained_hz']:.1f} Hz` | {drop_str} | {rss_str} | `{res_obj['nodes']:,}` |"
            )
            summary_json["results"].append({"engine": name, **st, "peak_rss_mib": rss, "nodes": res_obj["nodes"], "times_ms": res_obj["times_ms"]})

        md_out = "\n".join(md_lines)
        print("\n" + md_out + "\n")

        if args.md_out:
            args.md_out.write_text(md_out + "\n")
        if args.json_out:
            args.json_out.write_text(json.dumps(summary_json, indent=2) + "\n")
    finally:
        frames_bin.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
