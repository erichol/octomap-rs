#!/usr/bin/env python3
"""Times whole ROS 2 map servers: upstream `octomap_server` against `octomap_rs_server`.

Every server gets the same PointCloud2 messages and TF over real ROS topics, one scan at a time: the
next scan is sent only after the maps for the previous one have arrived. Three things are measured:
  - insert / publish: callback times that each server logs itself (same start and end points)
  - round trip: from sending the scan until all requested maps have been received
  - CPU time and peak memory of the server process (from /proc)

    source /opt/ros/jazzy/setup.bash && source install/setup.bash
    python3 benchmarks/ros/bench_server.py --server "name=/path/to/executable" ... --out results.json

Needs ROS 2, numpy and the octomap-rs Python package.
"""

import argparse
import hashlib
import json
import os
import re
import signal
import statistics as st
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import OccupancyGrid
from octomap_msgs.msg import Octomap
from rclpy.qos import QoSProfile
from sensor_msgs.msg import PointCloud2, PointField
from tf2_msgs.msg import TFMessage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "python"))
from replay_sensor_rate import load_geb079_lidar_sequence  # noqa: E402

INSERT = re.compile(r"Pointcloud insertion in OctomapServer done .*?, ([\d.]+) sec")
PUBLISH = re.compile(r"Map publishing in OctomapServer took ([\d.]+) sec")


def outdoor_sequence(num_frames: int, points: int):
    """Synthetic outdoor drive: ground plane plus box-shaped buildings, 10 cm voxels."""
    rng = np.random.default_rng(7)
    az = rng.uniform(0, 2 * np.pi, points)
    el = np.deg2rad(rng.uniform(-20, 12, points))
    d = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1)
    frames = []
    for i in range(num_frames):
        o = np.array([0.8 * i, 0.0, 1.7])
        with np.errstate(divide="ignore", invalid="ignore"):
            ground = np.where(d[:, 2] < 0, -o[2] / d[:, 2], np.inf)
            wall_y = np.where(np.abs(d[:, 1]) > 1e-6, 14.0 / np.abs(d[:, 1]), np.inf)
        gap = np.floor((o[0] + wall_y * d[:, 0]) / 9.0) % 3 == 0
        t = np.minimum(ground, np.where(gap, np.inf, wall_y))
        ok = t < 40.0
        frames.append((tuple(map(float, o)), (o + d[ok] * t[ok, None]).astype(np.float32)))
    return frames


def scenes(names):
    make = {
        "building_5cm": lambda: (
            0.05,
            load_geb079_lidar_sequence(ROOT / "verification/golden-master/fixtures/geb079.bt", 40, 32768, 15.0),
        ),
        "outdoor_10cm": lambda: (0.10, outdoor_sequence(25, 20000)),
    }
    return {n: make[n]() for n in names}


def cloud_msg(points: np.ndarray, stamp) -> PointCloud2:
    m = PointCloud2()
    m.header.frame_id, m.header.stamp = "lidar", stamp
    m.height, m.width = 1, len(points)
    m.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate("xyz")]
    m.point_step, m.row_step, m.is_dense = 12, 12 * len(points), True
    m.data = points.astype("<f4").tobytes()
    return m


def proc_stats(pid: int):
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    cpu = (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    hwm = int(re.search(r"VmHWM:\s+(\d+)", Path(f"/proc/{pid}/status").read_text())[1]) / 1024
    return cpu, hwm


def run(node, exe: str, threads: int, res: float, frames, topics, params) -> dict:
    got = {}
    types = {"octomap_binary": Octomap, "octomap_full": Octomap, "projected_map": OccupancyGrid}
    subs = [
        node.create_subscription(types[t], t, lambda m, t=t: got.__setitem__(t, m), QoSProfile(depth=1)) for t in topics
    ]
    pub = node.create_publisher(PointCloud2, "cloud_in", QoSProfile(depth=1))
    tf_pub = node.create_publisher(TFMessage, "/tf", QoSProfile(depth=100))

    args = {"resolution": res, "frame_id": "map", "sensor_model.max_range": 60.0, **params}
    cmd = [exe, "--ros-args", "-r", "__node:=octomap_server", "--log-level", "octomap_server:=debug"]
    for k, v in args.items():
        cmd += ["-p", f"{k}:={str(v).lower() if isinstance(v, bool) else v}"]
    log = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False)
    proc = subprocess.Popen(cmd, stdout=log, stderr=log, env={**os.environ, "RAYON_NUM_THREADS": str(threads)})

    def spin_until(ok, timeout):
        end = time.monotonic() + timeout
        while not ok():
            if proc.poll() is not None or time.monotonic() > end:
                log.seek(0)
                raise RuntimeError(f"{exe}: no answer (exit {proc.poll()})\n" + log.read()[-3000:])
            rclpy.spin_once(node, timeout_sec=0.05)

    try:
        spin_until(
            lambda: pub.get_subscription_count() > 0
            and tf_pub.get_subscription_count() > 0
            and all(node.count_publishers(t) > 0 for t in topics),
            30,
        )
        time.sleep(1.0)
        cpu0, _ = proc_stats(proc.pid)
        round_trip = []
        for origin, world in frames:
            stamp = node.get_clock().now().to_msg()
            tf = TransformStamped()
            tf.header.frame_id, tf.header.stamp, tf.child_frame_id = "map", stamp, "lidar"
            t = tf.transform.translation
            t.x, t.y, t.z = origin
            tf.transform.rotation.w = 1.0
            msg = cloud_msg(world - np.asarray(origin, dtype=np.float32), stamp)
            tf_pub.publish(TFMessage(transforms=[tf]))
            time.sleep(0.05)
            got.clear()
            t0 = time.perf_counter()
            pub.publish(msg)
            spin_until(lambda: all(t in got and got[t].header.stamp == stamp for t in topics), 60)
            round_trip.append(1000 * (time.perf_counter() - t0))
        time.sleep(0.3)
        cpu1, hwm = proc_stats(proc.pid)
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
        for s in subs:
            node.destroy_subscription(s)
        node.destroy_publisher(pub)
        node.destroy_publisher(tf_pub)
    log.seek(0)
    text = log.read()
    ins = [1000 * float(x) for x in INSERT.findall(text)]
    out = [1000 * float(x) for x in PUBLISH.findall(text)]
    assert len(ins) == len(frames), (exe, len(ins), len(frames), text[-2000:])
    digest = {t: hashlib.sha256(bytes(got[t].data)).hexdigest()[:12] for t in topics}
    return {
        "insert_ms": st.mean(ins),
        # the last scan may be logged after shutdown starts
        "publish_ms": st.mean(out),
        "round_trip_ms": st.mean(round_trip),
        "cpu_ms": 1000 * (cpu1 - cpu0) / len(frames),
        "peak_rss_mib": hwm,
        "bytes": {t: len(got[t].data) for t in topics},
        "sha": digest,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server", action="append", required=True, help="name=executable[@threads]")
    ap.add_argument("--scenes", nargs="+", default=["building_5cm", "outdoor_10cm"])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("ros_bench.json"))
    args = ap.parse_args()
    servers = {}
    for s in args.server:
        name, exe = s.split("=", 1)
        exe, _, threads = exe.partition("@")
        servers[name] = (exe, int(threads or 1))

    rclpy.init()
    node = rclpy.create_node("bench_driver")
    all_topics = ["octomap_binary", "octomap_full", "projected_map"]
    # "3 topics": both servers send the same three maps. "defaults": all settings left as shipped.
    configs = {
        "binary only": (["octomap_binary"], {"latch": False}, {"projected_map_half_extent": 60.0}),
        "3 topics": (all_topics, {"latch": False}, {"publish_full": True, "projected_map_half_extent": 60.0}),
        "defaults": (all_topics, {}, None),
    }
    results = []
    for scene, (res, frames) in scenes(args.scenes).items():
        print(f"\n## {scene}: {len(frames)} scans, {np.mean([len(p) for _, p in frames]):,.0f} points each\n", flush=True)
        print("| Config | Server | Insert | Publish | Callback total | Round trip | CPU per scan | Peak RAM |")
        print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |", flush=True)
        for config, (topics, up_params, rs_params) in configs.items():
            runs = {n: [] for n in servers}
            for _ in range(args.rounds):
                for name, (exe, threads) in servers.items():
                    params = rs_params if "octomap_rs" in exe else up_params
                    if params is not None:
                        runs[name].append(run(node, exe, threads, res, frames, topics, params))
            for name, rr in runs.items():
                if not rr:
                    continue
                m = {k: st.median(r[k] for r in rr) for k in rr[0] if isinstance(rr[0][k], float)}
                m |= {"scene": scene, "config": config, "server": name, "sha": rr[0]["sha"], "bytes": rr[0]["bytes"], "rounds": rr}
                results.append(m)
                print(
                    f"| {config} | {name} | {m['insert_ms']:.1f} ms | {m['publish_ms']:.1f} ms | "
                    f"{m['insert_ms'] + m['publish_ms']:.1f} ms | {m['round_trip_ms']:.1f} ms | "
                    f"{m['cpu_ms']:.1f} ms | {m['peak_rss_mib']:.0f} MiB |",
                    flush=True,
                )
            for t in topics:
                seen = {n: (rr[0]["sha"][t], rr[0]["bytes"][t]) for n, rr in runs.items() if rr}
                same = "identical" if len({v[0] for v in seen.values()}) == 1 else f"DIFFERENT {seen}"
                print(f"<!-- {config} / {t}: {same} -->", flush=True)
    args.out.write_text(json.dumps(results, indent=1))
    rclpy.shutdown()


if __name__ == "__main__":
    main()
