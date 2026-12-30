#!/usr/bin/env python3
"""Runs `octomap_server` and `octomap_rs_server` side by side and compares every message they send.

Both nodes get the same launch parameters, point clouds, TF, service calls and parameter changes.
Voxel lists (markers, point clouds) are sorted first, because their order has no meaning.

    source install/setup.bash && python3 ros2/octomap_rs_server/test/compare_with_upstream.py

Known, intended differences:
  - `free_cells_vis_array`: upstream writes the alpha setting into the red channel, so free cells
    are invisible. We use the configured color.
  - `projected_map` with `max_depth` < 16: upstream leaves parts of large voxels out. Our map must
    contain at least everything upstream's does.
"""

import os
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Point, TransformStamped
from nav_msgs.msg import OccupancyGrid
from octomap_msgs.msg import Octomap
from octomap_msgs.srv import BoundingBoxQuery, GetOctomap
from rcl_interfaces.srv import DescribeParameters, ListParameters, SetParameters
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import PointCloud2, PointField
from std_srvs.srv import Empty
from tf2_msgs.msg import TFMessage
from visualization_msgs.msg import MarkerArray

PACKAGES = {"up": "octomap_server", "rs": "octomap_rs_server"}
TOPICS = {
    "octomap_binary": Octomap,
    "octomap_full": Octomap,
    "projected_map": OccupancyGrid,
    "occupied_cells_vis_array": MarkerArray,
    "octomap_point_cloud_centers": PointCloud2,
    "free_cells_vis_array": MarkerArray,
}
CASES = {
    "defaults": {},
    "all outputs": {"publish_free_space": True, "use_height_map": True, "min_x_size": 30.0, "min_y_size": 25.0},
    "limits": {
        "sensor_model.max_range": 3.0,
        "point_cloud_min_z": -0.5,
        "point_cloud_max_z": 1.2,
        "point_cloud_max_x": 3.5,
        "occupancy_min_z": 0.0,
        "occupancy_max_z": 0.9,
        "publish_free_space": True,
    },
    "sensor model": {
        "sensor_model.hit": 0.8,
        "sensor_model.miss": 0.3,
        "sensor_model.min": 0.2,
        "sensor_model.max": 0.9,
        "compress_map": False,
    },
    "ground filter": {"filter_ground_plane": True, "base_frame_id": "base", "ground_filter.distance": 0.05},
    "coarse output": {"max_depth": 14, "publish_free_space": True},
    "not latched": {"latch": False},
}


def scan(seed: int, n: int = 6000) -> np.ndarray:
    """A room with a floor, walls and a few pillars, seen from 0.8 m height, plus some NaNs."""
    rng = np.random.default_rng(seed)
    az, el = rng.uniform(-np.pi, np.pi, n), rng.uniform(-0.7, 0.4, n)
    d = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1)
    with np.errstate(divide="ignore"):
        t = np.min([np.where(d[:, 2] < 0, -0.8 / d[:, 2], 50.0), 5.0 / np.abs(d[:, 0]), 4.0 / np.abs(d[:, 1])], axis=0)
    t = np.where(np.abs((az * 3) % 2 - 1) < 0.15, np.minimum(t, 2.2), t)
    p = (d * t[:, None] + rng.normal(0, 0.004, (n, 3))).astype("<f4")
    p[rng.integers(0, n, 20)] = np.nan
    return p


class Check:
    def __init__(self, node):
        self.node = node
        self.failures = 0
        self.compared = 0
        self.got = {}
        qos = QoSProfile(depth=5, durability=DurabilityPolicy.VOLATILE)
        for s in PACKAGES:
            for t, kind in TOPICS.items():
                node.create_subscription(kind, f"/{s}/{t}", lambda m, k=(s, t): self.got.__setitem__(k, m), qos)
        self.cloud = node.create_publisher(PointCloud2, "/cloud", QoSProfile(depth=5))
        self.tf = node.create_publisher(TFMessage, "/tf", QoSProfile(depth=50))

    def expect(self, ok, what):
        self.compared += 1
        if not ok:
            self.failures += 1
            print(f"    DIFFERENT: {what}", flush=True)

    def spin_until(self, ok, timeout, what):
        end = time.monotonic() + timeout
        while not ok():
            if time.monotonic() > end:
                self.expect(False, f"timeout: {what}, received {sorted(self.got)}")
                return False
            rclpy.spin_once(self.node, timeout_sec=0.05)
        return True

    def call(self, kind, name, request):
        """Calls a service on both servers and returns both answers."""
        answers = {}
        for s in PACKAGES:
            client = self.node.create_client(kind, f"/{s}/{name}")
            if not client.wait_for_service(10):
                self.expect(False, f"{s} has no service {name}")
                return None
            future = client.call_async(request)
            rclpy.spin_until_future_complete(self.node, future, timeout_sec=15)
            answers[s] = future.result()
            self.expect(answers[s] is not None, f"{s}/{name} answered")
            self.node.destroy_client(client)
        return answers

    def same_messages(self, topics, params, step, stamps=True):
        """Waits for one message per topic and server, then compares them."""
        want = [(s, t) for s in PACKAGES for t in topics]
        if self.spin_until(lambda: all(k in self.got for k in want), 20, step):
            for t in topics:
                self.same(t, self.got["up", t], self.got["rs", t], params, f"{step} / {t}", stamps)
        self.got.clear()

    def same(self, topic, a, b, params, what, stamps=True):
        if isinstance(a, MarkerArray):
            self.expect(len(a.markers) == len(b.markers), f"{what}: number of markers")
            for m, n in zip(a.markers, b.markers):
                keys = ["ns", "id", "type", "action", "pose", "scale", "lifetime", "frame_locked"]
                if topic != "free_cells_vis_array":
                    keys.append("color")
                for k in keys:
                    self.expect(getattr(m, k) == getattr(n, k), f"{what}: marker {m.id} {k}")
                self.header(m, n, what, stamps)
                self.expect(np.array_equal(cubes(m), cubes(n)), f"{what}: marker {m.id} voxels")
            return
        self.header(a, b, what, stamps)
        if isinstance(a, Octomap):
            self.expect((a.binary, a.id, a.resolution) == (b.binary, b.id, b.resolution), f"{what}: metadata")
            self.expect(len(a.data) > 0 and a.data == b.data, f"{what}: data ({len(a.data)} and {len(b.data)} bytes)")
        elif isinstance(a, OccupancyGrid):
            a.info.map_load_time = b.info.map_load_time
            self.expect(a.info == b.info, f"{what}: {a.info} and {b.info}")
            x, y = np.array(a.data), np.array(b.data)
            if params.get("max_depth", 16) == 16:
                self.expect(np.array_equal(x, y), f"{what}: cells")
            else:
                self.expect(x.shape == y.shape and (y >= x).all(), f"{what}: cells missing")
        else:
            self.expect((a.fields, a.point_step, a.width) == (b.fields, b.point_step, b.width), f"{what}: layout")
            self.expect(np.array_equal(centers(a), centers(b)), f"{what}: points")

    def header(self, a, b, what, stamps):
        self.expect(a.header.frame_id == b.header.frame_id, f"{what}: frame")
        if stamps:
            self.expect(a.header.stamp == b.header.stamp, f"{what}: stamp")

    def send(self, seed):
        stamp = self.node.get_clock().now().to_msg()
        yaw = 0.2 * seed
        # map -> base -> sensor
        frames = [("map", "base", (0.3 * seed, 0.1 * seed, 0.0), yaw), ("base", "sensor", (0.0, 0.0, 0.8), 0.0)]
        transforms = []
        for parent, child, offset, angle in frames:
            t = TransformStamped(child_frame_id=child)
            t.header.frame_id, t.header.stamp = parent, stamp
            v, q = t.transform.translation, t.transform.rotation
            v.x, v.y, v.z = offset
            q.z, q.w = float(np.sin(angle / 2)), float(np.cos(angle / 2))
            transforms.append(t)
        points = scan(seed)
        m = PointCloud2()
        m.header.frame_id, m.header.stamp = "sensor", stamp
        m.height, m.width, m.point_step, m.row_step = 1, len(points), 12, 12 * len(points)
        m.fields = [PointField(name=n, offset=4 * i, datatype=7, count=1) for i, n in enumerate("xyz")]
        m.data, m.is_dense = points.tobytes(), False
        self.tf.publish(TFMessage(transforms=transforms))
        time.sleep(0.1)
        self.cloud.publish(m)


def rows(a):
    a = np.asarray(a, dtype=np.float64)
    return a[np.lexsort(a.T)] if a.size else a


def cubes(marker):
    points = np.array([(p.x, p.y, p.z) for p in marker.points]).reshape(-1, 3)
    colors = np.array([(c.r, c.g, c.b, c.a) for c in marker.colors]).reshape(-1, 4)
    return rows(np.hstack([points, colors]) if len(colors) else points)


def centers(cloud):
    raw = np.frombuffer(bytes(cloud.data), dtype=np.uint8).reshape(-1, cloud.point_step)
    return rows(raw[:, :12].copy().view("<f4"))


def start(params, extra=()):
    procs = []
    for ns, package in PACKAGES.items():
        cmd = ["ros2", "run", package, "octomap_server_node", "--ros-args", "-r", f"__ns:=/{ns}", "-r", "cloud_in:=/cloud"]
        for k, v in {"resolution": 0.1, "frame_id": "map", **params}.items():
            cmd += ["-p", f"{k}:={str(v).lower() if isinstance(v, bool) else v}"]
        log = tempfile.NamedTemporaryFile("w+", suffix=f"_{ns}.log", delete=False)
        procs.append((subprocess.Popen(cmd, stdout=log, stderr=log, start_new_session=True), log))
    return procs


def stop(procs):
    for p, _ in procs:
        os.killpg(p.pid, signal.SIGINT)
    for p, _ in procs:
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()


def interface(check):
    """Topics, services and parameters (with descriptions, types and ranges) exist under the same names."""
    node = check.node
    # The TF listener is a hidden node with a random name
    own = lambda n, s: n.startswith(f"/{s}/") and "transform_listener_impl" not in n
    strip = lambda names, s: sorted((n[len(s) + 2 :], t) for n, t in names if own(n, s))
    time.sleep(1.0)
    topics, services = node.get_topic_names_and_types(), node.get_service_names_and_types()
    for what, names in [("topics", topics), ("services", services)]:
        a, b = strip(names, "up"), strip(names, "rs")
        check.expect(a and a == b, f"{what}: only one server has {sorted(set(map(str, a)) ^ set(map(str, b)))}")
    listed = check.call(ListParameters, "octomap_server/list_parameters", ListParameters.Request())
    names = {s: sorted(r.result.names) for s, r in listed.items()}
    check.expect(names["up"] == names["rs"], f"parameters: {set(names['up']) ^ set(names['rs'])}")
    described = check.call(
        DescribeParameters, "octomap_server/describe_parameters", DescribeParameters.Request(names=names["up"])
    )
    for a, b in zip(described["up"].descriptors, described["rs"].descriptors):
        check.expect(a == b, f"parameter {a.name}: {a} and {b}")
    print(f"  interface: {len(strip(topics, 'up'))} topics, {len(names['up'])} parameters", flush=True)


def run_case(check, name, params):
    print(f"\n{name}: {params}", flush=True)
    topics = [t for t in TOPICS if t != "free_cells_vis_array" or params.get("publish_free_space")]
    before = check.failures
    procs = start(params)
    try:
        ready = lambda: check.cloud.get_subscription_count() >= 2 and check.tf.get_subscription_count() >= 2
        if not check.spin_until(ready, 30, "servers start"):
            return
        time.sleep(1.0)
        if name == "defaults":
            interface(check)
        for i in range(4):
            check.got.clear()
            check.send(i)
            check.same_messages(topics, params, f"scan {i}")

        for srv in ["octomap_binary", "octomap_full"]:
            answers = check.call(GetOctomap, srv, GetOctomap.Request())
            if answers and all(answers.values()):
                check.same(srv, answers["up"].map, answers["rs"].map, params, f"service {srv}", stamps=False)

        check.got.clear()
        box = BoundingBoxQuery.Request(min=Point(x=-1.0, y=-1.5, z=-0.3), max=Point(x=2.03, y=1.1, z=0.77))
        check.call(BoundingBoxQuery, "octomap_server/clear_bbox", box)
        check.same_messages(topics, params, "clear_bbox", stamps=False)

        changes = [("sensor_model.max", 0.85), ("occupancy_max_z", 0.7), ("sensor_model.max_range", 2.5), ("max_depth", 15)]
        for key, value in changes:
            check.got.clear()
            request = SetParameters.Request(parameters=[Parameter(key, value=value).to_parameter_msg()])
            check.call(SetParameters, "octomap_server/set_parameters", request)
            check.same_messages(topics, {**params, key: value}, f"set {key}", stamps=False)
        check.got.clear()
        check.send(5)
        check.same_messages(topics, {"max_depth": 15}, "scan after changes")

        check.got.clear()
        check.call(Empty, "octomap_server/reset", Empty.Request())
        time.sleep(0.5)
        check.got.clear()
        check.send(6)
        check.same_messages(topics, {"max_depth": 15}, "scan after reset")
    finally:
        stop(procs)
        if check.failures > before:
            for _, log in procs:
                log.seek(0)
                print(log.name, log.read()[-1500:], sep="\n")


def main():
    rclpy.init()
    check = Check(rclpy.create_node("compare"))
    chosen = sys.argv[1:] or CASES
    for name in chosen:
        run_case(check, name, CASES[name])
        while check.cloud.get_subscription_count():
            rclpy.spin_once(check.node, timeout_sec=0.05)
    print(f"\nSERVER_PARITY {'FAILED' if check.failures else 'OK'}: {check.failures} of {check.compared} comparisons differ")
    sys.exit(bool(check.failures))


if __name__ == "__main__":
    main()
