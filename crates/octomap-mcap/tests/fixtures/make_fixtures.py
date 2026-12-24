"""Writes the reader test fixtures with the official `mcap` Python writer.

    python -m venv .venv && .venv/bin/pip install mcap zstandard lz4
    .venv/bin/python make_fixtures.py

Each file holds the same data: three PointCloud2 frames on /points (frame `lidar`), dynamic
/tf (odom -> base_link) and /tf_static (base_link -> lidar), and one /chatter string message.
"""

import struct
from pathlib import Path

from mcap.writer import CompressionType, IndexType, Writer

HERE = Path(__file__).parent
T0 = 1_700_000_000_000_000_000


class Cdr:
    def __init__(self):
        self.b = bytearray(b"\x00\x01\x00\x00")

    def align(self, n):
        while (len(self.b) - 4) % n:
            self.b.append(0)

    def u8(self, v):
        self.b.append(v)

    def u32(self, v):
        self.align(4)
        self.b += struct.pack("<I", v)

    def i32(self, v):
        self.align(4)
        self.b += struct.pack("<i", v)

    def f64(self, v):
        self.align(8)
        self.b += struct.pack("<d", v)

    def string(self, s):
        self.u32(len(s) + 1)
        self.b += s.encode() + b"\x00"

    def time(self, ns):
        self.i32(ns // 1_000_000_000)
        self.u32(ns % 1_000_000_000)


def pointcloud2(ns, frame, pts):
    c = Cdr()
    c.time(ns)
    c.string(frame)
    c.u32(1)
    c.u32(len(pts))
    c.u32(4)
    for name, off, dt in (("x", 0, 7), ("y", 4, 7), ("z", 8, 7), ("intensity", 12, 7)):
        c.string(name)
        c.u32(off)
        c.u8(dt)
        c.u32(1)
    c.u8(0)
    c.u32(16)
    c.u32(16 * len(pts))
    data = b"".join(struct.pack("<ffff", *p, 1.0) for p in pts)
    c.u32(len(data))
    c.b += data
    c.u8(1)
    return bytes(c.b)


def tf_message(transforms):
    c = Cdr()
    c.u32(len(transforms))
    for ns, parent, child, t, q in transforms:
        c.time(ns)
        c.string(parent)
        c.string(child)
        for v in t:
            c.f64(v)
        for v in q:
            c.f64(v)
    return bytes(c.b)


def write(name, **kw):
    with open(HERE / name, "wb") as f:
        w = Writer(f, **kw)
        w.start(profile="ros2", library="make_fixtures.py")
        pc = w.register_schema("sensor_msgs/msg/PointCloud2", "ros2msg", b"")
        tf = w.register_schema("tf2_msgs/msg/TFMessage", "ros2msg", b"")
        st = w.register_schema("std_msgs/msg/String", "ros2msg", b"")
        ch_pc = w.register_channel("/points", "cdr", pc)
        ch_tf = w.register_channel("/tf", "cdr", tf)
        ch_tfs = w.register_channel("/tf_static", "cdr", tf)
        ch_s = w.register_channel("/chatter", "cdr", st)
        static = tf_message([(T0, "base_link", "lidar", (0, 0, 1.0), (0, 0, 0, 1))])
        w.add_message(ch_tfs, T0, static, T0)
        for i in range(3):
            ns = T0 + i * 100_000_000
            dyn = tf_message([(ns, "odom", "base_link", (0.5 * i, 0, 0), (0, 0, 0, 1))])
            w.add_message(ch_tf, ns, dyn, ns, sequence=i)
            pts = [(1.0 + i, 0.0, 0.0), (float("nan"), 0, 0), (0.0, 2.0, 0.5)]
            w.add_message(ch_pc, ns + 1000, pointcloud2(ns, "lidar", pts), ns + 1000, sequence=i)
        c = Cdr()
        c.string("hello")
        w.add_message(ch_s, T0 + 50_000_000, bytes(c.b), T0 + 50_000_000)
        w.finish()


write("zstd.mcap", compression=CompressionType.ZSTD, chunk_size=256)
write("lz4.mcap", compression=CompressionType.LZ4)
write("unchunked.mcap", use_chunking=False)
write(
    "no_index.mcap",
    compression=CompressionType.ZSTD,
    index_types=IndexType.NONE,
    use_statistics=False,
    repeat_channels=False,
    repeat_schemas=False,
)
