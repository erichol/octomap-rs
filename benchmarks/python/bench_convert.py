#!/usr/bin/env python3
"""Time and memory for converting a real robot map between octomap-rs and octomap::OcTree.

Builds the GrandTour map (same scans as `bench_mcap.py`), then converts it in both directions.
Peak memory is measured in separate processes, with and without one conversion to `octomap::OcTree`.

    python3 benchmarks/python/bench_convert.py --grandtour-dir path/to/mission
"""

import argparse
import tempfile
from pathlib import Path

from bench_mcap import ROOT, extract_from_grandtour, run_timed_binary, write_frames_bin

BIN = ROOT / "verification" / "golden-master" / "build" / "bench_convert"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grandtour-dir", type=Path, required=True)
    ap.add_argument("--start-frame", type=int, default=1000)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--res", type=float, nargs="+", default=[0.05, 0.1])
    ap.add_argument("--max-range", type=float, default=25.0)
    args = ap.parse_args()

    _, frames = extract_from_grandtour(
        args.grandtour_dir, "livox_points_undistorted_filtered", "dlio_map_odometry", args.start_frame, args.frames, 1
    )
    print("| Map | Nodes | to octomap::OcTree | from octomap::OcTree | Peak RAM, mapping only | Peak RAM, mapping + converting to octomap::OcTree |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for res in args.res:
        with tempfile.NamedTemporaryFile(suffix=".bin") as tf:
            write_frames_bin(Path(tf.name), frames, res, args.max_range, False)
            build = run_timed_binary([str(BIN), tf.name, "build"])
            once = run_timed_binary([str(BIN), tf.name, "to-once"])
            conv = run_timed_binary([str(BIN), tf.name, "convert"])
        print(
            f"| GrandTour, {res * 100:.0f} cm | {conv['nodes']:,} | {conv['to_octomap_ms']:,.0f} ms | "
            f"{conv['from_octomap_ms']:,.0f} ms | {build['peak_rss_mib']:,.0f} MiB | {once['peak_rss_mib']:,.0f} MiB |"
        )


if __name__ == "__main__":
    main()
