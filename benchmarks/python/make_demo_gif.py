#!/usr/bin/env python3
"""Renders docs/assets/demo_side_by_side.gif from a measured GrandTour run.

The clocks replay the per-scan insertion times recorded by `bench_mcap.py --json-out`. Both panels
draw the same map snapshots, because both engines build the same map.

    python3 benchmarks/python/bench_mcap.py --grandtour-dir DIR --start-frame 1000 --frames 200 \
        --res 0.05 --max-range 25 --json-out gt.json
    python3 benchmarks/python/make_demo_gif.py --grandtour-dir DIR --times gt.json

Needs numpy, zarr, pillow and the octomap-rs Python package.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import octomap_rs
from PIL import Image, ImageDraw, ImageFont

from bench_mcap import ROOT, extract_from_grandtour

W, H, PW, PH = 960, 392, 455, 286
BG, PANEL, MUTED = (13, 16, 23), (18, 22, 29), (150, 158, 170)
RS, CPP = (46, 214, 155), (255, 122, 26)
TOP = 60


def font(size: int) -> ImageFont.ImageFont:
    for f in ("/System/Library/Fonts/Menlo.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size)


def turbo(t: np.ndarray) -> np.ndarray:
    c = np.stack([1.5 - np.abs(4 * t - k) for k in (3, 2, 1)], axis=1)
    return (np.clip(c, 0, 1) * 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grandtour-dir", type=Path, required=True)
    ap.add_argument(
        "--times", type=Path, nargs="+", required=True, help="JSON from bench_mcap.py --json-out; the median round is used"
    )
    ap.add_argument("--start-frame", type=int, default=1000)
    ap.add_argument("--res", type=float, default=0.05)
    ap.add_argument("--max-range", type=float, default=25.0)
    ap.add_argument("--azimuth", type=float, default=205.0, help="camera direction in degrees")
    ap.add_argument("--elevation", type=float, default=30.0, help="camera height angle in degrees")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "assets" / "demo_side_by_side.gif")
    args = ap.parse_args()

    rounds = [json.loads(p.read_text())["results"] for p in args.times]

    def median_round(engine: int) -> np.ndarray:
        ordered = sorted((r[engine]["times_ms"] for r in rounds), key=np.mean)
        return np.array(ordered[len(ordered) // 2])

    # The race is 1 core against 1 core; the 8-core time is only mentioned in the caption.
    cpp_ms, rs_ms, rs8_ms = median_round(0), median_round(1), median_round(2)
    n = len(cpp_ms)
    cpp_t, rs_t = np.cumsum(cpp_ms) / 1000, np.cumsum(rs_ms) / 1000

    _, frames = extract_from_grandtour(
        args.grandtour_dir, "livox_points_undistorted_filtered", "dlio_map_odometry", args.start_frame, n, 1
    )

    # C++ needs far longer, so the replay runs faster than real time.
    steps = 70
    ticks = np.linspace(0, cpp_t[-1], steps + 1)
    frame_ms = 80
    speed = (ticks[1] - ticks[0]) * 1000 / frame_ms
    # Extra early ticks so that octomap-rs is visible while it builds
    ticks = np.unique(np.concatenate([np.linspace(0, rs_t[-1], 16), ticks[ticks > rs_t[-1]]]))
    done = lambda t, now: int(np.searchsorted(t, now + 1e-9, side="right"))
    wanted = sorted({done(t, now) for t in (cpp_t, rs_t) for now in ticks} | {n})

    origins = np.array([o for _, o, _ in frames])
    az, el = np.radians(args.azimuth), np.radians(args.elevation)
    right = np.array([np.cos(az), np.sin(az), 0])
    up = np.array([-np.sin(az) * np.sin(el), np.cos(az) * np.sin(el), np.cos(el)])
    view = np.cross(right, up)
    center = origins.mean(axis=0)
    scale = PW / 34.0

    def project(p):
        d = p - center
        return np.stack([PW / 2 + d @ right * scale, PH / 2 - d @ up * scale], axis=1), d @ view

    # Voxel panels for every scan count that appears in the animation
    tree = octomap_rs.OcTree(args.res)
    panels, k = {}, 0
    lo, hi = tuple(center - 60), tuple(center + 60)
    all_pts = np.concatenate([p for _, _, p in frames[::10]])
    zlo, zhi = np.percentile(all_pts[:, 2], [2, 98])
    for want in wanted:
        while k < want:
            _, o, pts = frames[k]
            tree.insert_point_cloud(pts, o, args.max_range, False, False)
            k += 1
        img = np.full((PH, PW, 3), PANEL, dtype=np.uint8)
        if want:
            c, _ = tree.get_occupied_voxels_bbx(tuple(map(float, lo)), tuple(map(float, hi)))
            xy, depth = project(c)
            order = np.argsort(depth)
            ij, col = xy[order].astype(int), turbo(np.clip((c[order, 2] - zlo) / (zhi - zlo), 0, 1))
            for dx in (0, 1):
                for dy in (0, 1):
                    x, y = ij[:, 0] + dx, ij[:, 1] + dy
                    ok = (x >= 0) & (x < PW) & (y >= 0) & (y < PH)
                    img[y[ok], x[ok]] = col[ok]
        panels[want] = Image.fromarray(img)

    path, _ = project(origins)
    f_big, f_small = font(16), font(12)
    speedup = cpp_ms.mean() / rs_ms.mean()

    def panel(im, d, x0, name, color, t, now, note=""):
        i = done(t, now)
        finished = i >= n
        im.paste(panels[i], (x0, TOP))
        if i > 1:
            d.line([(x0 + x, TOP + y) for x, y in path[:i]], fill=color, width=2)
        if i:
            x, y = path[i - 1]
            d.ellipse([x0 + x - 5, TOP + y - 5, x0 + x + 5, TOP + y + 5], fill=color, outline="white")
        d.rectangle([x0, TOP, x0 + PW - 1, TOP + PH - 1], outline=color)
        d.text((x0, TOP - 26), name, font=f_big, fill=color)
        clock = f"{min(now, t[-1]):.1f} s" + (" done" if finished else "")
        d.text((x0 + PW, TOP - 26), clock, font=f_big, fill=color, anchor="ra")
        y = TOP + PH + 8
        d.rectangle([x0, y, x0 + PW - 1, y + 6], fill=(30, 36, 44))
        if i:
            d.rectangle([x0, y, x0 + int((PW - 1) * i / n), y + 6], fill=color)
        d.text((x0, y + 12), f"{i}/{n} scans, {1000 * t[-1] / n:.0f} ms per scan{note}", font=f_small, fill=MUTED)

    title = f"Map-building time, {n} real robot scans (GrandTour, {args.res * 100:.0f} cm voxels)"
    out = []
    for now in ticks:
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        d.text((18, 9), title, font=f_small, fill=MUTED)
        d.text((943, 9), f"replay {speed:.0f}x faster than real time", font=f_small, fill=MUTED, anchor="ra")
        panel(im, d, 18, "octomap-rs, 1 core", RS, rs_t, now, f"  (with 8 cores: {rs8_ms.mean():.0f} ms)")
        panel(im, d, 488, "C++ OctoMap, 1 core", CPP, cpp_t, now)
        out.append(im)
    # Uneven ticks get proportional durations, so the replay speed is the same throughout.
    durations = [max(20, round(dt * 1000 / speed / 10) * 10) for dt in np.diff(ticks)] + [2500]
    pal = out[-1].quantize(128, method=Image.Quantize.MEDIANCUT)
    out = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in out]
    out[0].save(args.out, save_all=True, append_images=out[1:], duration=durations, loop=0, optimize=True)
    print(f"{args.out}: {len(out)} frames, {args.out.stat().st_size / 1024:.0f} KiB, {speedup:.1f}x")


if __name__ == "__main__":
    main()
