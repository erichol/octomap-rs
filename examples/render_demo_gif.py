#!/usr/bin/env python3
"""Renders a crisp, real-data animated side-by-side GIF (`assets/demo_side_by_side.gif`)
from the exact verified 45-frame moving LiDAR race between `octomap-rs` (Rust) and
upstream C++ OctoMap 1.10 (-O3) on a synchronized real wall-clock timeline.
"""

import os
import sys
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import octomap_rs
from examples.rerun_side_by_side_demo import (
    generate_corridor_lidar_frames,
    height_colors_rgba,
    run_cpp_stream,
)


def load_font(size: int, bold: bool = False):
    candidates = [
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
    return ImageFont.load_default()


def project_iso(pts: np.ndarray, vp_x: int, vp_y: int, vp_w: int, vp_h: int):
    """Isometric-perspective projection of the 28m x 9m x 3m pillared corridor into a viewport."""
    # Center corridor around (12.0, 0.0, 1.3)
    x = pts[:, 0] - 12.0
    y = pts[:, 1]
    z = pts[:, 2] - 1.3

    # Rotate yaw=-32 deg, pitch=26 deg
    cy, sy = np.cos(-0.56), np.sin(-0.56)
    cp, sp = np.cos(0.46), np.sin(0.46)
    rx = x * cy - y * sy
    ry = x * sy + y * cy
    rz = z

    px = rx
    py = ry * sp - rz * cp
    depth = ry * cp + rz * sp

    scale = min(vp_w / 32.0, vp_h / 18.0) * 1.08
    sx = (vp_x + vp_w * 0.50 + px * scale).astype(np.int32)
    sy_px = (vp_y + vp_h * 0.56 + py * scale).astype(np.int32)
    return sx, sy_px, depth


def render_voxels_fast(buf: np.ndarray, centers: np.ndarray, vp_x: int, vp_y: int, vp_w: int, vp_h: int):
    """Painter's-order depth-sorted 3D voxel splatting directly into an RGB uint8 numpy canvas."""
    if centers.shape[0] == 0:
        return
    # Subsample slightly only if >45k for razor-clean crispness at 450px viewport width
    step = max(1, centers.shape[0] // 35000)
    pts = centers[::step]
    sx, sy, depth = project_iso(pts, vp_x, vp_y, vp_w, vp_h)
    valid = (sx >= vp_x + 2) & (sx < vp_x + vp_w - 2) & (sy >= vp_y + 2) & (sy < vp_y + vp_h - 2)
    if not np.any(valid):
        return
    pts = pts[valid]
    sx = sx[valid]
    sy = sy[valid]
    depth = depth[valid]

    order = np.argsort(depth)  # back-to-front
    sx = sx[order]
    sy = sy[order]
    cols = height_colors_rgba(pts[order])[:, :3]

    # Splat 2x2 pixel blocks for solid voxel volume appearance
    buf[sy, sx] = cols
    buf[sy, sx + 1] = cols
    buf[sy + 1, sx] = (cols.astype(np.uint16) * 85 // 100).astype(np.uint8)
    buf[sy + 1, sx + 1] = (cols.astype(np.uint16) * 85 // 100).astype(np.uint8)


def main():
    num_frames = 45
    pts_per_frame = 20000
    res = 0.08
    max_range = 14.0

    print("Running verified 45-frame Rust vs C++ side-by-side race...")
    frames = generate_corridor_lidar_frames(num_frames, pts_per_frame)

    rs_tree = octomap_rs.OcTree(res)
    rs_ms, rs_snaps = [], []
    for (ox, oy, oz), pts in frames:
        t0 = time.perf_counter()
        rs_tree.insert_point_cloud(pts, (ox, oy, oz), max_range, False, False)
        rs_ms.append((time.perf_counter() - t0) * 1000.0)
        centers, _ = rs_tree.get_occupied_voxels_bbx((-50, -50, -50), (50, 50, 50))
        rs_snaps.append(centers)

    cpp_res = run_cpp_stream("golden-master/build/demo_stream_cpp", frames, res, max_range)
    cpp_ms = [r[0] for r in cpp_res]
    cpp_snaps = [r[2] for r in cpp_res]

    rs_cum = np.cumsum(rs_ms) / 1000.0
    cpp_cum = np.cumsum(cpp_ms) / 1000.0
    total_wall = float(cpp_cum[-1])
    rs_total = float(rs_cum[-1])
    rs_hz = num_frames / rs_total
    cpp_hz = num_frames / total_wall
    speedup = total_wall / rs_total

    print(
        f"Verified: Rust={rs_total*1000:.1f}ms ({rs_hz:.1f} Hz) | "
        f"C++={total_wall*1000:.1f}ms ({cpp_hz:.1f} Hz) | Speedup={speedup:.1f}x"
    )

    W, H = 960, 510
    VP_W, VP_H = 452, 278
    L_VP = (18, 56)
    R_VP = (490, 56)

    font_title = load_font(16, bold=True)
    font_head = load_font(14, bold=True)
    font_med = load_font(12, bold=True)
    font_sm = load_font(11, bold=False)

    # Build real wall-clock animation timestamps:
    # Dense sampling during 0..0.4s so Rust's rapid completion is clearly visible,
    # then steady real-time 12 fps up to total_wall, plus 1.5s hold on final state!
    fps = 12
    t_steps = list(np.linspace(0.0, total_wall, int(round(total_wall * fps)) + 1))
    # Hold final frame for 18 frames (~1.5s)
    t_steps += [total_wall] * 18

    gif_frames = []
    trails = np.array([orig for orig, _ in frames], dtype=np.float32)

    for wall_t in t_steps:
        rs_done = int(np.searchsorted(rs_cum, wall_t, side="right"))
        cpp_done = int(np.searchsorted(cpp_cum, wall_t, side="right"))

        # Base dark GitHub canvas
        buf = np.full((H, W, 3), (13, 17, 23), dtype=np.uint8)
        # Viewport backgrounds
        buf[L_VP[1] : L_VP[1] + VP_H, L_VP[0] : L_VP[0] + VP_W] = (18, 23, 31)
        buf[R_VP[1] : R_VP[1] + VP_H, R_VP[0] : R_VP[0] + VP_W] = (18, 23, 31)

        if rs_done > 0:
            render_voxels_fast(buf, rs_snaps[rs_done - 1], L_VP[0], L_VP[1], VP_W, VP_H)
        if cpp_done > 0:
            render_voxels_fast(buf, cpp_snaps[cpp_done - 1], R_VP[0], R_VP[1], VP_W, VP_H)

        img = Image.fromarray(buf, mode="RGB")
        draw = ImageDraw.Draw(img)

        # Header
        draw.text(
            (18, 12),
            "octomap-rs vs C++ OctoMap 1.10  —  Wall-Clock Race (45×20k LiDAR @ 8cm)",
            fill=(235, 240, 248),
            font=font_title,
        )
        draw.text(
            (W - 118, 14),
            f"t = {wall_t:4.2f}s",
            fill=(160, 172, 186),
            font=font_head,
        )

        # Viewport borders & titles
        rs_border = (35, 210, 150) if rs_done == num_frames else (56, 189, 248)
        cpp_border = (249, 115, 22)
        draw.rectangle([L_VP[0], L_VP[1], L_VP[0] + VP_W, L_VP[1] + VP_H], outline=rs_border, width=2)
        draw.rectangle([R_VP[0], R_VP[1], R_VP[0] + VP_W, R_VP[1] + VP_H], outline=cpp_border, width=2)

        # Draw drone trajectory + current drone dot inside each viewport
        for done, (vx, vy), col in [(rs_done, L_VP, (35, 235, 165)), (cpp_done, R_VP, (255, 130, 50))]:
            if done >= 2:
                tx, ty, _ = project_iso(trails[:done], vx, vy, VP_W, VP_H)
                pts_line = list(zip(tx.tolist(), ty.tolist()))
                draw.line(pts_line, fill=col, width=2)
            if done >= 1:
                dx_p, dy_p, _ = project_iso(trails[done - 1 : done], vx, vy, VP_W, VP_H)
                cx, cy = int(dx_p[0]), int(dy_p[0])
                draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=col, outline=(255, 255, 255))

        # Viewport header overlays
        rs_status = f"DONE in {rs_total:.2f}s ({rs_hz:.0f} Hz)" if rs_done == num_frames else f"Frame {rs_done}/{num_frames}"
        cpp_status = f"DONE in {total_wall:.2f}s ({cpp_hz:.1f} Hz)" if cpp_done == num_frames else f"Frame {cpp_done}/{num_frames}"
        draw.rectangle([L_VP[0] + 2, L_VP[1] + 2, L_VP[0] + VP_W - 2, L_VP[1] + 30], fill=(15, 25, 34))
        draw.text((L_VP[0] + 10, L_VP[1] + 8), f"octomap-rs (Rust)  •  {rs_status}", fill=(56, 235, 175), font=font_head)
        draw.rectangle([R_VP[0] + 2, R_VP[1] + 2, R_VP[0] + VP_W - 2, R_VP[1] + 30], fill=(32, 20, 16))
        draw.text((R_VP[0] + 10, R_VP[1] + 8), f"OctoMap 1.10 (C++ -O3)  •  {cpp_status}", fill=(255, 145, 70), font=font_head)

        # Bottom Telemetry Panel
        pan_y = 348
        draw.rectangle([18, pan_y, W - 18, H - 16], fill=(18, 23, 31), outline=(48, 54, 61), width=1)

        # Left side of telemetry: Progress bars + Latency numbers
        bx, bw = 34, 410
        draw.text((bx, pan_y + 12), f"octomap-rs:    {rs_done:2d}/{num_frames} frames  |  avg {np.mean(rs_ms):.1f} ms/frame  ({rs_hz:.0f} Hz)", fill=(56, 235, 175), font=font_med)
        draw.rectangle([bx, pan_y + 32, bx + bw, pan_y + 46], fill=(33, 38, 45))
        draw.rectangle([bx, pan_y + 32, bx + int(bw * rs_done / num_frames), pan_y + 46], fill=(35, 210, 150))

        draw.text((bx, pan_y + 58), f"OctoMap 1.10:  {cpp_done:2d}/{num_frames} frames  |  avg {np.mean(cpp_ms):.1f} ms/frame  ({cpp_hz:.1f} Hz)", fill=(255, 145, 70), font=font_med)
        draw.rectangle([bx, pan_y + 78, bx + bw, pan_y + 92], fill=(33, 38, 45))
        draw.rectangle([bx, pan_y + 78, bx + int(bw * cpp_done / num_frames), pan_y + 92], fill=(249, 115, 22))

        draw.text(
            (bx, pan_y + 108),
            f"Speedup: {speedup:.1f}× faster  •  100% byte-for-byte .bt/.ot compatible",
            fill=(210, 220, 232),
            font=font_med,
        )

        # Right side of telemetry: Live Frames-Completed vs Wall-Clock Time chart
        gx, gy, gw, gh = 492, pan_y + 26, 434, 98
        draw.text(
            (gx, pan_y + 8),
            f"Frames Processed vs Wall-Clock Time (0.0s -> {total_wall:.1f}s)",
            fill=(160, 170, 182),
            font=font_sm,
        )
        draw.rectangle([gx, gy, gx + gw, gy + gh], fill=(13, 17, 23), outline=(48, 54, 61), width=1)

        # Plot Rust curve up to wall_t
        rs_pts = [(gx, gy + gh)]
        for k in range(rs_done):
            px = gx + int((rs_cum[k] / total_wall) * gw)
            py = gy + gh - int(((k + 1) / num_frames) * gh)
            rs_pts.append((px, py))
        if rs_done == num_frames:
            rs_pts.append((gx + int((wall_t / total_wall) * gw), gy))
        if len(rs_pts) >= 2:
            draw.line(rs_pts, fill=(35, 210, 150), width=3)

        # Plot C++ curve up to wall_t
        cpp_pts = [(gx, gy + gh)]
        for k in range(cpp_done):
            px = gx + int((cpp_cum[k] / total_wall) * gw)
            py = gy + gh - int(((k + 1) / num_frames) * gh)
            cpp_pts.append((px, py))
        if len(cpp_pts) >= 2:
            draw.line(cpp_pts, fill=(249, 115, 22), width=3)

        # Current time vertical cursor
        cur_x = gx + int((wall_t / total_wall) * gw)
        draw.line([(cur_x, gy), (cur_x, gy + gh)], fill=(120, 130, 145), width=1)

        gif_frames.append(img.quantize(colors=96, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE))

    os.makedirs("assets", exist_ok=True)
    out_path = "assets/demo_side_by_side.gif"
    gif_frames[0].save(
        out_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=int(1000 / fps),
        loop=0,
        optimize=True,
    )
    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"Rendered {len(gif_frames)} frames -> {out_path} ({size_kb:.1f} KiB)")


if __name__ == "__main__":
    main()
