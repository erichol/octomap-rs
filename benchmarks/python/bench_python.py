"""Diverse, difficult stress benchmark suite for Python `octomap_rs` (PyO3 + NumPy).
Matches `verification/golden-master/bench_stress.cpp` and `examples/bench_stress.rs` scenario-for-scenario.
"""

import math
import statistics
import time
import numpy as np
import octomap_rs


def median_ms(iters, fn):
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        result = fn()  # keep maps alive: teardown is not part of the measured operation
        times.append((time.perf_counter() - t0) * 1000.0)
        del result
    return statistics.median(times)


def gen_outdoor_lidar():
    rings = np.linspace(-22.5, 22.5, 128, dtype=np.float32) * (math.pi / 180.0)
    az = np.linspace(0.0, 2.0 * math.pi, 1024, endpoint=False, dtype=np.float32)
    elev_g, yaw_g = np.meshgrid(rings, az, indexing="ij")
    ce = np.cos(elev_g)
    dx = (ce * np.cos(yaw_g)).ravel()
    dy = (ce * np.sin(yaw_g)).ravel()
    dz = np.sin(elev_g).ravel()

    dist = np.full_like(dx, 75.0)
    mask_g = dz < -1e-4
    dist[mask_g] = np.minimum(dist[mask_g], -1.8 / dz[mask_g])
    mask_y = np.abs(dy) > 1e-4
    dist[mask_y] = np.minimum(dist[mask_y], 18.0 / np.abs(dy[mask_y]))
    modx = np.abs(np.sin(yaw_g.ravel() * 6.0))
    mask_c = (modx > 0.85) & (np.abs(dz) < 0.15)
    dist[mask_c] = np.minimum(dist[mask_c], 12.0 + 15.0 * (1.0 - modx[mask_c]))
    dist = np.maximum(dist, 1.0)
    return np.ascontiguousarray(np.stack([dx * dist, dy * dist, dz * dist], axis=1), dtype=np.float32)


def gen_tabletop_1cm(n=100_000):
    i = np.arange(n, dtype=np.float32)
    golden = np.float32(math.pi * (3.0 - math.sqrt(5.0)))
    u = (i + 0.5) / np.float32(n)
    theta = golden * i
    x = 0.4 + 1.2 * u
    y = -0.6 + 1.2 * (0.5 + 0.5 * np.sin(theta))
    d1 = (x - 0.8) ** 2 + (y - 0.1) ** 2
    d2 = (x - 1.2) ** 2 + (y + 0.25) ** 2
    z = np.zeros_like(x)
    z = np.where(x > 1.45, 0.4 * (0.5 + 0.5 * np.cos(theta * 3.0)), z)
    z = np.where(d2 < 0.03, 0.25, z)
    z = np.where(d1 < 0.02, 0.18, z)
    return np.ascontiguousarray(np.stack([x, y, z], axis=1), dtype=np.float32)


def gen_cluttered_office(n=80_000):
    i = np.arange(n, dtype=np.float32)
    golden = np.float32(math.pi * (3.0 - math.sqrt(5.0)))
    t = (i + 0.5) / np.float32(n)
    dz = 1.0 - 2.0 * t
    rxy = np.sqrt(np.maximum(0.0, 1.0 - dz * dz))
    th = golden * i
    dx = rxy * np.cos(th)
    dy = rxy * np.sin(th)

    dist = np.full(n, 16.0, dtype=np.float32)
    mx = np.abs(dx) > 1e-5
    dist[mx] = np.minimum(dist[mx], 14.0 / np.abs(dx[mx]))
    my = np.abs(dy) > 1e-5
    dist[my] = np.minimum(dist[my], 10.0 / np.abs(dy[my]))
    mzp = dz > 1e-5
    dist[mzp] = np.minimum(dist[mzp], 2.8 / dz[mzp])
    mzn = dz < -1e-5
    dist[mzn] = np.minimum(dist[mzn], 1.2 / -dz[mzn])
    mw1 = (dx > 0.1) & (np.abs(dy / np.where(dx > 0.1, dx, 1.0)) > 0.3)
    dist[mw1] = np.minimum(dist[mw1], 4.0 / dx[mw1])
    mw2 = (dy < -0.1) & (np.abs(dx / np.where(dy < -0.1, dy, -1.0)) < 0.6)
    dist[mw2] = np.minimum(dist[mw2], -3.5 / dy[mw2])
    clutter = np.sin(th * 11.0) * np.cos(dz * 9.0)
    mc = clutter > 0.6
    dist[mc] = np.minimum(dist[mc], 1.5 + 3.0 * (1.0 - clutter[mc]))
    dist = np.maximum(dist, 0.3)
    return np.ascontiguousarray(np.stack([dx * dist, dy * dist, dz * dist], axis=1), dtype=np.float32)


def gen_dynamic_frame(n, frame):
    i = np.arange(n, dtype=np.float32)
    golden = np.float32(math.pi * (3.0 - math.sqrt(5.0)))
    t = (i + 0.5) / np.float32(n)
    dz = 1.0 - 2.0 * t
    rxy = np.sqrt(np.maximum(0.0, 1.0 - dz * dz))
    th = golden * i
    dx = rxy * np.cos(th)
    dy = rxy * np.sin(th)
    dist = np.full(n, 12.0, dtype=np.float32)
    mx = np.abs(dx) > 1e-5
    dist[mx] = np.minimum(dist[mx], 6.0 / np.abs(dx[mx]))
    my = np.abs(dy) > 1e-5
    dist[my] = np.minimum(dist[my], 5.0 / np.abs(dy[my]))
    mzp = dz > 1e-5
    dist[mzp] = np.minimum(dist[mzp], 2.2 / dz[mzp])
    mzn = dz < -1e-5
    dist[mzn] = np.minimum(dist[mzn], 1.2 / -dz[mzn])

    box_x = -3.0 + 0.3 * frame
    box_y = math.sin(frame * 0.4) * 2.0
    ocx, ocy, ocz = -box_x, -box_y, -0.3
    b = dx * ocx + dy * ocy + dz * ocz
    c = ocx * ocx + ocy * ocy + ocz * ocz - 0.85 * 0.85
    disc = b * b - c
    mhit = disc > 0.0
    hit = np.where(mhit, -b - np.sqrt(np.maximum(disc, 0.0)), dist)
    mvalid = mhit & (hit > 0.4) & (hit < dist)
    dist[mvalid] = hit[mvalid]
    return np.ascontiguousarray(np.stack([dx * dist, dy * dist, dz * dist], axis=1), dtype=np.float32)


def gen_extreme_multiscale(n=40_000):
    i = np.arange(n, dtype=np.float32)
    golden = np.float32(math.pi * (3.0 - math.sqrt(5.0)))
    t = (i + 0.5) / np.float32(n)
    dz = 1.0 - 2.0 * t
    rxy = np.sqrt(np.maximum(0.0, 1.0 - dz * dz))
    th = golden * i
    r = 10.0 + 50.0 * (0.5 + 0.5 * np.sin(th * 5.0))
    return np.ascontiguousarray(
        np.stack([300.0 + rxy * np.cos(th) * r, -250.0 + rxy * np.sin(th) * r, 80.0 + dz * 25.0], axis=1),
        dtype=np.float32,
    )


def gen_drone_corridor_frame(n, frame):
    ox = float(frame * 2.0)
    oy = float(3.0 * math.sin(frame * 0.25))
    oz = float(1.5 + 0.5 * math.cos(frame * 0.2))
    i = np.arange(n, dtype=np.float32)
    golden = np.float32(math.pi * (3.0 - math.sqrt(5.0)))
    t = (i + 0.5) / np.float32(n)
    dz = 1.0 - 2.0 * t
    rxy = np.sqrt(np.maximum(0.0, 1.0 - dz * dz))
    th = golden * i
    dx = rxy * np.cos(th)
    dy = rxy * np.sin(th)
    dist = np.full(n, 18.0, dtype=np.float32)
    mx = np.abs(dx) > 1e-4
    dist[mx] = np.minimum(dist[mx], 15.0 / np.abs(dx[mx]))
    my = np.abs(dy) > 1e-4
    dist[my] = np.minimum(dist[my], 4.0 / np.abs(dy[my]))
    mzp = dz > 1e-4
    dist[mzp] = np.minimum(dist[mzp], 2.5 / dz[mzp])
    mzn = dz < -1e-4
    dist[mzn] = np.minimum(dist[mzn], 1.5 / -dz[mzn])
    arch = np.sin((ox + dx * dist) * 0.8)
    ma = arch > 0.85
    dist[ma] = np.minimum(dist[ma], 3.0 + 4.0 * (1.0 - arch[ma]))
    dist = np.maximum(dist, 0.5)
    pts = np.ascontiguousarray(
        np.stack([ox + dx * dist, oy + dy * dist, oz + dz * dist], axis=1),
        dtype=np.float32,
    )
    return pts, (ox, oy, oz)


def gen_vga_rgbd_640x480():
    v_g, u_g = np.meshgrid(np.arange(480, dtype=np.float32), np.arange(640, dtype=np.float32), indexing="ij")
    ny = -(v_g - 240.0) / 525.0
    nx = -(u_g - 320.0) / 525.0
    depth = 4.2 - 0.6 * np.abs(nx) - 0.4 * np.abs(ny)
    obj = (u_g > 180) & (u_g < 440) & (v_g > 220) & (v_g < 420)
    depth = np.where(obj, 1.4 + 0.35 * np.sin(nx * 8.0) * np.cos(ny * 8.0), depth)
    depth = np.where(v_g >= 420, 0.8 + 2.0 * (480.0 - v_g) / 60.0, depth)
    d = depth.ravel()
    pts = np.ascontiguousarray(np.stack([d, (nx * depth).ravel(), (ny * depth).ravel()], axis=1), dtype=np.float32)
    idx = np.arange(640 * 480, dtype=np.uint32)
    rgb = np.ascontiguousarray(
        np.stack([(idx & 255), ((idx >> 3) & 255), ((idx >> 6) & 255)], axis=1).astype(np.uint8)
    )
    return pts, rgb


def gen_hotspot_cluster(n=100_000):
    i = np.arange(n, dtype=np.float32)
    golden = np.float32(math.pi * (3.0 - math.sqrt(5.0)))
    u = (i + 0.5) / np.float32(n)
    th = golden * i
    x = 0.75 + 0.25 * np.cos(th * 3.0) * u
    y = 0.25 * np.sin(th) * np.sqrt(u)
    z = 0.25 * np.cos(th) * np.sqrt(1.0 - 0.5 * u)
    return np.ascontiguousarray(np.stack([x, y, z], axis=1), dtype=np.float32)


def main():
    print("=== Python octomap_rs (PyO3 + NumPy) Diverse Stress Benchmark ===")

    # S1: Outdoor 131k LiDAR
    pts1 = gen_outdoor_lidar()
    nodes = [0]
    ms1 = median_ms(3, lambda: _run_s1(pts1, nodes))
    print(f"PY_STRESS s1_outdoor_131k ms_8t={ms1:.3f} nodes={nodes[0]}")

    # S2: Tabletop 1cm (OcTree + ColorOcTree)
    pts2 = gen_tabletop_1cm(100_000)
    idx = np.arange(100_000, dtype=np.uint32)
    rgb2 = np.ascontiguousarray(
        np.stack([(idx & 255), ((idx * 5) & 255), ((idx * 9) & 255)], axis=1).astype(np.uint8)
    )
    ms2 = median_ms(3, lambda: _run_s2(pts2, nodes))
    ms2_col = median_ms(3, lambda: _run_s2_color(pts2, rgb2, nodes))
    print(f"PY_STRESS s2_tabletop_1cm_100k ms_8t={ms2:.3f} color_ms_8t={ms2_col:.3f} nodes={nodes[0]}")

    # S3: Cluttered office 80k
    pts3 = gen_cluttered_office(80_000)
    ms3 = median_ms(3, lambda: _run_s3(pts3, -1.0, nodes))
    print(f"PY_STRESS s3_cluttered_office_80k ms_8t={ms3:.3f} nodes={nodes[0]}")

    # S4: Dynamic obstacles 20 x 15k
    frames = [gen_dynamic_frame(15_000, f) for f in range(20)]
    ms4 = median_ms(3, lambda: _run_s4(frames, nodes))
    print(f"PY_STRESS s4_dynamic_20x15k ms_8t={ms4:.3f} nodes={nodes[0]}")

    # S5: High max_range cutoff (4.0m on 80k)
    ms5 = median_ms(3, lambda: _run_s3(pts3, 4.0, nodes))
    print(f"PY_STRESS s5_maxrange_cutoff_80k ms_8t={ms5:.3f} nodes={nodes[0]}")

    # S6: Extreme multi-scale coords
    pts6 = gen_extreme_multiscale(40_000)
    ms6 = median_ms(3, lambda: _run_s6(pts6, nodes))
    print(f"PY_STRESS s6_extreme_coords_40k ms_8t={ms6:.3f} nodes={nodes[0]}")

    # S7, S8, S9 on real Freiburg geb079.bt
    t_geb = octomap_rs.OcTree.read_bt("verification/golden-master/fixtures/geb079.bt")

    # S7: 100k parallel cast_ray_batch
    i = np.arange(100_000, dtype=np.float32)
    golden = np.float32(math.pi * (3.0 - math.sqrt(5.0)))
    z = 1.0 - 2.0 * ((i + 0.5) / 100_000.0)
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    th = golden * i
    dirs = np.ascontiguousarray(np.stack([r * np.cos(th), r * np.sin(th), z], axis=1), dtype=np.float32)
    hits_count = [0]
    ms7 = median_ms(3, lambda: _run_s7(t_geb, dirs, hits_count))
    print(f"PY_STRESS s7_castray_100k ms_8t={ms7:.3f} hits={hits_count[0]}")

    # S8: 200 BBX windows (single-window loop vs parallel batch API)
    bbx_mins = np.array(
        [[-4.0 + (w % 20) * 1.5 - 1.5, -4.0 + (w // 20) * 1.0 - 1.5, 0.0] for w in range(200)],
        dtype=np.float32,
    )
    bbx_maxs = np.array(
        [[-4.0 + (w % 20) * 1.5 + 1.5, -4.0 + (w // 20) * 1.0 + 1.5, 2.0] for w in range(200)],
        dtype=np.float32,
    )
    bbx_count = [0]
    ms8_loop = median_ms(5, lambda: _run_s8(t_geb, bbx_count))
    ms8_batch_vox = median_ms(5, lambda: _run_s8_batch_vox(t_geb, bbx_mins, bbx_maxs, bbx_count))
    ms8_batch_cnt = median_ms(5, lambda: _run_s8_batch_cnt(t_geb, bbx_mins, bbx_maxs, bbx_count))
    print(
        f"PY_STRESS s8_bbx_200_windows ms_loop={ms8_loop:.3f} ms_batch_vox={ms8_batch_vox:.3f} ms_batch_cnt={ms8_batch_cnt:.3f} occ_leaves={bbx_count[0]}"
    )

    # S9: 200k batch searches (100k inside + 100k outside): 3-array vs 1-array vs zero-alloc into
    occ_c, _ = t_geb.get_occupied_voxels_bbx((-100.0, -100.0, -100.0), (100.0, 100.0, 100.0))
    q_in = occ_c[:100_000]
    q_out = q_in + np.array([100.0, 100.0, 50.0], dtype=np.float32)
    queries = np.ascontiguousarray(np.vstack([q_in, q_out]), dtype=np.float32)
    out_buf = np.empty(queries.shape[0], dtype=np.float32)
    sh = [0]
    ms9 = median_ms(5, lambda: _run_s9(t_geb, queries, sh))
    ms9_lo = median_ms(5, lambda: _run_s9_lo(t_geb, queries, sh))
    ms9_into = median_ms(5, lambda: _run_s9_into(t_geb, queries, out_buf, sh))
    print(
        f"PY_STRESS s9_search_200k ms_3arr={ms9:.3f} ms_1arr={ms9_lo:.3f} ms_into={ms9_into:.3f} known={sh[0]}"
    )

    # S10: Dense 1cm tabletop with discretize=True
    ms10 = median_ms(3, lambda: _run_s10(pts2, nodes))
    print(f"PY_STRESS s10_tabletop_discretize_100k ms_8t={ms10:.3f} nodes={nodes[0]}")

    # S11: Multi-pose 3D drone SLAM tunnel (30 x 10k)
    drone_frames = [gen_drone_corridor_frame(10_000, f) for f in range(30)]
    ms11 = median_ms(3, lambda: _run_s11(drone_frames, nodes))
    print(f"PY_STRESS s11_drone_slam_30x10k ms_8t={ms11:.3f} nodes={nodes[0]}")

    # S12: Full VGA 640x480 RGB-D ColorOcTree (307,200 colored points)
    pts12, rgb12 = gen_vga_rgbd_640x480()
    ms12 = median_ms(3, lambda: _run_s12(pts12, rgb12, nodes))
    print(f"PY_STRESS s12_vga_rgbd_307k_color ms_8t={ms12:.3f} nodes={nodes[0]}")

    # S13: Outdoor 16.6M-node LiDAR map — 25k cast_ray_batch (ignore_unknown=True, 60m)
    t_out = octomap_rs.OcTree(0.10)
    t_out.insert_point_cloud(pts1, (0.0, 0.0, 0.0), 60.0)
    i13 = np.arange(25_000, dtype=np.float32)
    z13 = 1.0 - 2.0 * ((i13 + 0.5) / 25_000.0)
    r13 = np.sqrt(np.maximum(0.0, 1.0 - z13 * z13))
    th13 = golden * i13
    dirs13 = np.ascontiguousarray(np.stack([r13 * np.cos(th13), r13 * np.sin(th13), z13], axis=1), dtype=np.float32)
    ms13 = median_ms(3, lambda: _run_s13(t_out, dirs13, hits_count))
    print(f"PY_STRESS s13_outdoor_castray_25k ms_8t={ms13:.3f} hits={hits_count[0]}")

    # S14: Adversarial single-cluster hotspot (100k rays)
    pts14 = gen_hotspot_cluster(100_000)
    ms14 = median_ms(3, lambda: _run_s14(pts14, nodes))
    print(f"PY_STRESS s14_hotspot_cluster_100k ms_8t={ms14:.3f} nodes={nodes[0]}")

    # S15: Full persistence + maintenance pipeline on 3.7M-node office map
    t_off = octomap_rs.OcTree(0.05)
    t_off.insert_point_cloud(pts3, (0.0, 0.0, 0.0), -1.0)
    ms15 = median_ms(3, lambda: _run_s15(t_off, nodes))
    print(f"PY_STRESS s15_maint_io_pipeline_3.7M ms={ms15:.3f} nodes={nodes[0]}")


def _run_s1(pts, nodes):
    t = octomap_rs.OcTree(0.10)
    t.insert_point_cloud(pts, (0.0, 0.0, 0.0), 60.0)
    nodes[0] = len(t)
    return t


def _run_s2(pts, nodes):
    t = octomap_rs.OcTree(0.01)
    t.insert_point_cloud(pts, (0.0, 0.0, 0.8), 3.0)
    nodes[0] = len(t)
    return t


def _run_s2_color(pts, rgb, nodes):
    ct = octomap_rs.ColorOcTree(0.01)
    ct.insert_colored_point_cloud(pts, rgb, (0.0, 0.0, 0.8), 3.0)
    nodes[0] = len(ct)
    return ct


def _run_s3(pts, max_range, nodes):
    t = octomap_rs.OcTree(0.05)
    t.insert_point_cloud(pts, (0.0, 0.0, 0.0), max_range)
    nodes[0] = len(t)
    return t


def _run_s4(frames, nodes):
    t = octomap_rs.OcTree(0.05)
    for f in frames:
        t.insert_point_cloud(f, (0.0, 0.0, 0.0), -1.0)
    nodes[0] = len(t)
    return t


def _run_s6(pts, nodes):
    t = octomap_rs.OcTree(0.10)
    t.insert_point_cloud(pts, (300.0, -250.0, 80.0), 60.0)
    nodes[0] = len(t)
    return t


def _run_s7(t, dirs, hits_count):
    _, mask = t.cast_ray_batch((0.0, 0.0, 1.0), dirs, True, 20.0)
    hits_count[0] = int(mask.sum())


def _run_s8(t, bbx_count):
    total = 0
    for w in range(200):
        cx = -4.0 + (w % 20) * 1.5
        cy = -4.0 + (w // 20) * 1.0
        c, _ = t.get_occupied_voxels_bbx((cx - 1.5, cy - 1.5, 0.0), (cx + 1.5, cy + 1.5, 2.0))
        total += c.shape[0]
    bbx_count[0] = total


def _run_s8_batch_vox(t, mins, maxs, bbx_count):
    offsets, _, _ = t.get_occupied_voxels_bbx_batch(mins, maxs)
    bbx_count[0] = int(offsets[-1])


def _run_s8_batch_cnt(t, mins, maxs, bbx_count):
    counts = t.count_bbx_occupied_batch(mins, maxs)
    bbx_count[0] = int(counts.sum())


def _run_s9(t, queries, sh):
    _, known, _ = t.search_batch(queries)
    sh[0] = int(known.sum())


def _run_s9_lo(t, queries, sh):
    lo = t.search_batch_log_odds(queries)
    sh[0] = int(np.count_nonzero(~np.isnan(lo)))


def _run_s9_into(t, queries, out_buf, sh):
    t.search_batch_into(queries, out_buf)
    sh[0] = int(np.count_nonzero(~np.isnan(out_buf)))


def _run_s10(pts, nodes):
    t = octomap_rs.OcTree(0.01)
    t.insert_point_cloud(pts, (0.0, 0.0, 0.8), 3.0, False, True)
    nodes[0] = len(t)
    return t


def _run_s11(frames, nodes):
    t = octomap_rs.OcTree(0.10)
    for pts, orig in frames:
        t.insert_point_cloud(pts, orig, 20.0)
    nodes[0] = len(t)
    return t


def _run_s12(pts, rgb, nodes):
    ct = octomap_rs.ColorOcTree(0.02)
    ct.insert_colored_point_cloud(pts, rgb, (0.0, 0.0, 0.0), 5.0)
    nodes[0] = len(ct)
    return ct


def _run_s13(t, dirs, hits_count):
    _, mask = t.cast_ray_batch((0.0, 0.0, 0.5), dirs, True, 60.0)
    hits_count[0] = int(mask.sum())


def _run_s14(pts, nodes):
    t = octomap_rs.OcTree(0.02)
    t.insert_point_cloud(pts, (0.0, 0.0, 0.0), -1.0)
    nodes[0] = len(t)
    return t


def _run_s15(base, nodes):
    t = base.copy()
    t.expand()
    t.prune()
    t.write_ot("/tmp/octomap_stress_s15_py.ot")
    _ot = octomap_rs.OcTree.read_ot("/tmp/octomap_stress_s15_py.ot")
    t.write_bt("/tmp/octomap_stress_s15_py.bt")
    bt = octomap_rs.OcTree.read_bt("/tmp/octomap_stress_s15_py.bt")
    nodes[0] = len(bt)


if __name__ == "__main__":
    main()
