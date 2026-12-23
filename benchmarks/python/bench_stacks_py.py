"""Full-Stack Robotics Benchmark Suite for Python `octomap_rs` (PyO3 + NumPy),
matching `verification/golden-master/bench_stacks.cpp` and `examples/bench_stacks.rs`.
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


def gen_office(n):
    i = np.arange(n, dtype=np.float32)
    golden = np.float32(math.pi * (3.0 - math.sqrt(5.0)))
    t = (i + 0.5) / np.float32(n)
    dz = 1.0 - 2.0 * t
    rxy = np.sqrt(np.maximum(0.0, 1.0 - dz * dz))
    th = golden * i
    dx, dy = rxy * np.cos(th), rxy * np.sin(th)
    dist = np.full(n, 10.0, dtype=np.float32)
    mx = np.abs(dx) > 1e-5
    dist[mx] = np.minimum(dist[mx], 6.0 / np.abs(dx[mx]))
    my = np.abs(dy) > 1e-5
    dist[my] = np.minimum(dist[my], 6.0 / np.abs(dy[my]))
    mzp = dz > 1e-5
    dist[mzp] = np.minimum(dist[mzp], 2.2 / dz[mzp])
    mzn = dz < -1e-5
    dist[mzn] = np.minimum(dist[mzn], 1.2 / -dz[mzn])
    pillar = np.sin(th * 9.0) * np.cos(dz * 7.0)
    mp = pillar > 0.65
    dist[mp] = np.minimum(dist[mp], 1.5 + 2.5 * (1.0 - pillar[mp]))
    dist = np.maximum(dist, 0.3)
    return np.ascontiguousarray(np.stack([dx * dist, dy * dist, dz * dist], axis=1), dtype=np.float32)


def gen_tabletop(n=100_000):
    i = np.arange(n, dtype=np.float32)
    golden = np.float32(math.pi * (3.0 - math.sqrt(5.0)))
    u = (i + 0.5) / np.float32(n)
    theta = golden * i
    x = 0.4 + 1.2 * u
    y = -0.6 + 1.2 * (0.5 + 0.5 * np.sin(theta))
    d1 = (x - 0.8) ** 2 + (y - 0.1) ** 2
    d2 = (x - 1.2) ** 2 + (y + 0.25) ** 2
    z = np.zeros_like(x)
    z = np.where(d2 < 0.03, 0.25, z)
    z = np.where(d1 < 0.02, 0.18, z)
    return np.ascontiguousarray(np.stack([x, y, z], axis=1), dtype=np.float32)


def main():
    print("=== Python octomap_rs Full-Stack Robotics Benchmarks ===")
    geb = octomap_rs.OcTree.read_bt("verification/golden-master/fixtures/geb079.bt")
    office_pc = gen_office(60_000)
    office = octomap_rs.OcTree(0.05)
    office.insert_point_cloud(office_pc, (0.0, 0.0, 0.0), -1.0)

    # ---- STACK 1: UAV / Drone Planner ----
    ms_1a = median_ms(3, lambda: geb.compute_esdf_bbx((-5.0, -5.0, 0.0), (5.0, 5.0, 4.0), 3.0, False, False))
    print(f"PY_STACK s1a_uav_esdf_geb079_810k ms_8t={ms_1a:.3f}")

    ms_1b = median_ms(3, lambda: office.compute_esdf_bbx((-6.0, -6.0, -1.5), (6.0, 6.0, 2.5), 2.5, False, False))
    print(f"PY_STACK s1b_uav_esdf_office_4.7M ms_8t={ms_1b:.3f}")

    esdf = geb.compute_esdf_bbx((-5.0, -5.0, 0.0), (5.0, 5.0, 4.0), 3.0, False, False)
    u = np.arange(200_000, dtype=np.float32) / 200_000.0
    qs = np.ascontiguousarray(
        np.stack(
            [-4.5 + 9.0 * np.mod(u * 137.0, 1.0), -4.5 + 9.0 * np.mod(u * 293.0, 1.0), 0.2 + 3.5 * np.mod(u * 541.0, 1.0)],
            axis=1,
        ),
        dtype=np.float32,
    )
    ms_1c_d = median_ms(5, lambda: esdf.query_batch(qs))
    ms_1c_g = median_ms(5, lambda: esdf.query_gradient_batch(qs))
    print(f"PY_STACK s1c_uav_esdf_query_200k ms_dist8t={ms_1c_d:.3f} ms_grad8t={ms_1c_g:.3f}")

    drone_scan = gen_office(15_000)
    traj = np.ascontiguousarray(qs[:10_000])

    def _uav_tick():
        t = octomap_rs.OcTree(0.05)
        t.insert_point_cloud(drone_scan, (0.0, 0.0, 0.0), 10.0)
        e = t.compute_esdf_bbx((-4.0, -4.0, -1.0), (4.0, 4.0, 2.0), 2.5, False, False)
        e.query_gradient_batch(traj)
        return t

    ms_1d = median_ms(3, _uav_tick)
    print(f"PY_STACK s1d_uav_full_tick ms_8t={ms_1d:.3f}")

    # ---- STACK 2: Nav2 / AMR / Quadruped ----
    occ_cnt = [0]

    def _grid2d_geb():
        g, _, _ = geb.to_occupancy_grid_2d(0.1, 1.8, (-15.0, -15.0), (25.0, 15.0))
        occ_cnt[0] = int(np.count_nonzero(g == 100))

    ms_2a = median_ms(5, _grid2d_geb)
    print(f"PY_STACK s2a_nav2_grid2d_geb079 ms={ms_2a:.3f} occ={occ_cnt[0]}")

    def _grid2d_off():
        g, _, _ = office.to_occupancy_grid_2d(0.1, 2.0, (-6.0, -6.0), (6.0, 6.0))
        occ_cnt[0] = int(np.count_nonzero(g == 100))

    ms_2b = median_ms(5, _grid2d_off)
    print(f"PY_STACK s2b_nav2_grid2d_office ms={ms_2b:.3f} occ={occ_cnt[0]}")

    amr_scan = gen_office(50_000)

    def _amr_stamped():
        st = octomap_rs.OcTreeStamped(0.05)
        st.insert_point_cloud_stamped(amr_scan, 100, (0.0, 0.0, 0.0), 10.0)
        st.degrade_outdated_nodes_at(200, 10)
        return st

    ms_2c = median_ms(3, _amr_stamped)
    print(f"PY_STACK s2c_amr_stamped_50k_decay ms_8t={ms_2c:.3f}")

    tick_scan = gen_office(20_000)

    def _amr_tick():
        st = octomap_rs.OcTreeStamped(0.05)
        st.insert_point_cloud_stamped(tick_scan, 100, (0.0, 0.0, 0.0), 10.0)
        st.degrade_outdated_nodes_at(200, 10)
        return st

    ms_2d = median_ms(3, _amr_tick)
    print(f"PY_STACK s2d_amr_full_tick_stamped_only ms_8t={ms_2d:.3f}")

    # ---- STACK 3: MoveIt 2 / Manipulation ----
    tt_pc = gen_tabletop(100_000)
    chg = [0]

    def _moveit_chg():
        t = octomap_rs.OcTree(0.01)
        t.enable_change_detection(True)
        t.insert_point_cloud(tt_pc, (0.0, 0.0, 0.8), 3.0, False, True)
        chg[0] = t.num_changed_keys()
        return t

    ms_3a = median_ms(3, _moveit_chg)
    print(f"PY_STACK s3a_moveit_tabletop_changedet ms_8t={ms_3a:.3f} changed={chg[0]}")

    tt = octomap_rs.OcTree(0.01)
    tt.insert_point_cloud(tt_pc, (0.0, 0.0, 0.8), 3.0, False, True)
    u5 = np.arange(50_000, dtype=np.float32) / 50_000.0
    arm_pts = np.ascontiguousarray(
        np.stack(
            [0.45 + 1.1 * np.mod(u5 * 137.0, 1.0), -0.55 + 1.1 * np.mod(u5 * 293.0, 1.0), 0.02 + 0.7 * np.mod(u5 * 541.0, 1.0)],
            axis=1,
        ),
        dtype=np.float32,
    )

    def _moveit_esdf(signed):
        e = tt.compute_esdf_bbx((0.4, -0.6, 0.0), (1.6, 0.6, 0.8), 0.5, False, signed)
        e.query_gradient_batch(arm_pts)

    ms_3b = median_ms(3, lambda: _moveit_esdf(False))
    ms_3b_s = median_ms(3, lambda: _moveit_esdf(True))
    print(f"PY_STACK s3b_moveit_tabletop_esdf_1.2M_50k_q ms_8t={ms_3b:.3f} ms_signed8t={ms_3b_s:.3f}")

    # ---- STACK 4: RL / Simulation (64-Agent Synthetic LiDAR) ----
    i4 = np.arange(131_072, dtype=np.float32)
    golden = np.float32(math.pi * (3.0 - math.sqrt(5.0)))
    z4 = 1.0 - 2.0 * ((i4 + 0.5) / 131_072.0)
    r4 = np.sqrt(np.maximum(0.0, 1.0 - z4 * z4))
    th4 = golden * i4
    dirs4 = np.ascontiguousarray(np.stack([r4 * np.cos(th4), r4 * np.sin(th4), z4], axis=1), dtype=np.float32)
    hits = [0]

    def _rl_lidar():
        _, mask = geb.cast_ray_batch((0.0, 0.0, 1.0), dirs4, True, 20.0)
        hits[0] = int(mask.sum())

    ms_4a = median_ms(3, _rl_lidar)
    print(f"PY_STACK s4a_rl_64agent_lidar_131k ms_8t={ms_4a:.3f} hits={hits[0]}")


if __name__ == "__main__":
    main()
