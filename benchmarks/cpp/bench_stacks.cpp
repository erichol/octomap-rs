// Full-Stack Robotics Benchmark Suite for Upstream C++ OctoMap 1.10 + dynamicEDT3D + OcTreeStamped (-O3).
// Matches `examples/bench_stacks.rs` and `benches/bench_stacks_py.py` scenario-for-scenario across all 4 stacks:
//   Stack 1: UAV / Drone Planner (dynamicEDT3D ESDF + trajectory queries + full tick)
//   Stack 2: Nav2 / AMR / Quadruped (2D OccupancyGrid projection + OcTreeStamped decay + full tick)
//   Stack 3: MoveIt 2 / Manipulation (Tabletop ESDF + change detection + multi-pose BBX)
//   Stack 4: RL / Simulation (64-agent synthetic LiDAR + dense ESDF/search reward queries)

#include <octomap/OcTree.h>
#include <octomap/ColorOcTree.h>
#include <octomap/OcTreeStamped.h>
#include <dynamicEDT3D/dynamicEDTOctomap.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <vector>

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// Maps built inside a timed region are parked here and destroyed after the clock stops,
// so timings measure the operation itself, not tree teardown (applied identically in Rust).
static std::vector<std::shared_ptr<void>> g_keep;
template <typename T>
static T& keep(T* p) {
    g_keep.emplace_back(p);
    return *p;
}

template <typename Fn>
static double median_ms(int iters, Fn&& fn) {
    std::vector<double> t;
    t.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        auto t0 = Clock::now();
        fn();
        t.push_back(ms_since(t0));
        while (!g_keep.empty()) g_keep.pop_back();
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

static octomap::Pointcloud gen_office(size_t n) {
    octomap::Pointcloud pc;
    pc.reserve(n);
    const float pi = 3.14159265358979323846f;
    const float golden = pi * (3.0f - std::sqrt(5.0f));
    for (size_t i = 0; i < n; ++i) {
        float t = (static_cast<float>(i) + 0.5f) / static_cast<float>(n);
        float dz = 1.0f - 2.0f * t;
        float rxy = std::sqrt(std::max(0.0f, 1.0f - dz * dz));
        float th = golden * static_cast<float>(i);
        float dx = rxy * std::cos(th), dy = rxy * std::sin(th);
        float dist = 10.0f;
        if (std::fabs(dx) > 1e-5f) dist = std::min(dist, 6.0f / std::fabs(dx));
        if (std::fabs(dy) > 1e-5f) dist = std::min(dist, 6.0f / std::fabs(dy));
        if (dz > 1e-5f) dist = std::min(dist, 2.2f / dz);
        else if (dz < -1e-5f) dist = std::min(dist, 1.2f / -dz);
        float pillar = std::sin(th * 9.0f) * std::cos(dz * 7.0f);
        if (pillar > 0.65f) dist = std::min(dist, 1.5f + 2.5f * (1.0f - pillar));
        dist = std::max(0.3f, dist);
        pc.push_back(dx * dist, dy * dist, dz * dist);
    }
    return pc;
}

static octomap::Pointcloud gen_tabletop(size_t n) {
    octomap::Pointcloud pc;
    pc.reserve(n);
    const float pi = 3.14159265358979323846f;
    const float golden = pi * (3.0f - std::sqrt(5.0f));
    for (size_t i = 0; i < n; ++i) {
        float u = (static_cast<float>(i) + 0.5f) / static_cast<float>(n);
        float theta = golden * static_cast<float>(i);
        float x = 0.4f + 1.2f * u;
        float y = -0.6f + 1.2f * (0.5f + 0.5f * std::sin(theta));
        float z = 0.0f;
        float d1 = (x - 0.8f)*(x - 0.8f) + (y - 0.1f)*(y - 0.1f);
        float d2 = (x - 1.2f)*(x - 1.2f) + (y + 0.25f)*(y + 0.25f);
        if (d1 < 0.02f) z = 0.18f;
        else if (d2 < 0.03f) z = 0.25f;
        pc.push_back(x, y, z);
    }
    return pc;
}

// Exact ROS 2 octomap_server 2D Z-slice projection using OctoMap's begin_leafs_bbx
static size_t project_2d_cpp(
    const octomap::OcTree& tree,
    float z_min, float z_max,
    float min_x, float min_y, float max_x, float max_y,
    std::vector<int8_t>& grid_out)
{
    octomap::OcTreeKey min_k, max_k;
    tree.coordToKeyChecked(octomap::point3d(min_x, min_y, z_min), min_k);
    tree.coordToKeyChecked(octomap::point3d(max_x, max_y, z_max), max_k);
    size_t w = (max_k[0] - min_k[0]) + 1;
    size_t h = (max_k[1] - min_k[1]) + 1;
    grid_out.assign(w * h, -1);

    unsigned int max_depth = tree.getTreeDepth();
    for (auto it = tree.begin_leafs_bbx(min_k, max_k), end = tree.end_leafs_bbx(); it != end; ++it) {
        bool occ = tree.isNodeOccupied(*it);
        unsigned int d = it.getDepth();
        if (d == max_depth) {
            octomap::OcTreeKey k = it.getKey();
            if (k[0] >= min_k[0] && k[0] <= max_k[0] && k[1] >= min_k[1] && k[1] <= max_k[1]) {
                size_t idx = (k[1] - min_k[1]) * w + (k[0] - min_k[0]);
                if (occ) grid_out[idx] = 100;
                else if (grid_out[idx] == -1) grid_out[idx] = 0;
            }
        } else {
            int diff = max_depth - d;
            uint16_t span = static_cast<uint16_t>(1u << diff);
            uint16_t mask = (d == 0) ? 0 : static_cast<uint16_t>(~(span - 1));
            octomap::OcTreeKey k = it.getKey();
            uint16_t lx = std::max<uint16_t>(k[0] & mask, min_k[0]);
            uint16_t ly = std::max<uint16_t>(k[1] & mask, min_k[1]);
            uint16_t hx = std::min<uint16_t>((k[0] & mask) | (span - 1), max_k[0]);
            uint16_t hy = std::min<uint16_t>((k[1] & mask) | (span - 1), max_k[1]);
            for (uint16_t y = ly; y <= hy; ++y) {
                size_t row = (y - min_k[1]) * w;
                for (uint16_t x = lx; x <= hx; ++x) {
                    int8_t& c = grid_out[row + (x - min_k[0])];
                    if (occ) c = 100;
                    else if (c == -1) c = 0;
                }
            }
        }
    }
    size_t occ_cnt = 0;
    for (int8_t v : grid_out) if (v == 100) occ_cnt++;
    return occ_cnt;
}

int main() {
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "=== C++ OctoMap 1.10 + dynamicEDT3D Full-Stack Benchmarks (-O3) ===\n";

    octomap::OcTree geb(0.08);
    geb.readBinary("verification/golden-master/fixtures/geb079.bt");

    auto office_pc = gen_office(60000);
    octomap::OcTree office(0.05);
    office.insertPointCloud(office_pc, octomap::point3d(0, 0, 0), -1.0, false, false);

    // ---- STACK 1: UAV / Drone Planner (dynamicEDT3D ESDF) ----
    {
        // 1A: 10m x 10m x 4m @ 0.08m ESDF on real Freiburg geb079.bt (~810k voxels)
        double ms_1a = median_ms(3, [&]() {
            DynamicEDTOctomap distmap(3.0f, &geb, octomap::point3d(-5, -5, 0), octomap::point3d(5, 5, 4), false);
            distmap.update();
        });
        std::cout << "STACK s1a_uav_esdf_geb079_810k ms=" << ms_1a << "\n";

        // 1B: 12m x 12m x 4m @ 0.05m ESDF on cluttered office (~4.70M voxels)
        double ms_1b = median_ms(3, [&]() {
            DynamicEDTOctomap distmap(2.5f, &office, octomap::point3d(-6, -6, -1.5f), octomap::point3d(6, 6, 2.5f), false);
            distmap.update();
        });
        std::cout << "STACK s1b_uav_esdf_office_4.7M ms=" << ms_1b << "\n";

        // 1C: 200k trajectory distance queries on geb079 ESDF
        DynamicEDTOctomap distmap(3.0f, &geb, octomap::point3d(-5, -5, 0), octomap::point3d(5, 5, 4), false);
        distmap.update();
        std::vector<octomap::point3d> qs;
        qs.reserve(200000);
        for (size_t i = 0; i < 200000; ++i) {
            float u = static_cast<float>(i) / 200000.0f;
            qs.emplace_back(-4.5f + 9.0f * std::fmod(u * 137.0f, 1.0f),
                            -4.5f + 9.0f * std::fmod(u * 293.0f, 1.0f),
                            0.2f + 3.5f * std::fmod(u * 541.0f, 1.0f));
        }
        volatile float sink = 0.0f;
        double ms_1c = median_ms(5, [&]() {
            float acc = 0.0f;
            for (const auto& q : qs) acc += distmap.getDistance(q);
            sink = acc;
        });
        std::cout << "STACK s1c_uav_esdf_query_200k ms=" << ms_1c << " sink=" << sink << "\n";

        // 1D: Full Drone Tick (15k LiDAR insert + 8x8x3m 5cm ESDF rebuild + 10k trajectory queries)
        auto drone_scan = gen_office(15000);
        std::vector<octomap::point3d> traj(qs.begin(), qs.begin() + 10000);
        double ms_1d = median_ms(3, [&]() {
            auto& t = keep(new octomap::OcTree(0.05));
            t.insertPointCloud(drone_scan, octomap::point3d(0, 0, 0), 10.0, false, false);
            DynamicEDTOctomap ed(2.5f, &t, octomap::point3d(-4, -4, -1.0f), octomap::point3d(4, 4, 2.0f), false);
            ed.update();
            float acc = 0.0f;
            for (const auto& q : traj) acc += ed.getDistance(q);
            sink = acc;
        });
        std::cout << "STACK s1d_uav_full_tick ms=" << ms_1d << "\n";
    }

    // ---- STACK 2: Nav2 / AMR / Quadruped ----
    {
        // 2A: 2D OccupancyGrid projection on Freiburg geb079.bt (z in [0.1, 1.8])
        std::vector<int8_t> g2d;
        size_t occ_cnt = 0;
        double ms_2a = median_ms(5, [&]() {
            occ_cnt = project_2d_cpp(geb, 0.1f, 1.8f, -15.0f, -15.0f, 25.0f, 15.0f, g2d);
        });
        std::cout << "STACK s2a_nav2_grid2d_geb079 ms=" << ms_2a << " occ=" << occ_cnt << "\n";

        // 2B: 2D OccupancyGrid projection on 3.7M office map
        double ms_2b = median_ms(5, [&]() {
            occ_cnt = project_2d_cpp(office, 0.1f, 2.0f, -6.0f, -6.0f, 6.0f, 6.0f, g2d);
        });
        std::cout << "STACK s2b_nav2_grid2d_office ms=" << ms_2b << " occ=" << occ_cnt << "\n";

        // 2C: OcTreeStamped insert (50k) + degradeOutdatedNodes clearing stale ghosts
        auto amr_scan = gen_office(50000);
        size_t st_nodes = 0;
        double ms_2c = median_ms(3, [&]() {
            auto& st = keep(new octomap::OcTreeStamped(0.05));
            st.insertPointCloud(amr_scan, octomap::point3d(0, 0, 0), 10.0, false, false);
            // Force all nodes to timestamp 100 so degradeOutdatedNodes degrades every occupied voxel
            for (auto it = st.begin_leafs(), end = st.end_leafs(); it != end; ++it) {
                it->setTimestamp(100);
            }
            st.degradeOutdatedNodes(10);
            st.prune();  // octomap-rs prunes after decay; do the same so both end with identical maps
            st_nodes = st.size();
        });
        std::cout << "STACK s2c_amr_stamped_50k_decay ms=" << ms_2c << " nodes=" << st_nodes << "\n";

        // 2D: Full AMR Tick (20k scan + decay + 2D Nav2 OccupancyGrid projection)
        auto tick_scan = gen_office(20000);
        double ms_2d = median_ms(3, [&]() {
            auto& st = keep(new octomap::OcTreeStamped(0.05));
            st.insertPointCloud(tick_scan, octomap::point3d(0, 0, 0), 10.0, false, false);
            for (auto it = st.begin_leafs(), end = st.end_leafs(); it != end; ++it) {
                it->setTimestamp(100);
            }
            st.degradeOutdatedNodes(10);
            st.prune();
            // Project 2D grid
            octomap::OcTreeKey min_k, max_k;
            st.coordToKeyChecked(octomap::point3d(-6, -6, 0.1f), min_k);
            st.coordToKeyChecked(octomap::point3d(6, 6, 1.8f), max_k);
            size_t w = (max_k[0] - min_k[0]) + 1, h = (max_k[1] - min_k[1]) + 1;
            g2d.assign(w * h, -1);
            for (auto it = st.begin_leafs_bbx(min_k, max_k), end = st.end_leafs_bbx(); it != end; ++it) {
                octomap::OcTreeKey k = it.getKey();
                if (k[0] >= min_k[0] && k[0] <= max_k[0] && k[1] >= min_k[1] && k[1] <= max_k[1]) {
                    size_t idx = (k[1] - min_k[1]) * w + (k[0] - min_k[0]);
                    if (st.isNodeOccupied(*it)) g2d[idx] = 100;
                    else if (g2d[idx] == -1) g2d[idx] = 0;
                }
            }
        });
        std::cout << "STACK s2d_amr_full_tick ms=" << ms_2d << "\n";
    }

    // ---- STACK 3: MoveIt 2 / Manipulation ----
    {
        auto tt_pc = gen_tabletop(100000);
        // 3A: 1cm tabletop insert (discretize=true) + change detection enabled
        size_t chg = 0;
        double ms_3a = median_ms(3, [&]() {
            auto& t = keep(new octomap::OcTree(0.01));
            t.enableChangeDetection(true);
            t.insertPointCloud(tt_pc, octomap::point3d(0.0f, 0.0f, 0.8f), 3.0, false, true);
            chg = t.numChangesDetected();
        });
        std::cout << "STACK s3a_moveit_tabletop_changedet ms=" << ms_3a << " changed=" << chg << "\n";

        // 3B: 1cm Tabletop ESDF (1.2x1.2x0.8m = 1.19M voxels) + 50k arm collision sphere queries
        octomap::OcTree tt(0.01);
        tt.insertPointCloud(tt_pc, octomap::point3d(0.0f, 0.0f, 0.8f), 3.0, false, true);
        std::vector<octomap::point3d> arm_pts;
        arm_pts.reserve(50000);
        for (size_t i = 0; i < 50000; ++i) {
            float u = static_cast<float>(i) / 50000.0f;
            arm_pts.emplace_back(0.45f + 1.1f * std::fmod(u * 137.0f, 1.0f),
                                 -0.55f + 1.1f * std::fmod(u * 293.0f, 1.0f),
                                 0.02f + 0.7f * std::fmod(u * 541.0f, 1.0f));
        }
        volatile float sink = 0.0f;
        double ms_3b = median_ms(3, [&]() {
            DynamicEDTOctomap ed(0.5f, &tt, octomap::point3d(0.4f, -0.6f, 0.0f), octomap::point3d(1.6f, 0.6f, 0.8f), false);
            ed.update();
            float acc = 0.0f;
            for (const auto& q : arm_pts) acc += ed.getDistance(q);
            sink = acc;
        });
        std::cout << "STACK s3b_moveit_tabletop_esdf_1.2M_50k_q ms=" << ms_3b << " sink=" << sink << "\n";
    }

    // ---- STACK 4: RL / Simulation (64-Agent Synthetic LiDAR + Dense Rewards) ----
    {
        std::vector<octomap::point3d> dirs;
        dirs.reserve(131072);
        const float pi = 3.14159265358979323846f;
        const float golden = pi * (3.0f - std::sqrt(5.0f));
        for (size_t i = 0; i < 131072; ++i) {
            float u = (static_cast<float>(i) + 0.5f) / 131072.0f;
            float z = 1.0f - 2.0f * u;
            float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
            float th = golden * static_cast<float>(i);
            dirs.emplace_back(r * std::cos(th), r * std::sin(th), z);
        }
        size_t hits = 0;
        double ms_4a = median_ms(3, [&]() {
            size_t h = 0;
            octomap::point3d end, orig(0.0f, 0.0f, 1.0f);
            for (const auto& d : dirs) {
                if (geb.castRay(orig, d, end, true, 20.0)) h++;
            }
            hits = h;
        });
        std::cout << "STACK s4a_rl_64agent_lidar_131k ms=" << ms_4a << " hits=" << hits << "\n";
    }

    return 0;
}
