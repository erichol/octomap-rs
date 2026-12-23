// Diverse, difficult robotics stress benchmark suite for upstream C++ OctoMap 1.10 (-O3).
// Matches `examples/bench_stress.rs` and `benches/bench_python.py` scenario-for-scenario.

#include <octomap/OcTree.h>
#include <octomap/ColorOcTree.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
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

// Scenario 1: Outdoor Autonomous Driving LiDAR (Ouster OS1-128: 128 rings x 1024 az = 131,072 beams, up to 60m)
static octomap::Pointcloud gen_outdoor_lidar() {
    octomap::Pointcloud pc;
    pc.reserve(131072);
    const float pi = 3.14159265358979323846f;
    for (int ring = 0; ring < 128; ++ring) {
        float elev = (-22.5f + 45.0f * (ring / 127.0f)) * (pi / 180.0f);
        float ce = std::cos(elev), se = std::sin(elev);
        for (int az = 0; az < 1024; ++az) {
            float yaw = (2.0f * pi) * (az / 1024.0f);
            float dx = ce * std::cos(yaw);
            float dy = ce * std::sin(yaw);
            float dz = se;

            float dist = 75.0f; // sky / far miss -> clipped by max_range=60
            // Ground plane at z = -1.8m
            if (dz < -1e-4f) dist = std::min(dist, -1.8f / dz);
            // Street canyon buildings at y = +-18m
            if (std::fabs(dy) > 1e-4f) dist = std::min(dist, 18.0f / std::fabs(dy));
            // Periodic parked cars/pillars along x
            float modx = std::fabs(std::sin(yaw * 6.0f));
            if (modx > 0.85f && std::fabs(dz) < 0.15f) dist = std::min(dist, 12.0f + 15.0f * (1.0f - modx));
            dist = std::max(1.0f, dist);
            pc.push_back(dx * dist, dy * dist, dz * dist);
        }
    }
    return pc;
}

// Scenario 2: Dense 1cm Tabletop Manipulation RGB-D (100k points at 0.4m - 2.2m)
static octomap::Pointcloud gen_tabletop_1cm(size_t n) {
    octomap::Pointcloud pc;
    pc.reserve(n);
    const float pi = 3.14159265358979323846f;
    const float golden = pi * (3.0f - std::sqrt(5.0f));
    for (size_t i = 0; i < n; ++i) {
        float u = (static_cast<float>(i) + 0.5f) / static_cast<float>(n);
        float theta = golden * static_cast<float>(i);
        float x = 0.4f + 1.2f * u;
        float y = -0.6f + 1.2f * (0.5f + 0.5f * std::sin(theta));
        // Tabletop at z=0.0 with 3 object bumps
        float z = 0.0f;
        float d1 = (x - 0.8f)*(x - 0.8f) + (y - 0.1f)*(y - 0.1f);
        float d2 = (x - 1.2f)*(x - 1.2f) + (y + 0.25f)*(y + 0.25f);
        if (d1 < 0.02f) z = 0.18f;
        else if (d2 < 0.03f) z = 0.25f;
        else if (x > 1.45f) z = 0.4f * (0.5f + 0.5f * std::cos(theta * 3.0f));
        pc.push_back(x, y, z);
    }
    return pc;
}

// Scenario 3: Cluttered Multi-Room Indoor Office (80k rays, mixed 0.5m - 15m corridors + pillars)
static octomap::Pointcloud gen_cluttered_office(size_t n) {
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

        float dist = 16.0f;
        if (std::fabs(dx) > 1e-5f) dist = std::min(dist, 14.0f / std::fabs(dx));
        if (std::fabs(dy) > 1e-5f) dist = std::min(dist, 10.0f / std::fabs(dy));
        if (dz > 1e-5f) dist = std::min(dist, 2.8f / dz);
        else if (dz < -1e-5f) dist = std::min(dist, 1.2f / -dz);

        // Interior partition walls with doorways & pillars
        if (dx > 0.1f && std::fabs(dy / dx) > 0.3f) dist = std::min(dist, 4.0f / dx);
        if (dy < -0.1f && std::fabs(dx / dy) < 0.6f) dist = std::min(dist, -3.5f / dy);
        // Furniture clutter bump
        float clutter = std::sin(th * 11.0f) * std::cos(dz * 9.0f);
        if (clutter > 0.6f) dist = std::min(dist, 1.5f + 3.0f * (1.0f - clutter));
        dist = std::max(0.3f, dist);
        pc.push_back(dx * dist, dy * dist, dz * dist);
    }
    return pc;
}

// Scenario 4: Dynamic Obstacles (20 frames x 15k rays, moving boxes crossing pruned free space)
static octomap::Pointcloud gen_dynamic_frame(size_t n, int frame) {
    octomap::Pointcloud pc;
    pc.reserve(n);
    const float pi = 3.14159265358979323846f;
    const float golden = pi * (3.0f - std::sqrt(5.0f));
    float box_x = -3.0f + 0.3f * frame;
    float box_y = std::sin(frame * 0.4f) * 2.0f;
    for (size_t i = 0; i < n; ++i) {
        float t = (static_cast<float>(i) + 0.5f) / static_cast<float>(n);
        float dz = 1.0f - 2.0f * t;
        float rxy = std::sqrt(std::max(0.0f, 1.0f - dz * dz));
        float th = golden * static_cast<float>(i);
        float dx = rxy * std::cos(th), dy = rxy * std::sin(th);

        float dist = 12.0f;
        if (std::fabs(dx) > 1e-5f) dist = std::min(dist, 6.0f / std::fabs(dx));
        if (std::fabs(dy) > 1e-5f) dist = std::min(dist, 5.0f / std::fabs(dy));
        if (dz > 1e-5f) dist = std::min(dist, 2.2f / dz);
        else if (dz < -1e-5f) dist = std::min(dist, 1.2f / -dz);

        // Ray-sphere approximation for moving obstacle
        float ocx = -box_x, ocy = -box_y, ocz = -0.3f;
        float b = dx * ocx + dy * ocy + dz * ocz;
        float c = ocx * ocx + ocy * ocy + ocz * ocz - 0.85f * 0.85f;
        float disc = b * b - c;
        if (disc > 0.0f) {
            float hit = -b - std::sqrt(disc);
            if (hit > 0.4f && hit < dist) dist = hit;
        }
        pc.push_back(dx * dist, dy * dist, dz * dist);
    }
    return pc;
}

// Scenario 6: Multi-scale extreme coordinates (+-400m sparse drone corridor)
static octomap::Pointcloud gen_extreme_multiscale(size_t n) {
    octomap::Pointcloud pc;
    pc.reserve(n);
    const float pi = 3.14159265358979323846f;
    const float golden = pi * (3.0f - std::sqrt(5.0f));
    for (size_t i = 0; i < n; ++i) {
        float t = (static_cast<float>(i) + 0.5f) / static_cast<float>(n);
        float dz = 1.0f - 2.0f * t;
        float rxy = std::sqrt(std::max(0.0f, 1.0f - dz * dz));
        float th = golden * static_cast<float>(i);
        float r = 10.0f + 50.0f * (0.5f + 0.5f * std::sin(th * 5.0f));
        pc.push_back(300.0f + rxy * std::cos(th) * r,
                     -250.0f + rxy * std::sin(th) * r,
                     80.0f + dz * 25.0f);
    }
    return pc;
}

// Scenario 11: Multi-pose 3D drone SLAM corridor (30 poses x 10k rays)
static void gen_drone_corridor_frame(size_t n, int frame, octomap::Pointcloud& pc, octomap::point3d& origin) {
    pc.clear();
    pc.reserve(n);
    float ox = frame * 2.0f;
    float oy = 3.0f * std::sin(frame * 0.25f);
    float oz = 1.5f + 0.5f * std::cos(frame * 0.2f);
    origin = octomap::point3d(ox, oy, oz);
    const float pi = 3.14159265358979323846f;
    const float golden = pi * (3.0f - std::sqrt(5.0f));
    for (size_t i = 0; i < n; ++i) {
        float t = (static_cast<float>(i) + 0.5f) / static_cast<float>(n);
        float dz = 1.0f - 2.0f * t;
        float rxy = std::sqrt(std::max(0.0f, 1.0f - dz * dz));
        float th = golden * static_cast<float>(i);
        float dx = rxy * std::cos(th), dy = rxy * std::sin(th);
        float dist = 18.0f;
        if (std::fabs(dx) > 1e-4f) dist = std::min(dist, 15.0f / std::fabs(dx));
        if (std::fabs(dy) > 1e-4f) dist = std::min(dist, 4.0f / std::fabs(dy));
        if (dz > 1e-4f) dist = std::min(dist, 2.5f / dz);
        else if (dz < -1e-4f) dist = std::min(dist, 1.5f / -dz);
        float arch = std::sin((ox + dx * dist) * 0.8f);
        if (arch > 0.85f) dist = std::min(dist, 3.0f + 4.0f * (1.0f - arch));
        dist = std::max(0.5f, dist);
        pc.push_back(ox + dx * dist, oy + dy * dist, oz + dz * dist);
    }
}

// Scenario 12: Full VGA 640x480 RGB-D depth camera frame (307,200 colored points)
static octomap::Pointcloud gen_vga_rgbd_640x480() {
    octomap::Pointcloud pc;
    pc.reserve(640 * 480);
    for (int v = 0; v < 480; ++v) {
        float ny = -(static_cast<float>(v) - 240.0f) / 525.0f;
        for (int u = 0; u < 640; ++u) {
            float nx = -(static_cast<float>(u) - 320.0f) / 525.0f;
            // Structured room: back wall at 4.2m, foreground object cluster + table
            float depth = 4.2f - 0.6f * std::fabs(nx) - 0.4f * std::fabs(ny);
            if (u > 180 && u < 440 && v > 220 && v < 420) {
                depth = 1.4f + 0.35f * std::sin(nx * 8.0f) * std::cos(ny * 8.0f);
            } else if (v >= 420) {
                depth = 0.8f + 2.0f * (480.0f - static_cast<float>(v)) / 60.0f;
            }
            pc.push_back(depth, nx * depth, ny * depth);
        }
    }
    return pc;
}

// Scenario 14: Adversarial single-cluster hotspot (100k rays all targeting a 0.5m cube)
static octomap::Pointcloud gen_hotspot_cluster(size_t n) {
    octomap::Pointcloud pc;
    pc.reserve(n);
    const float pi = 3.14159265358979323846f;
    const float golden = pi * (3.0f - std::sqrt(5.0f));
    for (size_t i = 0; i < n; ++i) {
        float u = (static_cast<float>(i) + 0.5f) / static_cast<float>(n);
        float th = golden * static_cast<float>(i);
        float x = 0.75f + 0.25f * std::cos(th * 3.0f) * u;
        float y = 0.25f * std::sin(th) * std::sqrt(u);
        float z = 0.25f * std::cos(th) * std::sqrt(1.0f - 0.5f * u);
        pc.push_back(x, y, z);
    }
    return pc;
}

int main() {
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "=== C++ OctoMap 1.10 Diverse Stress Benchmark (-O3) ===\n";

    // S1: Outdoor 131k LiDAR (res=0.10m, max_range=60m)
    {
        auto pc = gen_outdoor_lidar();
        size_t nodes = 0;
        double ms = median_ms(3, [&]() {
            auto& t = keep(new octomap::OcTree(0.10));
            t.insertPointCloud(pc, octomap::point3d(0, 0, 0), 60.0, false, false);
            nodes = t.size();
        });
        std::cout << "STRESS s1_outdoor_131k ms=" << ms << " nodes=" << nodes << "\n";
    }

    // S2: Tabletop 1cm manipulation (100k OcTree + 100k ColorOcTree)
    {
        auto pc = gen_tabletop_1cm(100000);
        size_t nodes = 0;
        double ms = median_ms(3, [&]() {
            auto& t = keep(new octomap::OcTree(0.01));
            t.insertPointCloud(pc, octomap::point3d(0.0f, 0.0f, 0.8f), 3.0, false, false);
            nodes = t.size();
        });
        std::cout << "STRESS s2_tabletop_1cm_100k ms=" << ms << " nodes=" << nodes << "\n";

        double ms_col = median_ms(3, [&]() {
            auto& ct = keep(new octomap::ColorOcTree(0.01));
            ct.insertPointCloud(pc, octomap::point3d(0.0f, 0.0f, 0.8f), 3.0, true, false);
            for (size_t i = 0; i < pc.size(); ++i) {
                ct.integrateNodeColor(pc[i].x(), pc[i].y(), pc[i].z(),
                                      static_cast<uint8_t>(i & 255),
                                      static_cast<uint8_t>((i * 5) & 255),
                                      static_cast<uint8_t>((i * 9) & 255));
            }
            ct.prune();
            ct.updateInnerOccupancy();
            nodes = ct.size();
        });
        std::cout << "STRESS s2_tabletop_1cm_color_100k ms=" << ms_col << " nodes=" << nodes << "\n";
    }

    // S3: Cluttered multi-room office (80k rays, res=0.05m)
    {
        auto pc = gen_cluttered_office(80000);
        size_t nodes = 0;
        double ms = median_ms(3, [&]() {
            auto& t = keep(new octomap::OcTree(0.05));
            t.insertPointCloud(pc, octomap::point3d(0, 0, 0), -1.0, false, false);
            nodes = t.size();
        });
        std::cout << "STRESS s3_cluttered_office_80k ms=" << ms << " nodes=" << nodes << "\n";
    }

    // S4: Dynamic obstacle stress (20 frames x 15k = 300k rays, res=0.05m)
    {
        std::vector<octomap::Pointcloud> frames;
        for (int f = 0; f < 20; ++f) frames.push_back(gen_dynamic_frame(15000, f));
        size_t nodes = 0;
        double ms = median_ms(3, [&]() {
            auto& t = keep(new octomap::OcTree(0.05));
            for (int f = 0; f < 20; ++f) {
                t.insertPointCloud(frames[f], octomap::point3d(0, 0, 0), -1.0, false, false);
            }
            nodes = t.size();
        });
        std::cout << "STRESS s4_dynamic_20x15k ms=" << ms << " nodes=" << nodes << "\n";
    }

    // S5: High range-cutoff truncation (max_range=4.0m on 80k office rays)
    {
        auto pc = gen_cluttered_office(80000);
        size_t nodes = 0;
        double ms = median_ms(3, [&]() {
            auto& t = keep(new octomap::OcTree(0.05));
            t.insertPointCloud(pc, octomap::point3d(0, 0, 0), 4.0, false, false);
            nodes = t.size();
        });
        std::cout << "STRESS s5_maxrange_cutoff_80k ms=" << ms << " nodes=" << nodes << "\n";
    }

    // S6: Extreme multi-scale coordinates (+-400m drone corridor, 40k rays, res=0.10m)
    {
        auto pc = gen_extreme_multiscale(40000);
        size_t nodes = 0;
        double ms = median_ms(3, [&]() {
            auto& t = keep(new octomap::OcTree(0.10));
            t.insertPointCloud(pc, octomap::point3d(300.0f, -250.0f, 80.0f), 60.0, false, false);
            nodes = t.size();
        });
        std::cout << "STRESS s6_extreme_coords_40k ms=" << ms << " nodes=" << nodes << "\n";
    }

    // S7, S8, S9 on real Freiburg geb079.bt
    {
        octomap::OcTree tree(0.08);
        tree.readBinary("verification/golden-master/fixtures/geb079.bt");

        // S7: 100,000 castRay (RL / simulation workload)
        std::vector<octomap::point3d> dirs;
        dirs.reserve(100000);
        const float pi = 3.14159265358979323846f;
        const float golden = pi * (3.0f - std::sqrt(5.0f));
        for (size_t i = 0; i < 100000; ++i) {
            float t = (static_cast<float>(i) + 0.5f) / 100000.0f;
            float z = 1.0f - 2.0f * t;
            float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
            float th = golden * static_cast<float>(i);
            dirs.emplace_back(r * std::cos(th), r * std::sin(th), z);
        }
        size_t hits = 0;
        double ms_cast = median_ms(3, [&]() {
            size_t h = 0;
            octomap::point3d end;
            octomap::point3d orig(0.0f, 0.0f, 1.0f);
            for (const auto& d : dirs) {
                if (tree.castRay(orig, d, end, true, 20.0)) h++;
            }
            hits = h;
        });
        std::cout << "STRESS s7_castray_100k ms=" << ms_cast << " hits=" << hits << "\n";

        // S8: 200 local 3m x 3m x 2m MoveIt/Nav2 BBX extractions across geb079.bt
        size_t total_bbx = 0;
        double ms_bbx = median_ms(5, [&]() {
            size_t count = 0;
            for (int w = 0; w < 200; ++w) {
                float cx = -4.0f + (w % 20) * 1.5f;
                float cy = -4.0f + (w / 20) * 1.0f;
                octomap::point3d bmin(cx - 1.5f, cy - 1.5f, 0.0f);
                octomap::point3d bmax(cx + 1.5f, cy + 1.5f, 2.0f);
                for (auto it = tree.begin_leafs_bbx(bmin, bmax); it != tree.end_leafs_bbx(); ++it) {
                    if (tree.isNodeOccupied(*it)) count++;
                }
            }
            total_bbx = count;
        });
        std::cout << "STRESS s8_bbx_200_windows ms=" << ms_bbx << " occ_leaves=" << total_bbx << "\n";

        // S9: 200,000 batch searches (100k in-map + 100k out-of-map)
        std::vector<octomap::point3d> queries;
        queries.reserve(200000);
        for (auto it = tree.begin_leafs(); it != tree.end_leafs() && queries.size() < 100000; ++it) {
            queries.push_back(it.getCoordinate());
        }
        for (size_t i = 0; i < 100000; ++i) {
            auto p = queries[i];
            queries.emplace_back(p.x() + 100.0f, p.y() + 100.0f, p.z() + 50.0f);
        }
        volatile size_t sh = 0;
        double ms_search = median_ms(5, [&]() {
            size_t h = 0;
            for (const auto& q : queries) {
                if (tree.search(q) != nullptr) h++;
            }
            sh = h;
        });
        std::cout << "STRESS s9_search_200k ms=" << ms_search << " hits=" << sh << "\n";
    }

    // S10: Dense 1cm tabletop with discretize=true (real-world depth-camera setting)
    {
        auto pc = gen_tabletop_1cm(100000);
        size_t nodes = 0;
        double ms = median_ms(3, [&]() {
            auto& t = keep(new octomap::OcTree(0.01));
            t.insertPointCloud(pc, octomap::point3d(0.0f, 0.0f, 0.8f), 3.0, false, true);
            nodes = t.size();
        });
        std::cout << "STRESS s10_tabletop_discretize_100k ms=" << ms << " nodes=" << nodes << "\n";
    }

    // S11: Multi-pose 3D drone SLAM tunnel (30 poses x 10k = 300k rays, res=0.10m)
    {
        std::vector<octomap::Pointcloud> frames(30);
        std::vector<octomap::point3d> origins(30);
        for (int f = 0; f < 30; ++f) gen_drone_corridor_frame(10000, f, frames[f], origins[f]);
        size_t nodes = 0;
        double ms = median_ms(3, [&]() {
            auto& t = keep(new octomap::OcTree(0.10));
            for (int f = 0; f < 30; ++f) {
                t.insertPointCloud(frames[f], origins[f], 20.0, false, false);
            }
            nodes = t.size();
        });
        std::cout << "STRESS s11_drone_slam_30x10k ms=" << ms << " nodes=" << nodes << "\n";
    }

    // S12: Full VGA 640x480 RGB-D frame (307,200 colored points, res=0.02m, ColorOcTree)
    {
        auto pc = gen_vga_rgbd_640x480();
        size_t nodes = 0;
        double ms = median_ms(3, [&]() {
            auto& ct = keep(new octomap::ColorOcTree(0.02));
            ct.insertPointCloud(pc, octomap::point3d(0, 0, 0), 5.0, true, false);
            for (size_t i = 0; i < pc.size(); ++i) {
                ct.integrateNodeColor(pc[i].x(), pc[i].y(), pc[i].z(),
                                      static_cast<uint8_t>(i & 255),
                                      static_cast<uint8_t>((i >> 3) & 255),
                                      static_cast<uint8_t>((i >> 6) & 255));
            }
            ct.prune();
            ct.updateInnerOccupancy();
            nodes = ct.size();
        });
        std::cout << "STRESS s12_vga_rgbd_307k_color ms=" << ms << " nodes=" << nodes << "\n";
    }

    // S13: Large-scale 16.6M-node outdoor LiDAR map — 25k castRay (ignore_unknown=true, 60m)
    {
        auto pc = gen_outdoor_lidar();
        octomap::OcTree t(0.10);
        t.insertPointCloud(pc, octomap::point3d(0, 0, 0), 60.0, false, false);
        std::vector<octomap::point3d> dirs;
        dirs.reserve(25000);
        const float pi = 3.14159265358979323846f;
        const float golden = pi * (3.0f - std::sqrt(5.0f));
        for (size_t i = 0; i < 25000; ++i) {
            float u = (static_cast<float>(i) + 0.5f) / 25000.0f;
            float z = 1.0f - 2.0f * u;
            float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
            float th = golden * static_cast<float>(i);
            dirs.emplace_back(r * std::cos(th), r * std::sin(th), z);
        }
        size_t hits = 0;
        double ms = median_ms(3, [&]() {
            size_t h = 0;
            octomap::point3d end;
            octomap::point3d orig(0.0f, 0.0f, 0.5f);
            for (const auto& d : dirs) {
                if (t.castRay(orig, d, end, true, 60.0)) h++;
            }
            hits = h;
        });
        std::cout << "STRESS s13_outdoor_castray_25k ms=" << ms << " hits=" << hits << "\n";
    }

    // S14: Adversarial single-cluster hotspot (100k rays targeting one 0.5m cube, res=0.02m)
    {
        auto pc = gen_hotspot_cluster(100000);
        size_t nodes = 0;
        double ms = median_ms(3, [&]() {
            auto& t = keep(new octomap::OcTree(0.02));
            t.insertPointCloud(pc, octomap::point3d(0, 0, 0), -1.0, false, false);
            nodes = t.size();
        });
        std::cout << "STRESS s14_hotspot_cluster_100k ms=" << ms << " nodes=" << nodes << "\n";
    }

    // S15: Full persistence + maintenance pipeline on 3.7M-node cluttered office map
    // (expand -> prune -> write .ot -> read .ot -> write .bt -> read .bt)
    {
        auto pc = gen_cluttered_office(80000);
        octomap::OcTree base(0.05);
        base.insertPointCloud(pc, octomap::point3d(0, 0, 0), -1.0, false, false);
        size_t final_nodes = 0;
        double ms = median_ms(3, [&]() {
            auto& t = keep(new octomap::OcTree(base));
            t.expand();
            t.prune();
            t.write("/tmp/octomap_stress_s15_cpp.ot");
            std::unique_ptr<octomap::AbstractOcTree> ot_loaded(
                octomap::AbstractOcTree::read("/tmp/octomap_stress_s15_cpp.ot"));
            t.writeBinary("/tmp/octomap_stress_s15_cpp.bt");
            auto& bt_loaded = keep(new octomap::OcTree(0.05));
            bt_loaded.readBinary("/tmp/octomap_stress_s15_cpp.bt");
            final_nodes = bt_loaded.size();
        });
        std::cout << "STRESS s15_maint_io_pipeline_3.7M ms=" << ms << " nodes=" << final_nodes << "\n";
    }

    return 0;
}
