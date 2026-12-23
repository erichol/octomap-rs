// Strictly fair 1-core vs 1-core head-to-head benchmark comparing:
//   1. Upstream C++ OctoMap 1.10 (1-core, discretize=true & discretize=false)
//   2. Upstream C++ Bonxai 2023 ProbabilisticMap (1-core, RayMode::Exact — endpoint-deduped)
// on REAL Freiburg 3D laser scans (`scan.dat` 88,206 pts, `spherical_scan.graph`)
// and synthetic robotics stress scenes.

#include <octomap/OcTree.h>
#include <bonxai_map/probabilistic_map.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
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

struct Pt { float x, y, z; };

static std::vector<Pt> load_xyz_file(const std::string& path) {
    std::ifstream f(path);
    std::vector<Pt> pts;
    float x, y, z;
    while (f >> x >> y >> z) {
        pts.push_back({x, y, z});
    }
    return pts;
}

static std::vector<Pt> gen_outdoor_lidar() {
    std::vector<Pt> pts;
    pts.reserve(131072);
    const float pi = 3.14159265358979323846f;
    for (int ring = 0; ring < 128; ++ring) {
        float elev = (-22.5f + 45.0f * (ring / 127.0f)) * (pi / 180.0f);
        float ce = std::cos(elev), se = std::sin(elev);
        for (int az = 0; az < 1024; ++az) {
            float yaw = (2.0f * pi) * (az / 1024.0f);
            float dx = ce * std::cos(yaw), dy = ce * std::sin(yaw), dz = se;
            float dist = 75.0f;
            if (dz < -1e-4f) dist = std::min(dist, -1.8f / dz);
            if (std::fabs(dy) > 1e-4f) dist = std::min(dist, 18.0f / std::fabs(dy));
            float modx = std::fabs(std::sin(yaw * 6.0f));
            if (modx > 0.85f && std::fabs(dz) < 0.15f) dist = std::min(dist, 12.0f + 15.0f * (1.0f - modx));
            dist = std::max(1.0f, dist);
            pts.push_back({dx * dist, dy * dist, dz * dist});
        }
    }
    return pts;
}

static std::vector<Pt> gen_tabletop(size_t n) {
    std::vector<Pt> pts;
    pts.reserve(n);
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
        pts.push_back({x, y, z});
    }
    return pts;
}

static std::vector<Pt> gen_cluttered_office(size_t n) {
    std::vector<Pt> pts;
    pts.reserve(n);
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
        if (dx > 0.1f && std::fabs(dy / dx) > 0.3f) dist = std::min(dist, 4.0f / dx);
        if (dy < -0.1f && std::fabs(dx / dy) < 0.6f) dist = std::min(dist, -3.5f / dy);
        float clutter = std::sin(th * 11.0f) * std::cos(dz * 9.0f);
        if (clutter > 0.6f) dist = std::min(dist, 1.5f + 3.0f * (1.0f - clutter));
        dist = std::max(0.3f, dist);
        pts.push_back({dx * dist, dy * dist, dz * dist});
    }
    return pts;
}

static void bench_dataset(
    const std::string& name,
    const std::vector<Pt>& pts,
    Pt orig,
    double res,
    double max_range)
{
    octomap::Pointcloud opc;
    opc.reserve(pts.size());
    std::vector<Eigen::Vector3d> bpc;
    bpc.reserve(pts.size());
    for (const auto& p : pts) {
        opc.push_back(p.x, p.y, p.z);
        bpc.emplace_back(p.x, p.y, p.z);
    }
    octomap::point3d o_orig(orig.x, orig.y, orig.z);
    Eigen::Vector3d b_orig(orig.x, orig.y, orig.z);
    double b_max = (max_range > 0.0) ? max_range : 1e6;

    double octo_d_false = median_ms(3, [&]() {
        auto& t = keep(new octomap::OcTree(res));
        t.insertPointCloud(opc, o_orig, max_range, false, false);
    });
    double octo_d_true = median_ms(3, [&]() {
        auto& t = keep(new octomap::OcTree(res));
        t.insertPointCloud(opc, o_orig, max_range, false, true);
    });
    double bonxai_exact = median_ms(3, [&]() {
        auto& bm = keep(new Bonxai::ProbabilisticMap(res));
        auto opts = bm.options();
        opts.ray_mode = Bonxai::ProbabilisticMap::Options::RayMode::Exact;
        bm.setOptions(opts);
        bm.insertPointCloud(bpc, b_orig, b_max);
    });
    double bonxai_approx = median_ms(3, [&]() {
        auto& bm = keep(new Bonxai::ProbabilisticMap(res));
        auto opts = bm.options();
        opts.ray_mode = Bonxai::ProbabilisticMap::Options::RayMode::Approximate;
        bm.setOptions(opts);
        bm.insertPointCloud(bpc, b_orig, b_max);
    });

    // Also measure 200k occupancy queries on the built map!
    octomap::OcTree ot(res);
    ot.insertPointCloud(opc, o_orig, max_range, false, true);
    Bonxai::ProbabilisticMap bm(res);
    bm.insertPointCloud(bpc, b_orig, b_max);
    const size_t nq = 200000;
    std::vector<Pt> qs;
    qs.reserve(nq);
    for (size_t i = 0; i < nq; ++i) {
        const auto& p = pts[i % pts.size()];
        if (i < nq / 2) qs.push_back(p);
        else qs.push_back({p.x + 100.0f, p.y + 100.0f, p.z + 50.0f});
    }
    volatile size_t sink = 0;
    double octo_q = median_ms(5, [&]() {
        size_t h = 0;
        for (const auto& q : qs) {
            auto* n = ot.search(q.x, q.y, q.z);
            if (n && ot.isNodeOccupied(n)) h++;
        }
        sink = h;
    });
    double bonxai_q = median_ms(5, [&]() {
        size_t h = 0;
        const auto& grid = bm.grid();
        for (const auto& q : qs) {
            auto c = grid.posToCoord(q.x, q.y, q.z);
            if (bm.isOccupied(c)) h++;
        }
        sink = h;
    });

    std::cout << "COMPARE " << name
              << " pts=" << pts.size()
              << " octomap_1c_dfalse=" << octo_d_false
              << " octomap_1c_dtrue=" << octo_d_true
              << " bonxai_1c_exact=" << bonxai_exact
              << " bonxai_1c_approx=" << bonxai_approx
              << " octomap_q200k=" << octo_q
              << " bonxai_q200k=" << bonxai_q
              << " octo_mem_mib=" << (ot.memoryUsage() / (1024.0 * 1024.0))
              << " bonxai_mem_mib=" << (bm.grid().memUsage() / (1024.0 * 1024.0))
              << " sink=" << sink << "\n";
}

int main() {
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "=== C++ OctoMap 1.10 vs C++ Bonxai (1-core vs 1-core, -O3) ===\n";

    auto freiburg = load_xyz_file("/tmp/freiburg_scan.dat");
    bench_dataset("freiburg_scan_0.05m", freiburg, {0, 0, 0}, 0.05, -1.0);
    bench_dataset("freiburg_scan_0.02m", freiburg, {0, 0, 0}, 0.02, -1.0);
    bench_dataset("outdoor_131k_0.10m", gen_outdoor_lidar(), {0, 0, 0}, 0.10, 60.0);
    bench_dataset("office_80k_0.05m", gen_cluttered_office(80000), {0, 0, 0}, 0.05, -1.0);
    bench_dataset("tabletop_100k_0.01m", gen_tabletop(100000), {0, 0, 0.8f}, 0.01, 3.0);
    return 0;
}
