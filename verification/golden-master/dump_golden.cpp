// Golden Master ground-truth generator and fair 1-core C++ benchmark harness
// linked directly against upstream OctoMap/octomap C++ 1.10.

#include <octomap/OcTree.h>
#include <octomap/ColorOcTree.h>
#include <octomap/ScanGraph.h>
#include <octomap/Pointcloud.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

// Deterministic xorshift64* PRNG shared between C++ Golden Master and Rust tests.
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        return x * 2685821657736338717ULL;
    }
    float next_f32(float lo, float hi) {
        double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + u * (hi - lo));
    }
};

// Exact same synthetic 3D LiDAR sweep used in `octomap-cli` and `benches/single_core_vs_cpp.rs`.
static octomap::Pointcloud generate_lidar_sweep(size_t num_points) {
    octomap::Pointcloud pc;
    pc.reserve(num_points);
    const float pi = 3.14159265358979323846f;
    const float golden = pi * (3.0f - std::sqrt(5.0f));

    for (size_t i = 0; i < num_points; ++i) {
        float t = (static_cast<float>(i) + 0.5f) / static_cast<float>(num_points);
        float z_dir = 1.0f - 2.0f * t;
        float r_xy = std::sqrt(std::max(0.0f, 1.0f - z_dir * z_dir));
        float theta = golden * static_cast<float>(i);
        float dx = r_xy * std::cos(theta);
        float dy = r_xy * std::sin(theta);
        float dz = z_dir;

        float dist = 15.0f;
        if (std::fabs(dx) > 1e-6f) dist = std::min(dist, 6.0f / std::fabs(dx));
        if (std::fabs(dy) > 1e-6f) dist = std::min(dist, 5.0f / std::fabs(dy));
        if (dz > 1e-6f) dist = std::min(dist, 2.5f / dz);
        else if (dz < -1e-6f) dist = std::min(dist, 1.5f / -dz);

        pc.push_back(dx * dist, dy * dist, dz * dist);
    }
    return pc;
}

static void dump_golden_fixtures(const std::string& out_dir, const std::string& fixtures_dir) {
    const double res = 0.05;
    octomap::OcTree ref_tree(res);

    // 1. Key quantization & depth adjustment golden vectors
    {
        std::ofstream f(out_dir + "/golden_keys.txt");
        f << std::setprecision(9);
        Rng rng(0x123456789ABCDEF0ULL);

        // Edge cases + 200 pseudorandom points
        std::vector<octomap::point3d> pts = {
            {0.0f, 0.0f, 0.0f},
            {-0.0001f, -0.05f, 0.05f},
            {0.025f, -0.025f, 0.075f},
            {12.345f, -67.89f, 100.001f},
            {-1000.0f, 1000.0f, -0.5f},
        };
        for (int i = 0; i < 200; ++i) {
            pts.emplace_back(rng.next_f32(-50.0f, 50.0f),
                             rng.next_f32(-50.0f, 50.0f),
                             rng.next_f32(-50.0f, 50.0f));
        }

        for (const auto& p : pts) {
            octomap::OcTreeKey k;
            bool ok = ref_tree.coordToKeyChecked(p, k);
            octomap::point3d center = ref_tree.keyToCoord(k);
            octomap::OcTreeKey k12 = ref_tree.adjustKeyAtDepth(k, 12);
            f << p.x() << " " << p.y() << " " << p.z() << " "
              << (ok ? 1 : 0) << " "
              << k[0] << " " << k[1] << " " << k[2] << " "
              << center.x() << " " << center.y() << " " << center.z() << " "
              << k12[0] << " " << k12[1] << " " << k12[2] << "\n";
        }
    }

    // 2. 3D DDA computeRayKeys golden vectors (200 diverse rays)
    {
        std::ofstream f(out_dir + "/golden_rays.txt");
        f << std::setprecision(9);
        Rng rng(0xDEADBEEFCAFEBABEULL);
        octomap::KeyRay ray;

        struct RayPair { octomap::point3d o, e; };
        std::vector<RayPair> rays = {
            {{0.025f, 0.025f, 0.025f}, {0.525f, 0.025f, 0.025f}},
            {{0.025f, 0.025f, 0.025f}, {0.03f, 0.03f, 0.03f}},
            {{0.0f, 0.0f, 0.0f}, {-2.0f, -3.0f, -1.0f}},
            {{1.23f, -4.56f, 0.78f}, {-3.21f, 6.54f, -0.87f}},
        };
        for (int i = 0; i < 200; ++i) {
            octomap::point3d o(rng.next_f32(-5.0f, 5.0f),
                               rng.next_f32(-5.0f, 5.0f),
                               rng.next_f32(-5.0f, 5.0f));
            octomap::point3d e(rng.next_f32(-10.0f, 10.0f),
                               rng.next_f32(-10.0f, 10.0f),
                               rng.next_f32(-10.0f, 10.0f));
            rays.push_back({o, e});
        }

        for (const auto& r : rays) {
            bool ok = ref_tree.computeRayKeys(r.o, r.e, ray);
            f << r.o.x() << " " << r.o.y() << " " << r.o.z() << " "
              << r.e.x() << " " << r.e.y() << " " << r.e.z() << " "
              << (ok ? 1 : 0) << " " << ray.size();
            for (auto it = ray.begin(); it != ray.end(); ++it) {
                f << " " << (*it)[0] << "," << (*it)[1] << "," << (*it)[2];
            }
            f << "\n";
        }
    }

    // 3. Synthetic multi-sweep point cloud -> golden_synthetic.bt
    {
        octomap::OcTree tree(0.05);
        auto sweep1 = generate_lidar_sweep(5000);
        // Persist exact raw f32 coordinates so Rust tests ingest bit-identical input points
        {
            std::ofstream pf(out_dir + "/golden_synthetic_points.bin", std::ios::binary);
            for (size_t i = 0; i < sweep1.size(); ++i) {
                float xyz[3] = {sweep1[i].x(), sweep1[i].y(), sweep1[i].z()};
                pf.write(reinterpret_cast<const char*>(xyz), sizeof(xyz));
            }
        }
        tree.insertPointCloud(sweep1, octomap::point3d(0.0f, 0.0f, 0.0f), -1.0, false, false);
        // Second sweep shifted by (0.3, -0.2, 0.1) to test repeated hit/miss accumulation & clamping
        tree.insertPointCloud(sweep1, octomap::point3d(0.3f, -0.2f, 0.1f), 5.0, false, false);

        std::cout << "[Golden Synthetic] pre-bt nodes=" << tree.size()
                  << " leaves=" << tree.getNumLeafNodes() << "\n";
        // Write full-probability .ot BEFORE binarizing to .bt
        tree.write(out_dir + "/golden_synthetic.ot");
        tree.writeBinary(out_dir + "/golden_synthetic.bt");
        std::cout << "[Golden Synthetic] post-bt nodes=" << tree.size()
                  << " leaves=" << tree.getNumLeafNodes() << "\n";
    }

    // 3b. ColorOcTree golden dump (setNodeColor, averageNodeColor, integrateNodeColor, prune, updateInnerOccupancy)
    {
        octomap::ColorOcTree ctree(0.05);
        // Create occupied & free regions with varied colors
        for (int ix = 0; ix < 6; ++ix) {
            for (int iy = 0; iy < 4; ++iy) {
                for (int iz = 0; iz < 4; ++iz) {
                    float x = (ix + 0.5f) * 0.05f;
                    float y = (iy + 0.5f) * 0.05f;
                    float z = (iz + 0.5f) * 0.05f;
                    bool occ = (ix < 4);
                    ctree.updateNode(octomap::point3d(x, y, z), occ, true);
                    if (occ) {
                        uint8_t r = static_cast<uint8_t>(20 + ix * 40);
                        uint8_t g = static_cast<uint8_t>(30 + iy * 50);
                        uint8_t b = static_cast<uint8_t>(40 + iz * 50);
                        ctree.setNodeColor(x, y, z, r, g, b);
                        // Exercise averageNodeColor & integrateNodeColor on subsets
                        if ((ix + iy + iz) % 2 == 0) {
                            ctree.averageNodeColor(x, y, z, 200, 100, 50);
                        }
                        if ((ix + iy) % 3 == 0) {
                            ctree.updateNode(octomap::point3d(x, y, z), true, true);
                            ctree.integrateNodeColor(x, y, z, 10, 220, 180);
                        }
                    }
                }
            }
        }
        ctree.prune();
        ctree.updateInnerOccupancy();
        ctree.write(out_dir + "/golden_color.ot");
        std::cout << "[Golden ColorOcTree] nodes=" << ctree.size()
                  << " leaves=" << ctree.getNumLeafNodes() << "\n";
    }

    // 4. Freiburg spherical_scan.graph -> golden_spherical.bt
    {
        std::string graph_path = fixtures_dir + "/spherical_scan.graph";
        octomap::ScanGraph graph;
        if (graph.readBinary(graph_path)) {
            octomap::OcTree tree(0.05);
            auto t0 = Clock::now();
            for (auto it = graph.begin(); it != graph.end(); ++it) {
                tree.insertPointCloud(**it, -1.0, false, false);
            }
            auto t1 = Clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            tree.writeBinary(out_dir + "/golden_spherical.bt");
            std::cout << "[Golden Spherical] scans=" << graph.size()
                      << " nodes=" << tree.size()
                      << " leaves=" << tree.getNumLeafNodes()
                      << " time_ms=" << std::fixed << std::setprecision(2) << ms
                      << " mem_bytes=" << tree.memoryUsage() << "\n";
        }
    }

    // 5. Inspect geb079.bt ground truth
    {
        std::string bt_path = fixtures_dir + "/geb079.bt";
        octomap::OcTree tree(0.1);
        if (tree.readBinary(bt_path)) {
            size_t occ = 0, free_c = 0;
            for (auto it = tree.begin_leafs(); it != tree.end_leafs(); ++it) {
                if (tree.isNodeOccupied(*it)) occ++;
                else free_c++;
            }
            std::cout << "[Golden geb079.bt] res=" << tree.getResolution()
                      << " nodes=" << tree.size()
                      << " leaves=" << tree.getNumLeafNodes()
                      << " occupied=" << occ << " free=" << free_c
                      << " mem_bytes=" << tree.memoryUsage() << "\n";
        }
    }
}

static void run_cpp_benchmark(const std::string& fixtures_dir) {
    std::cout << "=== Upstream C++ OctoMap 1.10 Single-Core Benchmark ===\n";

    // 1. Point cloud insertion (10k, 50k, 100k rays at res = 0.05m)
    for (size_t n : {10000UL, 50000UL, 100000UL}) {
        auto pc = generate_lidar_sweep(n);
        std::vector<double> times_ms;
        size_t final_nodes = 0, final_leaves = 0, mem_bytes = 0;
        const int iters = (n <= 50000) ? 5 : 3;

        for (int it = 0; it < iters; ++it) {
            octomap::OcTree tree(0.05);
            auto t0 = Clock::now();
            tree.insertPointCloud(pc, octomap::point3d(0.0f, 0.0f, 0.0f), -1.0, false, false);
            auto t1 = Clock::now();
            times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            final_nodes = tree.size();
            final_leaves = tree.getNumLeafNodes();
            mem_bytes = tree.memoryUsage();
        }
        std::sort(times_ms.begin(), times_ms.end());
        double median_ms = times_ms[times_ms.size() / 2];
        std::cout << "insert_point_cloud(" << n << "): median=" << std::fixed << std::setprecision(2)
                  << median_ms << " ms (" << std::setprecision(0)
                  << (static_cast<double>(n) / (median_ms / 1000.0)) << " rays/s) "
                  << "nodes=" << final_nodes << " leaves=" << final_leaves
                  << " mem=" << std::setprecision(2) << (mem_bytes / (1024.0 * 1024.0)) << " MiB\n";
    }

    // 2. 10k DDA computeRayKeys
    {
        auto pc = generate_lidar_sweep(10000);
        octomap::OcTree tree(0.05);
        octomap::KeyRay ray;
        auto t0 = Clock::now();
        size_t total = 0;
        for (int r = 0; r < 10; ++r) {
            for (size_t i = 0; i < pc.size(); ++i) {
                tree.computeRayKeys(octomap::point3d(0.0f, 0.0f, 0.0f), pc[i], ray);
                total += ray.size();
            }
        }
        auto t1 = Clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 10.0;
        std::cout << "dda_10k_rays: " << std::fixed << std::setprecision(2) << ms
                  << " ms (total_keys=" << (total / 10) << ")\n";
    }

    // 3. geb079.bt parse + 10k searches
    {
        std::string bt_path = fixtures_dir + "/geb079.bt";
        octomap::OcTree tree(0.1);
        auto t0 = Clock::now();
        bool ok = tree.readBinary(bt_path);
        auto t1 = Clock::now();
        if (ok) {
            double parse_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::vector<octomap::point3d> queries;
            queries.reserve(10000);
            for (auto it = tree.begin_leafs(); it != tree.end_leafs() && queries.size() < 10000; ++it) {
                queries.push_back(it.getCoordinate());
            }
            auto s0 = Clock::now();
            size_t hits = 0;
            for (int r = 0; r < 100; ++r) {
                for (const auto& q : queries) {
                    if (tree.search(q) != nullptr) hits++;
                }
            }
            auto s1 = Clock::now();
            double search_ms = std::chrono::duration<double, std::milli>(s1 - s0).count() / 100.0;
            std::cout << "geb079.bt parse=" << std::fixed << std::setprecision(2) << parse_ms
                      << " ms, search_10k=" << std::setprecision(3) << search_ms
                      << " ms (hits=" << (hits / 100) << ")\n";
        }
    }
}

int main(int argc, char** argv) {
    std::string mode = (argc > 1) ? argv[1] : "--dump";
    std::string out_dir = (argc > 2) ? argv[2] : "verification/golden-master/build";
    std::string fixtures_dir = (argc > 3) ? argv[3] : "verification/golden-master/fixtures";

    if (mode == "--bench") {
        run_cpp_benchmark(fixtures_dir);
    } else {
        dump_golden_fixtures(out_dir, fixtures_dir);
    }
    return 0;
}
