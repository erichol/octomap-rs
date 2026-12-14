// Comprehensive apples-to-apples benchmark suite for upstream C++ OctoMap 1.10.
// Matches `examples/bench_all.rs` input-for-input and operation-for-operation.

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
#include <sstream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static octomap::Pointcloud generate_lidar_sweep(size_t num_points, float ox = 0.0f, float oy = 0.0f, float oz = 0.0f) {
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

        // Room bounds [-6, 6] x [-5, 5] x [-1.5, 2.5]
        float dist = 15.0f;
        if (dx > 1e-6f) dist = std::min(dist, (6.0f - ox) / dx);
        else if (dx < -1e-6f) dist = std::min(dist, (-6.0f - ox) / dx);
        if (dy > 1e-6f) dist = std::min(dist, (5.0f - oy) / dy);
        else if (dy < -1e-6f) dist = std::min(dist, (-5.0f - oy) / dy);
        if (dz > 1e-6f) dist = std::min(dist, (2.5f - oz) / dz);
        else if (dz < -1e-6f) dist = std::min(dist, (-1.5f - oz) / dz);

        dist = std::max(0.2f, dist);
        pc.push_back(ox + dx * dist, oy + dy * dist, oz + dz * dist);
    }
    return pc;
}

template <typename Fn>
static double median_ms(int iters, Fn&& fn) {
    std::vector<double> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        auto t0 = Clock::now();
        fn();
        times.push_back(ms_since(t0));
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

static void run_rss_mode(const std::string& mode) {
    if (mode == "--rss-100k") {
        auto pc = generate_lidar_sweep(100000);
        octomap::OcTree tree(0.05);
        auto t0 = Clock::now();
        tree.insertPointCloud(pc, octomap::point3d(0, 0, 0), -1.0, false, false);
        std::cout << "rss_100k_ms=" << std::fixed << std::setprecision(2) << ms_since(t0)
                  << " nodes=" << tree.size() << " reported_mib="
                  << (tree.memoryUsage() / (1024.0 * 1024.0)) << "\n";
    } else if (mode == "--rss-slam") {
        octomap::OcTree tree(0.05);
        std::vector<octomap::Pointcloud> scans;
        std::vector<octomap::point3d> origins;
        for (int s = 0; s < 10; ++s) {
            float ox = -2.25f + s * 0.5f;
            float oy = std::sin(s * 0.4f) * 1.0f;
            float oz = 0.0f;
            origins.emplace_back(ox, oy, oz);
            scans.push_back(generate_lidar_sweep(20000, ox, oy, oz));
        }
        auto t0 = Clock::now();
        for (int s = 0; s < 10; ++s) {
            tree.insertPointCloud(scans[s], origins[s], 8.0, false, false);
        }
        std::cout << "rss_slam_ms=" << std::fixed << std::setprecision(2) << ms_since(t0)
                  << " nodes=" << tree.size() << " reported_mib="
                  << (tree.memoryUsage() / (1024.0 * 1024.0)) << "\n";
    } else if (mode == "--rss-color") {
        auto pc = generate_lidar_sweep(50000);
        octomap::ColorOcTree ctree(0.05);
        auto t0 = Clock::now();
        ctree.insertPointCloud(pc, octomap::point3d(0, 0, 0), -1.0, true, false);
        for (size_t i = 0; i < pc.size(); ++i) {
            ctree.integrateNodeColor(pc[i].x(), pc[i].y(), pc[i].z(),
                                     static_cast<uint8_t>(i & 255),
                                     static_cast<uint8_t>((i * 3) & 255),
                                     static_cast<uint8_t>((i * 7) & 255));
        }
        ctree.prune();
        ctree.updateInnerOccupancy();
        std::cout << "rss_color_ms=" << std::fixed << std::setprecision(2) << ms_since(t0)
                  << " nodes=" << ctree.size() << " reported_mib="
                  << (ctree.memoryUsage() / (1024.0 * 1024.0)) << "\n";
    } else if (mode == "--rss-geb079") {
        octomap::OcTree tree(0.08);
        auto t0 = Clock::now();
        tree.readBinary("golden-master/fixtures/geb079.bt");
        std::cout << "rss_geb079_ms=" << std::fixed << std::setprecision(2) << ms_since(t0)
                  << " nodes=" << tree.size() << " reported_mib="
                  << (tree.memoryUsage() / (1024.0 * 1024.0)) << "\n";
    }
}

int main(int argc, char** argv) {
    if (argc > 1) {
        run_rss_mode(argv[1]);
        return 0;
    }

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "=== C++ OctoMap 1.10 Full Benchmark Suite (-O3) ===\n";

    // 1. Single-sweep point cloud insertion (10k, 50k, 100k, 250k)
    for (size_t n : {10000UL, 50000UL, 100000UL, 250000UL}) {
        auto pc = generate_lidar_sweep(n);
        int iters = (n <= 50000) ? 5 : 3;
        size_t nodes = 0, leaves = 0, mem = 0;
        double med = median_ms(iters, [&]() {
            octomap::OcTree tree(0.05);
            tree.insertPointCloud(pc, octomap::point3d(0, 0, 0), -1.0, false, false);
            nodes = tree.size();
            leaves = tree.getNumLeafNodes();
            mem = tree.memoryUsage();
        });
        std::cout << "BENCH insert_pc_" << n << " ms=" << med
                  << " rays_s=" << (static_cast<double>(n) / (med / 1000.0))
                  << " nodes=" << nodes << " leaves=" << leaves
                  << " mem_mib=" << (mem / (1024.0 * 1024.0)) << "\n";
    }

    // 2. Multi-sweep SLAM trajectory (10 x 20k rays = 200k rays, moving sensor)
    {
        std::vector<octomap::Pointcloud> scans;
        std::vector<octomap::point3d> origins;
        for (int s = 0; s < 10; ++s) {
            float ox = -2.25f + s * 0.5f;
            float oy = std::sin(s * 0.4f) * 1.0f;
            float oz = 0.0f;
            origins.emplace_back(ox, oy, oz);
            scans.push_back(generate_lidar_sweep(20000, ox, oy, oz));
        }
        size_t nodes = 0, leaves = 0, mem = 0;
        double med = median_ms(3, [&]() {
            octomap::OcTree tree(0.05);
            for (int s = 0; s < 10; ++s) {
                tree.insertPointCloud(scans[s], origins[s], 8.0, false, false);
            }
            nodes = tree.size();
            leaves = tree.getNumLeafNodes();
            mem = tree.memoryUsage();
        });
        std::cout << "BENCH slam_10x20k ms=" << med
                  << " rays_s=" << (200000.0 / (med / 1000.0))
                  << " nodes=" << nodes << " leaves=" << leaves
                  << " mem_mib=" << (mem / (1024.0 * 1024.0)) << "\n";
    }

    // 3. Freiburg spherical_scan.graph
    {
        octomap::ScanGraph graph;
        graph.readBinary("golden-master/fixtures/spherical_scan.graph");
        size_t nodes = 0, leaves = 0;
        double med = median_ms(5, [&]() {
            octomap::OcTree tree(0.05);
            for (auto it = graph.begin(); it != graph.end(); ++it) {
                tree.insertPointCloud(**it, -1.0, false, false);
            }
            nodes = tree.size();
            leaves = tree.getNumLeafNodes();
        });
        std::cout << "BENCH spherical_graph ms=" << med
                  << " nodes=" << nodes << " leaves=" << leaves << "\n";
    }

    // 4. ColorOcTree 50k RGB-D insertion + color integration + prune + updateInnerOccupancy
    {
        auto pc = generate_lidar_sweep(50000);
        size_t nodes = 0, leaves = 0, mem = 0;
        std::string color_ot_buf;
        double med = median_ms(3, [&]() {
            octomap::ColorOcTree ctree(0.05);
            ctree.insertPointCloud(pc, octomap::point3d(0, 0, 0), -1.0, true, false);
            for (size_t i = 0; i < pc.size(); ++i) {
                ctree.integrateNodeColor(pc[i].x(), pc[i].y(), pc[i].z(),
                                         static_cast<uint8_t>(i & 255),
                                         static_cast<uint8_t>((i * 3) & 255),
                                         static_cast<uint8_t>((i * 7) & 255));
            }
            ctree.prune();
            ctree.updateInnerOccupancy();
            nodes = ctree.size();
            leaves = ctree.getNumLeafNodes();
            mem = ctree.memoryUsage();
            if (color_ot_buf.empty()) {
                std::ostringstream oss(std::ios::binary);
                ctree.write(oss);
                color_ot_buf = oss.str();
            }
        });
        std::cout << "BENCH color_50k ms=" << med
                  << " rays_s=" << (50000.0 / (med / 1000.0))
                  << " nodes=" << nodes << " leaves=" << leaves
                  << " mem_mib=" << (mem / (1024.0 * 1024.0)) << "\n";

        // ColorOcTree .ot write & read
        double med_read = median_ms(5, [&]() {
            std::istringstream iss(color_ot_buf, std::ios::binary);
            auto* ptr = octomap::AbstractOcTree::read(iss);
            delete ptr;
        });
        std::cout << "BENCH color_ot_read ms=" << med_read
                  << " bytes=" << color_ot_buf.size() << "\n";
    }

    // 5. 3D DDA 50k rays
    {
        auto pc = generate_lidar_sweep(50000);
        octomap::OcTree tree(0.05);
        octomap::KeyRay ray;
        size_t total_keys = 0;
        double med = median_ms(5, [&]() {
            size_t t = 0;
            for (size_t i = 0; i < pc.size(); ++i) {
                tree.computeRayKeys(octomap::point3d(0, 0, 0), pc[i], ray);
                t += ray.size();
            }
            total_keys = t;
        });
        std::cout << "BENCH dda_50k ms=" << med << " keys=" << total_keys << "\n";
    }

    // 6. geb079.bt: parse, write, 100k search (hits + misses), 5k castRay, expand + prune
    {
        std::ifstream ifs("golden-master/fixtures/geb079.bt", std::ios::binary);
        std::string bt_bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

        double med_bt_read = median_ms(7, [&]() {
            octomap::OcTree tree(0.08);
            std::istringstream iss(bt_bytes, std::ios::binary);
            tree.readBinary(iss);
        });

        octomap::OcTree tree(0.08);
        {
            std::istringstream iss(bt_bytes, std::ios::binary);
            tree.readBinary(iss);
        }

        size_t bt_out_size = 0;
        double med_bt_write = median_ms(7, [&]() {
            std::ostringstream oss(std::ios::binary);
            tree.writeBinaryConst(oss);
            bt_out_size = oss.str().size();
        });

        std::cout << "BENCH geb079_bt_read ms=" << med_bt_read << " bytes=" << bt_bytes.size() << "\n";
        std::cout << "BENCH geb079_bt_write ms=" << med_bt_write << " bytes=" << bt_out_size << "\n";

        // 100k search queries (50k existing leaf centers + 50k shifted/miss queries)
        std::vector<octomap::point3d> queries;
        queries.reserve(100000);
        for (auto it = tree.begin_leafs(); it != tree.end_leafs() && queries.size() < 50000; ++it) {
            queries.push_back(it.getCoordinate());
        }
        for (size_t i = 0; i < 50000; ++i) {
            auto p = queries[i];
            queries.emplace_back(p.x() + 100.0f, p.y() + 100.0f, p.z() + 50.0f);
        }

        volatile size_t sink = 0;
        double med_search = median_ms(9, [&]() {
            size_t hits = 0;
            for (const auto& q : queries) {
                if (tree.search(q) != nullptr) hits++;
            }
            sink = hits;
        });
        std::cout << "BENCH geb079_search_100k ms=" << med_search << " hits=" << sink << "\n";

        // 5,000 castRay from free space along Fibonacci directions
        std::vector<octomap::point3d> dirs;
        dirs.reserve(5000);
        const float pi = 3.14159265358979323846f;
        const float golden = pi * (3.0f - std::sqrt(5.0f));
        for (size_t i = 0; i < 5000; ++i) {
            float t = (static_cast<float>(i) + 0.5f) / 5000.0f;
            float z = 1.0f - 2.0f * t;
            float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
            float th = golden * static_cast<float>(i);
            dirs.emplace_back(r * std::cos(th), r * std::sin(th), z);
        }
        octomap::point3d ray_origin(0.0f, 0.0f, 1.0f);
        size_t ray_hits = 0;
        double med_cast = median_ms(5, [&]() {
            size_t h = 0;
            octomap::point3d end;
            for (const auto& d : dirs) {
                if (tree.castRay(ray_origin, d, end, true, 20.0)) h++;
            }
            ray_hits = h;
        });
        std::cout << "BENCH geb079_castray_5k ms=" << med_cast << " hits=" << ray_hits << "\n";

        // expand() + prune() on geb079
        size_t expanded_nodes = 0, pruned_nodes = 0;
        double med_expand = 0.0, med_prune = 0.0;
        {
            std::vector<double> t_exp, t_prn;
            for (int r = 0; r < 5; ++r) {
                octomap::OcTree copy(tree);
                auto e0 = Clock::now();
                copy.expand();
                t_exp.push_back(ms_since(e0));
                expanded_nodes = copy.size();

                auto p0 = Clock::now();
                copy.prune();
                t_prn.push_back(ms_since(p0));
                pruned_nodes = copy.size();
            }
            std::sort(t_exp.begin(), t_exp.end());
            std::sort(t_prn.begin(), t_prn.end());
            med_expand = t_exp[2];
            med_prune = t_prn[2];
        }
        std::cout << "BENCH geb079_expand ms=" << med_expand << " nodes=" << expanded_nodes << "\n";
        std::cout << "BENCH geb079_prune ms=" << med_prune << " nodes=" << pruned_nodes << "\n";
    }

    // 7. Full-probability .ot read & write on 1,003,007-node golden_synthetic.ot
    {
        std::ifstream ifs("golden-master/build/golden_synthetic.ot", std::ios::binary);
        if (ifs.good()) {
            std::string ot_bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            double med_ot_read = median_ms(5, [&]() {
                std::istringstream iss(ot_bytes, std::ios::binary);
                auto* ptr = octomap::AbstractOcTree::read(iss);
                delete ptr;
            });
            std::istringstream iss(ot_bytes, std::ios::binary);
            auto* tree = octomap::AbstractOcTree::read(iss);
            size_t out_bytes = 0;
            double med_ot_write = median_ms(5, [&]() {
                std::ostringstream oss(std::ios::binary);
                tree->write(oss);
                out_bytes = oss.str().size();
            });
            delete tree;
            std::cout << "BENCH synthetic_ot_read ms=" << med_ot_read << " bytes=" << ot_bytes.size() << "\n";
            std::cout << "BENCH synthetic_ot_write ms=" << med_ot_write << " bytes=" << out_bytes << "\n";
        }
    }

    return 0;
}
