// One workload per process, for OS peak-RSS measurement by `benchmarks/python/bench_memory.py`.
// Mirrors `benchmarks/rust/bench_memory.rs` exactly (same scenes, same parameters).
//
//   bench_memory freiburg_2cm | decay | esdf | castray

#include <octomap/OcTree.h>
#include <octomap/OcTreeStamped.h>
#include <dynamicEDT3D/dynamicEDTOctomap.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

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

int main(int argc, char** argv) {
    const std::string w = argc > 1 ? argv[1] : "";
    if (w == "freiburg_2cm") {
        octomap::Pointcloud pc;
        std::ifstream f("/tmp/freiburg_scan.dat");
        float x, y, z;
        while (f >> x >> y >> z) pc.push_back(x, y, z);
        octomap::OcTree t(0.02);
        t.insertPointCloud(pc, octomap::point3d(0, 0, 0), -1.0, false, false);
        std::cout << "nodes=" << t.size() << "\n";
    } else if (w == "decay") {
        auto pc = gen_office(50000);
        octomap::OcTreeStamped st(0.05);
        st.insertPointCloud(pc, octomap::point3d(0, 0, 0), 10.0, false, false);
        for (auto it = st.begin_leafs(), end = st.end_leafs(); it != end; ++it) it->setTimestamp(100);
        st.degradeOutdatedNodes(10);
        st.prune();
        std::cout << "nodes=" << st.size() << "\n";
    } else if (w == "esdf") {
        auto pc = gen_office(60000);
        octomap::OcTree office(0.05);
        office.insertPointCloud(pc, octomap::point3d(0, 0, 0), -1.0, false, false);
        DynamicEDTOctomap distmap(2.5f, &office, octomap::point3d(-6, -6, -1.5f), octomap::point3d(6, 6, 2.5f), false);
        distmap.update();
        std::cout << "nodes=" << office.size() << " d=" << distmap.getDistance(octomap::point3d(0, 0, 0.5f)) << "\n";
    } else if (w == "castray") {
        octomap::OcTree tree(0.08);
        tree.readBinary("verification/golden-master/fixtures/geb079.bt");
        // Same data as the Rust runner: all ray directions in, all hit points out.
        const float pi = 3.14159265358979323846f;
        const float golden = pi * (3.0f - std::sqrt(5.0f));
        std::vector<octomap::point3d> dirs;
        dirs.reserve(100000);
        for (size_t i = 0; i < 100000; ++i) {
            float t = (static_cast<float>(i) + 0.5f) / 100000.0f;
            float z = 1.0f - 2.0f * t;
            float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
            float th = golden * static_cast<float>(i);
            dirs.emplace_back(r * std::cos(th), r * std::sin(th), z);
        }
        std::vector<octomap::point3d> ends(dirs.size());
        std::vector<bool> hit(dirs.size());
        const octomap::point3d orig(0.0f, 0.0f, 1.0f);
        for (size_t i = 0; i < dirs.size(); ++i) hit[i] = tree.castRay(orig, dirs[i], ends[i], true, 20.0);
        size_t hits = std::count(hit.begin(), hit.end(), true);
        std::cout << "hits=" << hits << "\n";
    } else {
        std::cerr << "usage: bench_memory freiburg_2cm|decay|esdf|castray\n";
        return 1;
    }
    return 0;
}
