// Checks `octomap_rs_convert.hpp` against upstream OctoMap 1.10 in both directions.
#undef NDEBUG
#include "octomap_rs_convert.hpp"

#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <sstream>

namespace rs = octomap_rs::compat;

// Same pattern as MoveIt's OccMapTree: a library class built on octomap::OcTree.
struct LibraryTree : octomap::OcTree {
    using octomap::OcTree::OcTree;
};
static std::size_t libraryFunction(const octomap::OcTree& tree) { return tree.size(); }

static std::string dataOf(const octomap::OcTree& t) {
    std::ostringstream s(std::ios::binary);
    if (t.size() > 0) t.writeData(s);
    return s.str();
}
static std::string dataOf(const rs::OcTree& t) {
    const auto b = t.toRosMsgFull();
    return std::string(b.begin(), b.end());
}

template <typename Cloud>
static Cloud scan(int n, float radius) {
    Cloud c;
    for (int i = 0; i < n; ++i) {
        const float a = static_cast<float>(i) * 0.37f;
        c.push_back(radius * std::cos(a), radius * std::sin(a), 2.0f * std::sin(static_cast<float>(i) * 0.011f));
    }
    return c;
}

int main() {
    // Empty maps
    assert(rs::toOctomap(rs::OcTree(0.1))->size() == 0);
    assert(rs::fromOctomap(octomap::OcTree(0.1)).size() == 0);

    rs::OcTree fast(0.05);
    octomap::OcTree ref(0.05);
    fast.setProbHit(0.8);
    ref.setProbHit(0.8);
    fast.insertPointCloud(scan<rs::Pointcloud>(20000, 6.0f), rs::point3d(0, 0, 0));
    ref.insertPointCloud(scan<octomap::Pointcloud>(20000, 6.0f), octomap::point3d(0, 0, 0));

    // octomap-rs -> OctoMap, usable by code that needs the original type
    const auto t0 = std::chrono::steady_clock::now();
    auto converted = rs::toOctomap(fast);
    const auto t1 = std::chrono::steady_clock::now();
    assert(*converted == ref);
    assert(dataOf(*converted) == dataOf(ref));
    assert(libraryFunction(*converted) == ref.size());

    LibraryTree derived(0.2);
    derived.updateNode(octomap::point3d(1, 1, 1), true);  // old contents are replaced
    rs::toOctomap(fast, derived);
    assert(derived.getResolution() == 0.05 && dataOf(derived) == dataOf(ref));

    // OctoMap -> octomap-rs
    const auto t2 = std::chrono::steady_clock::now();
    rs::OcTree back = rs::fromOctomap(ref);
    const auto t3 = std::chrono::steady_clock::now();
    assert(back.getResolution() == 0.05 && dataOf(back) == dataOf(ref));

    // Converted maps, including the sensor model, keep behaving identically
    converted->insertPointCloud(scan<octomap::Pointcloud>(3000, 4.0f), octomap::point3d(0, 0, 0));
    back.insertPointCloud(scan<rs::Pointcloud>(3000, 4.0f), rs::point3d(0, 0, 0));
    ref.insertPointCloud(scan<octomap::Pointcloud>(3000, 4.0f), octomap::point3d(0, 0, 0));
    assert(dataOf(*converted) == dataOf(ref));
    assert(dataOf(back) == dataOf(ref));

    const auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
    std::cout << "CONVERT_TEST_OK nodes=" << fast.size() << " to_octomap_ms=" << ms(t1 - t0)
              << " from_octomap_ms=" << ms(t3 - t2) << "\n";
    return 0;
}
