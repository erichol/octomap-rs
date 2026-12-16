// Clean, isolated C++ OctoMap 1.10 benchmark runner for `bench_mcap.py`.
// Streams LiDAR frames one-by-one from a binary frame file so Peak OS RSS
// reflects ONLY OctoMap's tree + per-scan scratch memory (no preloaded frame cache).
//
// Binary input format (little-endian):
//   uint32 num_frames, float64 resolution, float64 max_range, uint8 discretize
//   For each frame:
//     float64 timestamp_sec
//     float32 ox, oy, oz
//     uint32 num_points
//     float32[num_points * 3] xyz

#include <octomap/OcTree.h>

#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

using Clock = std::chrono::steady_clock;

template <typename T>
static bool read_val(std::istream& in, T& v) {
    return static_cast<bool>(in.read(reinterpret_cast<char*>(&v), sizeof(T)));
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: bench_mcap_cpp <frames.bin>\n";
        return 1;
    }

    std::ifstream in(argv[1], std::ios::binary);
    if (!in) {
        std::cerr << "Failed to open: " << argv[1] << "\n";
        return 1;
    }

    uint32_t num_frames = 0;
    double res = 0.05;
    double max_range = 30.0;
    uint8_t discretize = 0;
    if (!read_val(in, num_frames) || !read_val(in, res) || !read_val(in, max_range) ||
        !read_val(in, discretize)) {
        std::cerr << "Invalid frames.bin header\n";
        return 1;
    }

    octomap::OcTree tree(res);
    std::vector<float> xyz;
    std::vector<double> times_ms;
    times_ms.reserve(num_frames);

    for (uint32_t f = 0; f < num_frames; ++f) {
        double ts = 0.0;
        float ox = 0.0f, oy = 0.0f, oz = 0.0f;
        uint32_t npts = 0;
        if (!read_val(in, ts) || !read_val(in, ox) || !read_val(in, oy) || !read_val(in, oz) ||
            !read_val(in, npts)) {
            std::cerr << "Unexpected EOF at frame " << f << "\n";
            return 1;
        }
        xyz.resize(static_cast<size_t>(npts) * 3);
        if (npts > 0) {
            in.read(reinterpret_cast<char*>(xyz.data()),
                    static_cast<std::streamsize>(xyz.size() * sizeof(float)));
        }

        octomap::Pointcloud pc;
        pc.reserve(npts);
        for (uint32_t i = 0; i < npts; ++i) {
            pc.push_back(xyz[i * 3], xyz[i * 3 + 1], xyz[i * 3 + 2]);
        }

        auto t0 = Clock::now();
        tree.insertPointCloud(
            pc, octomap::point3d(ox, oy, oz), max_range, /*lazy_eval=*/false, discretize != 0);
        double dt_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        times_ms.push_back(dt_ms);
    }

    // Emit clean JSON for `bench_mcap.py`
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "{\"nodes\":" << tree.size()
              << ",\"leaves\":" << tree.getNumLeafNodes()
              << ",\"steady_bytes\":" << tree.memoryUsage()
              << ",\"times_ms\":[";
    for (size_t i = 0; i < times_ms.size(); ++i) {
        if (i > 0) std::cout << ",";
        std::cout << times_ms[i];
    }
    std::cout << "]}\n";
    return 0;
}
