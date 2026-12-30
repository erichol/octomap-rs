// Cost of converting between octomap-rs and the original octomap::OcTree (`octomap_rs_convert.hpp`).
// Builds the map from a `frames.bin` written by `bench_convert.py`, then converts it.
//
//   bench_convert <frames.bin> build     build the map only (memory baseline)
//   bench_convert <frames.bin> to-once   build the map, then convert it once to octomap::OcTree
//   bench_convert <frames.bin> convert   build the map, then time 5 conversions in each direction

#include "octomap_rs_convert.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace rs = octomap_rs::compat;
using Clock = std::chrono::steady_clock;

template <typename T>
static T read_val(std::istream& in) {
    T v{};
    in.read(reinterpret_cast<char*>(&v), sizeof(T));
    if (!in) {
        std::cerr << "unexpected end of input\n";
        std::exit(1);
    }
    return v;
}

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: bench_convert <frames.bin> build|to-once|convert\n";
        return 1;
    }
    std::ifstream in(argv[1], std::ios::binary);
    const auto num_frames = read_val<std::uint32_t>(in);
    const auto res = read_val<double>(in);
    const auto max_range = read_val<double>(in);
    const bool discretize = read_val<std::uint8_t>(in) != 0;

    rs::OcTree map(res);
    for (std::uint32_t f = 0; f < num_frames; ++f) {
        read_val<double>(in);  // timestamp
        const float ox = read_val<float>(in), oy = read_val<float>(in), oz = read_val<float>(in);
        const auto n = read_val<std::uint32_t>(in);
        std::vector<float> xyz(static_cast<std::size_t>(n) * 3);
        in.read(reinterpret_cast<char*>(xyz.data()), static_cast<std::streamsize>(xyz.size() * sizeof(float)));
        rs::Pointcloud cloud;
        cloud.reserve(n);
        for (std::uint32_t i = 0; i < n; ++i) cloud.push_back(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]);
        map.insertPointCloud(cloud, rs::point3d(ox, oy, oz), max_range, false, discretize);
    }

    double to_ms = 0.0, from_ms = 0.0;
    const std::string mode = argv[2];
    if (mode == "to-once") {
        const auto original = rs::toOctomap(map);
        if (original->size() != map.size()) return 1;
    } else if (mode == "convert") {
        // One converted map is alive at a time; freeing it is not timed.
        std::vector<double> to, from;
        for (int i = 0; i < 5; ++i) {
            auto t0 = Clock::now();
            auto original = rs::toOctomap(map);
            to.push_back(ms_since(t0));

            t0 = Clock::now();
            rs::OcTree back = rs::fromOctomap(*original);
            from.push_back(ms_since(t0));
            if (original->size() != map.size() || back.toRosMsgFull() != map.toRosMsgFull()) {
                std::cerr << "conversion is not lossless\n";
                return 1;
            }
        }
        to_ms = median(to);
        from_ms = median(from);
    }
    std::cout << "{\"nodes\":" << map.size() << ",\"to_octomap_ms\":" << to_ms
              << ",\"from_octomap_ms\":" << from_ms << "}\n";
    return 0;
}
