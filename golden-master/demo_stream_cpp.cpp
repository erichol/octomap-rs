// Streaming C++ OctoMap 1.10 helper binary for the side-by-side Rerun.io benchmark demo.
// Reads binary LiDAR frames from a file and writes per-frame timing + occupied voxel snapshots
// to an output binary file so `examples/rerun_side_by_side_demo.py` visualizes real C++ vs Rust timing.
//
// Input binary format (little-endian):
//   uint32 num_frames, float64 resolution, float64 max_range
//   For each frame:
//     float32 ox, oy, oz
//     uint32 num_points
//     float32[num_points * 3] xyz
//
// Output binary format (little-endian):
//   uint32 num_frames
//   For each frame:
//     float64 insert_ms
//     uint64 total_nodes
//     uint32 num_occ_leaves
//     float32[num_occ_leaves * 3] centers
//     float32[num_occ_leaves] sizes

#include <octomap/OcTree.h>

#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>

using Clock = std::chrono::steady_clock;

template <typename T>
static bool read_val(std::istream& in, T& v) {
    return static_cast<bool>(in.read(reinterpret_cast<char*>(&v), sizeof(T)));
}

template <typename T>
static void write_val(std::ostream& out, const T& v) {
    out.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: demo_stream_cpp <input_frames.bin> <output_trace.bin>\n";
        return 1;
    }

    std::ifstream in(argv[1], std::ios::binary);
    if (!in) {
        std::cerr << "Failed to open input: " << argv[1] << "\n";
        return 1;
    }
    std::ofstream out(argv[2], std::ios::binary);
    if (!out) {
        std::cerr << "Failed to open output: " << argv[2] << "\n";
        return 1;
    }

    uint32_t num_frames = 0;
    double res = 0.05;
    double max_range = 15.0;
    if (!read_val(in, num_frames) || !read_val(in, res) || !read_val(in, max_range)) {
        std::cerr << "Invalid input header\n";
        return 1;
    }

    write_val(out, num_frames);

    octomap::OcTree tree(res);
    std::vector<float> xyz;
    std::vector<float> occ_centers;
    std::vector<float> occ_sizes;

    for (uint32_t f = 0; f < num_frames; ++f) {
        float ox = 0.0f, oy = 0.0f, oz = 0.0f;
        uint32_t npts = 0;
        if (!read_val(in, ox) || !read_val(in, oy) || !read_val(in, oz) || !read_val(in, npts)) {
            std::cerr << "Unexpected EOF at frame " << f << "\n";
            return 1;
        }
        xyz.resize(static_cast<size_t>(npts) * 3);
        in.read(reinterpret_cast<char*>(xyz.data()), static_cast<std::streamsize>(xyz.size() * sizeof(float)));

        octomap::Pointcloud pc;
        pc.reserve(npts);
        for (uint32_t i = 0; i < npts; ++i) {
            pc.push_back(xyz[i * 3], xyz[i * 3 + 1], xyz[i * 3 + 2]);
        }

        auto t0 = Clock::now();
        tree.insertPointCloud(pc, octomap::point3d(ox, oy, oz), max_range, false, false);
        double insert_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

        occ_centers.clear();
        occ_sizes.clear();
        for (auto it = tree.begin_leafs(), end = tree.end_leafs(); it != end; ++it) {
            if (tree.isNodeOccupied(*it)) {
                auto c = it.getCoordinate();
                occ_centers.push_back(c.x());
                occ_centers.push_back(c.y());
                occ_centers.push_back(c.z());
                occ_sizes.push_back(static_cast<float>(it.getSize()));
            }
        }

        uint64_t total_nodes = static_cast<uint64_t>(tree.size());
        uint32_t num_occ = static_cast<uint32_t>(occ_sizes.size());
        write_val(out, insert_ms);
        write_val(out, total_nodes);
        write_val(out, num_occ);
        if (num_occ > 0) {
            out.write(reinterpret_cast<const char*>(occ_centers.data()),
                      static_cast<std::streamsize>(occ_centers.size() * sizeof(float)));
            out.write(reinterpret_cast<const char*>(occ_sizes.data()),
                      static_cast<std::streamsize>(occ_sizes.size() * sizeof(float)));
        }
    }

    return 0;
}
