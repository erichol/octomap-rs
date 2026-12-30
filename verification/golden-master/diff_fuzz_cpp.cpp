// Stateful Differential Fuzzer (C++ OctoMap 1.10 Oracle)
// Executes an arbitrary sequence of randomized stateful OcTree operations from a binary
// command file and writes exact query results + serialized .ot and .bt bytes so
// `examples/diff_fuzz.rs` can verify bit-exact equivalence across hundreds of random episodes.

#include <octomap/OcTree.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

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
        std::cerr << "Usage: diff_fuzz_cpp <ops.bin> <out_cpp.bin>\n";
        return 1;
    }

    std::ifstream in(argv[1], std::ios::binary);
    std::ofstream out(argv[2], std::ios::binary);
    if (!in || !out) {
        std::cerr << "Failed to open input/output files\n";
        return 1;
    }

    uint32_t num_episodes = 0;
    if (!read_val(in, num_episodes)) return 1;
    write_val(out, num_episodes);

    for (uint32_t ep = 0; ep < num_episodes; ++ep) {
        double res = 0.05;
        uint32_t num_ops = 0;
        if (!read_val(in, res) || !read_val(in, num_ops)) return 1;

        octomap::OcTree tree(res);
        // Must match `diff_fuzz.rs`: odd episodes cover the disabled path.
        tree.enableChangeDetection(ep % 2 == 0);

        for (uint32_t op_i = 0; op_i < num_ops; ++op_i) {
            uint8_t opcode = 0;
            if (!read_val(in, opcode)) return 1;

            switch (opcode) {
                case 0: {  // UpdateNodeBool
                    float x, y, z;
                    uint8_t occ, lazy;
                    read_val(in, x); read_val(in, y); read_val(in, z);
                    read_val(in, occ); read_val(in, lazy);
                    tree.updateNode(x, y, z, occ != 0, lazy != 0);
                    break;
                }
                case 1: {  // UpdateNodeLogOdds
                    float x, y, z, delta;
                    uint8_t lazy;
                    read_val(in, x); read_val(in, y); read_val(in, z);
                    read_val(in, delta); read_val(in, lazy);
                    tree.updateNode(x, y, z, delta, lazy != 0);
                    break;
                }
                case 2: {  // SetNodeValue
                    float x, y, z, val;
                    uint8_t lazy;
                    read_val(in, x); read_val(in, y); read_val(in, z);
                    read_val(in, val); read_val(in, lazy);
                    tree.setNodeValue(x, y, z, val, lazy != 0);
                    break;
                }
                case 3: {  // DeleteNode
                    float x, y, z;
                    read_val(in, x); read_val(in, y); read_val(in, z);
                    tree.deleteNode(x, y, z);
                    break;
                }
                case 4: {  // InsertRay
                    float ox, oy, oz, ex, ey, ez;
                    double max_range;
                    uint8_t lazy;
                    read_val(in, ox); read_val(in, oy); read_val(in, oz);
                    read_val(in, ex); read_val(in, ey); read_val(in, ez);
                    read_val(in, max_range); read_val(in, lazy);
                    tree.insertRay(
                        octomap::point3d(ox, oy, oz),
                        octomap::point3d(ex, ey, ez),
                        max_range,
                        lazy != 0);
                    break;
                }
                case 5: {  // InsertPointCloud
                    float ox, oy, oz;
                    double max_range;
                    uint8_t lazy, discretize;
                    uint32_t n;
                    read_val(in, ox); read_val(in, oy); read_val(in, oz);
                    read_val(in, max_range); read_val(in, lazy); read_val(in, discretize);
                    read_val(in, n);
                    octomap::Pointcloud pc;
                    pc.reserve(n);
                    for (uint32_t i = 0; i < n; ++i) {
                        float x, y, z;
                        read_val(in, x); read_val(in, y); read_val(in, z);
                        pc.push_back(x, y, z);
                    }
                    tree.insertPointCloud(pc, octomap::point3d(ox, oy, oz), max_range, lazy != 0, discretize != 0);
                    break;
                }
                case 6: {
                    tree.prune();
                    break;
                }
                case 7: {
                    tree.expand();
                    break;
                }
                case 8: {
                    tree.updateInnerOccupancy();
                    break;
                }
                case 9: {
                    tree.toMaxLikelihood();
                    break;
                }
                case 10: {  // SetParams
                    double ph, pm, ot, cmin, cmax;
                    read_val(in, ph); read_val(in, pm); read_val(in, ot);
                    read_val(in, cmin); read_val(in, cmax);
                    tree.setProbHit(ph);
                    tree.setProbMiss(pm);
                    tree.setOccupancyThres(ot);
                    tree.setClampingThresMin(cmin);
                    tree.setClampingThresMax(cmax);
                    break;
                }
                case 11: {  // SetBbxLimit
                    uint8_t enable;
                    float mn[3], mx[3];
                    read_val(in, enable);
                    read_val(in, mn[0]); read_val(in, mn[1]); read_val(in, mn[2]);
                    read_val(in, mx[0]); read_val(in, mx[1]); read_val(in, mx[2]);
                    tree.setBBXMin(octomap::point3d(mn[0], mn[1], mn[2]));
                    tree.setBBXMax(octomap::point3d(mx[0], mx[1], mx[2]));
                    tree.useBBXLimit(enable != 0);
                    break;
                }
                case 12: {
                    tree.clear();
                    break;
                }
                case 13: {
                    tree.resetChangeDetection();
                    break;
                }
                default:
                    std::cerr << "Unknown opcode " << static_cast<int>(opcode) << "\n";
                    return 2;
            }
        }

        // Change-detection records, sorted by key
        std::vector<std::pair<std::array<uint16_t, 3>, bool>> changed;
        changed.reserve(tree.numChangesDetected());
        for (auto it = tree.changedKeysBegin(); it != tree.changedKeysEnd(); ++it) {
            changed.push_back({{it->first[0], it->first[1], it->first[2]}, it->second});
        }
        std::sort(changed.begin(), changed.end());
        write_val(out, static_cast<uint32_t>(changed.size()));
        for (const auto& c : changed) {
            for (uint16_t k : c.first) write_val(out, k);
            write_val(out, static_cast<uint8_t>(c.second ? 1 : 0));
        }

        // Finalize any trailing lazy_eval=true operations per OctoMap's API contract
        tree.updateInnerOccupancy();

        // Record structural stats
        uint64_t sz = static_cast<uint64_t>(tree.size());
        uint64_t leaves = static_cast<uint64_t>(tree.getNumLeafNodes());
        write_val(out, sz);
        write_val(out, leaves);

        // Search queries
        uint32_t n_search = 0;
        read_val(in, n_search);
        write_val(out, n_search);
        for (uint32_t i = 0; i < n_search; ++i) {
            float x, y, z;
            read_val(in, x); read_val(in, y); read_val(in, z);
            auto* n = tree.search(x, y, z);
            uint8_t found = n != nullptr ? 1 : 0;
            float lo = n != nullptr ? n->getLogOdds() : 0.0f;
            uint8_t occ = (n != nullptr && tree.isNodeOccupied(n)) ? 1 : 0;
            write_val(out, found);
            write_val(out, lo);
            write_val(out, occ);
        }

        // CastRay queries
        uint32_t n_cast = 0;
        read_val(in, n_cast);
        write_val(out, n_cast);
        for (uint32_t i = 0; i < n_cast; ++i) {
            float ox, oy, oz, dx, dy, dz;
            uint8_t ignore_unk;
            double max_range;
            read_val(in, ox); read_val(in, oy); read_val(in, oz);
            read_val(in, dx); read_val(in, dy); read_val(in, dz);
            read_val(in, ignore_unk); read_val(in, max_range);
            octomap::point3d hit(0.0f, 0.0f, 0.0f);
            bool ok = tree.castRay(
                octomap::point3d(ox, oy, oz),
                octomap::point3d(dx, dy, dz),
                hit,
                ignore_unk != 0,
                max_range);
            uint8_t hit_flag = ok ? 1 : 0;
            float hx = ok ? hit.x() : 0.0f;
            float hy = ok ? hit.y() : 0.0f;
            float hz = ok ? hit.z() : 0.0f;
            write_val(out, hit_flag);
            write_val(out, hx); write_val(out, hy); write_val(out, hz);
        }

        // Serialize full .ot bytes (before writeBinary prunes the tree!)
        std::ostringstream ot_ss(std::ios::binary);
        tree.write(ot_ss);
        std::string ot_str = ot_ss.str();
        uint64_t ot_len = static_cast<uint64_t>(ot_str.size());
        write_val(out, ot_len);
        if (ot_len > 0) out.write(ot_str.data(), static_cast<std::streamsize>(ot_len));

        // Serialize binary .bt bytes (implicitly prunes, matching Rust to_bt_bytes)
        std::ostringstream bt_ss(std::ios::binary);
        tree.writeBinary(bt_ss);
        std::string bt_str = bt_ss.str();
        uint64_t bt_len = static_cast<uint64_t>(bt_str.size());
        write_val(out, bt_len);
        if (bt_len > 0) out.write(bt_str.data(), static_cast<std::streamsize>(bt_len));
    }

    return 0;
}
