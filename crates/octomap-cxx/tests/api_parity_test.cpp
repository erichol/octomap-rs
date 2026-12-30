// Runs the same source code against upstream OctoMap 1.10 and `octomap_rs_compat.hpp`
// and compares everything it returns, bit for bit.
#undef NDEBUG
#include "octomap_rs_compat.hpp"

#include <octomap/ColorOcTree.h>
#include <octomap/OcTree.h>
#include <octomap/OcTreeStamped.h>

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace up {
using namespace octomap;
using octomath::Quaternion;
} // namespace up
namespace rs = octomap_rs::compat;

struct Upstream {
    using OcTree = up::OcTree;
    using ColorOcTree = up::ColorOcTree;
    using OcTreeStamped = up::OcTreeStamped;
    using Pointcloud = up::Pointcloud;
    using point3d = up::point3d;
    using pose6d = up::pose6d;
    using Quaternion = up::Quaternion;
    using OcTreeKey = up::OcTreeKey;
    using KeyRay = up::KeyRay;
    using KeySet = up::KeySet;
    using KeyBoolMap = up::KeyBoolMap;
    using key_type = up::key_type;
};
struct Ours {
    using OcTree = rs::OcTree;
    using ColorOcTree = rs::ColorOcTree;
    using OcTreeStamped = rs::OcTreeStamped;
    using Pointcloud = rs::Pointcloud;
    using point3d = rs::point3d;
    using pose6d = rs::pose6d;
    using Quaternion = rs::Quaternion;
    using OcTreeKey = rs::OcTreeKey;
    using KeyRay = rs::KeyRay;
    using KeySet = rs::KeySet;
    using KeyBoolMap = rs::KeyBoolMap;
    using key_type = rs::key_type;
};

/// Everything the API returned, one line per call, floats in hex.
struct Log {
    std::vector<std::string> lines;
    std::string line;

    Log& begin(const char* what) {
        end();
        line = what;
        return *this;
    }
    void end() {
        if (!line.empty()) lines.push_back(line);
        line.clear();
    }
    Log& operator<<(double v) {
        char b[64];
        std::snprintf(b, sizeof b, " %a", v == 0 ? 0.0 : v); // -0 == 0
        line += b;
        return *this;
    }
    Log& operator<<(float v) { return *this << double(v); }
    template <typename T, std::enable_if_t<std::is_integral_v<T>, int> = 0>
    Log& operator<<(T v) {
        line += ' ' + std::to_string(v);
        return *this;
    }
    template <typename P>
    Log& point(const P& p) {
        return *this << p.x() << p.y() << p.z();
    }
    template <typename K>
    Log& key(const K& k) {
        return *this << int(k[0]) << int(k[1]) << int(k[2]);
    }
    /// Lines whose order is not part of the API
    void sorted(std::vector<std::string> v) {
        end();
        std::sort(v.begin(), v.end());
        lines.insert(lines.end(), v.begin(), v.end());
    }
};

template <typename L>
typename L::Pointcloud scan(int n, unsigned seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    const auto u = [&] { return float(rng() % 20001) / 10000.0f - 1.0f; };
    typename L::Pointcloud c;
    for (int i = 0; i < n; ++i) {
        const float x = u(), y = u(), z = u();
        c.push_back(4.0f * scale * x, 3.0f * scale * y, 1.5f * scale * z);
    }
    return c;
}

template <typename Tree, typename It>
void leaves(Log& log, const Tree& tree, It it, const It& end, const char* what) {
    std::vector<std::string> v;
    for (; it != end; ++it) {
        Log l;
        l.begin(what) << it.getDepth() << it.getSize() << it.getX() << it.getY() << it.getZ() << it->getLogOdds()
                      << (*it).getValue() << it->getOccupancy() << tree.isNodeOccupied(*it) << tree.isNodeAtThreshold(*it);
        l.key(it.getKey()).key(it.getIndexKey()).point(it.getCoordinate());
        l.end();
        v.push_back(l.lines[0]);
    }
    log.begin(what) << v.size();
    log.sorted(std::move(v));
}

/// Queries that all tree types share.
template <typename L, typename Tree>
void queries(Log& log, Tree& tree, unsigned seed) {
    using P = typename L::point3d;
    using K = typename L::OcTreeKey;
    log.end();
    log.lines.push_back(tree.getTreeType());
    log.begin("props") << tree.calcNumNodes() << tree.getNumLeafNodes() << tree.getResolution()
                       << tree.getTreeDepth() << tree.volume();
    log << tree.getProbHit() << tree.getProbMiss() << tree.getOccupancyThres() << tree.getClampingThresMin()
        << tree.getClampingThresMax() << tree.getProbHitLog() << tree.getProbMissLog() << tree.getOccupancyThresLog()
        << tree.getClampingThresMinLog() << tree.getClampingThresMaxLog();
    double x, y, z;
    tree.getMetricMin(x, y, z);
    log.begin("min") << x << y << z;
    tree.getMetricMax(x, y, z);
    log.begin("max") << x << y << z;
    tree.getMetricSize(x, y, z);
    log.begin("size") << x << y << z;
    for (unsigned d = 0; d <= 16; ++d) log.begin("nodesize") << tree.getNodeSize(d);

    std::mt19937 rng(seed);
    const auto u = [&](float s) { return s * (float(rng() % 20001) / 10000.0f - 1.0f); };
    for (int i = 0; i < 3000; ++i) {
        // Now and then outside the map or outside the addressable volume
        const float s = i % 50 == 0 ? 1e5f : i % 7 == 0 ? 8.0f : 3.0f;
        const float px = u(s), py = u(s), pz = u(s);
        const unsigned depth = i % 3 == 0 ? rng() % 17 : 0;
        const P p(px, py, pz);
        K k, kd;
        const bool ok = tree.coordToKeyChecked(p, k);
        log.begin("key") << ok;
        if (ok) {
            const unsigned dk = 1 + rng() % 16;
            typename L::key_type k1 = 0;
            log.key(k).key(tree.coordToKey(p)).key(tree.coordToKey(double(px), double(py), double(pz)));
            log.key(tree.coordToKey(p, dk)).key(tree.adjustKeyAtDepth(k, dk));
            log << tree.coordToKeyChecked(p, dk, kd);
            log.key(kd) << tree.coordToKeyChecked(double(px), k1) << int(k1) << int(tree.coordToKey(double(py)));
            log.point(tree.keyToCoord(k)).point(tree.keyToCoord(k, dk)) << tree.keyToCoord(k[2]) << tree.keyToCoord(k[1], dk);
            log << typename K::KeyHash()(k) << (k == kd) << (k != kd);
        }
        // Written the way code for upstream is written
        auto n = tree.search(p, depth);
        log.begin("search");
        if (n) log << n->getLogOdds() << n->getOccupancy() << tree.isNodeOccupied(n) << tree.isNodeAtThreshold(n);
        if (n == nullptr) log << 0;
        if (n != nullptr) log << (*n).getValue();
        if (ok) {
            auto nk = tree.search(k, depth);
            log << (nk != nullptr) << (nk ? nk->getLogOdds() : 0.0f);
        }
    }

    for (int i = 0; i < 400; ++i) {
        const P o(u(2), u(2), u(1)), e(u(4), u(4), u(2));
        typename L::KeyRay ray;
        log.begin("raykeys") << tree.computeRayKeys(o, e, ray) << ray.size();
        for (const auto& k : ray) log.key(k);
        std::vector<P> pts;
        log.begin("ray") << tree.computeRay(o, e, pts) << pts.size();
        for (const auto& p : pts) log.point(p);
        const P dir = i % 10 == 0 ? P(1, 0, 0) : e - o;
        for (const bool ignore : {false, true}) {
            P hit(0, 0, 0);
            const bool ok = tree.castRay(o, dir, hit, ignore, i % 2 ? 5.0 : -1.0);
            log.begin("cast") << ok;
            if (!ok) continue; // upstream leaves the last visited voxel in `end`
            log.point(hit);
            P at(0, 0, 0);
            log << tree.getRayIntersection(o, dir, hit, at, i % 3 ? 0.0 : 0.01);
            log.point(at);
        }
    }

    leaves(log, tree, tree.begin_leafs(), tree.end_leafs(), "leaf");
    leaves(log, tree, tree.begin(), tree.end(), "all");
    for (const int d : {1, 5, 10, 13, 14, 15, 16}) {
        leaves(log, tree, tree.begin_leafs(d), tree.end_leafs(), "leafdepth");
    }
    for (int i = 0; i < 12; ++i) {
        const P a(u(2), u(2), u(1)), b(a.x() + 1.0f, a.y() + 0.7f, a.z() + 0.5f);
        leaves(log, tree, tree.begin_leafs_bbx(a, b), tree.end_leafs_bbx(), "bbx");
        leaves(log, tree, tree.begin_leafs_bbx(tree.coordToKey(a), tree.coordToKey(b), 14), tree.end_leafs_bbx(), "bbx14");
    }
}

template <typename L>
void maths(Log& log) {
    using P = typename L::point3d;
    using Q = typename L::Quaternion;
    using Pose = typename L::pose6d;
    std::mt19937 rng(7);
    const auto u = [&] { return 3.0f * (float(rng() % 20001) / 10000.0f - 1.0f); };
    for (int i = 0; i < 500; ++i) {
        const P a(u(), u(), u()), b(u(), u(), u());
        P c = a;
        c += b;
        c -= b * 0.5f;
        c *= 1.7f;
        c /= 0.3f;
        log.begin("vec").point(a + b).point(a - b).point(-a).point(a * 2.5f).point(c).point(a.cross(b));
        log.point(a.normalized()) << a.dot(b) << a.norm() << a.norm_sq() << a.angleTo(b) << a.distance(b)
                                  << a.distanceXY(b) << (a == b) << (a == a) << a(1) << a.yaw();
        const double angle = u();
        const Q q(angle, 0.7 * angle, -0.3 * angle), r(b, angle);
        const auto quat = [&](const Q& v) { log << v(0) << v(1) << v.y() << v.z(); };
        log.begin("quat");
        quat(q), quat(r), quat(q * r), quat(q.inv()), quat(r.normalized());
        log.point(q.rotate(a)).point(q.toEuler()) << r.norm();
        const Pose s(a, q);
        Pose t(u(), u(), u(), double(u()), double(u()), double(u()));
        log.begin("pose").point(s.transform(b)).point((s * t).trans()).point(s.inv().trans()).point(t.trans());
        quat((s * t).rot()), quat(s.inv().rot());
        log << s.distance(t) << s.transLength() << t.roll() << t.pitch() << t.yaw();
        t *= s;
        log.begin("pose*=").point(t.trans());
        quat(t.rot());
    }
}

template <typename L>
Log run() {
    using P = typename L::point3d;
    using K = typename L::OcTreeKey;
    using Tree = typename L::OcTree;
    Log log;
    maths<L>(log);

    // Point clouds
    auto cloud = scan<L>(4000, 1);
    P lo, hi;
    cloud.calcBBX(lo, hi);
    log.begin("cloud").point(lo).point(hi).point(cloud.getPoint(3)).point(cloud.back()) << cloud.size();
    {
        auto c = cloud;
        c.push_back(cloud);
        c.crop(P(-1, -1, -1), P(1, 2, 1));
        c.minDist(0.5);
        c.transform(typename L::pose6d(1, 2, 3, 0.1, 0.2, 0.3));
        log.begin("cropped") << c.size();
        for (const auto& p : c) log.point(p);
    }

    const P origin(0.1f, -0.2f, 0.3f);
    Tree tree(0.1);
    queries<L>(log, tree, 3); // empty map
    tree.insertPointCloud(cloud, origin);
    log.begin("nodes") << tree.size();
    tree.insertPointCloud(scan<L>(3000, 2), P(0.5f, 0, 0), 2.5);
    queries<L>(log, tree, 4);

    tree.setProbHit(0.8);
    tree.setProbMiss(0.35);
    tree.setClampingThresMin(0.1);
    tree.setClampingThresMax(0.95);
    tree.setOccupancyThres(0.6);
    leaves(log, tree, tree.begin_leafs(), tree.end_leafs(), "step");
    tree.insertPointCloud(scan<L>(1000, 5), P(0.1f, 0, 0), typename L::pose6d(0.3f, 0.2f, 0.1f, 0.1, -0.2, 1.3), 3.0);
    leaves(log, tree, tree.begin_leafs(), tree.end_leafs(), "step");
    tree.insertPointCloud(scan<L>(1000, 6), origin, -1.0, false, true);
    leaves(log, tree, tree.begin_leafs(), tree.end_leafs(), "step");
    tree.insertPointCloudRays(scan<L>(300, 8), origin, 2.0);
    log.begin("ray") << tree.insertRay(origin, P(3, 2, 1), 2.0);
    leaves(log, tree, tree.begin_leafs(), tree.end_leafs(), "step");

    // Single voxels, by coordinate and by key
    std::mt19937 rng(9);
    const auto u = [&] { return 2.0f * (float(rng() % 20001) / 10000.0f - 1.0f); };
    for (int i = 0; i < 2000; ++i) {
        const P p(u(), u(), u());
        const K k = tree.coordToKey(p);
        const auto value = [&](const auto& n) { log << (n != nullptr) << (n ? n->getLogOdds() : 0.0f); };
        log.begin("update") << i % 8;
        switch (i % 8) {
        case 0: value(tree.updateNode(p, i % 3 == 0)); break;
        case 1: value(tree.updateNode(k, i % 3 == 0)); break;
        case 2: value(tree.updateNode(k, 0.3f * u())); break;
        case 3: value(tree.updateNode(p, 0.3f * u())); break;
        case 4: value(tree.setNodeValue(k, u())); break;
        case 5: value(tree.setNodeValue(p, 5.0f * u())); break;
        case 6: value(tree.updateNode(double(p.x()), double(p.y()), double(p.z()), true)); break;
        case 7: if (tree.search(p)) tree.deleteNode(p); break;
        }
        if (i % 100 == 0) leaves(log, tree, tree.begin_leafs(), tree.end_leafs(), "updates");
    }
    // Upstream only refreshes all coarse nodes after deleteNode() when told to
    tree.updateInnerOccupancy();
    {
        // Whole blocks. Upstream's size() is too high afterwards.
        Tree blocks(tree);
        for (int i = 0; i < 20; ++i) {
            const P p(u(), u(), u());
            if (blocks.search(p, 14)) blocks.deleteNode(p, 14);
        }
        leaves(log, blocks, blocks.begin_leafs(), blocks.end_leafs(), "blocks");
    }
    log.begin("outside") << (tree.updateNode(P(1e6f, 0, 0), true) == nullptr) << (tree.search(P(1e6f, 0, 0)) == nullptr);
    queries<L>(log, tree, 10);

    // Lazy updates
    for (int i = 0; i < 500; ++i) tree.updateNode(P(u(), u(), u()), true, true);
    tree.updateInnerOccupancy();
    tree.prune();
    queries<L>(log, tree, 11);
    tree.expand();
    log.begin("expanded") << tree.calcNumNodes();
    tree.prune();

    // Change detection
    tree.enableChangeDetection(true);
    tree.insertPointCloud(scan<L>(300, 12, 1.4f), origin);
    std::vector<std::string> changes;
    for (auto it = tree.changedKeysBegin(); it != tree.changedKeysEnd(); ++it) {
        Log l;
        l.begin("change").key(it->first) << it->second;
        l.end();
        changes.push_back(l.lines[0]);
    }
    log.begin("changes") << tree.numChangesDetected() << changes.size();
    log.sorted(changes);
    tree.resetChangeDetection();
    tree.enableChangeDetection(false);

    // Limited updates
    P bmin(-1, -1, -0.5f), bmax(1, 1.5f, 0.5f);
    tree.setBBXMin(bmin);
    tree.setBBXMax(bmax);
    tree.useBBXLimit(true);
    log.begin("bbxlimit").point(tree.getBBXMin()).point(tree.getBBXMax()).point(tree.getBBXBounds()).point(tree.getBBXCenter());
    log << tree.bbxSet() << tree.inBBX(P(0, 0, 0)) << tree.inBBX(P(2, 0, 0)) << tree.inBBX(tree.coordToKey(P(0, 1.2f, 0)));
    tree.insertPointCloud(scan<L>(1000, 13, 2.0f), P(0, 0, 0));
    tree.useBBXLimit(false);
    queries<L>(log, tree, 14);

    // Keys in standard containers
    typename L::KeySet set;
    for (auto it = tree.begin_leafs(); it != tree.end_leafs(); ++it) set.insert(it.getKey());
    log.begin("keyset") << set.size() << set.count(tree.coordToKey(origin));

    // Copies, streams and files
    Tree copy(tree);
    log.begin("copy") << (copy == tree);
    copy.updateNode(P(0, 0, 0), true);
    log << (copy == tree);
    std::stringstream full(std::ios::in | std::ios::out | std::ios::binary);
    log << tree.write(full);
    log << std::hash<std::string>()(full.str()) << full.str().size();
    const std::string file = "/tmp/octomap_api_parity.bt";
    std::stringstream bin(std::ios::in | std::ios::out | std::ios::binary);
    log.begin("binary") << copy.writeBinaryConst(bin) << std::hash<std::string>()(bin.str()) << copy.writeBinary(file);
    Tree loaded(file), streamed(0.5);
    log << streamed.readBinary(bin) << (streamed.size() == loaded.size());
    log << streamed.readBinary(file) << Tree(0.2).readBinary("/tmp/there_is_no_such_file.bt");
    queries<L>(log, loaded, 15);
    queries<L>(log, streamed, 16);
    loaded.toMaxLikelihood();
    loaded.swapContent(tree);
    log.begin("swapped") << loaded.calcNumNodes() << tree.calcNumNodes();
    tree.setResolution(0.2);
    queries<L>(log, tree, 17);
    tree.clear();
    log.begin("cleared") << tree.size();

    // Colors
    typename L::ColorOcTree color(0.1);
    color.insertPointCloud(cloud, origin, 3.0);
    int i = 0;
    for (const auto& p : cloud) {
        const auto c = [&](int f) { return std::uint8_t((i * f) % 251); };
        ++i;
        const K k = color.coordToKey(p);
        if (i % 3 == 0) color.setNodeColor(k, c(3), c(5), c(7));
        if (i % 3 == 1) color.averageNodeColor(p.x(), p.y(), p.z(), c(3), c(5), c(7));
        if (i % 3 == 2) color.integrateNodeColor(k, c(3), c(5), c(7));
        if (i % 100 == 0) color.updateNode(p, true);
    }
    color.updateInnerOccupancy();
    for (int d : {0, 16, 15, 14, 12}) {
        for (const auto& p : cloud) {
            auto n = color.search(p, d);
            log.begin("color") << (n != nullptr);
            if (n) log << n->getColor().r << n->getColor().g << n->getColor().b << n->isColorSet() << n->getLogOdds();
        }
    }
    color.prune();
    queries<L>(log, color, 18);

    // Timestamps
    typename L::OcTreeStamped stamped(0.1);
    stamped.insertPointCloud(cloud, origin, 3.0);
    stamped.updateNode(P(1, 1, 1), true);
    queries<L>(log, stamped, 19);
    log.begin("stamped") << (stamped.search(P(1, 1, 1))->getTimestamp() > 0) << (stamped.getLastUpdateTime() > 0);

    log.end();
    return log;
}

// With a file name, only writes octomap-rs' own results to it, to compare compilers with each other.
int main(int argc, char** argv) {
    if (argc > 1) {
        std::ofstream out(argv[1]);
        for (const std::string& line : run<Ours>().lines) out << line << "\n";
        return out ? 0 : 1;
    }
    const Log a = run<Upstream>(), b = run<Ours>();
    std::size_t bad = 0;
    std::string section; // "OcTree", "ColorOcTree", ... with its position
    const std::size_t n = std::min(a.lines.size(), b.lines.size());
    for (std::size_t i = 0; i < n; ++i) {
        if (a.lines[i].find("Tree") != std::string::npos) section = a.lines[i] + " queries at " + std::to_string(i);
        if (a.lines[i] == b.lines[i]) continue;
        if (++bad <= 6) {
            std::cout << "line " << i << " (" << section << ")\n  OctoMap    " << a.lines[i].substr(0, 300)
                      << "\n  octomap-rs " << b.lines[i].substr(0, 300) << "\n";
        }
    }
    std::cout << "API_PARITY " << (bad == 0 && a.lines.size() == b.lines.size() ? "OK" : "FAILED") << ": " << bad
              << " of " << a.lines.size() << " results differ (octomap-rs: " << b.lines.size() << ")\n";
    return bad == 0 && a.lines.size() == b.lines.size() ? 0 : 1;
}
