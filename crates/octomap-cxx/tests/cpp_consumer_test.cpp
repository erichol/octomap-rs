// Standalone C++17 consumer test linking `liboctomap_cxx.a` and `octomap_rs.h`,
// compiled with AddressSanitizer + UndefinedBehaviorSanitizer (-fsanitize=address,undefined).

#include "octomap_rs.h"
#include "octomap_rs_compat.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

int main() {
    // 1. OcTree creation, parallel point-cloud insertion, search, cast_ray, expand/prune
    auto tree = octomap_rs::new_octree(0.05);
    assert(std::fabs(tree->resolution() - 0.05) < 1e-9);
    assert(tree->size() == 0);

    std::vector<float> xyz;
    xyz.reserve(3000 * 3);
    for (int i = 0; i < 3000; ++i) {
        float a = static_cast<float>(i) * 0.01f;
        xyz.push_back(std::cos(a) * 2.0f);
        xyz.push_back(std::sin(a) * 2.0f);
        xyz.push_back(-0.5f + static_cast<float>(i % 20) * 0.05f);
    }
    // Mix in NaN and Inf to verify safe FFI handling
    xyz.push_back(std::numeric_limits<float>::quiet_NaN());
    xyz.push_back(0.0f);
    xyz.push_back(0.0f);
    xyz.push_back(std::numeric_limits<float>::infinity());
    xyz.push_back(0.0f);
    xyz.push_back(0.0f);

    tree->insert_point_cloud(
        rust::Slice<const float>(xyz.data(), xyz.size()),
        0.0f, 0.0f, 0.0f, 10.0, false, false);
    assert(tree->size() > 0);
    assert(tree->num_leaf_nodes() > 0);
    assert(tree->memory_usage() > 0);

    float lo = 0.0f;
    assert(tree->search(2.0f, 0.0f, -0.5f, lo));
    assert(tree->is_occupied(2.0f, 0.0f, -0.5f));
    assert(!tree->search(100.0f, 100.0f, 100.0f, lo));

    std::array<float, 3> hit = {0.0f, 0.0f, 0.0f};
    assert(tree->cast_ray(0.0f, 0.0f, -0.5f, 1.0f, 0.0f, 0.0f, true, 10.0, hit));
    assert(hit[0] > 1.8f && hit[0] < 2.2f);

    // 2. ROS 2 binary & full payload codecs + .ot / .bt file roundtrip
    auto ros_full = tree->to_ros_msg_full();
    assert(!ros_full.empty());
    tree->write_ot_file("/tmp/octomap_cxx_asan.ot");
    auto loaded_ot = octomap_rs::read_ot_file("/tmp/octomap_cxx_asan.ot");
    assert(loaded_ot->size() == tree->size());

    auto ros_bin = tree->to_ros_msg_binary();
    assert(!ros_bin.empty());
    tree->write_bt_file("/tmp/octomap_cxx_asan.bt");
    auto loaded_bt = octomap_rs::read_bt_file("/tmp/octomap_cxx_asan.bt");
    assert(loaded_bt->size() == tree->size());

    // 3. Error propagation across FFI must throw std::exception cleanly (no abort/leak)
    bool caught = false;
    try {
        auto bad = octomap_rs::read_bt_file("/tmp/this_file_does_not_exist_12345.bt");
        (void)bad;
    } catch (const std::exception& e) {
        caught = true;
    }
    assert(caught);

    // 4. ColorOcTree FFI roundtrip
    auto ctree = octomap_rs::new_color_octree(0.05);
    std::vector<float> c_xyz = {1.0f, 0.0f, 0.2f, 0.0f, 1.0f, 0.3f};
    std::vector<uint8_t> c_rgb = {220, 40, 20, 30, 200, 90};
    ctree->insert_colored_point_cloud(
        rust::Slice<const float>(c_xyz.data(), c_xyz.size()),
        rust::Slice<const uint8_t>(c_rgb.data(), c_rgb.size()),
        0.0f, 0.0f, 0.0f, 10.0, false, false);
    assert(ctree->color_size() > 0);
    assert(ctree->num_colored_nodes() > 0);

    std::array<uint8_t, 3> out_rgb = {0, 0, 0};
    assert(ctree->search_color(1.0f, 0.0f, 0.2f, lo, out_rgb));
    assert(out_rgb[0] == 220 && out_rgb[1] == 40 && out_rgb[2] == 20);

    ctree->write_color_ot_file("/tmp/octomap_cxx_asan_color.ot");
    auto c_loaded = octomap_rs::read_color_ot_file("/tmp/octomap_cxx_asan_color.ot");
    assert(c_loaded->color_size() == ctree->color_size());
    assert(c_loaded->num_colored_nodes() == ctree->num_colored_nodes());

    // 5. Change detection, 3D ESDF (+ gradient), 2D OccupancyGrid, and OcTreeStamped
    tree->enable_change_detection(true);
    tree->update_node(0.5f, 0.5f, 0.5f, true, false);
    assert(tree->num_changed_keys() >= 1);
    tree->reset_change_detection();
    assert(tree->num_changed_keys() == 0);

    std::array<float, 3> emin = {-2.5f, -2.5f, -0.6f};
    std::array<float, 3> emax = {2.5f, 2.5f, 0.6f};
    auto esdf = tree->compute_esdf_signed_bbx(emin, emax, 3.0f, false);
    auto dims = esdf->esdf_dims();
    assert(dims[0] > 50 && dims[1] > 50 && dims[2] > 10);
    float dist = 0.0f;
    std::array<float, 3> grad = {0.0f, 0.0f, 0.0f};
    assert(esdf->esdf_distance_and_gradient(0.0f, 0.0f, 0.0f, dist, grad));
    assert(std::isfinite(dist));

    std::size_t gw = 0, gh = 0;
    double gox = 0.0, goy = 0.0;
    auto g2d = tree->to_occupancy_grid_2d(-0.5f, 0.5f, {-2.5f, -2.5f}, {2.5f, 2.5f}, gw, gh, gox, goy);
    assert(gw > 50 && gh > 50 && g2d.size() == gw * gh);

    auto st = octomap_rs::new_stamped_octree(0.05);
    st->insert_point_cloud_stamped(
        rust::Slice<const float>(c_xyz.data(), c_xyz.size()),
        0.0f, 0.0f, 0.0f, 500u, 10.0, false, false);
    assert(st->last_update_time() == 500u);
    assert(st->stamped_size() > 0);
    std::uint32_t ts = 0;
    assert(st->search_stamped(1.0f, 0.0f, 0.2f, lo, ts));
    assert(ts == 500u);
    assert(st->degrade_outdated_nodes_at(600u, 30u) >= 1);
    st->write_stamped_ot_file("/tmp/octomap_cxx_asan_stamped.ot");
    auto st_loaded = octomap_rs::read_stamped_ot_file("/tmp/octomap_cxx_asan_stamped.ot");
    assert(st_loaded->stamped_size() == st->stamped_size());

    // 6. `octomap_rs::compat` wrapper (upstream OctoMap method names)
    {
        using namespace octomap_rs::compat;
        OcTree ct(0.05);
        Pointcloud pc;
        pc.push_back(1.0f, 0.0f, 0.2f);
        pc.push_back(point3d(0.0f, 1.0f, 0.3f));
        ct.enableChangeDetection(true);
        ct.insertPointCloud(pc, point3d(0.0f, 0.0f, 0.0f), 10.0);
        assert(ct.size() > 0 && ct.numChangesDetected() > 0);
        assert(ct.isChangeDetectionEnabled());
        std::size_t n_changed = 0;
        for (KeyBoolMap::const_iterator it = ct.changedKeysBegin(); it != ct.changedKeysEnd(); ++it) {
            assert(it->second);  // fresh map: every voxel is newly created
            assert(ct.search(it->first).has_value());
            ++n_changed;
        }
        assert(n_changed == ct.numChangesDetected());
        ct.resetChangeDetection();
        ct.insertPointCloud(pc, point3d(0.0f, 0.0f, 0.0f), 10.0);  // same scan: nothing changes
        assert(ct.numChangesDetected() == 0 && ct.changedKeysBegin() == ct.changedKeysEnd());
        auto node = ct.search(1.0f, 0.0f, 0.2f);
        assert(node.has_value() && ct.isNodeOccupied(*node) && node->getOccupancy() > 0.5f);
        point3d c_hit;
        assert(ct.castRay(point3d(0, 0, 0.2f), point3d(1, 0, 0), c_hit, true, 10.0));
        assert(c_hit.x() > 0.9f && c_hit.x() < 1.1f);
        auto c_esdf = ct.computeEsdfBbx(point3d(-1, -1, -1), point3d(2, 2, 1), 2.0f, false, true);
        float c_dist = 0.0f;
        point3d c_grad;
        assert(c_esdf.getDistanceAndGradient(point3d(0.5f, 0.0f, 0.2f), c_dist, c_grad));
        auto c_g2d = ct.toOccupancyGrid2D(-0.5f, 0.5f, {-1.0f, -1.0f}, {2.0f, 2.0f});
        assert(c_g2d.width > 0 && c_g2d.data.size() == c_g2d.width * c_g2d.height);
        assert(!ct.toRosMsgBinary().empty());
        assert(ct.writeBinary("/tmp/octomap_cxx_compat.bt"));
        auto ct2 = OcTree::readBinaryFile("/tmp/octomap_cxx_compat.bt");
        assert(ct2.size() == ct.size());

        OcTreeStamped st_compat(0.05);
        st_compat.insertPointCloudStamped(pc, point3d(0, 0, 0), 200u, 10.0);
        assert(st_compat.getLastUpdateTime() == 200u);
        assert(st_compat.degradeOutdatedNodesAt(300u, 20u) >= 1);

        // 7. Full upstream OctoMap parity APIs (params, BBX, bounds, delete, rays, unknown, normals, leaf iterators)
        assert(currentNumThreads() >= 1);
        OcTree full(0.1);
        full.setProbHit(0.8);
        full.setProbMiss(0.3);
        full.setOccupancyThres(0.55);
        full.setClampingThresMin(0.1);
        full.setClampingThresMax(0.95);
        assert(std::abs(full.getProbHit() - 0.8) < 1e-4);
        assert(std::abs(full.getProbMiss() - 0.3) < 1e-4);
        assert(std::abs(full.getOccupancyThres() - 0.55) < 1e-4);
        assert(std::abs(full.getClampingThresMin() - 0.1) < 1e-4);
        assert(std::abs(full.getClampingThresMax() - 0.95) < 1e-4);

        // 3x3 occupied floor at z=0.05, free above at z=0.15
        for (int ix = 0; ix < 3; ++ix) {
            for (int iy = 0; iy < 3; ++iy) {
                float x = ix * 0.1f + 0.05f;
                float y = iy * 0.1f + 0.05f;
                full.updateNode(x, y, 0.05f, true);
                full.updateNode(x, y, 0.15f, false);
            }
        }
        std::vector<point3d> norms;
        assert(full.getNormals(point3d(0.15f, 0.15f, 0.05f), norms, true));
        assert(norms.size() == 1 && norms[0].z() > 0.99f);

        std::vector<point3d> ray_pts;
        assert(full.computeRay(point3d(0.05f, 0.05f, 0.05f), point3d(0.55f, 0.05f, 0.05f), ray_pts));
        assert(ray_pts.size() == 5);

        std::vector<point3d> unknown_pts;
        full.getUnknownLeafCenters(unknown_pts, point3d(0.05f, 0.05f, 0.25f), point3d(0.25f, 0.25f, 0.25f));
        assert(unknown_pts.size() == 9);

        // Metric bounds & leaf iterators
        double mnx, mny, mnz, mxx, mxy, mxz, sx, sy, sz;
        full.getMetricMin(mnx, mny, mnz);
        full.getMetricMax(mxx, mxy, mxz);
        full.getMetricSize(sx, sy, sz);
        assert(sx > 0.25 && sy > 0.25 && sz > 0.15);

        std::size_t leaf_cnt = 0, occ_cnt = 0;
        for (auto it = full.begin_leafs(), end = full.end_leafs(); it != end; ++it) {
            ++leaf_cnt;
            if (full.isNodeOccupied(*it)) ++occ_cnt;
            assert(it.getSize() > 0.0 && it.getDepth() == 16);
        }
        assert(leaf_cnt == full.getNumLeafNodes() && occ_cnt == 9);

        std::size_t bbx_cnt = 0;
        for (auto it = full.begin_leafs_bbx(point3d(0.0f, 0.0f, 0.0f), point3d(0.12f, 0.12f, 0.1f)),
                  end = full.end_leafs_bbx();
             it != end; ++it) {
            ++bbx_cnt;
        }
        assert(bbx_cnt > 0 && bbx_cnt < leaf_cnt);

        // Custom log-odds update, setNodeValue, deleteNode, toMaxLikelihood, BBX clipping
        full.updateNode(0.55f, 0.55f, 0.55f, 2.0f);
        assert(full.isOccupied(point3d(0.55f, 0.55f, 0.55f)));
        assert(full.deleteNode(0.55f, 0.55f, 0.55f));
        assert(!full.search(0.55f, 0.55f, 0.55f).has_value());

        full.setNodeValue(0.65f, 0.65f, 0.65f, 0.5f);
        full.toMaxLikelihood();

        assert(full.setBBXMin(point3d(0.0f, 0.0f, 0.0f)));
        assert(full.setBBXMax(point3d(0.5f, 0.5f, 0.5f)));
        full.useBBXLimit(true);
        assert(full.bbxSet() && full.inBBX(point3d(0.2f, 0.2f, 0.2f)) && !full.inBBX(point3d(0.9f, 0.2f, 0.2f)));
        Pointcloud ray_cloud;
        ray_cloud.push_back(0.95f, 0.15f, 0.15f);
        full.insertPointCloud(ray_cloud, point3d(0.15f, 0.15f, 0.15f), -1.0);
        assert(!full.search(0.95f, 0.15f, 0.15f).has_value());
        full.useBBXLimit(false);
        full.insertPointCloudRays(ray_cloud, point3d(0.15f, 0.15f, 0.15f), -1.0);
        assert(full.search(0.95f, 0.15f, 0.15f).has_value());

        // 8. Invalid resolution throws a clean C++ exception instead of aborting across FFI
        bool caught = false;
        try {
            OcTree bad(0.0);
            (void)bad;
        } catch (const std::exception&) {
            caught = true;
        }
        assert(caught);
        caught = false;
        try {
            OcTree bad_nan(std::numeric_limits<double>::quiet_NaN());
            (void)bad_nan;
        } catch (const std::exception&) {
            caught = true;
        }
        assert(caught);
    }

    std::cout << "CPP_CXX_ASAN_TEST_OK nodes=" << tree->size()
              << " color_nodes=" << ctree->color_size()
              << " stamped_nodes=" << st->stamped_size() << "\n";
    return 0;
}
