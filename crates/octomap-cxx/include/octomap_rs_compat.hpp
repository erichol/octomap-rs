#pragma once
// Drop-in C++17 compatibility wrapper around `octomap_rs.h` mirroring upstream
// `octomap::OcTree`, `octomap::ColorOcTree`, `octomap::OcTreeStamped`, `octomap::Pointcloud`,
// `octomap::point3d`, and `EsdfGrid` method names for effortless migration from C++ OctoMap 1.10.
//
// Usage:
//   #include "octomap_rs_compat.hpp"
//   using namespace octomap_rs::compat;
//
//   OcTree tree(0.05);
//   Pointcloud cloud;
//   cloud.push_back(1.0f, 0.0f, 0.5f);
//   tree.insertPointCloud(cloud, point3d(0, 0, 0), /*maxrange=*/10.0);
//   point3d hit;
//   if (tree.castRay(point3d(0, 0, 0), point3d(1, 0, 0.5f), hit, true, 10.0)) { ... }
//   tree.writeBinary("map.bt");

#include "octomap_rs.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace octomap_rs {
namespace compat {

/// Drop-in 3D point/vector type matching `octomap::point3d` / `octomath::Vector3`.
struct point3d {
    float data[3];

    constexpr point3d() noexcept : data{0.0f, 0.0f, 0.0f} {}
    constexpr point3d(float x, float y, float z) noexcept : data{x, y, z} {}
    constexpr explicit point3d(const std::array<float, 3>& a) noexcept : data{a[0], a[1], a[2]} {}

    constexpr float x() const noexcept { return data[0]; }
    constexpr float y() const noexcept { return data[1]; }
    constexpr float z() const noexcept { return data[2]; }
    constexpr float& x() noexcept { return data[0]; }
    constexpr float& y() noexcept { return data[1]; }
    constexpr float& z() noexcept { return data[2]; }

    constexpr float operator()(unsigned int i) const noexcept { return data[i]; }
    constexpr float& operator()(unsigned int i) noexcept { return data[i]; }
    constexpr std::array<float, 3> to_array() const noexcept { return {data[0], data[1], data[2]}; }
};

/// Drop-in flat point cloud container matching `octomap::Pointcloud` (zero-copy to Rust).
class Pointcloud {
public:
    void reserve(std::size_t n) { xyz_.reserve(n * 3); }
    void clear() noexcept { xyz_.clear(); }
    std::size_t size() const noexcept { return xyz_.size() / 3; }
    bool empty() const noexcept { return xyz_.empty(); }

    void push_back(float x, float y, float z) {
        xyz_.push_back(x);
        xyz_.push_back(y);
        xyz_.push_back(z);
    }

    void push_back(const point3d& p) { push_back(p.x(), p.y(), p.z()); }

    point3d operator[](std::size_t i) const noexcept {
        return point3d(xyz_[i * 3], xyz_[i * 3 + 1], xyz_[i * 3 + 2]);
    }

    rust::Slice<const float> as_slice() const noexcept {
        return rust::Slice<const float>(xyz_.data(), xyz_.size());
    }

private:
    std::vector<float> xyz_;
};

/// Value-type voxel view matching `octomap::OcTreeNode` query getters.
struct OcTreeNode {
    float log_odds = 0.0f;

    constexpr float getLogOdds() const noexcept { return log_odds; }
    float getOccupancy() const noexcept { return 1.0f / (1.0f + std::exp(-log_odds)); }
};

/// Value-type colored voxel view matching `octomap::ColorOcTreeNode`.
struct ColorOcTreeNode : OcTreeNode {
    struct Color {
        std::uint8_t r = 255;
        std::uint8_t g = 255;
        std::uint8_t b = 255;
    } color;

    constexpr Color getColor() const noexcept { return color; }
};

/// Value-type stamped voxel view matching `octomap::OcTreeNodeStamped`.
struct OcTreeNodeStamped : OcTreeNode {
    std::uint32_t timestamp = 0;

    constexpr std::uint32_t getTimestamp() const noexcept { return timestamp; }
};

/// 2D projected occupancy grid matching ROS 2 `nav_msgs/msg/OccupancyGrid`.
struct OccupancyGrid2D {
    std::size_t width = 0;
    std::size_t height = 0;
    double resolution = 0.0;
    double origin_x = 0.0;
    double origin_y = 0.0;
    /// Row-major `data[y * width + x]`: `-1` unknown, `0` free, `100` occupied.
    std::vector<std::int8_t> data;
};

/// Drop-in exact parallel 3D Euclidean Distance Field (replaces `DynamicEDTOctomap`).
class EsdfGrid {
public:
    explicit EsdfGrid(rust::Box<EsdfGridRs> inner) noexcept : inner_(std::move(inner)) {}

    bool getDistance(const point3d& p, float& out_dist) const noexcept {
        return inner_->esdf_distance(p.x(), p.y(), p.z(), out_dist);
    }

    float getDistance(const point3d& p) const noexcept {
        float d = -1.0f;
        return inner_->esdf_distance(p.x(), p.y(), p.z(), d) ? d : -1.0f;
    }

    bool getDistanceAndGradient(const point3d& p, float& out_dist, point3d& out_grad) const noexcept {
        std::array<float, 3> g{0.0f, 0.0f, 0.0f};
        if (!inner_->esdf_distance_and_gradient(p.x(), p.y(), p.z(), out_dist, g)) {
            return false;
        }
        out_grad = point3d(g);
        return true;
    }

    std::array<std::size_t, 3> dims() const noexcept { return inner_->esdf_dims(); }

private:
    rust::Box<EsdfGridRs> inner_;
};

/// Drop-in replacement for `octomap::OcTree` backed by lock-free 64-shard `octomap-rs`.
class OcTree {
public:
    explicit OcTree(double resolution) : inner_(new_octree(resolution)) {}
    explicit OcTree(rust::Box<OcTreeRs> inner) noexcept : inner_(std::move(inner)) {}

    static OcTree readBinaryFile(const std::string& filename) {
        return OcTree(read_bt_file(rust::Str(filename)));
    }

    static OcTree readFile(const std::string& filename) {
        return OcTree(read_ot_file(rust::Str(filename)));
    }

    void insertPointCloud(
        const Pointcloud& scan,
        const point3d& sensor_origin,
        double maxrange = -1.0,
        bool lazy_eval = false,
        bool discretize = false) noexcept {
        inner_->insert_point_cloud(
            scan.as_slice(),
            sensor_origin.x(),
            sensor_origin.y(),
            sensor_origin.z(),
            maxrange,
            lazy_eval,
            discretize);
    }

    bool insertRay(
        const point3d& origin,
        const point3d& end,
        double maxrange = -1.0,
        bool lazy_eval = false) noexcept {
        return inner_->insert_ray(
            origin.x(), origin.y(), origin.z(),
            end.x(), end.y(), end.z(),
            maxrange, lazy_eval);
    }

    bool updateNode(const point3d& value, bool occupied, bool lazy_eval = false) noexcept {
        return inner_->update_node(value.x(), value.y(), value.z(), occupied, lazy_eval);
    }

    bool updateNode(float x, float y, float z, bool occupied, bool lazy_eval = false) noexcept {
        return inner_->update_node(x, y, z, occupied, lazy_eval);
    }

    std::optional<OcTreeNode> search(const point3d& value) const noexcept {
        float lo = 0.0f;
        if (inner_->search(value.x(), value.y(), value.z(), lo)) {
            return OcTreeNode{lo};
        }
        return std::nullopt;
    }

    std::optional<OcTreeNode> search(float x, float y, float z) const noexcept {
        return search(point3d(x, y, z));
    }

    bool isNodeOccupied(const OcTreeNode& node) const noexcept { return node.log_odds >= 0.0f; }
    bool isOccupied(const point3d& p) const noexcept {
        return inner_->is_occupied(p.x(), p.y(), p.z());
    }

    bool castRay(
        const point3d& origin,
        const point3d& direction,
        point3d& end,
        bool ignoreUnknownCells = false,
        double maxRange = -1.0) const noexcept {
        std::array<float, 3> hit{0.0f, 0.0f, 0.0f};
        if (!inner_->cast_ray(
                origin.x(), origin.y(), origin.z(),
                direction.x(), direction.y(), direction.z(),
                ignoreUnknownCells, maxRange, hit)) {
            return false;
        }
        end = point3d(hit);
        return true;
    }

    void prune() noexcept { inner_->prune(); }
    void expand() noexcept { inner_->expand(); }
    void updateInnerOccupancy() noexcept { inner_->update_inner_occupancy(); }
    void clear() noexcept { inner_->clear(); }

    void enableChangeDetection(bool enable) noexcept { inner_->enable_change_detection(enable); }
    std::size_t numChangesDetected() const noexcept { return inner_->num_changed_keys(); }
    void resetChangeDetection() noexcept { inner_->reset_change_detection(); }

    bool writeBinary(const std::string& filename) {
        inner_->write_bt_file(rust::Str(filename));
        return true;
    }

    bool write(const std::string& filename) const {
        inner_->write_ot_file(rust::Str(filename));
        return true;
    }

    bool readBinary(const std::string& filename) {
        inner_ = read_bt_file(rust::Str(filename));
        return true;
    }

    /// Raw `.bt` payload compatible with ROS 2 `octomap_msgs/msg/Octomap.data` (`binary = true`).
    std::vector<std::uint8_t> toRosMsgBinary() {
        auto v = inner_->to_ros_msg_binary();
        return std::vector<std::uint8_t>(v.begin(), v.end());
    }

    /// Raw `.ot` payload compatible with ROS 2 `octomap_msgs/msg/Octomap.data` (`binary = false`).
    std::vector<std::uint8_t> toRosMsgFull() const {
        auto v = inner_->to_ros_msg_full();
        return std::vector<std::uint8_t>(v.begin(), v.end());
    }

    /// Parallel exact 3D Euclidean Distance Field over `[bbx_min, bbx_max]`.
    EsdfGrid computeEsdfBbx(
        const point3d& bbx_min,
        const point3d& bbx_max,
        float max_dist = 5.0f,
        bool unknown_as_occupied = false,
        bool is_signed = false) const {
        if (is_signed) {
            return EsdfGrid(inner_->compute_esdf_signed_bbx(
                bbx_min.to_array(), bbx_max.to_array(), max_dist, unknown_as_occupied));
        }
        return EsdfGrid(inner_->compute_esdf_bbx(
            bbx_min.to_array(), bbx_max.to_array(), max_dist, unknown_as_occupied));
    }

    /// Projects height slice `[z_min, z_max]` into a ROS 2 `nav_msgs/OccupancyGrid`.
    OccupancyGrid2D toOccupancyGrid2D(
        float z_min,
        float z_max,
        std::array<float, 2> min_xy,
        std::array<float, 2> max_xy) const {
        OccupancyGrid2D g;
        g.resolution = inner_->resolution();
        auto raw = inner_->to_occupancy_grid_2d(
            z_min, z_max, min_xy, max_xy, g.width, g.height, g.origin_x, g.origin_y);
        g.data.assign(raw.begin(), raw.end());
        return g;
    }

    std::size_t size() const noexcept { return inner_->size(); }
    std::size_t getNumLeafNodes() const noexcept { return inner_->num_leaf_nodes(); }
    double getResolution() const noexcept { return inner_->resolution(); }
    std::size_t memoryUsage() const noexcept { return inner_->memory_usage(); }

    OcTreeRs& raw() noexcept { return *inner_; }
    const OcTreeRs& raw() const noexcept { return *inner_; }

private:
    rust::Box<OcTreeRs> inner_;
};

/// Drop-in replacement for `octomap::ColorOcTree`.
class ColorOcTree {
public:
    explicit ColorOcTree(double resolution) : inner_(new_color_octree(resolution)) {}
    explicit ColorOcTree(rust::Box<ColorOcTreeRs> inner) noexcept : inner_(std::move(inner)) {}

    static ColorOcTree readFile(const std::string& filename) {
        return ColorOcTree(read_color_ot_file(rust::Str(filename)));
    }

    void insertColoredPointCloud(
        const Pointcloud& scan,
        const std::vector<std::uint8_t>& rgb,
        const point3d& sensor_origin,
        double maxrange = -1.0,
        bool lazy_eval = false,
        bool discretize = false) noexcept {
        inner_->insert_colored_point_cloud(
            scan.as_slice(),
            rust::Slice<const std::uint8_t>(rgb.data(), rgb.size()),
            sensor_origin.x(),
            sensor_origin.y(),
            sensor_origin.z(),
            maxrange,
            lazy_eval,
            discretize);
    }

    bool updateNode(const point3d& p, bool occupied, bool lazy_eval = false) noexcept {
        return inner_->update_color_node(p.x(), p.y(), p.z(), occupied, lazy_eval);
    }

    bool setNodeColor(float x, float y, float z, std::uint8_t r, std::uint8_t g, std::uint8_t b) noexcept {
        return inner_->set_node_color(x, y, z, r, g, b);
    }

    bool averageNodeColor(float x, float y, float z, std::uint8_t r, std::uint8_t g, std::uint8_t b) noexcept {
        return inner_->average_node_color(x, y, z, r, g, b);
    }

    bool integrateNodeColor(float x, float y, float z, std::uint8_t r, std::uint8_t g, std::uint8_t b) noexcept {
        return inner_->integrate_node_color(x, y, z, r, g, b);
    }

    std::optional<ColorOcTreeNode> search(float x, float y, float z) const noexcept {
        float lo = 0.0f;
        std::array<std::uint8_t, 3> rgb{255, 255, 255};
        if (inner_->search_color(x, y, z, lo, rgb)) {
            ColorOcTreeNode n;
            n.log_odds = lo;
            n.color = {rgb[0], rgb[1], rgb[2]};
            return n;
        }
        return std::nullopt;
    }

    void prune() noexcept { inner_->prune_color(); }
    void updateInnerOccupancy() noexcept { inner_->update_color_inner_occupancy(); }
    bool write(const std::string& filename) const {
        inner_->write_color_ot_file(rust::Str(filename));
        return true;
    }
    bool writeBinary(const std::string& filename) {
        inner_->write_color_bt_file(rust::Str(filename));
        return true;
    }
    std::size_t size() const noexcept { return inner_->color_size(); }
    std::size_t numColoredNodes() const noexcept { return inner_->num_colored_nodes(); }

private:
    rust::Box<ColorOcTreeRs> inner_;
};

/// Drop-in replacement for `octomap::OcTreeStamped` with fast temporal ghost-obstacle decay.
class OcTreeStamped {
public:
    explicit OcTreeStamped(double resolution) : inner_(new_stamped_octree(resolution)) {}
    explicit OcTreeStamped(rust::Box<OcTreeStampedRs> inner) noexcept : inner_(std::move(inner)) {}

    static OcTreeStamped readFile(const std::string& filename) {
        return OcTreeStamped(read_stamped_ot_file(rust::Str(filename)));
    }

    void insertPointCloudStamped(
        const Pointcloud& scan,
        const point3d& sensor_origin,
        std::uint32_t timestamp,
        double maxrange = -1.0,
        bool lazy_eval = false,
        bool discretize = false) noexcept {
        inner_->insert_point_cloud_stamped(
            scan.as_slice(),
            sensor_origin.x(),
            sensor_origin.y(),
            sensor_origin.z(),
            timestamp,
            maxrange,
            lazy_eval,
            discretize);
    }

    std::size_t degradeOutdatedNodes(std::uint32_t time_thres) noexcept {
        return inner_->degrade_outdated_nodes(time_thres);
    }

    std::size_t degradeOutdatedNodesAt(std::uint32_t current_time, std::uint32_t time_thres) noexcept {
        return inner_->degrade_outdated_nodes_at(current_time, time_thres);
    }

    std::optional<OcTreeNodeStamped> search(float x, float y, float z) const noexcept {
        float lo = 0.0f;
        std::uint32_t ts = 0;
        if (inner_->search_stamped(x, y, z, lo, ts)) {
            OcTreeNodeStamped n;
            n.log_odds = lo;
            n.timestamp = ts;
            return n;
        }
        return std::nullopt;
    }

    bool write(const std::string& filename) const {
        inner_->write_stamped_ot_file(rust::Str(filename));
        return true;
    }

    std::size_t size() const noexcept { return inner_->stamped_size(); }
    std::uint32_t getLastUpdateTime() const noexcept { return inner_->last_update_time(); }

private:
    rust::Box<OcTreeStampedRs> inner_;
};

} // namespace compat
} // namespace octomap_rs
