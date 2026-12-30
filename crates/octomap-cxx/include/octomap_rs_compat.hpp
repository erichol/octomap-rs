#pragma once
// C++17 wrapper around `octomap_rs.h` with an API close to upstream
// `octomap::OcTree`, `octomap::ColorOcTree`, `octomap::OcTreeStamped`, `octomap::Pointcloud`,
// `octomap::point3d`, and `EsdfGrid` method names for effortless migration from C++ OctoMap 1.10.
//
// These are separate types, not `octomap::OcTree`: `search()` returns a `std::optional` value instead
// of a node pointer, and `updateNode()` returns `bool`. For libraries that need the original type,
// convert with `octomap_rs_convert.hpp`.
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
#include <iterator>
#include <list>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace octomap_rs {
namespace compat {

/// Configures the global Rayon worker thread count (call once before first parallel operation).
inline bool setNumThreads(std::size_t num_threads) noexcept {
    return ::octomap_rs::set_num_threads(num_threads);
}

/// Returns the active number of Rayon worker threads.
inline std::size_t currentNumThreads() noexcept {
    return ::octomap_rs::current_num_threads();
}

/// 3D point/vector type matching `octomap::point3d` / `octomath::Vector3`.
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

/// Voxel key matching `octomap::OcTreeKey`.
struct OcTreeKey {
    std::uint16_t k[3] = {0, 0, 0};

    constexpr OcTreeKey() noexcept = default;
    constexpr OcTreeKey(std::uint16_t a, std::uint16_t b, std::uint16_t c) noexcept : k{a, b, c} {}

    constexpr const std::uint16_t& operator[](unsigned int i) const noexcept { return k[i]; }
    constexpr std::uint16_t& operator[](unsigned int i) noexcept { return k[i]; }
    constexpr bool operator==(const OcTreeKey& o) const noexcept {
        return k[0] == o.k[0] && k[1] == o.k[1] && k[2] == o.k[2];
    }
    constexpr bool operator!=(const OcTreeKey& o) const noexcept { return !(*this == o); }
};

/// Read-only stand-in for `octomap::KeyBoolMap`, used to iterate over changed voxels.
struct KeyBoolMap {
    /// Iterates over a snapshot taken by `changedKeysBegin()`; later map updates do not affect it.
    class const_iterator {
    public:
        using iterator_category = std::forward_iterator_tag;
        using value_type = std::pair<const OcTreeKey, bool>;
        using difference_type = std::ptrdiff_t;
        using pointer = const value_type*;
        using reference = const value_type&;

        const_iterator() noexcept = default;
        explicit const_iterator(std::vector<value_type> items)
            : items_(std::make_shared<const std::vector<value_type>>(std::move(items))) {}

        reference operator*() const noexcept { return (*items_)[idx_]; }
        pointer operator->() const noexcept { return &(*items_)[idx_]; }
        const_iterator& operator++() noexcept {
            ++idx_;
            return *this;
        }
        const_iterator operator++(int) noexcept {
            const_iterator copy(*this);
            ++idx_;
            return copy;
        }
        bool operator==(const const_iterator& o) const noexcept {
            if (is_end() || o.is_end()) return is_end() == o.is_end();
            return items_ == o.items_ && idx_ == o.idx_;
        }
        bool operator!=(const const_iterator& o) const noexcept { return !(*this == o); }

    private:
        bool is_end() const noexcept { return !items_ || idx_ >= items_->size(); }

        std::shared_ptr<const std::vector<value_type>> items_;
        std::size_t idx_ = 0;
    };
    using iterator = const_iterator;
};

/// Flat point cloud container matching `octomap::Pointcloud` (zero-copy to Rust).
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

/// Exact parallel 3D Euclidean Distance Field (replaces `DynamicEDTOctomap`).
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

/// Counterpart of `octomap::OcTree` backed by lock-free 64-shard `octomap-rs`.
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

    std::optional<OcTreeNode> search(const OcTreeKey& key) const noexcept {
        return search(keyToCoord(key));
    }

    /// Center of the finest-level voxel at `key`.
    point3d keyToCoord(const OcTreeKey& key) const noexcept {
        const double res = inner_->resolution();
        const auto axis = [res](std::uint16_t k) {
            return static_cast<float>((static_cast<double>(k) - 32768.0 + 0.5) * res);
        };
        return point3d(axis(key[0]), axis(key[1]), axis(key[2]));
    }

    bool isNodeOccupied(const OcTreeNode& node) const noexcept {
        return node.log_odds >= static_cast<float>(std::log(getOccupancyThres() / (1.0 - getOccupancyThres())));
    }
    bool isOccupied(const point3d& p) const noexcept {
        return inner_->is_occupied(p.x(), p.y(), p.z());
    }

    // ---- Sensor Model Parameters ----

    void setOccupancyThres(double prob) noexcept { inner_->set_occupancy_thres(prob); }
    double getOccupancyThres() const noexcept { return inner_->get_occupancy_thres(); }
    void setProbHit(double prob) noexcept { inner_->set_prob_hit(prob); }
    double getProbHit() const noexcept { return inner_->get_prob_hit(); }
    void setProbMiss(double prob) noexcept { inner_->set_prob_miss(prob); }
    double getProbMiss() const noexcept { return inner_->get_prob_miss(); }
    void setClampingThresMin(double prob) noexcept { inner_->set_clamping_thres_min(prob); }
    double getClampingThresMin() const noexcept { return inner_->get_clamping_thres_min(); }
    void setClampingThresMax(double prob) noexcept { inner_->set_clamping_thres_max(prob); }
    double getClampingThresMax() const noexcept { return inner_->get_clamping_thres_max(); }

    // ---- Workspace BBX Clipping ----

    void useBBXLimit(bool enable) noexcept { inner_->use_bbx_limit(enable); }
    bool bbxSet() const noexcept { return inner_->bbx_set(); }
    bool setBBXMin(const point3d& min) noexcept { return inner_->set_bbx_min(min.to_array()); }
    bool setBBXMax(const point3d& max) noexcept { return inner_->set_bbx_max(max.to_array()); }
    point3d getBBXMin() const noexcept { return point3d(inner_->get_bbx_min()); }
    point3d getBBXMax() const noexcept { return point3d(inner_->get_bbx_max()); }
    bool inBBX(const point3d& p) const noexcept { return inner_->in_bbx(p.x(), p.y(), p.z()); }

    // ---- Custom Log-Odds Updates, Delete & Max Likelihood ----

    bool updateNodeLogOdds(const point3d& value, float log_odds_update, bool lazy_eval = false) noexcept {
        return inner_->update_node_log_odds(value.x(), value.y(), value.z(), log_odds_update, lazy_eval);
    }
    bool updateNode(float x, float y, float z, float log_odds_update, bool lazy_eval = false) noexcept {
        return inner_->update_node_log_odds(x, y, z, log_odds_update, lazy_eval);
    }
    bool setNodeValue(const point3d& value, float log_odds_value, bool lazy_eval = false) noexcept {
        return inner_->set_node_value(value.x(), value.y(), value.z(), log_odds_value, lazy_eval);
    }
    bool setNodeValue(float x, float y, float z, float log_odds_value, bool lazy_eval = false) noexcept {
        return inner_->set_node_value(x, y, z, log_odds_value, lazy_eval);
    }
    bool deleteNode(const point3d& value) noexcept {
        return inner_->delete_node(value.x(), value.y(), value.z());
    }
    bool deleteNode(float x, float y, float z) noexcept {
        return inner_->delete_node(x, y, z);
    }
    void toMaxLikelihood() noexcept { inner_->to_max_likelihood(); }

    // ---- Rays, Frontier Unknown Centers & Surface Normals ----

    void insertPointCloudRays(
        const Pointcloud& scan,
        const point3d& sensor_origin,
        double maxrange = -1.0,
        bool lazy_eval = false) noexcept {
        inner_->insert_point_cloud_rays(
            scan.as_slice(),
            sensor_origin.x(), sensor_origin.y(), sensor_origin.z(),
            maxrange, lazy_eval);
    }

    bool computeRay(const point3d& origin, const point3d& end, std::vector<point3d>& ray) const {
        auto flat = inner_->compute_ray(
            origin.x(), origin.y(), origin.z(), end.x(), end.y(), end.z());
        ray.clear();
        ray.reserve(flat.size() / 3);
        for (std::size_t i = 0; i + 2 < flat.size(); i += 3) {
            ray.emplace_back(flat[i], flat[i + 1], flat[i + 2]);
        }
        return !ray.empty() || (origin.x() == end.x() && origin.y() == end.y() && origin.z() == end.z());
    }

    void getUnknownLeafCenters(
        std::vector<point3d>& node_centers,
        const point3d& pmin,
        const point3d& pmax,
        unsigned int depth = 0) const {
        auto flat = inner_->get_unknown_leaf_centers(
            pmin.to_array(), pmax.to_array(), static_cast<std::uint8_t>(depth));
        node_centers.clear();
        node_centers.reserve(flat.size() / 3);
        for (std::size_t i = 0; i + 2 < flat.size(); i += 3) {
            node_centers.emplace_back(flat[i], flat[i + 1], flat[i + 2]);
        }
    }

    void getUnknownLeafCenters(
        std::list<point3d>& node_centers,
        const point3d& pmin,
        const point3d& pmax,
        unsigned int depth = 0) const {
        auto flat = inner_->get_unknown_leaf_centers(
            pmin.to_array(), pmax.to_array(), static_cast<std::uint8_t>(depth));
        node_centers.clear();
        for (std::size_t i = 0; i + 2 < flat.size(); i += 3) {
            node_centers.emplace_back(flat[i], flat[i + 1], flat[i + 2]);
        }
    }

    bool getNormals(
        const point3d& point,
        std::vector<point3d>& normals,
        bool unknownStatus = true) const {
        auto flat = inner_->get_normals(point.x(), point.y(), point.z(), unknownStatus);
        normals.clear();
        normals.reserve(flat.size() / 3);
        for (std::size_t i = 0; i + 2 < flat.size(); i += 3) {
            normals.emplace_back(flat[i], flat[i + 1], flat[i + 2]);
        }
        return !normals.empty();
    }

    // ---- Metric Bounds ----

    void getMetricMin(double& x, double& y, double& z) const noexcept {
        std::array<float, 3> mn{0.0f, 0.0f, 0.0f}, mx{0.0f, 0.0f, 0.0f};
        inner_->get_metric_bounds(mn, mx);
        x = mn[0]; y = mn[1]; z = mn[2];
    }

    void getMetricMax(double& x, double& y, double& z) const noexcept {
        std::array<float, 3> mn{0.0f, 0.0f, 0.0f}, mx{0.0f, 0.0f, 0.0f};
        inner_->get_metric_bounds(mn, mx);
        x = mx[0]; y = mx[1]; z = mx[2];
    }

    void getMetricSize(double& x, double& y, double& z) const noexcept {
        std::array<float, 3> mn{0.0f, 0.0f, 0.0f}, mx{0.0f, 0.0f, 0.0f};
        if (inner_->get_metric_bounds(mn, mx)) {
            x = static_cast<double>(mx[0]) - static_cast<double>(mn[0]);
            y = static_cast<double>(mx[1]) - static_cast<double>(mn[1]);
            z = static_cast<double>(mx[2]) - static_cast<double>(mn[2]);
        } else {
            x = y = z = 0.0;
        }
    }

    // ---- Leaf Iterators (begin_leafs / begin_leafs_bbx) ----

    class leaf_iterator {
    public:
        leaf_iterator() noexcept = default;
        explicit leaf_iterator(std::vector<LeafInfo> leaves)
            : leaves_(std::make_shared<std::vector<LeafInfo>>(std::move(leaves))), idx_(0) {
            sync_node();
        }

        const OcTreeNode& operator*() const noexcept { return current_node_; }
        const OcTreeNode* operator->() const noexcept { return &current_node_; }

        leaf_iterator& operator++() noexcept {
            if (leaves_ && idx_ < leaves_->size()) {
                ++idx_;
                sync_node();
            }
            return *this;
        }

        leaf_iterator operator++(int) noexcept {
            leaf_iterator copy(*this);
            ++(*this);
            return copy;
        }

        bool operator==(const leaf_iterator& other) const noexcept {
            const bool a_end = is_end();
            const bool b_end = other.is_end();
            if (a_end && b_end) return true;
            if (a_end != b_end) return false;
            return leaves_ == other.leaves_ && idx_ == other.idx_;
        }

        bool operator!=(const leaf_iterator& other) const noexcept { return !(*this == other); }

        point3d getCoordinate() const noexcept {
            const auto& l = (*leaves_)[idx_];
            return point3d(l.x, l.y, l.z);
        }
        float getX() const noexcept { return (*leaves_)[idx_].x; }
        float getY() const noexcept { return (*leaves_)[idx_].y; }
        float getZ() const noexcept { return (*leaves_)[idx_].z; }
        double getSize() const noexcept { return static_cast<double>((*leaves_)[idx_].size); }
        unsigned int getDepth() const noexcept { return static_cast<unsigned int>((*leaves_)[idx_].depth); }

    private:
        bool is_end() const noexcept { return !leaves_ || idx_ >= leaves_->size(); }
        void sync_node() noexcept {
            if (!is_end()) {
                current_node_.log_odds = (*leaves_)[idx_].log_odds;
            }
        }

        std::shared_ptr<std::vector<LeafInfo>> leaves_;
        std::size_t idx_ = 0;
        OcTreeNode current_node_{};
    };

    using leaf_bbx_iterator = leaf_iterator;

    leaf_iterator begin_leafs() const {
        auto raw = inner_->collect_leaves();
        return leaf_iterator(std::vector<LeafInfo>(raw.begin(), raw.end()));
    }
    leaf_iterator end_leafs() const noexcept { return leaf_iterator(); }

    leaf_bbx_iterator begin_leafs_bbx(const point3d& min, const point3d& max) const {
        auto raw = inner_->collect_leaves_bbx(min.to_array(), max.to_array());
        return leaf_bbx_iterator(std::vector<LeafInfo>(raw.begin(), raw.end()));
    }
    leaf_bbx_iterator end_leafs_bbx() const noexcept { return leaf_bbx_iterator(); }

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
    bool isChangeDetectionEnabled() const noexcept { return inner_->is_change_detection_enabled(); }
    /// Iterates over `(key, newly_created)` for voxels changed since the last reset.
    KeyBoolMap::const_iterator changedKeysBegin() const {
        const auto raw = inner_->collect_changed_keys();
        std::vector<KeyBoolMap::const_iterator::value_type> items;
        items.reserve(raw.size());
        for (const auto& c : raw) {
            items.emplace_back(OcTreeKey(c.key[0], c.key[1], c.key[2]), c.created);
        }
        return KeyBoolMap::const_iterator(std::move(items));
    }
    KeyBoolMap::const_iterator changedKeysEnd() const noexcept { return {}; }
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
    std::vector<std::uint8_t> toRosMsgBinary() const {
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

/// Counterpart of `octomap::ColorOcTree`.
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

/// Counterpart of `octomap::OcTreeStamped` with fast temporal ghost-obstacle decay.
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
