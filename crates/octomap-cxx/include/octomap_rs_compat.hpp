#pragma once
// C++17 wrapper around `octomap_rs.h` with the everyday API of upstream OctoMap 1.10:
// `octomap::OcTree`, `ColorOcTree`, `OcTreeStamped`, `Pointcloud`, `point3d`, `pose6d`, `OcTreeKey`.
//
// Differences to upstream:
// - `search()` and `updateNode()` return a value (`NodeResult`), not a node pointer. Write
//   `auto n = tree.search(p);`. `if (n)`, `n == nullptr`, `*n` and `n->getOccupancy()` work as before,
//   but changing the returned node does not change the map: use `updateNode()` or `setNodeValue()`.
// - Leaf iterators visit the same leaves in a different order, over a snapshot of the map.
// - There is no access to inner nodes (`getRoot()`, `getNodeChild()`, `begin_tree()`) and no
//   deriving from the tree classes to add node types.
// These are separate types, not `octomap::OcTree`. For libraries that need the original type,
// convert with `octomap_rs_convert.hpp`.
//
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

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <exception>
#include <fstream>
#include <functional>
#include <istream>
#include <iterator>
#include <limits>
#include <list>
#include <memory>
#include <optional>
#include <ostream>
#include <sstream>
#include <string>
#include <type_traits>
#include <unordered_set>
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

/// Log-odds of a probability, and back.
inline float logodds(double probability) { return static_cast<float>(std::log(probability / (1 - probability))); }
inline double probability(double logodds) { return 1. - (1. / (1. + std::exp(logodds))); }

namespace detail {
/// Rounds to `float`. GCC 11 and 12 can skip this rounding when they vectorize (`-O3`, in GCC 12 also
/// `-O2`) and the value is used as a `double` again. The empty `asm` forces the value to be stored.
inline float to_float(double v) noexcept {
    float f = static_cast<float>(v);
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ == 11 || __GNUC__ == 12)
    __asm__("" : "+m"(f));
#endif
    return f;
}
} // namespace detail

/// 3D point/vector type matching `octomap::point3d` / `octomath::Vector3`.
struct point3d {
    float data[3];

    constexpr point3d() noexcept : data{0.0f, 0.0f, 0.0f} {}
    constexpr point3d(float x, float y, float z) noexcept : data{x, y, z} {}
    constexpr explicit point3d(const std::array<float, 3>& a) noexcept : data{a[0], a[1], a[2]} {}

    constexpr const float& x() const noexcept { return data[0]; }
    constexpr const float& y() const noexcept { return data[1]; }
    constexpr const float& z() const noexcept { return data[2]; }
    constexpr float& x() noexcept { return data[0]; }
    constexpr float& y() noexcept { return data[1]; }
    constexpr float& z() noexcept { return data[2]; }
    constexpr const float& roll() const noexcept { return data[0]; }
    constexpr const float& pitch() const noexcept { return data[1]; }
    constexpr const float& yaw() const noexcept { return data[2]; }
    constexpr float& roll() noexcept { return data[0]; }
    constexpr float& pitch() noexcept { return data[1]; }
    constexpr float& yaw() noexcept { return data[2]; }

    constexpr const float& operator()(unsigned int i) const noexcept { return data[i]; }
    constexpr float& operator()(unsigned int i) noexcept { return data[i]; }
    constexpr std::array<float, 3> to_array() const noexcept { return {data[0], data[1], data[2]}; }

    constexpr point3d operator-() const noexcept { return {-data[0], -data[1], -data[2]}; }
    constexpr point3d operator+(const point3d& o) const noexcept {
        return {data[0] + o.data[0], data[1] + o.data[1], data[2] + o.data[2]};
    }
    constexpr point3d operator-(const point3d& o) const noexcept {
        return {data[0] - o.data[0], data[1] - o.data[1], data[2] - o.data[2]};
    }
    constexpr point3d operator*(float f) const noexcept { return {data[0] * f, data[1] * f, data[2] * f}; }
    constexpr void operator+=(const point3d& o) noexcept { *this = *this + o; }
    constexpr void operator-=(const point3d& o) noexcept { *this = *this - o; }
    constexpr void operator*=(float f) noexcept { *this = *this * f; }
    constexpr void operator/=(float f) noexcept {
        for (float& v : data) v /= f;
    }
    constexpr bool operator==(const point3d& o) const noexcept {
        return data[0] == o.data[0] && data[1] == o.data[1] && data[2] == o.data[2];
    }
    constexpr bool operator!=(const point3d& o) const noexcept { return !(*this == o); }
    constexpr bool operator<(const point3d& o) const noexcept {
        for (int i = 0; i < 3; ++i) {
            if (data[i] != o.data[i]) return data[i] < o.data[i];
        }
        return false;
    }

    constexpr point3d cross(const point3d& o) const noexcept {
        return {y() * o.z() - z() * o.y(), z() * o.x() - x() * o.z(), x() * o.y() - y() * o.x()};
    }
    constexpr double dot(const point3d& o) const noexcept { return x() * o.x() + y() * o.y() + z() * o.z(); }
    constexpr double norm_sq() const noexcept { return x() * x() + y() * y() + z() * z(); }
    double norm() const noexcept { return std::sqrt(norm_sq()); }
    point3d& normalize() noexcept {
        const double len = norm();
        if (len > 0) *this /= static_cast<float>(len);
        return *this;
    }
    point3d normalized() const noexcept {
        point3d result(*this);
        return result.normalize();
    }
    double angleTo(const point3d& o) const noexcept { return std::acos(dot(o) / (norm() * o.norm())); }
    double distance(const point3d& o) const noexcept {
        const double dx = x() - o.x(), dy = y() - o.y(), dz = z() - o.z();
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    }
    double distanceXY(const point3d& o) const noexcept {
        const double dx = x() - o.x(), dy = y() - o.y();
        return std::sqrt(dx * dx + dy * dy);
    }
};
static_assert(sizeof(point3d) == 3 * sizeof(float), "point clouds are passed to Rust as flat floats");

inline std::ostream& operator<<(std::ostream& out, const point3d& v) {
    return out << '(' << v.x() << ' ' << v.y() << ' ' << v.z() << ')';
}

using Vector3 = point3d;
using point3d_collection = std::vector<point3d>;
using point3d_list = std::list<point3d>;

/// Rotation matching `octomath::Quaternion` (order `u, x, y, z`).
class Quaternion {
public:
    Quaternion() noexcept = default;
    Quaternion(float u, float x, float y, float z) noexcept : data_{u, x, y, z} {}
    explicit Quaternion(const point3d& rpy) noexcept : Quaternion(double(rpy.roll()), double(rpy.pitch()), double(rpy.yaw())) {}
    Quaternion(const point3d& axis, double angle) noexcept {
        const double sa = std::sin(angle / 2), ca = std::cos(angle / 2);
        data_ = {detail::to_float(ca), detail::to_float(axis.x() * sa), detail::to_float(axis.y() * sa), detail::to_float(axis.z() * sa)};
    }
    Quaternion(double roll, double pitch, double yaw) noexcept {
        const double sr = std::sin(roll), sp = std::sin(pitch), sy = std::sin(yaw);
        const double cr = std::cos(roll), cp = std::cos(pitch), cy = std::cos(yaw);
        const double m[3][3] = {{cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr},
                                {sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr},
                                {-sp, cp * sr, cp * cr}};
        const auto half_root = [](double v) { return detail::to_float(std::sqrt(std::max(0., v)) / 2.0); };
        const auto signed_as = [](float v, double sign) { return sign >= 0 ? std::fabs(v) : -std::fabs(v); };
        data_ = {half_root(1 + m[0][0] + m[1][1] + m[2][2]),
                 signed_as(half_root(1 + m[0][0] - m[1][1] - m[2][2]), m[2][1] - m[1][2]),
                 signed_as(half_root(1 - m[0][0] + m[1][1] - m[2][2]), m[0][2] - m[2][0]),
                 signed_as(half_root(1 - m[0][0] - m[1][1] + m[2][2]), m[1][0] - m[0][1])};
    }

    const float& operator()(unsigned int i) const noexcept { return data_[i]; }
    float& operator()(unsigned int i) noexcept { return data_[i]; }
    const float& u() const noexcept { return data_[0]; }
    const float& x() const noexcept { return data_[1]; }
    const float& y() const noexcept { return data_[2]; }
    const float& z() const noexcept { return data_[3]; }
    float& u() noexcept { return data_[0]; }
    float& x() noexcept { return data_[1]; }
    float& y() noexcept { return data_[2]; }
    float& z() noexcept { return data_[3]; }

    bool operator==(const Quaternion& o) const noexcept { return data_ == o.data_; }
    bool operator!=(const Quaternion& o) const noexcept { return !(*this == o); }

    float norm() const noexcept {
        double n = 0;
        for (float v : data_) n += v * v;
        return static_cast<float>(std::sqrt(n));
    }
    Quaternion& normalize() noexcept {
        const float len = norm();
        if (len > 0) {
            for (float& v : data_) v /= len;
        }
        return *this;
    }
    Quaternion normalized() const noexcept {
        Quaternion q(*this);
        return q.normalize();
    }
    Quaternion inv() const noexcept { return {u(), -x(), -y(), -z()}; }
    Quaternion& inv_IP() noexcept { return *this = inv(); }
    Quaternion operator*(const Quaternion& o) const noexcept {
        return {u() * o.u() - x() * o.x() - y() * o.y() - z() * o.z(),
                y() * o.z() - o.y() * z() + u() * o.x() + o.u() * x(),
                z() * o.x() - o.z() * x() + u() * o.y() + o.u() * y(),
                x() * o.y() - o.x() * y() + u() * o.z() + o.u() * z()};
    }
    point3d rotate(const point3d& v) const noexcept {
        const Quaternion q = *this * Quaternion(0, v.x(), v.y(), v.z()) * inv();
        return {q.x(), q.y(), q.z()};
    }
    point3d toEuler() const noexcept {
        const double n = norm();
        const double s = n > 0 ? 2. / (n * n) : 0.;
        const double xs = x() * s, ys = y() * s, zs = z() * s;
        const double r00 = 1.0 - (y() * ys + z() * zs), r10 = x() * ys + u() * zs;
        const double r20 = x() * zs - u() * ys, r21 = y() * zs + u() * xs, r22 = 1.0 - (x() * xs + y() * ys);
        return {detail::to_float(std::atan2(r21, r22)), detail::to_float(std::atan2(-r20, std::sqrt(r21 * r21 + r22 * r22))),
                detail::to_float(std::atan2(r10, r00))};
    }

private:
    std::array<float, 4> data_{1.0f, 0.0f, 0.0f, 0.0f};
};

/// Pose matching `octomap::pose6d` / `octomath::Pose6D`.
class Pose6D {
public:
    Pose6D() noexcept = default;
    Pose6D(const point3d& trans, const Quaternion& rot) noexcept : trans_(trans), rot_(rot) {}
    Pose6D(float x, float y, float z, double roll, double pitch, double yaw) noexcept
        : trans_(x, y, z), rot_(roll, pitch, yaw) {}

    point3d& trans() noexcept { return trans_; }
    const point3d& trans() const noexcept { return trans_; }
    Quaternion& rot() noexcept { return rot_; }
    const Quaternion& rot() const noexcept { return rot_; }
    const float& x() const noexcept { return trans_.x(); }
    const float& y() const noexcept { return trans_.y(); }
    const float& z() const noexcept { return trans_.z(); }
    double roll() const noexcept { return rot_.toEuler().roll(); }
    double pitch() const noexcept { return rot_.toEuler().pitch(); }
    double yaw() const noexcept { return rot_.toEuler().yaw(); }

    point3d transform(const point3d& v) const noexcept { return rot_.rotate(v) + trans_; }
    Pose6D inv() const noexcept {
        const Quaternion q = rot_.inv().normalized();
        return {q.rotate(-trans_), q};
    }
    Pose6D& inv_IP() noexcept { return *this = inv(); }
    Pose6D operator*(const Pose6D& o) const noexcept { return {transform(o.trans_), (rot_ * o.rot_).normalized()}; }
    const Pose6D& operator*=(const Pose6D& o) noexcept {
        trans_ = transform(o.trans_);
        rot_ = rot_ * o.rot_;
        return *this;
    }
    double distance(const Pose6D& o) const noexcept { return trans_.distance(o.trans_); }
    double transLength() const noexcept { return std::sqrt(x() * x() + y() * y() + z() * z()); }
    bool operator==(const Pose6D& o) const noexcept { return trans_ == o.trans_ && rot_ == o.rot_; }
    bool operator!=(const Pose6D& o) const noexcept { return !(*this == o); }

private:
    point3d trans_;
    Quaternion rot_;
};
using pose6d = Pose6D;

using key_type = std::uint16_t;

/// Voxel key matching `octomap::OcTreeKey`.
struct OcTreeKey {
    key_type k[3] = {0, 0, 0};

    constexpr OcTreeKey() noexcept = default;
    constexpr OcTreeKey(key_type a, key_type b, key_type c) noexcept : k{a, b, c} {}

    constexpr const key_type& operator[](unsigned int i) const noexcept { return k[i]; }
    constexpr key_type& operator[](unsigned int i) noexcept { return k[i]; }
    constexpr bool operator==(const OcTreeKey& o) const noexcept {
        return k[0] == o.k[0] && k[1] == o.k[1] && k[2] == o.k[2];
    }
    constexpr bool operator!=(const OcTreeKey& o) const noexcept { return !(*this == o); }
    constexpr std::array<key_type, 3> to_array() const noexcept { return {k[0], k[1], k[2]}; }

    struct KeyHash {
        std::size_t operator()(const OcTreeKey& key) const noexcept {
            return static_cast<std::size_t>(key.k[0]) + 1447 * static_cast<std::size_t>(key.k[1]) +
                   345637 * static_cast<std::size_t>(key.k[2]);
        }
    };
};

using KeySet = std::unordered_set<OcTreeKey, OcTreeKey::KeyHash>;

/// Keys traversed by a ray, matching `octomap::KeyRay`.
class KeyRay {
public:
    using iterator = std::vector<OcTreeKey>::iterator;
    using const_iterator = std::vector<OcTreeKey>::const_iterator;
    using reverse_iterator = std::vector<OcTreeKey>::reverse_iterator;

    void reset() noexcept { ray_.clear(); }
    void addKey(const OcTreeKey& k) { ray_.push_back(k); }
    std::size_t size() const noexcept { return ray_.size(); }
    std::size_t sizeMax() const noexcept { return 100000; }
    iterator begin() noexcept { return ray_.begin(); }
    iterator end() noexcept { return ray_.end(); }
    const_iterator begin() const noexcept { return ray_.begin(); }
    const_iterator end() const noexcept { return ray_.end(); }
    reverse_iterator rbegin() noexcept { return ray_.rbegin(); }
    reverse_iterator rend() noexcept { return ray_.rend(); }

private:
    std::vector<OcTreeKey> ray_;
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

/// Point cloud matching `octomap::Pointcloud` (passed to Rust without copying).
class Pointcloud {
public:
    using iterator = point3d_collection::iterator;
    using const_iterator = point3d_collection::const_iterator;

    void reserve(std::size_t n) { points_.reserve(n); }
    void clear() noexcept { points_.clear(); }
    std::size_t size() const noexcept { return points_.size(); }
    bool empty() const noexcept { return points_.empty(); }

    void push_back(float x, float y, float z) { points_.emplace_back(x, y, z); }
    void push_back(const point3d& p) { points_.push_back(p); }
    void push_back(const Pointcloud& other) {
        points_.reserve(size() + other.size());
        for (std::size_t i = 0, n = other.size(); i < n; ++i) points_.push_back(other.points_[i]);
    }

    const point3d& operator[](std::size_t i) const noexcept { return points_[i]; }
    point3d& operator[](std::size_t i) noexcept { return points_[i]; }
    point3d getPoint(unsigned int i) const noexcept { return i < size() ? points_[i] : point3d(); }
    iterator begin() noexcept { return points_.begin(); }
    iterator end() noexcept { return points_.end(); }
    const_iterator begin() const noexcept { return points_.begin(); }
    const_iterator end() const noexcept { return points_.end(); }
    point3d back() const noexcept { return points_.back(); }

    void transform(const pose6d& pose) {
        for (point3d& p : points_) p = pose.transform(p);
    }
    void calcBBX(point3d& lower, point3d& upper) const {
        constexpr float big = std::numeric_limits<float>::max();
        lower = point3d(big, big, big);
        upper = point3d(-big, -big, -big);
        for (const point3d& p : points_) {
            for (int i = 0; i < 3; ++i) {
                lower.data[i] = std::min(lower.data[i], p.data[i]);
                upper.data[i] = std::max(upper.data[i], p.data[i]);
            }
        }
    }
    /// Keeps only the points inside the box.
    void crop(const point3d& lower, const point3d& upper) {
        const auto outside = [&](const point3d& p) {
            return !(p.x() >= lower.x() && p.y() >= lower.y() && p.z() >= lower.z() && p.x() <= upper.x() &&
                     p.y() <= upper.y() && p.z() <= upper.z());
        };
        points_.erase(std::remove_if(points_.begin(), points_.end(), outside), points_.end());
    }
    /// Removes points closer than `thres` to the origin.
    void minDist(double thres) {
        const auto close = [&](const point3d& p) { return !(p.norm() > thres); };
        points_.erase(std::remove_if(points_.begin(), points_.end(), close), points_.end());
    }

    rust::Slice<const float> as_slice() const noexcept {
        if (points_.empty()) return {};
        return rust::Slice<const float>(points_.front().data, points_.size() * 3);
    }

private:
    point3d_collection points_;
};

/// Voxel value matching the getters of `octomap::OcTreeNode`.
struct OcTreeNode {
    float log_odds = 0.0f;

    constexpr float getLogOdds() const noexcept { return log_odds; }
    constexpr float getValue() const noexcept { return log_odds; }
    double getOccupancy() const noexcept { return probability(log_odds); }
};

/// Colored voxel value matching the getters of `octomap::ColorOcTreeNode`.
struct ColorOcTreeNode : OcTreeNode {
    struct Color {
        std::uint8_t r = 255;
        std::uint8_t g = 255;
        std::uint8_t b = 255;
        constexpr bool operator==(const Color& o) const noexcept { return r == o.r && g == o.g && b == o.b; }
        constexpr bool operator!=(const Color& o) const noexcept { return !(*this == o); }
    } color;

    constexpr Color getColor() const noexcept { return color; }
    constexpr bool isColorSet() const noexcept { return color != Color(); }
};

/// Timestamped voxel value matching the getters of `octomap::OcTreeNodeStamped`.
struct OcTreeNodeStamped : OcTreeNode {
    std::uint32_t timestamp = 0;

    constexpr std::uint32_t getTimestamp() const noexcept { return timestamp; }
};

/// What `search()` and `updateNode()` return instead of a node pointer. Empty if there is no voxel.
template <typename NodeT>
struct NodeResult : std::optional<NodeT> {
    using std::optional<NodeT>::optional;
    friend constexpr bool operator==(const NodeResult& n, std::nullptr_t) noexcept { return !n.has_value(); }
    friend constexpr bool operator!=(const NodeResult& n, std::nullptr_t) noexcept { return n.has_value(); }
    friend constexpr bool operator==(std::nullptr_t, const NodeResult& n) noexcept { return !n.has_value(); }
    friend constexpr bool operator!=(std::nullptr_t, const NodeResult& n) noexcept { return n.has_value(); }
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

namespace detail {

template <typename NodeT>
NodeT makeNode(float log_odds, std::uint32_t extra) noexcept {
    NodeT n;
    n.log_odds = log_odds;
    if constexpr (std::is_same_v<NodeT, ColorOcTreeNode>) {
        n.color = {std::uint8_t(extra >> 16), std::uint8_t(extra >> 8), std::uint8_t(extra)};
    } else if constexpr (std::is_same_v<NodeT, OcTreeNodeStamped>) {
        n.timestamp = extra;
    }
    return n;
}

inline std::string readAll(std::istream& in) {
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}
inline rust::Slice<const std::uint8_t> asBytes(const std::string& s) {
    return {reinterpret_cast<const std::uint8_t*>(s.data()), s.size()};
}
inline bool writeAll(std::ostream& out, const rust::Vec<std::uint8_t>& bytes) {
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return bool(out);
}

/// Everything the three tree types have in common. `Derived` provides `tree()`, `treeMut()`,
/// `find(key, depth)`, `applyLogOdds(...)` and `leaves(max_depth)`.
template <typename Derived, typename NodeT>
class OcTreeApi {
public:
    using NodeType = NodeT;

    // ---- Tree properties ----

    static constexpr unsigned int getTreeDepth() noexcept { return 16; }
    double getResolution() const noexcept { return tree().resolution(); }
    double getNodeSize(unsigned int depth) const noexcept {
        return getResolution() * static_cast<double>(1u << (16 - depth));
    }
    /// Changes the voxel size. As in OctoMap, existing voxels keep their keys, so the map is scaled.
    void setResolution(double r) { self().treeMut().set_resolution(r); }
    std::size_t size() const noexcept { return tree().size(); }
    std::size_t calcNumNodes() const noexcept { return size(); }
    std::size_t getNumLeafNodes() const noexcept { return tree().num_leaf_nodes(); }
    /// Bytes used by the occupancy data.
    std::size_t memoryUsage() const noexcept { return tree().memory_usage(); }

    // ---- Coordinates and keys ----

    key_type coordToKey(double c) const noexcept {
        return static_cast<key_type>(static_cast<int>(std::floor(factor() * c)) + 32768);
    }
    key_type coordToKey(double c, unsigned int depth) const noexcept { return adjustKeyAtDepth(coordToKey(c), depth); }
    OcTreeKey coordToKey(const point3d& p) const noexcept { return coordToKey(p.x(), p.y(), p.z()); }
    OcTreeKey coordToKey(double x, double y, double z) const noexcept {
        return {coordToKey(x), coordToKey(y), coordToKey(z)};
    }
    OcTreeKey coordToKey(const point3d& p, unsigned int depth) const noexcept {
        return adjustKeyAtDepth(coordToKey(p), depth);
    }
    OcTreeKey coordToKey(double x, double y, double z, unsigned int depth) const noexcept {
        return adjustKeyAtDepth(coordToKey(x, y, z), depth);
    }

    bool coordToKeyChecked(double c, key_type& key) const noexcept {
        const double cell = std::floor(factor() * c);
        if (!(cell >= -32768.0 && cell < 32768.0)) return false;
        key = static_cast<key_type>(static_cast<int>(cell) + 32768);
        return true;
    }
    bool coordToKeyChecked(double c, unsigned int depth, key_type& key) const noexcept {
        if (!coordToKeyChecked(c, key)) return false;
        key = adjustKeyAtDepth(key, depth);
        return true;
    }
    bool coordToKeyChecked(double x, double y, double z, OcTreeKey& key) const noexcept {
        return coordToKeyChecked(x, key[0]) && coordToKeyChecked(y, key[1]) && coordToKeyChecked(z, key[2]);
    }
    bool coordToKeyChecked(double x, double y, double z, unsigned int depth, OcTreeKey& key) const noexcept {
        if (!coordToKeyChecked(x, y, z, key)) return false;
        key = adjustKeyAtDepth(key, depth);
        return true;
    }
    bool coordToKeyChecked(const point3d& p, OcTreeKey& key) const noexcept {
        return coordToKeyChecked(double(p.x()), double(p.y()), double(p.z()), key);
    }
    bool coordToKeyChecked(const point3d& p, unsigned int depth, OcTreeKey& key) const noexcept {
        return coordToKeyChecked(double(p.x()), double(p.y()), double(p.z()), depth, key);
    }

    static key_type adjustKeyAtDepth(key_type key, unsigned int depth) noexcept {
        const unsigned int diff = 16 - depth;
        if (diff == 0) return key;
        return static_cast<key_type>((((key - 32768) >> diff) * (1 << diff)) + (1 << (diff - 1)) + 32768);
    }
    static OcTreeKey adjustKeyAtDepth(const OcTreeKey& key, unsigned int depth) noexcept {
        return {adjustKeyAtDepth(key[0], depth), adjustKeyAtDepth(key[1], depth), adjustKeyAtDepth(key[2], depth)};
    }

    double keyToCoord(key_type key) const noexcept { return (double(int(key) - 32768) + 0.5) * getResolution(); }
    double keyToCoord(key_type key, unsigned int depth) const noexcept {
        if (depth == 0) return 0.0;
        if (depth == 16) return keyToCoord(key);
        return (std::floor((double(key) - 32768.0) / double(1 << (16 - depth))) + 0.5) * getNodeSize(depth);
    }
    point3d keyToCoord(const OcTreeKey& key) const noexcept { return keyToCoord(key, 16); }
    point3d keyToCoord(const OcTreeKey& key, unsigned int depth) const noexcept {
        return {detail::to_float(keyToCoord(key[0], depth)), detail::to_float(keyToCoord(key[1], depth)), detail::to_float(keyToCoord(key[2], depth))};
    }

    // ---- Reading voxels ----

    NodeResult<NodeT> search(const OcTreeKey& key, unsigned int depth = 0) const noexcept {
        return self().find(key, static_cast<std::uint8_t>(depth));
    }
    NodeResult<NodeT> search(double x, double y, double z, unsigned int depth = 0) const noexcept {
        OcTreeKey key;
        if (!coordToKeyChecked(x, y, z, key)) return {};
        return search(key, depth);
    }
    NodeResult<NodeT> search(const point3d& p, unsigned int depth = 0) const noexcept {
        return search(double(p.x()), double(p.y()), double(p.z()), depth);
    }

    bool isNodeOccupied(const OcTreeNode& n) const noexcept { return n.log_odds >= getOccupancyThresLog(); }
    bool isNodeOccupied(const OcTreeNode* n) const noexcept { return isNodeOccupied(*n); }
    bool isNodeOccupied(const NodeResult<NodeT>& n) const noexcept { return isNodeOccupied(*n); }
    bool isNodeAtThreshold(const OcTreeNode& n) const noexcept {
        return n.log_odds >= getClampingThresMaxLog() || n.log_odds <= getClampingThresMinLog();
    }
    bool isNodeAtThreshold(const OcTreeNode* n) const noexcept { return isNodeAtThreshold(*n); }
    bool isNodeAtThreshold(const NodeResult<NodeT>& n) const noexcept { return isNodeAtThreshold(*n); }
    /// `true` if the voxel at `p` is known and occupied.
    bool isOccupied(const point3d& p) const noexcept { return tree().is_occupied(p.x(), p.y(), p.z()); }

    // ---- Updating voxels ----

    NodeResult<NodeT> updateNode(const OcTreeKey& key, bool occupied, bool lazy_eval = false) {
        return self().apply(key, occupied, lazy_eval);
    }
    NodeResult<NodeT> updateNode(const OcTreeKey& key, float log_odds_update, bool lazy_eval = false) {
        return self().applyLogOdds(key, log_odds_update, lazy_eval);
    }
    NodeResult<NodeT> updateNode(const point3d& p, bool occupied, bool lazy_eval = false) {
        return updateNode(double(p.x()), double(p.y()), double(p.z()), occupied, lazy_eval);
    }
    NodeResult<NodeT> updateNode(const point3d& p, float log_odds_update, bool lazy_eval = false) {
        return updateNode(double(p.x()), double(p.y()), double(p.z()), log_odds_update, lazy_eval);
    }
    NodeResult<NodeT> updateNode(double x, double y, double z, bool occupied, bool lazy_eval = false) {
        OcTreeKey key;
        if (!coordToKeyChecked(x, y, z, key)) return {};
        return updateNode(key, occupied, lazy_eval);
    }
    NodeResult<NodeT> updateNode(double x, double y, double z, float log_odds_update, bool lazy_eval = false) {
        OcTreeKey key;
        if (!coordToKeyChecked(x, y, z, key)) return {};
        return updateNode(key, log_odds_update, lazy_eval);
    }

    // ---- Rays ----

    bool computeRayKeys(const point3d& origin, const point3d& end, KeyRay& ray) const {
        ray.reset();
        rust::Vec<std::uint16_t> flat;
        if (!tree().compute_ray_keys(origin.to_array(), end.to_array(), flat)) return false;
        for (std::size_t i = 0; i + 2 < flat.size(); i += 3) ray.addKey({flat[i], flat[i + 1], flat[i + 2]});
        return true;
    }
    bool computeRay(const point3d& origin, const point3d& end, std::vector<point3d>& ray) const {
        ray.clear();
        KeyRay keys;
        if (!computeRayKeys(origin, end, keys)) return false;
        for (const OcTreeKey& k : keys) ray.push_back(keyToCoord(k));
        return true;
    }
    /// On a miss, `end` is left unchanged.
    bool castRay(const point3d& origin, const point3d& direction, point3d& end, bool ignoreUnknownCells = false,
                 double maxRange = -1.0) const noexcept {
        std::array<float, 3> hit{0.0f, 0.0f, 0.0f};
        if (!tree().cast_ray(origin.x(), origin.y(), origin.z(), direction.x(), direction.y(), direction.z(),
                             ignoreUnknownCells, maxRange, hit)) {
            return false;
        }
        end = point3d(hit);
        return true;
    }
    /// Entry point of a ray into the voxel centered at `center` (as returned by `castRay`).
    bool getRayIntersection(const point3d& origin, const point3d& direction, const point3d& center,
                            point3d& intersection, double delta = 0.0) const noexcept {
        const float half = static_cast<float>(getResolution() / 2.0);
        double best = std::numeric_limits<double>::max();
        bool found = false;
        for (unsigned int axis = 0; axis < 3; ++axis) {
            if (direction(axis) == 0.0f) continue;
            const unsigned int a = axis == 0 ? 1 : 0, b = axis == 2 ? 1 : 2;
            for (const float side : {-half, half}) {
                const double d = double((center(axis) + side) - origin(axis)) / double(direction(axis));
                const point3d p = direction * float(d) + origin;
                const auto inside = [&](unsigned int i) {
                    return !(p(i) < (center(i) - half) - 1e-6 || p(i) > (center(i) + half) + 1e-6);
                };
                if (inside(a) && inside(b)) {
                    best = std::min(best, d);
                    found = true;
                }
            }
        }
        // Moves the point `delta` further along the ray, for example into the voxel
        if (found) intersection = direction * float(best + delta) + origin;
        return found;
    }

    // ---- Unknown space and surface normals ----

    template <typename Container>
    void getUnknownLeafCenters(Container& centers, const point3d& pmin, const point3d& pmax,
                               unsigned int depth = 0) const {
        const auto flat =
            tree().get_unknown_leaf_centers(pmin.to_array(), pmax.to_array(), static_cast<std::uint8_t>(depth));
        centers.clear();
        for (std::size_t i = 0; i + 2 < flat.size(); i += 3) {
            centers.push_back(point3d(flat[i], flat[i + 1], flat[i + 2]));
        }
    }
    bool getNormals(const point3d& point, std::vector<point3d>& normals, bool unknownStatus = true) const {
        const auto flat = tree().get_normals(point.x(), point.y(), point.z(), unknownStatus);
        normals.clear();
        for (std::size_t i = 0; i + 2 < flat.size(); i += 3) normals.emplace_back(flat[i], flat[i + 1], flat[i + 2]);
        return !normals.empty();
    }

    // ---- Extent ----

    void getMetricMin(double& x, double& y, double& z) const noexcept {
        const auto b = bounds();
        x = b.first[0], y = b.first[1], z = b.first[2];
    }
    void getMetricMax(double& x, double& y, double& z) const noexcept {
        const auto b = bounds();
        x = b.second[0], y = b.second[1], z = b.second[2];
    }
    void getMetricSize(double& x, double& y, double& z) const noexcept {
        const auto b = bounds();
        x = b.second[0] - b.first[0], y = b.second[1] - b.first[1], z = b.second[2] - b.first[2];
    }
    double volume() const noexcept {
        double x, y, z;
        getMetricSize(x, y, z);
        return x * y * z;
    }

    // ---- Sensor model ----

    void setOccupancyThres(double prob) noexcept { self().treeMut().set_occupancy_thres(prob); }
    void setProbHit(double prob) noexcept { self().treeMut().set_prob_hit(prob); }
    void setProbMiss(double prob) noexcept { self().treeMut().set_prob_miss(prob); }
    void setClampingThresMin(double prob) noexcept { self().treeMut().set_clamping_thres_min(prob); }
    void setClampingThresMax(double prob) noexcept { self().treeMut().set_clamping_thres_max(prob); }
    double getOccupancyThres() const noexcept { return tree().get_occupancy_thres(); }
    double getProbHit() const noexcept { return tree().get_prob_hit(); }
    double getProbMiss() const noexcept { return tree().get_prob_miss(); }
    double getClampingThresMin() const noexcept { return tree().get_clamping_thres_min(); }
    double getClampingThresMax() const noexcept { return tree().get_clamping_thres_max(); }
    float getOccupancyThresLog() const noexcept { return tree().occupancy_thres_log(); }
    float getProbHitLog() const noexcept { return tree().prob_hit_log(); }
    float getProbMissLog() const noexcept { return tree().prob_miss_log(); }
    float getClampingThresMinLog() const noexcept { return tree().clamping_thres_min_log(); }
    float getClampingThresMaxLog() const noexcept { return tree().clamping_thres_max_log(); }

    // ---- Bounding box for updates ----

    void useBBXLimit(bool enable) noexcept { self().treeMut().use_bbx_limit(enable); }
    bool bbxSet() const noexcept { return tree().bbx_set(); }
    /// Returns `false` if the point is outside the addressable volume (upstream only logs an error).
    bool setBBXMin(const point3d& min) noexcept { return self().treeMut().set_bbx_min(min.to_array()); }
    bool setBBXMax(const point3d& max) noexcept { return self().treeMut().set_bbx_max(max.to_array()); }
    point3d getBBXMin() const noexcept { return point3d(tree().get_bbx_min()); }
    point3d getBBXMax() const noexcept { return point3d(tree().get_bbx_max()); }
    point3d getBBXBounds() const noexcept {
        point3d half = getBBXMax() - getBBXMin();
        half /= 2.0f;
        return half;
    }
    point3d getBBXCenter() const noexcept { return getBBXMin() + getBBXBounds(); }
    bool inBBX(const point3d& p) const noexcept { return tree().in_bbx(p.x(), p.y(), p.z()); }
    bool inBBX(const OcTreeKey& key) const noexcept {
        const OcTreeKey lo = coordToKey(getBBXMin()), hi = coordToKey(getBBXMax());
        for (unsigned int i = 0; i < 3; ++i) {
            if (key[i] < lo[i] || key[i] > hi[i]) return false;
        }
        return true;
    }

    // ---- Leaf iterators ----

    /// Iterates over a snapshot of the leaves, in no particular order.
    class leaf_iterator {
    public:
        using iterator_category = std::forward_iterator_tag;
        using value_type = NodeT;
        using difference_type = std::ptrdiff_t;
        using pointer = const NodeT*;
        using reference = const NodeT&;

        leaf_iterator() noexcept = default;
        leaf_iterator(const Derived* tree, rust::Vec<LeafKey> leaves)
            : tree_(tree), leaves_(std::make_shared<const rust::Vec<LeafKey>>(std::move(leaves))) {
            load();
        }

        reference operator*() const noexcept { return node_; }
        pointer operator->() const noexcept { return &node_; }
        leaf_iterator& operator++() noexcept {
            ++idx_;
            load();
            return *this;
        }
        leaf_iterator operator++(int) noexcept {
            leaf_iterator copy(*this);
            ++(*this);
            return copy;
        }
        bool operator==(const leaf_iterator& o) const noexcept {
            if (atEnd() || o.atEnd()) return atEnd() == o.atEnd();
            return leaves_ == o.leaves_ && idx_ == o.idx_;
        }
        bool operator!=(const leaf_iterator& o) const noexcept { return !(*this == o); }

        const OcTreeKey& getKey() const noexcept { return key_; }
        /// Key of the lowest corner voxel, for nodes above the finest level.
        OcTreeKey getIndexKey() const noexcept {
            const auto mask = static_cast<key_type>(0xFFFFu << (16 - getDepth()));
            return {key_type(key_[0] & mask), key_type(key_[1] & mask), key_type(key_[2] & mask)};
        }
        point3d getCoordinate() const noexcept { return tree_->keyToCoord(key_, getDepth()); }
        double getX() const noexcept { return tree_->keyToCoord(key_[0], getDepth()); }
        double getY() const noexcept { return tree_->keyToCoord(key_[1], getDepth()); }
        double getZ() const noexcept { return tree_->keyToCoord(key_[2], getDepth()); }
        double getSize() const noexcept { return tree_->getNodeSize(getDepth()); }
        unsigned int getDepth() const noexcept { return (*leaves_)[idx_].depth; }

    private:
        bool atEnd() const noexcept { return !leaves_ || idx_ >= leaves_->size(); }
        void load() noexcept {
            if (atEnd()) return;
            const LeafKey& l = (*leaves_)[idx_];
            key_ = OcTreeKey(l.key[0], l.key[1], l.key[2]);
            node_ = makeNode<NodeT>(l.log_odds, l.extra);
        }

        const Derived* tree_ = nullptr;
        std::shared_ptr<const rust::Vec<LeafKey>> leaves_;
        std::size_t idx_ = 0;
        OcTreeKey key_;
        NodeT node_{};
    };
    using iterator = leaf_iterator;
    using leaf_bbx_iterator = leaf_iterator;

    /// `maxDepth` cuts the tree off at that depth; `0` visits all leaves.
    leaf_iterator begin(unsigned char maxDepth = 0) const { return begin_leafs(maxDepth); }
    leaf_iterator end() const noexcept { return {}; }
    leaf_iterator begin_leafs(unsigned char maxDepth = 0) const { return {&self(), self().leaves(maxDepth)}; }
    leaf_iterator end_leafs() const noexcept { return {}; }
    leaf_bbx_iterator begin_leafs_bbx(const OcTreeKey& min, const OcTreeKey& max, unsigned char maxDepth = 0) const {
        auto leaves = tree().collect_leaf_keys_bbx(min.to_array(), max.to_array(), maxDepth);
        if constexpr (!std::is_same_v<NodeT, OcTreeNode>) {
            for (LeafKey& l : leaves) {
                l.extra = self().extra(OcTreeKey(l.key[0], l.key[1], l.key[2]), l.depth);
            }
        }
        return {&self(), std::move(leaves)};
    }
    leaf_bbx_iterator begin_leafs_bbx(const point3d& min, const point3d& max, unsigned char maxDepth = 0) const {
        OcTreeKey lo, hi;
        if (!coordToKeyChecked(min, lo) || !coordToKeyChecked(max, hi)) return {};
        return begin_leafs_bbx(lo, hi, maxDepth);
    }
    leaf_bbx_iterator end_leafs_bbx() const noexcept { return {}; }

    // ---- Change detection ----

    void enableChangeDetection(bool enable) noexcept { self().treeMut().enable_change_detection(enable); }
    bool isChangeDetectionEnabled() const noexcept { return tree().is_change_detection_enabled(); }
    /// Iterates over `(key, newly_created)` for voxels changed since the last reset.
    KeyBoolMap::const_iterator changedKeysBegin() const {
        const auto raw = tree().collect_changed_keys();
        std::vector<KeyBoolMap::const_iterator::value_type> items;
        items.reserve(raw.size());
        for (const auto& c : raw) items.emplace_back(OcTreeKey(c.key[0], c.key[1], c.key[2]), c.created);
        return KeyBoolMap::const_iterator(std::move(items));
    }
    KeyBoolMap::const_iterator changedKeysEnd() const noexcept { return {}; }
    std::size_t numChangesDetected() const noexcept { return tree().num_changed_keys(); }
    void resetChangeDetection() noexcept { self().treeMut().reset_change_detection(); }

    // ---- Not in upstream: distance field and 2D grid ----

    /// Parallel exact 3D Euclidean Distance Field over `[bbx_min, bbx_max]`.
    EsdfGrid computeEsdfBbx(const point3d& bbx_min, const point3d& bbx_max, float max_dist = 5.0f,
                            bool unknown_as_occupied = false, bool is_signed = false) const {
        const auto lo = bbx_min.to_array(), hi = bbx_max.to_array();
        return EsdfGrid(is_signed ? tree().compute_esdf_signed_bbx(lo, hi, max_dist, unknown_as_occupied)
                                  : tree().compute_esdf_bbx(lo, hi, max_dist, unknown_as_occupied));
    }
    /// Projects height slice `[z_min, z_max]` into a ROS 2 `nav_msgs/OccupancyGrid`.
    OccupancyGrid2D toOccupancyGrid2D(float z_min, float z_max, std::array<float, 2> min_xy,
                                      std::array<float, 2> max_xy) const {
        OccupancyGrid2D g;
        g.resolution = getResolution();
        auto raw = tree().to_occupancy_grid_2d(z_min, z_max, min_xy, max_xy, g.width, g.height, g.origin_x, g.origin_y);
        g.data.assign(raw.begin(), raw.end());
        return g;
    }

protected:
    const Derived& self() const noexcept { return static_cast<const Derived&>(*this); }
    Derived& self() noexcept { return static_cast<Derived&>(*this); }
    const OcTreeRs& tree() const noexcept { return self().tree(); }
    double factor() const noexcept { return 1.0 / getResolution(); }
    std::pair<std::array<double, 3>, std::array<double, 3>> bounds() const noexcept {
        std::pair<std::array<double, 3>, std::array<double, 3>> b{};
        tree().metric_bounds(b.first, b.second);
        return b;
    }

    /// Runs a file operation and reports failure as `false`, like upstream.
    template <typename F>
    static bool succeeds(F&& f) {
        try {
            f();
            return true;
        } catch (const std::exception&) {
            return false;
        }
    }
};

} // namespace detail

/// Counterpart of `octomap::OcTree`.
class OcTree : public detail::OcTreeApi<OcTree, OcTreeNode> {
public:
    explicit OcTree(double resolution) : inner_(new_octree(resolution)) {}
    /// Loads a `.bt` file. Throws if that fails.
    explicit OcTree(const std::string& filename) : inner_(read_bt_file(rust::Str(filename))) {}
    explicit OcTree(rust::Box<OcTreeRs> inner) noexcept : inner_(std::move(inner)) {}
    OcTree(const OcTree& o) : inner_(clone_octree(*o.inner_)) {}
    OcTree(OcTree&&) noexcept = default;
    OcTree& operator=(const OcTree& o) {
        if (this != &o) inner_ = clone_octree(*o.inner_);
        return *this;
    }
    OcTree& operator=(OcTree&&) noexcept = default;

    std::string getTreeType() const { return "OcTree"; }
    /// Swaps the voxels. Both trees keep their resolution and sensor model.
    void swapContent(OcTree& o) {
        const double res = getResolution(), other_res = o.getResolution();
        auto model = new_octree(res);
        model->copy_sensor_model(*inner_);
        std::swap(inner_, o.inner_);
        o.inner_->copy_sensor_model(*inner_);
        inner_->copy_sensor_model(*model);
        setResolution(res);
        o.setResolution(other_res);
    }
    /// Same resolution, nodes and values.
    bool operator==(const OcTree& o) const {
        if (getResolution() != o.getResolution() || size() != o.size()) return false;
        const auto a = inner_->to_ros_msg_full(), b = o.inner_->to_ros_msg_full();
        return std::equal(a.begin(), a.end(), b.begin(), b.end());
    }
    bool operator!=(const OcTree& o) const { return !(*this == o); }

    // ---- Inserting measurements ----

    void insertPointCloud(const Pointcloud& scan, const point3d& sensor_origin, double maxrange = -1.0,
                          bool lazy_eval = false, bool discretize = false) noexcept {
        inner_->insert_point_cloud(scan.as_slice(), sensor_origin.x(), sensor_origin.y(), sensor_origin.z(), maxrange,
                                   lazy_eval, discretize);
    }
    /// `scan` and `sensor_origin` are given relative to `frame_origin`.
    void insertPointCloud(const Pointcloud& scan, const point3d& sensor_origin, const pose6d& frame_origin,
                          double maxrange = -1.0, bool lazy_eval = false, bool discretize = false) {
        Pointcloud world(scan);
        world.transform(frame_origin);
        insertPointCloud(world, frame_origin.transform(sensor_origin), maxrange, lazy_eval, discretize);
    }
    /// Updates every ray on its own. Ignores `maxrange`, exactly like upstream.
    void insertPointCloudRays(const Pointcloud& scan, const point3d& sensor_origin, double /* maxrange */ = -1.0,
                              bool lazy_eval = false) noexcept {
        inner_->insert_point_cloud_rays(scan.as_slice(), sensor_origin.x(), sensor_origin.y(), sensor_origin.z(), -1.0,
                                        lazy_eval);
    }
    bool insertRay(const point3d& origin, const point3d& end, double maxrange = -1.0, bool lazy_eval = false) noexcept {
        return inner_->insert_ray(origin.x(), origin.y(), origin.z(), end.x(), end.y(), end.z(), maxrange, lazy_eval);
    }
    /// Inserts one scan like the ROS `octomap_server`: rays to `ground` points only clear space.
    void insertScan(const Pointcloud& ground, const Pointcloud& nonground, const point3d& sensor_origin,
                    double maxrange = -1.0) noexcept {
        inner_->insert_scan(ground.as_slice(), nonground.as_slice(), sensor_origin.to_array(), maxrange);
    }

    // ---- Changing voxels ----

    NodeResult<OcTreeNode> setNodeValue(const OcTreeKey& key, float log_odds_value, bool lazy_eval = false) {
        return OcTreeNode{inner_->set_node_value_key(key.to_array(), log_odds_value, lazy_eval)};
    }
    NodeResult<OcTreeNode> setNodeValue(double x, double y, double z, float log_odds_value, bool lazy_eval = false) {
        OcTreeKey key;
        if (!coordToKeyChecked(x, y, z, key)) return {};
        return setNodeValue(key, log_odds_value, lazy_eval);
    }
    NodeResult<OcTreeNode> setNodeValue(const point3d& p, float log_odds_value, bool lazy_eval = false) {
        return setNodeValue(double(p.x()), double(p.y()), double(p.z()), log_odds_value, lazy_eval);
    }
    bool updateNodeLogOdds(const point3d& p, float log_odds_update, bool lazy_eval = false) {
        return updateNode(p, log_odds_update, lazy_eval).has_value();
    }
    /// Returns whether a voxel was deleted (upstream returns `false` unless the whole map is gone).
    bool deleteNode(const OcTreeKey& key, unsigned int depth = 0) noexcept {
        return inner_->delete_node_key(key.to_array(), static_cast<std::uint8_t>(depth == 0 ? 16 : depth));
    }
    bool deleteNode(double x, double y, double z, unsigned int depth = 0) noexcept {
        OcTreeKey key;
        return coordToKeyChecked(x, y, z, key) && deleteNode(key, depth);
    }
    bool deleteNode(const point3d& p, unsigned int depth = 0) noexcept {
        return deleteNode(double(p.x()), double(p.y()), double(p.z()), depth);
    }

    void prune() noexcept { inner_->prune(); }
    void expand() noexcept { inner_->expand(); }
    void updateInnerOccupancy() noexcept { inner_->update_inner_occupancy(); }
    void toMaxLikelihood() noexcept { inner_->to_max_likelihood(); }
    void clear() noexcept { inner_->clear(); }

    // ---- Files and streams: `false` on failure ----

    /// `.bt`: rounds the tree to free/occupied and prunes it first, like upstream.
    bool writeBinary(const std::string& filename) {
        toMaxLikelihood();
        prune();
        return writeBinaryConst(filename);
    }
    bool writeBinary(std::ostream& s) {
        toMaxLikelihood();
        prune();
        return writeBinaryConst(s);
    }
    bool writeBinaryConst(const std::string& filename) const {
        std::ofstream file(filename, std::ios_base::binary);
        return file.is_open() && writeBinaryConst(file) && file.flush().good();
    }
    bool writeBinaryConst(std::ostream& s) const { return detail::writeAll(s, inner_->to_bt_bytes_const()); }
    /// `.ot`: full probabilities.
    bool write(const std::string& filename) const {
        std::ofstream file(filename, std::ios_base::binary);
        return file.is_open() && write(file) && file.flush().good();
    }
    bool write(std::ostream& s) const { return detail::writeAll(s, inner_->to_ot_bytes()); }

    /// Replaces the map with a `.bt` file and keeps the sensor model. Reads streams to their end.
    bool readBinary(const std::string& filename) {
        return succeeds([&] { adopt(read_bt_file(rust::Str(filename))); });
    }
    bool readBinary(std::istream& s) {
        return succeeds([&] { adopt(octree_from_bt_bytes(detail::asBytes(detail::readAll(s)))); });
    }
    /// Loads an `.ot` file, or returns null if that fails.
    static std::unique_ptr<OcTree> read(const std::string& filename) {
        std::unique_ptr<OcTree> tree;
        succeeds([&] { tree = std::make_unique<OcTree>(read_ot_file(rust::Str(filename))); });
        return tree;
    }
    static std::unique_ptr<OcTree> read(std::istream& s) {
        std::unique_ptr<OcTree> tree;
        succeeds([&] { tree = std::make_unique<OcTree>(octree_from_ot_bytes(detail::asBytes(detail::readAll(s)))); });
        return tree;
    }
    /// Loaders that throw with a message instead.
    static OcTree readBinaryFile(const std::string& filename) { return OcTree(read_bt_file(rust::Str(filename))); }
    static OcTree readFile(const std::string& filename) { return OcTree(read_ot_file(rust::Str(filename))); }

    /// `octomap_msgs/msg/Octomap.data` with `binary = true` (same bytes as `binaryMapToMsg`).
    std::vector<std::uint8_t> toRosMsgBinary() const {
        const auto v = inner_->to_ros_msg_binary();
        return {v.begin(), v.end()};
    }
    /// `octomap_msgs/msg/Octomap.data` with `binary = false` (same bytes as `fullMapToMsg`).
    std::vector<std::uint8_t> toRosMsgFull() const {
        const auto v = inner_->to_ros_msg_full();
        return {v.begin(), v.end()};
    }

    OcTreeRs& raw() noexcept { return *inner_; }
    const OcTreeRs& raw() const noexcept { return *inner_; }

private:
    friend class detail::OcTreeApi<OcTree, OcTreeNode>;
    const OcTreeRs& tree() const noexcept { return *inner_; }
    OcTreeRs& treeMut() noexcept { return *inner_; }
    NodeResult<OcTreeNode> find(const OcTreeKey& key, std::uint8_t depth) const noexcept {
        float lo = 0.0f;
        if (!inner_->search_key(key.to_array(), depth, lo)) return {};
        return OcTreeNode{lo};
    }
    NodeResult<OcTreeNode> apply(const OcTreeKey& key, bool occupied, bool lazy) {
        return OcTreeNode{inner_->update_node_key(key.to_array(), occupied, lazy)};
    }
    NodeResult<OcTreeNode> applyLogOdds(const OcTreeKey& key, float update, bool lazy) {
        return OcTreeNode{inner_->update_node_log_odds_key(key.to_array(), update, lazy)};
    }
    rust::Vec<LeafKey> leaves(std::uint8_t max_depth) const { return inner_->collect_leaf_keys(max_depth); }
    void adopt(rust::Box<OcTreeRs> fresh) {
        fresh->copy_sensor_model(*inner_);
        fresh->enable_change_detection(inner_->is_change_detection_enabled());
        inner_ = std::move(fresh);
    }

    rust::Box<OcTreeRs> inner_;
};

/// Counterpart of `octomap::ColorOcTree`.
class ColorOcTree : public detail::OcTreeApi<ColorOcTree, ColorOcTreeNode> {
public:
    explicit ColorOcTree(double resolution) : inner_(new_color_octree(resolution)) {}
    explicit ColorOcTree(rust::Box<ColorOcTreeRs> inner) noexcept : inner_(std::move(inner)) {}
    ColorOcTree(const ColorOcTree& o) : inner_(clone_color(*o.inner_)) {}
    ColorOcTree(ColorOcTree&&) noexcept = default;
    ColorOcTree& operator=(const ColorOcTree& o) {
        if (this != &o) inner_ = clone_color(*o.inner_);
        return *this;
    }
    ColorOcTree& operator=(ColorOcTree&&) noexcept = default;

    std::string getTreeType() const { return "ColorOcTree"; }

    /// Points without colors.
    void insertPointCloud(const Pointcloud& scan, const point3d& sensor_origin, double maxrange = -1.0,
                          bool lazy_eval = false, bool discretize = false) noexcept {
        inner_->insert_uncolored_point_cloud(scan.as_slice(), sensor_origin.to_array(), maxrange, lazy_eval, discretize);
    }
    /// `rgb` holds three bytes per point.
    void insertColoredPointCloud(const Pointcloud& scan, const std::vector<std::uint8_t>& rgb,
                                 const point3d& sensor_origin, double maxrange = -1.0, bool lazy_eval = false,
                                 bool discretize = false) noexcept {
        inner_->insert_colored_point_cloud(scan.as_slice(), rust::Slice<const std::uint8_t>(rgb.data(), rgb.size()),
                                           sensor_origin.x(), sensor_origin.y(), sensor_origin.z(), maxrange, lazy_eval,
                                           discretize);
    }

    NodeResult<ColorOcTreeNode> setNodeValue(const OcTreeKey& key, float log_odds_value, bool lazy_eval = false) {
        inner_->set_color_node_value_key(key.to_array(), log_odds_value, lazy_eval);
        return find(key, 0);
    }

    // The color functions return an empty result if the voxel does not exist
    NodeResult<ColorOcTreeNode> setNodeColor(const OcTreeKey& key, std::uint8_t r, std::uint8_t g, std::uint8_t b) {
        return changeColor(key, {r, g, b}, 0);
    }
    NodeResult<ColorOcTreeNode> averageNodeColor(const OcTreeKey& key, std::uint8_t r, std::uint8_t g, std::uint8_t b) {
        return changeColor(key, {r, g, b}, 1);
    }
    NodeResult<ColorOcTreeNode> integrateNodeColor(const OcTreeKey& key, std::uint8_t r, std::uint8_t g, std::uint8_t b) {
        return changeColor(key, {r, g, b}, 2);
    }
    NodeResult<ColorOcTreeNode> setNodeColor(float x, float y, float z, std::uint8_t r, std::uint8_t g, std::uint8_t b) {
        return changeColor(point3d(x, y, z), {r, g, b}, 0);
    }
    NodeResult<ColorOcTreeNode> averageNodeColor(float x, float y, float z, std::uint8_t r, std::uint8_t g, std::uint8_t b) {
        return changeColor(point3d(x, y, z), {r, g, b}, 1);
    }
    NodeResult<ColorOcTreeNode> integrateNodeColor(float x, float y, float z, std::uint8_t r, std::uint8_t g, std::uint8_t b) {
        return changeColor(point3d(x, y, z), {r, g, b}, 2);
    }

    void prune() noexcept { inner_->prune_color(); }
    void expand() noexcept { inner_->expand_color(); }
    void updateInnerOccupancy() noexcept { inner_->update_color_inner_occupancy(); }
    void clear() noexcept { inner_->clear_color(); }
    std::size_t numColoredNodes() const noexcept { return inner_->num_colored_nodes(); }

    static ColorOcTree readFile(const std::string& filename) {
        return ColorOcTree(read_color_ot_file(rust::Str(filename)));
    }
    bool write(const std::string& filename) const {
        return succeeds([&] { inner_->write_color_ot_file(rust::Str(filename)); });
    }
    bool writeBinary(const std::string& filename) {
        return succeeds([&] { inner_->write_color_bt_file(rust::Str(filename)); });
    }

private:
    friend class detail::OcTreeApi<ColorOcTree, ColorOcTreeNode>;
    const OcTreeRs& tree() const noexcept { return inner_->color_tree(); }
    OcTreeRs& treeMut() noexcept { return inner_->color_tree_mut(); }
    NodeResult<ColorOcTreeNode> find(const OcTreeKey& key, std::uint8_t depth) const noexcept {
        ColorOcTreeNode n;
        std::array<std::uint8_t, 3> rgb{255, 255, 255};
        if (!inner_->search_color_key(key.to_array(), depth, n.log_odds, rgb)) return {};
        n.color = {rgb[0], rgb[1], rgb[2]};
        return n;
    }
    std::uint32_t extra(const OcTreeKey& key, std::uint8_t depth) const noexcept {
        const auto n = find(key, depth);
        const auto c = n ? n->color : ColorOcTreeNode::Color();
        return std::uint32_t(c.r) << 16 | std::uint32_t(c.g) << 8 | c.b;
    }
    NodeResult<ColorOcTreeNode> apply(const OcTreeKey& key, bool occupied, bool lazy) {
        inner_->update_color_node_key(key.to_array(), occupied, lazy);
        return find(key, 0);
    }
    NodeResult<ColorOcTreeNode> applyLogOdds(const OcTreeKey& key, float update, bool lazy) {
        inner_->update_color_node_log_odds_key(key.to_array(), update, lazy);
        return find(key, 0);
    }
    NodeResult<ColorOcTreeNode> changeColor(const OcTreeKey& key, std::array<std::uint8_t, 3> rgb, std::uint8_t mode) {
        if (!inner_->change_node_color_key(key.to_array(), rgb, mode)) return {};
        return find(key, 0);
    }
    NodeResult<ColorOcTreeNode> changeColor(const point3d& p, std::array<std::uint8_t, 3> rgb, std::uint8_t mode) {
        OcTreeKey key;
        if (!coordToKeyChecked(p, key)) return {};
        return changeColor(key, rgb, mode);
    }
    rust::Vec<LeafKey> leaves(std::uint8_t max_depth) const { return inner_->collect_color_leaf_keys(max_depth); }

    rust::Box<ColorOcTreeRs> inner_;
};

/// Counterpart of `octomap::OcTreeStamped`: voxels remember when they were last seen occupied.
class OcTreeStamped : public detail::OcTreeApi<OcTreeStamped, OcTreeNodeStamped> {
public:
    explicit OcTreeStamped(double resolution) : inner_(new_stamped_octree(resolution)) {}
    explicit OcTreeStamped(rust::Box<OcTreeStampedRs> inner) noexcept : inner_(std::move(inner)) {}
    OcTreeStamped(const OcTreeStamped& o) : inner_(clone_stamped(*o.inner_)) {}
    OcTreeStamped(OcTreeStamped&&) noexcept = default;
    OcTreeStamped& operator=(const OcTreeStamped& o) {
        if (this != &o) inner_ = clone_stamped(*o.inner_);
        return *this;
    }
    OcTreeStamped& operator=(OcTreeStamped&&) noexcept = default;

    std::string getTreeType() const { return "OcTreeStamped"; }

    /// Stamps with the current time, like upstream.
    void insertPointCloud(const Pointcloud& scan, const point3d& sensor_origin, double maxrange = -1.0,
                          bool lazy_eval = false, bool discretize = false) noexcept {
        insertPointCloudStamped(scan, sensor_origin, now(), maxrange, lazy_eval, discretize);
    }
    void insertPointCloudStamped(const Pointcloud& scan, const point3d& sensor_origin, std::uint32_t timestamp,
                                 double maxrange = -1.0, bool lazy_eval = false, bool discretize = false) noexcept {
        inner_->insert_point_cloud_stamped(scan.as_slice(), sensor_origin.x(), sensor_origin.y(), sensor_origin.z(),
                                           timestamp, maxrange, lazy_eval, discretize);
    }
    NodeResult<OcTreeNodeStamped> updateNodeStamped(const OcTreeKey& key, bool occupied, std::uint32_t timestamp,
                                                    bool lazy_eval = false) {
        inner_->update_node_stamped_key(key.to_array(), occupied, timestamp, lazy_eval);
        return find(key, 0);
    }

    std::size_t degradeOutdatedNodes(std::uint32_t time_thres) noexcept {
        return inner_->degrade_outdated_nodes(time_thres);
    }
    std::size_t degradeOutdatedNodesAt(std::uint32_t current_time, std::uint32_t time_thres) noexcept {
        return inner_->degrade_outdated_nodes_at(current_time, time_thres);
    }
    std::uint32_t getLastUpdateTime() const noexcept { return inner_->last_update_time(); }

    void prune() noexcept { inner_->prune_stamped(); }
    void updateInnerOccupancy() noexcept { inner_->update_stamped_inner_occupancy(); }
    void clear() noexcept { inner_->clear_stamped(); }

    static OcTreeStamped readFile(const std::string& filename) {
        return OcTreeStamped(read_stamped_ot_file(rust::Str(filename)));
    }
    bool write(const std::string& filename) const {
        return succeeds([&] { inner_->write_stamped_ot_file(rust::Str(filename)); });
    }

private:
    friend class detail::OcTreeApi<OcTreeStamped, OcTreeNodeStamped>;
    static std::uint32_t now() noexcept { return static_cast<std::uint32_t>(std::time(nullptr)); }
    const OcTreeRs& tree() const noexcept { return inner_->stamped_tree(); }
    OcTreeRs& treeMut() noexcept { return inner_->stamped_tree_mut(); }
    NodeResult<OcTreeNodeStamped> find(const OcTreeKey& key, std::uint8_t depth) const noexcept {
        OcTreeNodeStamped n;
        if (!inner_->search_stamped_key(key.to_array(), depth, n.log_odds, n.timestamp)) return {};
        return n;
    }
    std::uint32_t extra(const OcTreeKey& key, std::uint8_t depth) const noexcept {
        const auto n = find(key, depth);
        return n ? n->timestamp : 0;
    }
    NodeResult<OcTreeNodeStamped> apply(const OcTreeKey& key, bool occupied, bool lazy) {
        return updateNodeStamped(key, occupied, now(), lazy);
    }
    rust::Vec<LeafKey> leaves(std::uint8_t max_depth) const { return inner_->collect_stamped_leaf_keys(max_depth); }

    rust::Box<OcTreeStampedRs> inner_;
};

} // namespace compat
} // namespace octomap_rs
