#pragma once
// In-memory conversion between `octomap_rs::compat::OcTree` and the original `octomap::OcTree`,
// for libraries that need OctoMap's own types (for example MoveIt).
//
// Optional header: requires upstream OctoMap (headers and `liboctomap`).
//
//   octomap_rs::compat::OcTree fast(0.05);
//   fast.insertPointCloud(cloud, origin);
//   std::unique_ptr<octomap::OcTree> tree = octomap_rs::compat::toOctomap(fast);
//
// Every conversion copies the whole map: all nodes, exact log-odds, resolution and sensor-model
// parameters. Bounding-box limits and change-detection records are not copied.

#include "octomap_rs_compat.hpp"

#include <octomap/OcTree.h>

#include <istream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string>

namespace octomap_rs {
namespace compat {

namespace detail {

/// Read-only stream buffer over existing bytes (avoids copying the payload into a string).
class ByteViewBuf : public std::streambuf {
public:
    ByteViewBuf(const std::uint8_t* data, std::size_t size) {
        char* p = const_cast<char*>(reinterpret_cast<const char*>(data));
        setg(p, p, p + size);
    }
};

template <typename From, typename To>
void copySensorModel(const From& from, To& to) {
    to.setOccupancyThres(from.getOccupancyThres());
    to.setProbHit(from.getProbHit());
    to.setProbMiss(from.getProbMiss());
    to.setClampingThresMin(from.getClampingThresMin());
    to.setClampingThresMax(from.getClampingThresMax());
}

} // namespace detail

/// Replaces the contents of `dst` with a copy of `src`. `dst` may be a class derived from
/// `octomap::OcTree`.
inline void toOctomap(const OcTree& src, octomap::OcTree& dst) {
    dst.clear();
    dst.setResolution(src.getResolution());
    detail::copySensorModel(src, dst);
    if (src.size() == 0) return;

    const auto bytes = src.raw().to_ros_msg_full();
    detail::ByteViewBuf buf(bytes.data(), bytes.size());
    std::istream in(&buf);
    dst.readData(in);
    if (!in || dst.size() != src.size()) {
        throw std::runtime_error("octomap_rs: conversion to octomap::OcTree failed");
    }
}

/// Returns a copy of `src` as an original `octomap::OcTree`.
inline std::unique_ptr<octomap::OcTree> toOctomap(const OcTree& src) {
    auto dst = std::make_unique<octomap::OcTree>(src.getResolution());
    toOctomap(src, *dst);
    return dst;
}

/// Returns a copy of an original `octomap::OcTree` (or a class derived from it).
inline OcTree fromOctomap(const octomap::OcTree& src) {
    std::string bytes;
    if (src.size() > 0) {
        std::ostringstream out(std::ios::binary);
        src.writeData(out);
        bytes = out.str();
    }
    OcTree dst(octree_from_ros_msg_full(
        src.getResolution(),
        rust::Slice<const std::uint8_t>(
            reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size())));
    detail::copySensorModel(src, dst);
    return dst;
}

} // namespace compat
} // namespace octomap_rs
