// Copyright 2010-2013, A. Hornung, University of Freiburg. All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//    * Redistributions of source code must retain the above copyright
//      notice, this list of conditions and the following disclaimer.
//
//    * Redistributions in binary form must reproduce the above copyright
//      notice, this list of conditions and the following disclaimer in the
//      documentation and/or other materials provided with the distribution.
//
//    * Neither the name of the Willow Garage nor the names of its
//      contributors may be used to endorse or promote products derived from
//      this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

// This is the ROS 2 `octomap_server` 2.3.1 (https://github.com/OctoMap/octomap_mapping), changed to
// store and publish the map with octomap-rs. Changes: the map type, `insertScan`, `publishAll` and
// the 2D projection. Parameters, topics, services and point filtering are upstream's code.

#ifndef OCTOMAP_RS_SERVER__OCTOMAP_SERVER_HPP_
#define OCTOMAP_RS_SERVER__OCTOMAP_SERVER_HPP_

#include "octomap_rs_compat.hpp"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"  // pcl::SAC_SAMPLE_SIZE is protected since PCL 1.8.0 // NOLINT
#include <pcl/sample_consensus/model_types.h>
#pragma GCC diagnostic pop

#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/io/pcd_io.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/filters/passthrough.h>

#include "rclcpp/rclcpp.hpp"
#include "visualization_msgs/msg/marker_array.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "std_msgs/msg/color_rgba.hpp"

#include "sensor_msgs/msg/point_cloud2.hpp"
#include "std_srvs/srv/empty.hpp"

#include "pcl_conversions/pcl_conversions.h"
#include "pcl_ros/transforms.hpp"

#include "tf2_ros/buffer.hpp"
#include "tf2_ros/create_timer_ros.hpp"
#include "tf2_ros/message_filter.hpp"
#include "tf2_ros/transform_listener.hpp"
#include "message_filters/subscriber.hpp"
#include "octomap_msgs/msg/octomap.hpp"
#include "octomap_msgs/srv/get_octomap.hpp"
#include "octomap_msgs/srv/bounding_box_query.hpp"

#include <memory>
#include <string>
#include <vector>

namespace octomap_rs_server
{
namespace octomap = octomap_rs::compat;

using nav_msgs::msg::MapMetaData;
using nav_msgs::msg::OccupancyGrid;
using octomap_msgs::msg::Octomap;
using sensor_msgs::msg::PointCloud2;
using std_msgs::msg::ColorRGBA;
using visualization_msgs::msg::MarkerArray;

class OctomapServer : public rclcpp::Node
{
public:
  using PCLPoint = pcl::PointXYZ;
  using PCLPointCloud = pcl::PointCloud<pcl::PointXYZ>;
  using OcTreeT = octomap::OcTree;
  using OctomapSrv = octomap_msgs::srv::GetOctomap;
  using BBoxSrv = octomap_msgs::srv::BoundingBoxQuery;
  using ResetSrv = std_srvs::srv::Empty;

  explicit OctomapServer(const rclcpp::NodeOptions & node_options);
  virtual bool onOctomapBinarySrv(
    const std::shared_ptr<OctomapSrv::Request> req,
    const std::shared_ptr<OctomapSrv::Response> res);
  virtual bool onOctomapFullSrv(
    const std::shared_ptr<OctomapSrv::Request> req,
    const std::shared_ptr<OctomapSrv::Response> res);
  bool clearBBoxSrv(
    const std::shared_ptr<BBoxSrv::Request> req,
    const std::shared_ptr<BBoxSrv::Response> resp);
  bool resetSrv(
    const std::shared_ptr<ResetSrv::Request> req,
    const std::shared_ptr<ResetSrv::Response> resp);

  virtual void insertCloudCallback(const PointCloud2::ConstSharedPtr cloud);
  virtual bool openFile(const std::string & filename);

protected:
  OnSetParametersCallbackHandle::SharedPtr set_param_res_;
  rcl_interfaces::msg::SetParametersResult onParameter(
    const std::vector<rclcpp::Parameter> & parameters);
  void publishBinaryOctoMap(const rclcpp::Time & rostime) const;
  void publishFullOctoMap(const rclcpp::Time & rostime) const;
  virtual void publishAll(const rclcpp::Time & rostime);

  /**
  * @brief update occupancy map with a scan labeled as ground and nonground.
  * The scans should be in the global map frame.
  *
  * @param sensor_origin origin of the measurements for raycasting
  * @param ground scan endpoints on the ground plane (only clear space)
  * @param nonground all other endpoints (clear up to occupied endpoint)
  */
  virtual void insertScan(
    const tf2::Vector3 & sensor_origin, const PCLPointCloud & ground,
    const PCLPointCloud & nonground);

  /// label the input cloud "pc" into ground and nonground.
  /// Should be in the robot's fixed frame (not world!)
  void filterGroundPlane(
    const PCLPointCloud & pc, PCLPointCloud & ground,
    PCLPointCloud & nonground) const;

  /// Sets size, resolution and origin of the projected 2D map. False if it can't be represented.
  bool initGridMap(const rclcpp::Time & rostime);

  /// One marker per voxel size, with a cube for every voxel
  MarkerArray cubeMarkers(
    const rclcpp::Time & rostime, const rust::Vec<octomap_rs::NodeKey> & nodes,
    const ColorRGBA & color, bool use_height_map) const;

  bool fillOctomapMsg(Octomap & msg, bool binary) const;

  static ColorRGBA heightMapColor(double h);

  rclcpp::Publisher<MarkerArray>::SharedPtr marker_pub_;
  rclcpp::Publisher<Octomap>::SharedPtr binary_map_pub_;
  rclcpp::Publisher<Octomap>::SharedPtr full_map_pub_;
  rclcpp::Publisher<PointCloud2>::SharedPtr point_cloud_pub_;
  rclcpp::Publisher<OccupancyGrid>::SharedPtr map_pub_;
  rclcpp::Publisher<MarkerArray>::SharedPtr fmarker_pub_;
  message_filters::Subscriber<PointCloud2> point_cloud_sub_;
  std::shared_ptr<tf2_ros::MessageFilter<PointCloud2>> tf_point_cloud_sub_;
  rclcpp::Service<OctomapSrv>::SharedPtr octomap_binary_srv_;
  rclcpp::Service<OctomapSrv>::SharedPtr octomap_full_srv_;
  rclcpp::Service<BBoxSrv>::SharedPtr clear_bbox_srv_;
  rclcpp::Service<ResetSrv>::SharedPtr reset_srv_;
  std::shared_ptr<tf2_ros::Buffer> tf2_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf2_listener_;

  std::unique_ptr<OcTreeT> octree_;
  octomap::Pointcloud ground_points_;  // temp storage for insertion
  octomap::Pointcloud nonground_points_;
  bool needs_prune_{false};  // insertion keeps a pruned map pruned

  double max_range_;
  std::string world_frame_id_;  // the map frame
  std::string base_frame_id_;  // base of the robot for ground plane filtering
  bool use_height_map_;
  ColorRGBA color_;
  ColorRGBA color_free_;
  double color_factor_;

  bool latched_topics_;
  bool publish_free_space_;

  double res_;
  size_t tree_depth_;
  size_t max_tree_depth_;

  double point_cloud_min_x_;
  double point_cloud_max_x_;
  double point_cloud_min_y_;
  double point_cloud_max_y_;
  double point_cloud_min_z_;
  double point_cloud_max_z_;
  double occupancy_min_z_;
  double occupancy_max_z_;
  double min_x_size_;
  double min_y_size_;
  bool filter_ground_plane_;
  double ground_filter_distance_;
  double ground_filter_angle_;
  double ground_filter_plane_distance_;

  bool compress_map_;

  // downprojected 2D map:
  OccupancyGrid gridmap_;
  octomap::OcTreeKey padded_min_key_;
};
}  // namespace octomap_rs_server

#endif  // OCTOMAP_RS_SERVER__OCTOMAP_SERVER_HPP_
