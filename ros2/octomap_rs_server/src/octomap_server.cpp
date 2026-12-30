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

#include <octomap_rs_server/octomap_server.hpp>

#include <algorithm>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>

namespace
{
template<typename T>
bool update_param(const std::vector<rclcpp::Parameter> & p, const std::string & name, T & value)
{
  auto it = std::find_if(
    p.cbegin(), p.cend(), [&name](const rclcpp::Parameter & parameter) {
      return parameter.get_name() == name;
    });
  if (it != p.cend()) {
    value = it->template get_value<T>();
    return true;
  }
  return false;
}
}  // namespace
namespace octomap_rs_server
{
OctomapServer::OctomapServer(const rclcpp::NodeOptions & node_options)
: Node("octomap_server", node_options)
{
  using std::placeholders::_1;
  using std::placeholders::_2;

  world_frame_id_ = declare_parameter("frame_id", "map");
  base_frame_id_ = declare_parameter("base_frame_id", "base_footprint");
  use_height_map_ = declare_parameter("use_height_map", false);
  const bool use_colored_map = declare_parameter("colored_map", false);
  color_factor_ = declare_parameter("color_factor", 0.8);

  point_cloud_min_x_ = declare_parameter("point_cloud_min_x", -std::numeric_limits<double>::max());
  point_cloud_max_x_ = declare_parameter("point_cloud_max_x", std::numeric_limits<double>::max());
  point_cloud_min_y_ = declare_parameter("point_cloud_min_y", -std::numeric_limits<double>::max());
  point_cloud_max_y_ = declare_parameter("point_cloud_max_y", std::numeric_limits<double>::max());
  {
    rcl_interfaces::msg::ParameterDescriptor point_cloud_min_z_desc;
    point_cloud_min_z_desc.description = "Minimum height of points to consider for insertion";
    rcl_interfaces::msg::FloatingPointRange point_cloud_min_z_range;
    point_cloud_min_z_range.from_value = -100.0;
    point_cloud_min_z_range.to_value = 100.0;
    point_cloud_min_z_desc.floating_point_range.push_back(point_cloud_min_z_range);
    point_cloud_min_z_ = declare_parameter("point_cloud_min_z", -100.0, point_cloud_min_z_desc);
  }
  {
    rcl_interfaces::msg::ParameterDescriptor point_cloud_max_z_desc;
    point_cloud_max_z_desc.description = "Maximum height of points to consider for insertion";
    rcl_interfaces::msg::FloatingPointRange point_cloud_max_z_range;
    point_cloud_max_z_range.from_value = -100.0;
    point_cloud_max_z_range.to_value = 100.0;
    point_cloud_max_z_desc.floating_point_range.push_back(point_cloud_max_z_range);
    point_cloud_max_z_ = declare_parameter("point_cloud_max_z", 100.0, point_cloud_max_z_desc);
  }
  {
    rcl_interfaces::msg::ParameterDescriptor occupancy_min_z_desc;
    occupancy_min_z_desc.description =
      "Minimum height of occupied cells to consider in the final map";
    rcl_interfaces::msg::FloatingPointRange occupancy_min_z_range;
    occupancy_min_z_range.from_value = -100.0;
    occupancy_min_z_range.to_value = 100.0;
    occupancy_min_z_desc.floating_point_range.push_back(occupancy_min_z_range);
    occupancy_min_z_ = declare_parameter("occupancy_min_z", -100.0, occupancy_min_z_desc);
  }
  {
    rcl_interfaces::msg::ParameterDescriptor occupancy_max_z_desc;
    occupancy_max_z_desc.description =
      "Maximum height of occupied cells to consider in the final map";
    rcl_interfaces::msg::FloatingPointRange occupancy_max_z_range;
    occupancy_max_z_range.from_value = -100.0;
    occupancy_max_z_range.to_value = 100.0;
    occupancy_max_z_desc.floating_point_range.push_back(occupancy_max_z_range);
    occupancy_max_z_ = declare_parameter("occupancy_max_z", 100.0, occupancy_max_z_desc);
  }
  min_x_size_ = declare_parameter("min_x_size", 0.0);
  min_y_size_ = declare_parameter("min_y_size", 0.0);

  {
    rcl_interfaces::msg::ParameterDescriptor filter_speckles_desc;
    filter_speckles_desc.description = "Filter speckle nodes (with no neighbors)";
    // Has no effect in upstream either: its speckle check never matches a voxel
    declare_parameter("filter_speckles", false, filter_speckles_desc);
  }
  {
    rcl_interfaces::msg::ParameterDescriptor filter_ground_plane_desc;
    filter_ground_plane_desc.description = "Filter ground plane";
    filter_ground_plane_ =
      declare_parameter("filter_ground_plane", false, filter_ground_plane_desc);
  }
  {
    // distance of points from plane for RANSAC
    rcl_interfaces::msg::ParameterDescriptor ground_filter_distance_desc;
    ground_filter_distance_desc.description =
      "Distance threshold to consider a point as ground";
    rcl_interfaces::msg::FloatingPointRange ground_filter_distance_range;
    ground_filter_distance_range.from_value = 0.001;
    ground_filter_distance_range.to_value = 1.0;
    ground_filter_distance_desc.floating_point_range.push_back(ground_filter_distance_range);
    ground_filter_distance_ =
      declare_parameter("ground_filter.distance", 0.04, ground_filter_distance_desc);
  }
  {
    // angular derivation of found plane:
    rcl_interfaces::msg::ParameterDescriptor ground_filter_angle_desc;
    ground_filter_angle_desc.description =
      "Angular threshold of the detected plane from the horizontal plane to be detected as ground";
    rcl_interfaces::msg::FloatingPointRange ground_filter_angle_range;
    ground_filter_angle_range.from_value = 0.001;
    ground_filter_angle_range.to_value = 15.0;
    ground_filter_angle_desc.floating_point_range.push_back(ground_filter_angle_range);
    ground_filter_angle_ = declare_parameter("ground_filter.angle", 0.15);
  }
  {
    // distance of found plane from z=0 to be detected as ground (e.g. to exclude tables)
    rcl_interfaces::msg::ParameterDescriptor ground_filter_plane_distance_desc;
    ground_filter_plane_distance_desc.description =
      "Distance threshold from z=0 for a plane to be detected as ground";
    rcl_interfaces::msg::FloatingPointRange ground_filter_plane_distance_range;
    ground_filter_plane_distance_range.from_value = 0.001;
    ground_filter_plane_distance_range.to_value = 1.0;
    ground_filter_plane_distance_desc.floating_point_range.push_back(
      ground_filter_plane_distance_range
    );
    ground_filter_plane_distance_ =
      declare_parameter("ground_filter.plane_distance", 0.07, ground_filter_plane_distance_desc);
  }
  {
    rcl_interfaces::msg::ParameterDescriptor max_range_desc;
    max_range_desc.description = "Sensor maximum range";
    rcl_interfaces::msg::FloatingPointRange max_range_range;
    max_range_range.from_value = -1.0;
    max_range_range.to_value = 100.0;
    max_range_desc.floating_point_range.push_back(max_range_range);
    max_range_ = declare_parameter("sensor_model.max_range", -1.0, max_range_desc);
  }

  res_ = declare_parameter("resolution", 0.05);

  rcl_interfaces::msg::ParameterDescriptor prob_hit_desc;
  prob_hit_desc.description =
    "Probabilities for hits in the sensor model when dynamically building a map";
  rcl_interfaces::msg::FloatingPointRange prob_hit_range;
  prob_hit_range.from_value = 0.5;
  prob_hit_range.to_value = 1.0;
  prob_hit_desc.floating_point_range.push_back(prob_hit_range);
  const double prob_hit = declare_parameter("sensor_model.hit", 0.7, prob_hit_desc);

  rcl_interfaces::msg::ParameterDescriptor prob_miss_desc;
  prob_miss_desc.description =
    "Probabilities for misses in the sensor model when dynamically building a map";
  rcl_interfaces::msg::FloatingPointRange prob_miss_range;
  prob_miss_range.from_value = 0.0;
  prob_miss_range.to_value = 0.5;
  prob_miss_desc.floating_point_range.push_back(prob_miss_range);
  const double prob_miss = declare_parameter("sensor_model.miss", 0.4, prob_miss_desc);

  rcl_interfaces::msg::ParameterDescriptor prob_min_desc;
  prob_min_desc.description =
    "Minimum probability for clamping when dynamically building a map";
  rcl_interfaces::msg::FloatingPointRange prob_min_range;
  prob_min_range.from_value = 0.0;
  prob_min_range.to_value = 1.0;
  prob_min_desc.floating_point_range.push_back(prob_min_range);
  const double thres_min = declare_parameter("sensor_model.min", 0.12, prob_min_desc);

  rcl_interfaces::msg::ParameterDescriptor prob_max_desc;
  prob_max_desc.description =
    "Maximum probability for clamping when dynamically building a map";
  rcl_interfaces::msg::FloatingPointRange prob_max_range;
  prob_max_range.from_value = 0.0;
  prob_max_range.to_value = 1.0;
  prob_max_desc.floating_point_range.push_back(prob_max_range);
  const double thres_max = declare_parameter("sensor_model.max", 0.97, prob_max_desc);

  {
    rcl_interfaces::msg::ParameterDescriptor compress_map_desc;
    compress_map_desc.description = "Compresses the map losslessly";
    compress_map_ = declare_parameter("compress_map", true, compress_map_desc);
  }
  {
    rcl_interfaces::msg::ParameterDescriptor incremental_2D_projection_desc;
    incremental_2D_projection_desc.description = "Incremental 2D projection";
    // The 2D map is always projected completely, which gives the same map
    declare_parameter("incremental_2D_projection", false, incremental_2D_projection_desc);
  }

  if (filter_ground_plane_ && (point_cloud_min_z_ > 0.0 || point_cloud_max_z_ < 0.0)) {
    RCLCPP_WARN_STREAM(
      get_logger(),
      "You enabled ground filtering but incoming pointclouds will be pre-filtered in [" <<
        point_cloud_min_z_ << ", " << point_cloud_max_z_ << "], excluding the ground level z=0. "
        "This will not work.");
  }

  if (use_colored_map) {
    RCLCPP_ERROR(get_logger(), "octomap_rs_server does not support colored maps yet");
  }

  // initialize octomap object & params
  octree_ = std::make_unique<OcTreeT>(res_);
  octree_->setProbHit(prob_hit);
  octree_->setProbMiss(prob_miss);
  octree_->setClampingThresMin(thres_min);
  octree_->setClampingThresMax(thres_max);
  tree_depth_ = octree_->getTreeDepth();
  max_tree_depth_ = tree_depth_;
  {
    rcl_interfaces::msg::ParameterDescriptor max_depth_desc;
    max_depth_desc.description =
      "Maximum depth when traversing the octree to send out markers."
      "16: full depth / max. resolution";
    rcl_interfaces::msg::IntegerRange max_depth_range;
    max_depth_range.from_value = 1;
    max_depth_range.to_value = 16;
    max_depth_desc.integer_range.push_back(max_depth_range);
    declare_parameter("max_depth", static_cast<int64_t>(max_tree_depth_), max_depth_desc);
  }
  gridmap_.info.resolution = res_;

  color_.r = declare_parameter("color.r", 0.0);
  color_.g = declare_parameter("color.g", 0.0);
  color_.b = declare_parameter("color.b", 1.0);
  color_.a = declare_parameter("color.a", 1.0);

  color_free_.r = declare_parameter("color_free.r", 0.0);
  color_free_.g = declare_parameter("color_free.g", 1.0);
  color_free_.b = declare_parameter("color_free.b", 0.0);
  color_free_.a = declare_parameter("color_free.a", 1.0);

  publish_free_space_ = declare_parameter("publish_free_space", false);

  latched_topics_ = declare_parameter("latch", true);
  if (latched_topics_) {
    RCLCPP_INFO(
      get_logger(),
      "Publishing latched (single publish will take longer, "
      "all topics are prepared)");
  } else {
    RCLCPP_INFO(
      get_logger(),
      "Publishing non-latched (topics are only prepared as needed, "
      "will only be re-published on map change");
  }
  auto qos = latched_topics_ ? rclcpp::QoS{1}.transient_local() : rclcpp::QoS{1};
  marker_pub_ = create_publisher<MarkerArray>("occupied_cells_vis_array", qos);
  binary_map_pub_ = create_publisher<Octomap>("octomap_binary", qos);
  full_map_pub_ = create_publisher<Octomap>("octomap_full", qos);
  point_cloud_pub_ = create_publisher<PointCloud2>("octomap_point_cloud_centers", qos);
  map_pub_ = create_publisher<OccupancyGrid>("projected_map", qos.keep_last(5));
  fmarker_pub_ = create_publisher<MarkerArray>("free_cells_vis_array", qos);

  tf2_buffer_ = std::make_shared<tf2_ros::Buffer>(get_clock());
  auto timer_interface = std::make_shared<tf2_ros::CreateTimerROS>(
    this->get_node_base_interface(),
    this->get_node_timers_interface());
  tf2_buffer_->setCreateTimerInterface(timer_interface);
  tf2_listener_ =
    std::make_shared<tf2_ros::TransformListener>(*tf2_buffer_);

  using std::chrono_literals::operator""s;
#ifdef USE_OLD_RMW_QOS_MESSAGE_FILTERS
  point_cloud_sub_.subscribe(this, "cloud_in", rmw_qos_profile_sensor_data);
#else
  point_cloud_sub_.subscribe(this, "cloud_in", rclcpp::SensorDataQoS());
#endif
  tf_point_cloud_sub_ = std::make_shared<tf2_ros::MessageFilter<PointCloud2>>(
    point_cloud_sub_, *tf2_buffer_, world_frame_id_, 5, this->get_node_logging_interface(),
    this->get_node_clock_interface(), 5s);

  tf_point_cloud_sub_->registerCallback(&OctomapServer::insertCloudCallback, this);

  octomap_binary_srv_ = create_service<OctomapSrv>(
    "octomap_binary", std::bind(&OctomapServer::onOctomapBinarySrv, this, _1, _2));
  octomap_full_srv_ = create_service<OctomapSrv>(
    "octomap_full", std::bind(&OctomapServer::onOctomapFullSrv, this, _1, _2));
  clear_bbox_srv_ = create_service<BBoxSrv>(
    "~/clear_bbox", std::bind(&OctomapServer::clearBBoxSrv, this, _1, _2));
  reset_srv_ = create_service<ResetSrv>(
    "~/reset", std::bind(&OctomapServer::resetSrv, this, _1, _2));

  // set parameter callback
  set_param_res_ =
    this->add_on_set_parameters_callback(std::bind(&OctomapServer::onParameter, this, _1));

  const auto filename = declare_parameter("octomap_path", "");
  if (!openFile(filename)) {
    RCLCPP_WARN(get_logger(), "Could not open file %s", filename.c_str());
  }
}

bool OctomapServer::openFile(const std::string & filename)
{
  if (filename.length() <= 3) {
    return false;
  }

  std::string suffix = filename.substr(filename.length() - 3, 3);
  if (suffix == ".bt") {
    if (!octree_->readBinary(filename)) {
      return false;
    }
  } else if (suffix == ".ot") {
    auto tree = octomap::OcTree::read(filename);
    if (!tree) {
      RCLCPP_ERROR(
        get_logger(),
        "Could not read OcTree in file, currently there are no other types supported in .ot");
      return false;
    }
    octree_ = std::move(tree);
  } else {
    return false;
  }

  RCLCPP_INFO(
    get_logger(), "Octomap file %s loaded (%zu nodes).", filename.c_str(),
    octree_->size());

  tree_depth_ = octree_->getTreeDepth();
  max_tree_depth_ = tree_depth_;
  res_ = octree_->getResolution();
  gridmap_.info.resolution = res_;
  needs_prune_ = true;

  publishAll(now());

  return true;
}

void OctomapServer::insertCloudCallback(const PointCloud2::ConstSharedPtr cloud)
{
  const auto start_time = rclcpp::Clock{}.now();

  //
  // ground filtering in base frame
  //
  PCLPointCloud pc;  // input cloud for filtering and ground-detection
  pcl::fromROSMsg(*cloud, pc);

  geometry_msgs::msg::TransformStamped sensor_to_world_transform_stamped;
  try {
    sensor_to_world_transform_stamped = tf2_buffer_->lookupTransform(
      world_frame_id_, cloud->header.frame_id, cloud->header.stamp,
      rclcpp::Duration::from_seconds(1.0));
  } catch (const tf2::TransformException & ex) {
    RCLCPP_WARN(this->get_logger(), "%s", ex.what());
    return;
  }

  // set up filter for height range, also removes NANs:
  pcl::PassThrough<PCLPoint> pass_x;
  pass_x.setFilterFieldName("x");
  pass_x.setFilterLimits(point_cloud_min_x_, point_cloud_max_x_);
  pcl::PassThrough<PCLPoint> pass_y;
  pass_y.setFilterFieldName("y");
  pass_y.setFilterLimits(point_cloud_min_y_, point_cloud_max_y_);
  pcl::PassThrough<PCLPoint> pass_z;
  pass_z.setFilterFieldName("z");
  pass_z.setFilterLimits(point_cloud_min_z_, point_cloud_max_z_);

  PCLPointCloud pc_ground;  // segmented ground plane
  PCLPointCloud pc_nonground;  // everything else

  if (filter_ground_plane_) {
    geometry_msgs::msg::TransformStamped sensor_to_base_transform_stamped;
    geometry_msgs::msg::TransformStamped base_to_world_transform_stamped;
    try {
      tf2_buffer_->canTransform(
        base_frame_id_, cloud->header.frame_id, cloud->header.stamp,
        rclcpp::Duration::from_seconds(0.2));
      sensor_to_base_transform_stamped = tf2_buffer_->lookupTransform(
        base_frame_id_, cloud->header.frame_id, cloud->header.stamp,
        rclcpp::Duration::from_seconds(1.0));
      base_to_world_transform_stamped = tf2_buffer_->lookupTransform(
        world_frame_id_, base_frame_id_, cloud->header.stamp,
        rclcpp::Duration::from_seconds(1.0));
    } catch (const tf2::TransformException & ex) {
      RCLCPP_ERROR_STREAM(
        get_logger(),
        "Transform error for ground plane filter: " << ex.what() << ", quitting callback.\n"
          "You need to set the base_frame_id or disable filter_ground.");
      return;
    }

    // transform pointcloud from sensor frame to fixed robot frame
    pcl_ros::transformPointCloud(pc, pc, sensor_to_base_transform_stamped);
    pass_x.setInputCloud(pc.makeShared());
    pass_x.filter(pc);
    pass_y.setInputCloud(pc.makeShared());
    pass_y.filter(pc);
    pass_z.setInputCloud(pc.makeShared());
    pass_z.filter(pc);
    filterGroundPlane(pc, pc_ground, pc_nonground);

    // transform clouds to world frame for insertion
    pcl_ros::transformPointCloud(pc_ground, pc_ground, base_to_world_transform_stamped);
    pcl_ros::transformPointCloud(pc_nonground, pc_nonground, base_to_world_transform_stamped);
  } else {
    // directly transform to map frame:
    pcl_ros::transformPointCloud(pc, pc, sensor_to_world_transform_stamped);

    // just filter height range:
    pass_x.setInputCloud(pc.makeShared());
    pass_x.filter(pc);
    pass_y.setInputCloud(pc.makeShared());
    pass_y.filter(pc);
    pass_z.setInputCloud(pc.makeShared());
    pass_z.filter(pc);

    pc_nonground = pc;
    // pc_nonground is empty without ground segmentation
    pc_ground.header = pc.header;
    pc_nonground.header = pc.header;
  }

  const auto & t = sensor_to_world_transform_stamped.transform.translation;
  tf2::Vector3 sensor_to_world_vec3{t.x, t.y, t.z};
  insertScan(sensor_to_world_vec3, pc_ground, pc_nonground);

  double total_elapsed = (rclcpp::Clock{}.now() - start_time).seconds();
  RCLCPP_DEBUG(
    get_logger(),
    "Pointcloud insertion in OctomapServer done (%zu+%zu pts (ground/nonground), %f sec)",
    pc_ground.size(), pc_nonground.size(), total_elapsed);

  publishAll(cloud->header.stamp);
}

void OctomapServer::insertScan(
  const tf2::Vector3 & sensor_origin_tf, const PCLPointCloud & ground,
  const PCLPointCloud & nonground)
{
  const octomap::point3d sensor_origin(
    sensor_origin_tf.x(), sensor_origin_tf.y(), sensor_origin_tf.z());
  octomap::OcTreeKey origin_key;
  if (!octree_->coordToKeyChecked(sensor_origin, origin_key)) {
    RCLCPP_ERROR_STREAM(get_logger(), "Could not generate Key for origin " << sensor_origin);
  }

  const auto copy = [](const PCLPointCloud & from, octomap::Pointcloud & to) {
      to.clear();
      to.reserve(from.size());
      for (const auto & p : from) {
        to.push_back(p.x, p.y, p.z);
      }
    };
  copy(ground, ground_points_);
  copy(nonground, nonground_points_);
  octree_->insertScan(ground_points_, nonground_points_, sensor_origin, max_range_);

  if (compress_map_ && needs_prune_) {
    octree_->prune();
    needs_prune_ = false;
  }
}

void OctomapServer::publishAll(const rclcpp::Time & rostime)
{
  const auto start_time = rclcpp::Clock{}.now();
  if (octree_->size() <= 1) {
    RCLCPP_WARN(get_logger(), "Nothing to publish, octree is empty");
    return;
  }

  const auto wanted = [this](const auto & publisher) {
      return latched_topics_ ||
             publisher->get_subscription_count() +
             publisher->get_intra_process_subscription_count() > 0;
    };
  const bool publish_free_marker_array = publish_free_space_ && wanted(fmarker_pub_);
  const bool publish_marker_array = wanted(marker_pub_);
  const bool publish_point_cloud = wanted(point_cloud_pub_);
  const bool publish_2d_map = wanted(map_pub_) && initGridMap(rostime);

  if (publish_free_marker_array || publish_marker_array || publish_point_cloud || publish_2d_map) {
    octomap_rs::LayerRequest request;
    request.max_depth = max_tree_depth_;
    request.min_z = occupancy_min_z_;
    request.max_z = occupancy_max_z_;
    request.occupied = publish_marker_array || publish_point_cloud;
    request.free = publish_free_marker_array;
    request.grid_min = {padded_min_key_[0], padded_min_key_[1]};
    request.grid_width = publish_2d_map ? gridmap_.info.width : 0;
    request.grid_height = publish_2d_map ? gridmap_.info.height : 0;
    const octomap_rs::MapLayers layers = octree_->raw().map_layers(request);

    if (publish_2d_map) {
      gridmap_.data.assign(layers.grid.begin(), layers.grid.end());
      map_pub_->publish(gridmap_);
    }
    if (publish_marker_array) {
      marker_pub_->publish(cubeMarkers(rostime, layers.occupied, color_, use_height_map_));
    }
    if (publish_free_marker_array) {
      fmarker_pub_->publish(cubeMarkers(rostime, layers.free, color_free_, false));
    }
    if (publish_point_cloud) {
      PCLPointCloud pcl_cloud;
      pcl_cloud.reserve(layers.occupied.size());
      for (const auto & node : layers.occupied) {
        pcl_cloud.push_back(
          PCLPoint(
            octree_->keyToCoord(node.key[0], node.depth),
            octree_->keyToCoord(node.key[1], node.depth),
            octree_->keyToCoord(node.key[2], node.depth)));
      }
      PointCloud2 cloud;
      pcl::toROSMsg(pcl_cloud, cloud);
      cloud.header.frame_id = world_frame_id_;
      cloud.header.stamp = rostime;
      point_cloud_pub_->publish(cloud);
    }
  }

  if (wanted(binary_map_pub_)) {
    publishBinaryOctoMap(rostime);
  }
  if (wanted(full_map_pub_)) {
    publishFullOctoMap(rostime);
  }
  double total_elapsed = (rclcpp::Clock{}.now() - start_time).seconds();
  RCLCPP_DEBUG(get_logger(), "Map publishing in OctomapServer took %f sec", total_elapsed);
}

MarkerArray OctomapServer::cubeMarkers(
  const rclcpp::Time & rostime, const rust::Vec<octomap_rs::NodeKey> & nodes,
  const ColorRGBA & color, bool use_height_map) const
{
  MarkerArray vis;
  // each array stores all cubes of a different size, one for each depth level:
  vis.markers.resize(tree_depth_ + 1);
  std::vector<size_t> count(tree_depth_ + 1, 0);
  for (const auto & node : nodes) {
    ++count[node.depth];
  }
  for (size_t i = 0; i < vis.markers.size(); ++i) {
    vis.markers[i].points.reserve(count[i]);
    vis.markers[i].colors.reserve(use_height_map ? count[i] : 0);
  }

  double min_x{}, min_y{}, min_z{}, max_x{}, max_y{}, max_z{};
  if (use_height_map) {
    octree_->getMetricMin(min_x, min_y, min_z);
    octree_->getMetricMax(max_x, max_y, max_z);
  }
  for (const auto & node : nodes) {
    geometry_msgs::msg::Point cube_center;
    cube_center.x = octree_->keyToCoord(node.key[0], node.depth);
    cube_center.y = octree_->keyToCoord(node.key[1], node.depth);
    cube_center.z = octree_->keyToCoord(node.key[2], node.depth);
    auto & marker = vis.markers[node.depth];
    marker.points.push_back(cube_center);
    if (use_height_map) {
      double h =
        (1.0 -
        std::min(std::max((cube_center.z - min_z) / (max_z - min_z), 0.0), 1.0)) * color_factor_;
      marker.colors.push_back(heightMapColor(h));
    }
  }

  for (size_t i = 0; i < vis.markers.size(); ++i) {
    double size = octree_->getNodeSize(i);
    auto & marker = vis.markers[i];
    marker.header.frame_id = world_frame_id_;
    marker.header.stamp = rostime;
    marker.ns = "map";
    marker.id = i;
    marker.type = visualization_msgs::msg::Marker::CUBE_LIST;
    marker.scale.x = size;
    marker.scale.y = size;
    marker.scale.z = size;
    marker.color = color;
    marker.action = marker.points.empty() ? visualization_msgs::msg::Marker::DELETE :
      visualization_msgs::msg::Marker::ADD;
  }
  return vis;
}

bool OctomapServer::fillOctomapMsg(Octomap & msg, bool binary) const
{
  // like octomap_msgs::binaryMapToMsg and octomap_msgs::fullMapToMsg
  const auto data = binary ? octree_->raw().to_ros_msg_binary() : octree_->raw().to_ros_msg_full();
  msg.binary = binary;
  msg.id = octree_->getTreeType();
  msg.resolution = octree_->getResolution();
  msg.data.assign(data.begin(), data.end());
  return true;
}

bool OctomapServer::onOctomapBinarySrv(
  [[maybe_unused]] const std::shared_ptr<OctomapSrv::Request> req,
  const std::shared_ptr<OctomapSrv::Response> res)
{
  const auto start_time = rclcpp::Clock{}.now();
  RCLCPP_INFO(get_logger(), "Sending binary map data on service request");
  res->map.header.frame_id = world_frame_id_;
  res->map.header.stamp = now();
  if (!fillOctomapMsg(res->map, true)) {
    return false;
  }

  double total_elapsed = (rclcpp::Clock{}.now() - start_time).seconds();
  RCLCPP_INFO(get_logger(), "Binary octomap sent in %f sec", total_elapsed);
  return true;
}

bool OctomapServer::onOctomapFullSrv(
  [[maybe_unused]] const std::shared_ptr<OctomapSrv::Request> req,
  const std::shared_ptr<OctomapSrv::Response> res)
{
  RCLCPP_INFO(get_logger(), "Sending full map data on service request");
  res->map.header.frame_id = world_frame_id_;
  res->map.header.stamp = now();


  if (!fillOctomapMsg(res->map, false)) {
    return false;
  }

  return true;
}

bool OctomapServer::clearBBoxSrv(
  const std::shared_ptr<BBoxSrv::Request> req,
  [[maybe_unused]] const std::shared_ptr<BBoxSrv::Response> resp)
{
  octomap::OcTreeKey min, max;
  if (octree_->coordToKeyChecked(octomap::point3d(req->min.x, req->min.y, req->min.z), min) &&
    octree_->coordToKeyChecked(octomap::point3d(req->max.x, req->max.y, req->max.z), max))
  {
    const double thres_min = octree_->getClampingThresMin();
    octree_->raw().set_leaf_values_bbx(
      min.to_array(), max.to_array(), octomap::logodds(thres_min));
    needs_prune_ = true;
  }

  publishAll(now());

  return true;
}

bool OctomapServer::resetSrv(
  [[maybe_unused]] const std::shared_ptr<ResetSrv::Request> req,
  [[maybe_unused]] const std::shared_ptr<ResetSrv::Response> resp)
{
  MarkerArray occupied_nodes_vis;
  occupied_nodes_vis.markers.resize(tree_depth_ + 1);
  const auto rostime = now();
  octree_->clear();
  // clear 2D map:
  gridmap_.data.clear();
  gridmap_.info.height = 0.0;
  gridmap_.info.width = 0.0;
  gridmap_.info.resolution = 0.0;
  gridmap_.info.origin.position.x = 0.0;
  gridmap_.info.origin.position.y = 0.0;

  RCLCPP_INFO(get_logger(), "Cleared octomap");
  publishAll(rostime);

  publishBinaryOctoMap(rostime);
  for (size_t i = 0; i < occupied_nodes_vis.markers.size(); ++i) {
    occupied_nodes_vis.markers[i].header.frame_id = world_frame_id_;
    occupied_nodes_vis.markers[i].header.stamp = rostime;
    occupied_nodes_vis.markers[i].ns = "map";
    occupied_nodes_vis.markers[i].id = i;
    occupied_nodes_vis.markers[i].type = visualization_msgs::msg::Marker::CUBE_LIST;
    occupied_nodes_vis.markers[i].action = visualization_msgs::msg::Marker::DELETE;
  }

  marker_pub_->publish(occupied_nodes_vis);

  MarkerArray free_nodes_vis;
  free_nodes_vis.markers.resize(tree_depth_ + 1);

  for (size_t i = 0; i < free_nodes_vis.markers.size(); ++i) {
    free_nodes_vis.markers[i].header.frame_id = world_frame_id_;
    free_nodes_vis.markers[i].header.stamp = rostime;
    free_nodes_vis.markers[i].ns = "map";
    free_nodes_vis.markers[i].id = i;
    free_nodes_vis.markers[i].type = visualization_msgs::msg::Marker::CUBE_LIST;
    free_nodes_vis.markers[i].action = visualization_msgs::msg::Marker::DELETE;
  }
  fmarker_pub_->publish(free_nodes_vis);
  return true;
}

void OctomapServer::publishBinaryOctoMap(const rclcpp::Time & rostime) const
{
  Octomap map;
  map.header.frame_id = world_frame_id_;
  map.header.stamp = rostime;
  if (fillOctomapMsg(map, true)) {
    binary_map_pub_->publish(map);
  } else {
    RCLCPP_ERROR(get_logger(), "Error serializing OctoMap");
  }
}

void OctomapServer::publishFullOctoMap(const rclcpp::Time & rostime) const
{
  Octomap map;
  map.header.frame_id = world_frame_id_;
  map.header.stamp = rostime;
  if (fillOctomapMsg(map, false)) {
    full_map_pub_->publish(map);
  } else {
    RCLCPP_ERROR(get_logger(), "Error serializing OctoMap");
  }
}

void OctomapServer::filterGroundPlane(
  const PCLPointCloud & pc, PCLPointCloud & ground,
  PCLPointCloud & nonground) const
{
  ground.header = pc.header;
  nonground.header = pc.header;

  if (pc.size() < 50) {
    RCLCPP_WARN(
      get_logger(), "Pointcloud in OctomapServer too small, skipping ground plane extraction");
    nonground = pc;
  } else {
    // plane detection for ground plane removal:
    pcl::ModelCoefficients::Ptr coefficients(new pcl::ModelCoefficients);
    pcl::PointIndices::Ptr inliers(new pcl::PointIndices);

    // Create the segmentation object and set up:
    pcl::SACSegmentation<PCLPoint> seg;
    seg.setOptimizeCoefficients(true);
    // TODO(someone): maybe a filtering based on the surface normals
    // might be more robust / accurate?
    seg.setModelType(pcl::SACMODEL_PERPENDICULAR_PLANE);
    seg.setMethodType(pcl::SAC_RANSAC);
    seg.setMaxIterations(200);
    seg.setDistanceThreshold(ground_filter_distance_);
    seg.setAxis(Eigen::Vector3f(0, 0, 1));
    seg.setEpsAngle(ground_filter_angle_);


    PCLPointCloud cloud_filtered(pc);
    // Create the filtering object
    pcl::ExtractIndices<PCLPoint> extract;
    bool ground_plane_found = false;

    while (cloud_filtered.size() > 10 && !ground_plane_found) {
      seg.setInputCloud(cloud_filtered.makeShared());
      seg.segment(*inliers, *coefficients);
      if (inliers->indices.size() == 0) {
        RCLCPP_INFO(get_logger(), "PCL segmentation did not find any plane.");

        break;
      }

      extract.setInputCloud(cloud_filtered.makeShared());
      extract.setIndices(inliers);

      if (std::abs(coefficients->values.at(3)) < ground_filter_plane_distance_) {
        RCLCPP_DEBUG(
          get_logger(),
          "Ground plane found: %zu/%zu inliers. Coeff: %f %f %f %f",
          inliers->indices.size(), cloud_filtered.size(),
          coefficients->values.at(0), coefficients->values.at(1), coefficients->values.at(
            2), coefficients->values.at(3));
        extract.setNegative(false);
        extract.filter(ground);

        // remove ground points from full pointcloud:
        // workaround for PCL bug:
        if (inliers->indices.size() != cloud_filtered.size()) {
          extract.setNegative(true);
          PCLPointCloud cloud_out;
          extract.filter(cloud_out);
          nonground += cloud_out;
          cloud_filtered = cloud_out;
        }

        ground_plane_found = true;
      } else {
        RCLCPP_DEBUG(
          get_logger(),
          "Horizontal plane (not ground) found: %zu/%zu inliers. Coeff: %f %f %f %f",
          inliers->indices.size(), cloud_filtered.size(),
          coefficients->values.at(0), coefficients->values.at(1), coefficients->values.at(
            2), coefficients->values.at(3));
        pcl::PointCloud<PCLPoint> cloud_out;
        extract.setNegative(false);
        extract.filter(cloud_out);
        nonground += cloud_out;
        // debug
        //            pcl::PCDWriter writer;
        //            writer.write<PCLPoint>("nonground_plane.pcd",cloud_out, false);

        // remove current plane from scan for next iteration:
        // workaround for PCL bug:
        if (inliers->indices.size() != cloud_filtered.size()) {
          extract.setNegative(true);
          cloud_out.points.clear();
          extract.filter(cloud_out);
          cloud_filtered = cloud_out;
        } else {
          cloud_filtered.points.clear();
        }
      }
    }
    // TODO(someone): also do this if overall starting pointcloud too small?
    if (!ground_plane_found) {  // no plane found or remaining points too small
      RCLCPP_WARN(get_logger(), "No ground plane found in scan");
      // do a rough fitlering on height to prevent spurious obstacles
      pcl::PassThrough<PCLPoint> second_pass;
      second_pass.setFilterFieldName("z");
      second_pass.setFilterLimits(-ground_filter_plane_distance_, ground_filter_plane_distance_);
      second_pass.setInputCloud(pc.makeShared());
      second_pass.filter(ground);
      second_pass.setNegative(true);
      second_pass.filter(nonground);
    }
    // debug:
    //        pcl::PCDWriter writer;
    //        if (pc_ground.size() > 0)
    //          writer.write<PCLPoint>("ground.pcd",pc_ground, false);
    //        if (pc_nonground.size() > 0)
    //          writer.write<PCLPoint>("nonground.pcd",pc_nonground, false);
  }
}

bool OctomapServer::initGridMap(const rclcpp::Time & rostime)
{
  gridmap_.header.frame_id = world_frame_id_;
  gridmap_.header.stamp = rostime;

  double min_x{}, min_y{}, min_z{}, max_x{}, max_y{}, max_z{};
  octree_->getMetricMin(min_x, min_y, min_z);
  octree_->getMetricMax(max_x, max_y, max_z);

  // add padding if requested (= new min/max_pts in x&y):
  double half_padded_x = 0.5 * min_x_size_;
  double half_padded_y = 0.5 * min_y_size_;
  min_x = std::min(min_x, -half_padded_x);
  max_x = std::max(max_x, half_padded_x);
  min_y = std::min(min_y, -half_padded_y);
  max_y = std::max(max_y, half_padded_y);
  const octomap::point3d min_pt(min_x, min_y, min_z);
  const octomap::point3d max_pt(max_x, max_y, max_z);

  octomap::OcTreeKey padded_max_key;
  if (!octree_->coordToKeyChecked(min_pt, max_tree_depth_, padded_min_key_)) {
    RCLCPP_ERROR(
      get_logger(),
      "Could not create padded min OcTree key at %f %f %f", min_pt.x(), min_pt.y(),
      min_pt.z());
    return false;
  }
  if (!octree_->coordToKeyChecked(max_pt, max_tree_depth_, padded_max_key)) {
    RCLCPP_ERROR(
      get_logger(),
      "Could not create padded max OcTree key at %f %f %f", max_pt.x(), max_pt.y(),
      max_pt.z());
    return false;
  }

  const unsigned multires_2d_scale = 1u << (tree_depth_ - max_tree_depth_);
  gridmap_.info.width = (padded_max_key[0] - padded_min_key_[0]) / multires_2d_scale + 1;
  gridmap_.info.height = (padded_max_key[1] - padded_min_key_[1]) / multires_2d_scale + 1;

  // might not exactly be min / max of octree:
  octomap::point3d origin = octree_->keyToCoord(padded_min_key_, tree_depth_);
  double grid_res = octree_->getNodeSize(max_tree_depth_);
  gridmap_.info.resolution = grid_res;
  gridmap_.info.origin.position.x = origin.x() - grid_res * 0.5;
  gridmap_.info.origin.position.y = origin.y() - grid_res * 0.5;
  if (max_tree_depth_ != tree_depth_) {
    gridmap_.info.origin.position.x -= res_ / 2.0;
    gridmap_.info.origin.position.y -= res_ / 2.0;
  }
  return true;
}

rcl_interfaces::msg::SetParametersResult OctomapServer::onParameter(
  const std::vector<rclcpp::Parameter> & parameters)
{
  int64_t max_tree_depth{get_parameter("max_depth").as_int()};
  update_param(parameters, "max_depth", max_tree_depth);
  max_tree_depth_ = static_cast<size_t>(max_tree_depth);
  update_param(parameters, "point_cloud_min_z", point_cloud_min_z_);
  update_param(parameters, "point_cloud_max_z", point_cloud_max_z_);
  update_param(parameters, "occupancy_min_z", occupancy_min_z_);
  update_param(parameters, "occupancy_max_z", occupancy_max_z_);
  update_param(parameters, "filter_ground_plane", filter_ground_plane_);
  if (update_param(parameters, "compress_map", compress_map_)) {
    needs_prune_ = true;
  }
  update_param(parameters, "ground_filter.distance", ground_filter_distance_);
  update_param(parameters, "ground_filter.angle", ground_filter_angle_);
  update_param(parameters, "ground_filter.plane_distance", ground_filter_plane_distance_);
  update_param(parameters, "sensor_model.max_range", max_range_);
  double sensor_model_min{get_parameter("sensor_model.min").as_double()};
  update_param(parameters, "sensor_model.min", sensor_model_min);
  octree_->setClampingThresMin(sensor_model_min);
  double sensor_model_max{get_parameter("sensor_model.max").as_double()};
  update_param(parameters, "sensor_model.max", sensor_model_max);
  octree_->setClampingThresMax(sensor_model_max);
  double sensor_model_hit{get_parameter("sensor_model.hit").as_double()};
  update_param(parameters, "sensor_model.hit", sensor_model_hit);
  octree_->setProbHit(sensor_model_hit);
  double sensor_model_miss{get_parameter("sensor_model.miss").as_double()};
  update_param(parameters, "sensor_model.miss", sensor_model_miss);
  octree_->setProbMiss(sensor_model_miss);
  publishAll(now());

  rcl_interfaces::msg::SetParametersResult result;
  result.successful = true;
  result.reason = "success";
  return result;
}

ColorRGBA OctomapServer::heightMapColor(double h)
{
  ColorRGBA color;
  color.a = 1.0;
  // blend over HSV-values (more colors)

  double s = 1.0;
  double v = 1.0;

  h -= floor(h);
  h *= 6;
  int i{};
  double m{};
  double n{};
  double f{};

  i = floor(h);
  f = h - i;
  if (!(i & 1)) {
    f = 1 - f;  // if i is even
  }
  m = v * (1 - s);
  n = v * (1 - s * f);

  switch (i) {
    case 6:
    case 0:
      color.r = v; color.g = n; color.b = m;
      break;
    case 1:
      color.r = n; color.g = v; color.b = m;
      break;
    case 2:
      color.r = m; color.g = v; color.b = n;
      break;
    case 3:
      color.r = m; color.g = n; color.b = v;
      break;
    case 4:
      color.r = n; color.g = m; color.b = v;
      break;
    case 5:
      color.r = v; color.g = m; color.b = n;
      break;
    default:
      color.r = 1; color.g = 0.5; color.b = 0.5;
      break;
  }

  return color;
}
}  // namespace octomap_rs_server

#include <rclcpp_components/register_node_macro.hpp>
RCLCPP_COMPONENTS_REGISTER_NODE(octomap_rs_server::OctomapServer)
