// ROS 2 `octomap_rs_server` node powered by `octomap-rs` (`octomap_rs_compat.hpp`).
//
// Subscribes to `cloud_in` (`sensor_msgs/msg/PointCloud2`) and publishes the exact standard
// `octomap_server` topics:
//   - `octomap_binary` (`octomap_msgs/msg/Octomap`, binary = true)
//   - `octomap_full`   (`octomap_msgs/msg/Octomap`, binary = false)
//   - `projected_map`  (`nav_msgs/msg/OccupancyGrid`, 2D Z-slice for Nav2)
//
// Built automatically when `rclcpp`, `sensor_msgs`, `nav_msgs`, `octomap_msgs`, and `tf2_ros`
// are present in a ROS 2 colcon workspace.

#include "octomap_rs_compat.hpp"

#include <rclcpp/rclcpp.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <octomap_msgs/msg/octomap.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include <chrono>
#include <cmath>
#include <memory>
#include <string>

class OctoMapRsServerNode : public rclcpp::Node {
public:
    OctoMapRsServerNode()
        : Node("octomap_rs_server"),
          tf_buffer_(this->get_clock()),
          tf_listener_(tf_buffer_) {
        resolution_ = this->declare_parameter<double>("resolution", 0.05);
        max_range_ = this->declare_parameter<double>("sensor_model.max_range", 20.0);
        frame_id_ = this->declare_parameter<std::string>("frame_id", "map");
        proj_z_min_ = static_cast<float>(this->declare_parameter<double>("occupancy_min_z", 0.1));
        proj_z_max_ = static_cast<float>(this->declare_parameter<double>("occupancy_max_z", 1.8));
        proj_half_extent_ = static_cast<float>(this->declare_parameter<double>("projected_map_half_extent", 25.0));
        publish_full_ = this->declare_parameter<bool>("publish_full", false);

        tree_ = std::make_unique<octomap_rs::compat::OcTree>(resolution_);

        pub_binary_ = this->create_publisher<octomap_msgs::msg::Octomap>("octomap_binary", rclcpp::QoS(1).transient_local());
        pub_full_ = this->create_publisher<octomap_msgs::msg::Octomap>("octomap_full", rclcpp::QoS(1).transient_local());
        pub_grid2d_ = this->create_publisher<nav_msgs::msg::OccupancyGrid>("projected_map", rclcpp::QoS(1).transient_local());

        sub_cloud_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
            "cloud_in",
            rclcpp::SensorDataQoS(),
            std::bind(&OctoMapRsServerNode::onCloud, this, std::placeholders::_1));

        RCLCPP_INFO(
            this->get_logger(),
            "octomap_rs_server started (res=%.3fm, max_range=%.1fm, frame_id=%s)",
            resolution_, max_range_, frame_id_.c_str());
    }

private:
    void onCloud(const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
        const auto start = std::chrono::steady_clock::now();
        // Lookup sensor pose in map frame (falls back to identity if already in frame_id_)
        double tx = 0.0, ty = 0.0, tz = 0.0;
        double qx = 0.0, qy = 0.0, qz = 0.0, qw = 1.0;
        if (msg->header.frame_id != frame_id_ && !msg->header.frame_id.empty()) {
            try {
                auto tf = tf_buffer_.lookupTransform(frame_id_, msg->header.frame_id, msg->header.stamp);
                tx = tf.transform.translation.x;
                ty = tf.transform.translation.y;
                tz = tf.transform.translation.z;
                qx = tf.transform.rotation.x;
                qy = tf.transform.rotation.y;
                qz = tf.transform.rotation.z;
                qw = tf.transform.rotation.w;
            } catch (const tf2::TransformException& ex) {
                RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "TF lookup failed: %s", ex.what());
                return;
            }
        }

        // Precompute 3x3 rotation matrix from quaternion
        const double r00 = 1.0 - 2.0 * (qy * qy + qz * qz);
        const double r01 = 2.0 * (qx * qy - qz * qw);
        const double r02 = 2.0 * (qx * qz + qy * qw);
        const double r10 = 2.0 * (qx * qy + qz * qw);
        const double r11 = 1.0 - 2.0 * (qx * qx + qz * qz);
        const double r12 = 2.0 * (qy * qz - qx * qw);
        const double r20 = 2.0 * (qx * qz - qy * qw);
        const double r21 = 2.0 * (qy * qz + qx * qw);
        const double r22 = 1.0 - 2.0 * (qx * qx + qy * qy);

        cloud_.clear();
        cloud_.reserve(static_cast<std::size_t>(msg->width) * msg->height);

        sensor_msgs::PointCloud2ConstIterator<float> iter_x(*msg, "x");
        sensor_msgs::PointCloud2ConstIterator<float> iter_y(*msg, "y");
        sensor_msgs::PointCloud2ConstIterator<float> iter_z(*msg, "z");
        for (; iter_x != iter_x.end(); ++iter_x, ++iter_y, ++iter_z) {
            const float lx = *iter_x, ly = *iter_y, lz = *iter_z;
            if (!std::isfinite(lx) || !std::isfinite(ly) || !std::isfinite(lz)) {
                continue;
            }
            const float wx = static_cast<float>(r00 * lx + r01 * ly + r02 * lz + tx);
            const float wy = static_cast<float>(r10 * lx + r11 * ly + r12 * lz + ty);
            const float wz = static_cast<float>(r20 * lx + r21 * ly + r22 * lz + tz);
            cloud_.push_back(wx, wy, wz);
        }

        const octomap_rs::compat::point3d origin(
            static_cast<float>(tx), static_cast<float>(ty), static_cast<float>(tz));
        tree_->insertPointCloud(cloud_, origin, max_range_, false, false);

        // Same wording as upstream octomap_server, so one parser reads both logs
        const auto inserted = std::chrono::steady_clock::now();
        RCLCPP_DEBUG(
            this->get_logger(), "Pointcloud insertion in OctomapServer done (0+%zu pts (ground/nonground), %f sec)",
            cloud_.size(), std::chrono::duration<double>(inserted - start).count());

        // Publish binary OctoMap message (zero-copy compatible with MoveIt 2 & RViz2)
        if (pub_binary_->get_subscription_count() > 0) {
            octomap_msgs::msg::Octomap out;
            out.header.frame_id = frame_id_;
            out.header.stamp = msg->header.stamp;
            out.binary = true;
            out.id = "OcTree";
            out.resolution = tree_->getResolution();
            auto bytes = tree_->toRosMsgBinary();
            out.data.assign(bytes.begin(), bytes.end());
            pub_binary_->publish(out);
        }

        // Publish full-probability OctoMap message if requested
        if (publish_full_ && pub_full_->get_subscription_count() > 0) {
            octomap_msgs::msg::Octomap out;
            out.header.frame_id = frame_id_;
            out.header.stamp = msg->header.stamp;
            out.binary = false;
            out.id = "OcTree";
            out.resolution = tree_->getResolution();
            auto bytes = tree_->toRosMsgFull();
            out.data.assign(bytes.begin(), bytes.end());
            pub_full_->publish(out);
        }

        // Publish 2D Nav2 OccupancyGrid Z-slice projection around sensor origin
        if (pub_grid2d_->get_subscription_count() > 0) {
            auto g = tree_->toOccupancyGrid2D(
                proj_z_min_, proj_z_max_,
                {origin.x() - proj_half_extent_, origin.y() - proj_half_extent_},
                {origin.x() + proj_half_extent_, origin.y() + proj_half_extent_});
            nav_msgs::msg::OccupancyGrid grid_msg;
            grid_msg.header.frame_id = frame_id_;
            grid_msg.header.stamp = msg->header.stamp;
            grid_msg.info.resolution = static_cast<float>(g.resolution);
            grid_msg.info.width = static_cast<uint32_t>(g.width);
            grid_msg.info.height = static_cast<uint32_t>(g.height);
            grid_msg.info.origin.position.x = g.origin_x;
            grid_msg.info.origin.position.y = g.origin_y;
            grid_msg.info.origin.orientation.w = 1.0;
            grid_msg.data = std::move(g.data);
            pub_grid2d_->publish(grid_msg);
        }
        RCLCPP_DEBUG(
            this->get_logger(), "Map publishing in OctomapServer took %f sec",
            std::chrono::duration<double>(std::chrono::steady_clock::now() - inserted).count());
    }

    double resolution_;
    double max_range_;
    std::string frame_id_;
    float proj_z_min_;
    float proj_z_max_;
    float proj_half_extent_;
    bool publish_full_;

    std::unique_ptr<octomap_rs::compat::OcTree> tree_;
    octomap_rs::compat::Pointcloud cloud_;
    tf2_ros::Buffer tf_buffer_;
    tf2_ros::TransformListener tf_listener_;

    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_cloud_;
    rclcpp::Publisher<octomap_msgs::msg::Octomap>::SharedPtr pub_binary_;
    rclcpp::Publisher<octomap_msgs::msg::Octomap>::SharedPtr pub_full_;
    rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr pub_grid2d_;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<OctoMapRsServerNode>());
    rclcpp::shutdown();
    return 0;
}
