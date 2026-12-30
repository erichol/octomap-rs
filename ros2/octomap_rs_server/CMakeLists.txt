cmake_minimum_required(VERSION 3.16)
project(octomap_rs_server LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 11
    AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 13)
  # GCC 11 (Humble) and 12 can skip a rounding from double to float with this optimization
  add_compile_options(-fno-tree-slp-vectorize)
endif()

set(DEPENDENCIES
  geometry_msgs message_filters nav_msgs octomap_msgs pcl_conversions pcl_ros rclcpp
  rclcpp_components sensor_msgs std_msgs std_srvs tf2 tf2_eigen tf2_geometry_msgs tf2_ros
  visualization_msgs)

find_package(ament_cmake REQUIRED)
find_package(octomap_rs_cxx REQUIRED)
find_package(PCL REQUIRED)
foreach(dependency ${DEPENDENCIES})
  find_package(${dependency} REQUIRED)
endforeach()

add_library(octomap_rs_server_component SHARED src/octomap_server.cpp)
target_include_directories(octomap_rs_server_component PUBLIC include)
target_include_directories(octomap_rs_server_component SYSTEM PUBLIC ${PCL_INCLUDE_DIRS})
target_link_libraries(octomap_rs_server_component octomap_rs::octomap_cxx ${PCL_LIBRARIES})
ament_target_dependencies(octomap_rs_server_component ${DEPENDENCIES})
if(message_filters_VERSION VERSION_LESS 5.0.0)
  # Jazzy and older
  target_compile_definitions(octomap_rs_server_component PUBLIC USE_OLD_RMW_QOS_MESSAGE_FILTERS=1)
endif()

rclcpp_components_register_node(octomap_rs_server_component
  PLUGIN "octomap_rs_server::OctomapServer"
  EXECUTABLE octomap_server_node
)

install(TARGETS octomap_rs_server_component
  ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
install(DIRECTORY launch params DESTINATION share/${PROJECT_NAME})

ament_package()
