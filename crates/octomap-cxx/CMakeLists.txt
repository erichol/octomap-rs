cmake_minimum_required(VERSION 3.16)
project(octomap_rs_cxx LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_program(CARGO_EXECUTABLE cargo REQUIRED)

set(OCTOMAP_RS_WORKSPACE "${CMAKE_CURRENT_SOURCE_DIR}/../..")
set(OCTOMAP_RS_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/cargo-target")
set(OCTOMAP_RS_STATIC_LIB "${OCTOMAP_RS_TARGET_DIR}/release/liboctomap_cxx.a")

add_custom_command(
    OUTPUT "${OCTOMAP_RS_STATIC_LIB}"
    COMMAND "${CARGO_EXECUTABLE}" build --release -p octomap-cxx --target-dir "${OCTOMAP_RS_TARGET_DIR}"
    WORKING_DIRECTORY "${OCTOMAP_RS_WORKSPACE}"
    COMMENT "Building octomap-cxx Rust static library & CXX bridge header"
    VERBATIM
)

add_custom_target(octomap_cxx_cargo ALL DEPENDS "${OCTOMAP_RS_STATIC_LIB}")

add_library(octomap_cxx STATIC IMPORTED GLOBAL)
add_dependencies(octomap_cxx octomap_cxx_cargo)
set_target_properties(octomap_cxx PROPERTIES
    IMPORTED_LOCATION "${OCTOMAP_RS_STATIC_LIB}"
    INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

if(UNIX AND NOT APPLE)
    target_link_libraries(octomap_cxx INTERFACE pthread dl m)
endif()

add_library(octomap_rs::octomap_cxx ALIAS octomap_cxx)

# Optional ROS 2 ament_cmake integration when built inside a colcon workspace
find_package(ament_cmake QUIET)
if(ament_cmake_FOUND)
    find_package(rclcpp QUIET)
    find_package(sensor_msgs QUIET)
    find_package(nav_msgs QUIET)
    find_package(octomap_msgs QUIET)
    find_package(tf2_ros QUIET)

    if(rclcpp_FOUND AND sensor_msgs_FOUND AND nav_msgs_FOUND AND octomap_msgs_FOUND AND tf2_ros_FOUND)
        add_executable(octomap_rs_server src/octomap_rs_server_node.cpp)
        target_link_libraries(octomap_rs_server octomap_cxx)
        ament_target_dependencies(octomap_rs_server rclcpp sensor_msgs nav_msgs octomap_msgs tf2_ros)
        install(TARGETS octomap_rs_server DESTINATION lib/${PROJECT_NAME})
    endif()

    install(FILES "${OCTOMAP_RS_STATIC_LIB}" DESTINATION lib)
    install(DIRECTORY include/ DESTINATION include)
    ament_export_include_directories(include)
    ament_export_libraries(octomap_cxx)
    ament_package()
endif()
