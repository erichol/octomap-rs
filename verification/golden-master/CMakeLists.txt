cmake_minimum_required(VERSION 3.16)
project(octomap_golden_master LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Option 1: System-installed OctoMap 1.10 (e.g. apt/brew/ROS 2)
find_package(octomap 1.10 QUIET)

if(octomap_FOUND)
    message(STATUS "Using system OctoMap: ${OCTOMAP_INCLUDE_DIRS}")
    add_executable(dump_golden dump_golden.cpp)
    target_include_directories(dump_golden PRIVATE ${OCTOMAP_INCLUDE_DIRS})
    target_link_libraries(dump_golden PRIVATE ${OCTOMAP_LIBRARIES})
    add_executable(demo_stream_cpp demo_stream_cpp.cpp)
    target_include_directories(demo_stream_cpp PRIVATE ${OCTOMAP_INCLUDE_DIRS})
    target_link_libraries(demo_stream_cpp PRIVATE ${OCTOMAP_LIBRARIES})
    add_executable(diff_fuzz_cpp diff_fuzz_cpp.cpp)
    target_include_directories(diff_fuzz_cpp PRIVATE ${OCTOMAP_INCLUDE_DIRS})
    target_link_libraries(diff_fuzz_cpp PRIVATE ${OCTOMAP_LIBRARIES})
    add_executable(bench_mcap_cpp ../../benchmarks/cpp/bench_mcap_cpp.cpp)
    target_include_directories(bench_mcap_cpp PRIVATE ${OCTOMAP_INCLUDE_DIRS})
    target_link_libraries(bench_mcap_cpp PRIVATE ${OCTOMAP_LIBRARIES})
else()
    # Option 2: Upstream source checkout via -DOCTOMAP_CPP_DIR=/path/to/octomap
    set(OCTOMAP_CPP_DIR "" CACHE PATH "Path to upstream OctoMap/octomap checkout")
    if(NOT OCTOMAP_CPP_DIR)
        message(FATAL_ERROR "OctoMap 1.10 not found. Install liboctomap-dev or pass -DOCTOMAP_CPP_DIR=/path/to/octomap")
    endif()

    set(OCTOMAP_SRC_ROOT "${OCTOMAP_CPP_DIR}/octomap")
    add_library(octomap_ref STATIC
        "${OCTOMAP_SRC_ROOT}/src/AbstractOcTree.cpp"
        "${OCTOMAP_SRC_ROOT}/src/AbstractOccupancyOcTree.cpp"
        "${OCTOMAP_SRC_ROOT}/src/OcTree.cpp"
        "${OCTOMAP_SRC_ROOT}/src/ColorOcTree.cpp"
        "${OCTOMAP_SRC_ROOT}/src/OcTreeNode.cpp"
        "${OCTOMAP_SRC_ROOT}/src/Pointcloud.cpp"
        "${OCTOMAP_SRC_ROOT}/src/ScanGraph.cpp"
        "${OCTOMAP_SRC_ROOT}/src/CountingOcTree.cpp"
        "${OCTOMAP_SRC_ROOT}/src/math/Vector3.cpp"
        "${OCTOMAP_SRC_ROOT}/src/math/Quaternion.cpp"
        "${OCTOMAP_SRC_ROOT}/src/math/Pose6D.cpp"
    )
    target_include_directories(octomap_ref PUBLIC "${OCTOMAP_SRC_ROOT}/include")

    add_executable(dump_golden dump_golden.cpp)
    target_link_libraries(dump_golden PRIVATE octomap_ref)
    add_executable(demo_stream_cpp demo_stream_cpp.cpp)
    target_link_libraries(demo_stream_cpp PRIVATE octomap_ref)
    add_executable(diff_fuzz_cpp diff_fuzz_cpp.cpp)
    target_link_libraries(diff_fuzz_cpp PRIVATE octomap_ref)
    add_executable(bench_mcap_cpp ../../benchmarks/cpp/bench_mcap_cpp.cpp)
    target_link_libraries(bench_mcap_cpp PRIVATE octomap_ref)
endif()

target_compile_options(dump_golden PRIVATE -O3)
target_compile_options(demo_stream_cpp PRIVATE -O3)
target_compile_options(diff_fuzz_cpp PRIVATE -O2 -DNDEBUG -ffp-contract=off)
target_compile_options(bench_mcap_cpp PRIVATE -O3 -DNDEBUG)
