cmake_minimum_required(VERSION 3.16)
project(octomap_rs_cpp_reference LANGUAGES CXX)

# Builds upstream C++ OctoMap 1.10 (+ dynamicEDT3D) from source together with the
# golden-master dumpers, the differential fuzzer and all C++ benchmark runners.
#
#   cmake -S verification/golden-master -B verification/golden-master/build \
#         -DOCTOMAP_CPP_DIR=/path/to/octomap [-DBONXAI_DIR=/path/to/Bonxai]
#   cmake --build verification/golden-master/build -j
#
# Everything, including the OctoMap library itself, is compiled with the same
# optimisation flags (Release: -O3 -DNDEBUG) so the C++ baseline is never handicapped.
# -ffp-contract=off matches Rust, which never fuses multiply-adds; it is required for
# bit-exact parity and puts both implementations on equal floating-point footing.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
add_compile_options(-ffp-contract=off)

set(OCTOMAP_CPP_DIR "" CACHE PATH "Path to an upstream OctoMap/octomap v1.10.0 checkout")
if(NOT OCTOMAP_CPP_DIR)
    message(FATAL_ERROR "Pass -DOCTOMAP_CPP_DIR=/path/to/octomap (git clone --branch v1.10.0 https://github.com/OctoMap/octomap)")
endif()

set(OM "${OCTOMAP_CPP_DIR}/octomap")
add_library(octomap_ref STATIC
    ${OM}/src/AbstractOcTree.cpp
    ${OM}/src/AbstractOccupancyOcTree.cpp
    ${OM}/src/OcTree.cpp
    ${OM}/src/ColorOcTree.cpp
    ${OM}/src/OcTreeStamped.cpp
    ${OM}/src/OcTreeNode.cpp
    ${OM}/src/CountingOcTree.cpp
    ${OM}/src/Pointcloud.cpp
    ${OM}/src/ScanGraph.cpp
    ${OM}/src/math/Vector3.cpp
    ${OM}/src/math/Quaternion.cpp
    ${OM}/src/math/Pose6D.cpp
    ${OCTOMAP_CPP_DIR}/dynamicEDT3D/src/dynamicEDT3D.cpp
)
target_include_directories(octomap_ref PUBLIC
    ${OM}/include
    ${OCTOMAP_CPP_DIR}/dynamicEDT3D/include
    ${OCTOMAP_CPP_DIR}/dynamicEDT3D/include/dynamicEDT3D
)

set(BENCH ${CMAKE_CURRENT_SOURCE_DIR}/../../benchmarks/cpp)
foreach(t dump_golden demo_stream_cpp diff_fuzz_cpp)
    add_executable(${t} ${t}.cpp)
    target_link_libraries(${t} PRIVATE octomap_ref)
endforeach()
foreach(t bench_mcap_cpp bench_memory bench_stress bench_stacks)
    add_executable(${t} ${BENCH}/${t}.cpp)
    target_link_libraries(${t} PRIVATE octomap_ref)
endforeach()

# Optional: OctoMap vs Bonxai head-to-head (needs a Bonxai checkout and Eigen 3).
set(BONXAI_DIR "" CACHE PATH "Path to a Bonxai checkout (optional)")
if(BONXAI_DIR)
    find_package(Eigen3 REQUIRED NO_MODULE)
    add_executable(bench_vs_bonxai ${BENCH}/bench_vs_bonxai.cpp
        ${BONXAI_DIR}/bonxai_map/src/probabilistic_map.cpp)
    target_include_directories(bench_vs_bonxai PRIVATE
        ${BONXAI_DIR}/bonxai_core/include ${BONXAI_DIR}/bonxai_map/include)
    target_link_libraries(bench_vs_bonxai PRIVATE Eigen3::Eigen)
    target_link_libraries(bench_vs_bonxai PRIVATE octomap_ref)
endif()

# Optional: conversion benchmark (needs `cargo build --release -p octomap-cxx` first).
set(OCTOMAP_CXX_LIB "" CACHE FILEPATH "Path to liboctomap_cxx.a (optional)")
if(OCTOMAP_CXX_LIB)
    find_package(Threads REQUIRED)
    add_executable(bench_convert ${BENCH}/bench_convert.cpp)
    target_include_directories(bench_convert PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../crates/octomap-cxx/include)
    target_link_libraries(bench_convert PRIVATE ${OCTOMAP_CXX_LIB} octomap_ref Threads::Threads ${CMAKE_DL_LIBS})
endif()
