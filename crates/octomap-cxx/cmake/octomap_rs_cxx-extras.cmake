# Target for packages that call find_package(octomap_rs_cxx)
get_filename_component(_octomap_rs_prefix "${octomap_rs_cxx_DIR}/../../.." ABSOLUTE)
if(NOT TARGET octomap_rs::octomap_cxx)
    add_library(octomap_rs::octomap_cxx STATIC IMPORTED)
    set_target_properties(octomap_rs::octomap_cxx PROPERTIES
        IMPORTED_LOCATION "${_octomap_rs_prefix}/lib/liboctomap_cxx.a"
        INTERFACE_INCLUDE_DIRECTORIES "${_octomap_rs_prefix}/include")
    if(UNIX AND NOT APPLE)
        set_property(TARGET octomap_rs::octomap_cxx PROPERTY INTERFACE_LINK_LIBRARIES pthread dl m)
    endif()
endif()
unset(_octomap_rs_prefix)
