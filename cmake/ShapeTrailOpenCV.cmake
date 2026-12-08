if(TARGET ShapeTrail::OpenCV)
    return()
endif()
add_library(ShapeTrail::OpenCV INTERFACE IMPORTED GLOBAL)
# Reuse a caller-provided OpenCV target; installed consumers discover their own dependencies.
if(DEFINED SHAPETRAIL_OPENCV_TARGET AND TARGET "${SHAPETRAIL_OPENCV_TARGET}")
    set_property(TARGET ShapeTrail::OpenCV PROPERTY INTERFACE_LINK_LIBRARIES "${SHAPETRAIL_OPENCV_TARGET}")
elseif(SHAPETRAIL_OPENCV_WORLD_ROOT)
    # A Windows world package can be linked without an additional CUDA SDK.
    # Require one release library version instead of silently choosing between incompatible builds.
    set(_root "${SHAPETRAIL_OPENCV_WORLD_ROOT}")
    if(NOT EXISTS "${_root}/include/opencv2/core.hpp")
        message(FATAL_ERROR "SHAPETRAIL_OPENCV_WORLD_ROOT must contain include/opencv2/core.hpp")
    endif()
    file(GLOB_RECURSE _world LIST_DIRECTORIES FALSE "${_root}/opencv_world*.lib")
    list(FILTER _world EXCLUDE REGEX "d\\.lib$")
    list(LENGTH _world _count)
    if(NOT _count EQUAL 1)
        message(FATAL_ERROR "Expected exactly one release opencv_world*.lib under ${_root}; use OpenCV_DIR for a modular package")
    endif()
    list(GET _world 0 _release)
    string(REGEX REPLACE "\\.lib$" "d.lib" _debug "${_release}")
    add_library(ShapeTrail::OpenCVWorld UNKNOWN IMPORTED GLOBAL)
    set_target_properties(ShapeTrail::OpenCVWorld PROPERTIES IMPORTED_LOCATION "${_release}")
    if(EXISTS "${_debug}")
        set_target_properties(ShapeTrail::OpenCVWorld PROPERTIES IMPORTED_LOCATION_DEBUG "${_debug}")
    endif()
    set_target_properties(ShapeTrail::OpenCV PROPERTIES
        INTERFACE_LINK_LIBRARIES ShapeTrail::OpenCVWorld
        INTERFACE_INCLUDE_DIRECTORIES "${_root}/include")
else()
    find_package(OpenCV 4 CONFIG REQUIRED COMPONENTS core imgproc video calib3d photo)
    set_target_properties(ShapeTrail::OpenCV PROPERTIES
        INTERFACE_LINK_LIBRARIES "${OpenCV_LIBS}"
        INTERFACE_INCLUDE_DIRECTORIES "${OpenCV_INCLUDE_DIRS}")
endif()
