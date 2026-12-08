cmake_minimum_required(VERSION 3.25)
project(ShapeTrail VERSION 1.0.0 LANGUAGES CXX)

option(SHAPETRAIL_BUILD_TESTS "Build image-analysis API tests" ${PROJECT_IS_TOP_LEVEL})
include(cmake/ShapeTrailOpenCV.cmake)

add_library(shapetrail src/tracker.cpp src/background.cpp)
add_library(ShapeTrail::shapetrail ALIAS shapetrail)
target_compile_features(shapetrail PUBLIC cxx_std_20)
target_link_libraries(shapetrail PUBLIC ShapeTrail::OpenCV)
target_include_directories(shapetrail PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
    $<INSTALL_INTERFACE:include>)
set_target_properties(shapetrail PROPERTIES POSITION_INDEPENDENT_CODE ON
    CXX_EXTENSIONS OFF VERSION ${PROJECT_VERSION} SOVERSION 1
    AUTOMOC OFF AUTOUIC OFF AUTORCC OFF)
if(MSVC)
    target_compile_options(shapetrail PRIVATE /permissive- /Zc:__cplusplus)
endif()
target_compile_options(shapetrail PUBLIC $<$<CXX_COMPILER_ID:MSVC>:/utf-8>)
include(GenerateExportHeader)
generate_export_header(shapetrail EXPORT_FILE_NAME include/shapetrail/export.hpp)
if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(shapetrail PUBLIC SHAPETRAIL_STATIC_DEFINE)
endif()

# Fingerprint implementation, public contract, and deterministic sampling for reproducible analysis.
set(_fingerprint "")
foreach(_source include/shapetrail/tracker.hpp src/tracker.cpp src/background.cpp
                src/background.hpp src/motion.hpp src/random.hpp src/normal_constants.hpp)
    file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/${_source}" _hash)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${_source}")
    string(APPEND _fingerprint "${_source}:${_hash}\n")
endforeach()
string(SHA256 SHAPETRAIL_FINGERPRINT "${_fingerprint}")
if(NOT PROJECT_IS_TOP_LEVEL)
    set(SHAPETRAIL_FINGERPRINT "${SHAPETRAIL_FINGERPRINT}" PARENT_SCOPE)
endif()

if(SHAPETRAIL_BUILD_TESTS)
    enable_testing()
    add_executable(shapetrail_api_test tests/api_test.cpp)
    target_link_libraries(shapetrail_api_test PRIVATE ShapeTrail::shapetrail)
    set_target_properties(shapetrail_api_test PROPERTIES AUTOMOC OFF AUTOUIC OFF AUTORCC OFF)
    add_test(NAME shapetrail_api COMMAND shapetrail_api_test)
endif()


include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
install(TARGETS shapetrail EXPORT ShapeTrailTargets
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/include/shapetrail/export.hpp"
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/shapetrail)
set(_config_dir "${CMAKE_INSTALL_LIBDIR}/cmake/ShapeTrail")
configure_package_config_file(cmake/ShapeTrailConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/ShapeTrailConfig.cmake" INSTALL_DESTINATION "${_config_dir}")
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/ShapeTrailConfigVersion.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(EXPORT ShapeTrailTargets NAMESPACE ShapeTrail:: DESTINATION "${_config_dir}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/ShapeTrailConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/ShapeTrailConfigVersion.cmake"
    cmake/ShapeTrailOpenCV.cmake DESTINATION "${_config_dir}")
install(FILES LICENSE third_party/numpy-LICENSE README.md DESTINATION ${CMAKE_INSTALL_DATADIR}/ShapeTrail)
